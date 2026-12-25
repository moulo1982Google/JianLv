//! 跨平台纯安全 COFF / ELF 目标文件审计器与重定位算术核（Step 3A §5.4，零 `unsafe`、无 `#[cfg]`、Miri 洁净）。
//!
//! 关键安全边界（闭环 C-04 / C-05 / M-05）：
//! 1. 仅支持 `x86_64` Windows COFF 与 `x86_64` Linux ELF；其余架构/OS 确定性 Fail-Closed 拒绝；
//! 2. 节区白名单仅接纳代码节（`.text*`）与只读数据节（`.rodata*`/`.rdata*`），安全忽略元数据节，
//!    拒绝任何可写数据节、BSS 节、TLS 节或未知可分配节；
//! 3. 零外部未定义符号（0 External Imports），绝不调用任何 `memcpy`/`__chkstk` 等外部 C 符号；
//! 4. 绝不依赖 Windows COFF 恒为 0 的 `Symbol::size()`，统一校核 `sym_sec_offset + record.code_len <= sec_len`
//!    并验证全函数区间严格互不重叠；
//! 5. COFF 白名单移除 `ADDR32NB` 仅保留 `ADDR64` 与 `REL32..=REL32_5`；ELF 仅保留 `64/PC32/PLT32/32/32S/PC64`；
//! 6. 重定位数学与边界检查完全位于纯安全函数 `apply_relocations_to_buffer`，可在双平台与 Miri 下 100% 实测。

use crate::aot_format::{
    AotTargetArch, AotTargetOs, CompiledFnRecord, MAX_AOT_OBJ_BYTES, MIN_AOT_OBJ_BYTES,
};
use crate::JitCompileError;
use jian_vm::jit_hook::NativePcSpan;
use object::{
    BinaryFormat, Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget,
    SectionFlags, SectionIndex, SectionKind, SymbolKind,
};
use std::collections::HashMap;

// 平台节标志常量（ELF / PE-COFF 规范，用于强制拦截可写节伪装成 .text/.rodata）
const ELF_SHF_WRITE: u64 = 0x1;
const ELF_SHF_ALLOC: u64 = 0x2;
const COFF_IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

// Windows x86_64 COFF 重定位类型白名单常量（PE/COFF 规范 §5.2.1）
const IMAGE_REL_AMD64_ADDR64: u16 = 0x0001;
const IMAGE_REL_AMD64_REL32: u16 = 0x0004;
const IMAGE_REL_AMD64_REL32_1: u16 = 0x0005;
const IMAGE_REL_AMD64_REL32_2: u16 = 0x0006;
const IMAGE_REL_AMD64_REL32_3: u16 = 0x0007;
const IMAGE_REL_AMD64_REL32_4: u16 = 0x0008;
const IMAGE_REL_AMD64_REL32_5: u16 = 0x0009;

// Linux x86_64 ELF 重定位类型白名单常量（System V AMD64 ABI）
const R_X86_64_64: u32 = 1;
const R_X86_64_PC32: u32 = 2;
const R_X86_64_PLT32: u32 = 4;
const R_X86_64_32: u32 = 10;
const R_X86_64_32S: u32 = 11;
const R_X86_64_PC64: u32 = 24;

/// 经白名单审计通过的单条重定位指令。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidatedRelocKind {
    /// 64 位绝对地址：`S + A`（COFF `ADDR64` 含隐式原值；ELF `R_X86_64_64` 用显式 `addend`）。
    Abs64 { addend: i64, implicit: bool },
    /// 32 位 PC 相对偏移：`S + A - (P + adjust)`，严格校验落入 `i32` 范围。
    PcRel32 {
        addend: i64,
        adjust: i64,
        implicit: bool,
    },
    /// 64 位 PC 相对偏移：`S + A - P`（ELF `R_X86_64_PC64`）。
    PcRel64 { addend: i64 },
    /// 32 位无符号绝对地址：`S + A` 落入 `u32`（ELF `R_X86_64_32`）。
    Abs32Unsigned { addend: i64 },
    /// 32 位有符号绝对地址：`S + A` 落入 `i32`（ELF `R_X86_64_32S`）。
    Abs32Signed { addend: i64 },
}

impl ValidatedRelocKind {
    pub const fn patch_width(self) -> usize {
        match self {
            Self::Abs64 { .. } | Self::PcRel64 { .. } => 8,
            Self::PcRel32 { .. } | Self::Abs32Unsigned { .. } | Self::Abs32Signed { .. } => 4,
        }
    }
}

/// 经审计的单一平坦镜像重定位记录。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedReloc {
    pub patch_offset: usize,
    pub target_offset: usize,
    pub kind: ValidatedRelocKind,
}

/// 经审计通过的单个函数在平坦只读可执行镜像中的定位与 SourceMap。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedAotFn {
    pub fn_id: u32,
    pub is_coro: bool,
    pub image_offset: usize,
    pub code_len: u32,
    pub spans: Vec<NativePcSpan>,
}

/// 跨平台纯安全审计输出的平坦镜像装载计划（供 `aot_mem.rs` 写入 RW 页并切 RX）。
#[derive(Clone, Debug)]
pub struct ValidatedAotImage {
    pub image_bytes: Vec<u8>,
    pub relocs: Vec<ValidatedReloc>,
    pub functions: Vec<ResolvedAotFn>,
}

fn align_up(v: usize, align: usize) -> Option<usize> {
    let a = align.max(1);
    if !a.is_power_of_two() {
        return None;
    }
    let rem = v & (a - 1);
    if rem == 0 {
        Some(v)
    } else {
        v.checked_add(a - rem)
    }
}

fn section_is_writable(flags: SectionFlags) -> bool {
    match flags {
        SectionFlags::Elf { sh_flags, .. } => (sh_flags.0 & ELF_SHF_WRITE) != 0,
        SectionFlags::Coff { characteristics } => (characteristics.0 & COFF_IMAGE_SCN_MEM_WRITE) != 0,
        _ => false,
    }
}

/// 判断一个未映射的节是否属于允许安全忽略的非执行元数据/异常表节（严禁放行可写节或数据/BSS/TLS 节）。
fn is_ignorable_metadata_section(name: &str, kind: SectionKind, flags: SectionFlags) -> bool {
    if section_is_writable(flags) {
        return false;
    }
    if matches!(
        kind,
        SectionKind::Data
            | SectionKind::UninitializedData
            | SectionKind::Tls
            | SectionKind::UninitializedTls
            | SectionKind::Text
    ) {
        return false;
    }
    // ELF SHF_ALLOC 只读非映射节仅允许异常展开表与 note（禁止未知 SHF_ALLOC 节混入）
    if let SectionFlags::Elf { sh_flags, .. } = flags {
        if (sh_flags.0 & ELF_SHF_ALLOC) != 0 {
            return name == ".eh_frame" || name.starts_with(".note");
        }
    }
    if matches!(
        kind,
        SectionKind::Metadata
            | SectionKind::Debug
            | SectionKind::OtherString
            | SectionKind::Linker
            | SectionKind::Note
    ) {
        return true;
    }
    name.is_empty()
        || name == ".comment"
        || name == ".pdata"
        || name == ".xdata"
        || name == ".eh_frame"
        || name == ".drectve"
        || name == ".llvm_addrsig"
        || name == ".strtab"
        || name == ".symtab"
        || name == ".shstrtab"
        || name.starts_with(".note")
        || name.starts_with(".debug")
        || name.starts_with(".rela.")
        || name.starts_with(".rel.")
}

/// 判断节区是否属于允许装入连续只读可执行镜像的代码节或只读常量节（严格以 `SectionKind` 与不可写标志为准，闭环 Major-01）。
fn classify_mapped_section(kind: SectionKind, flags: SectionFlags) -> Option<bool> {
    if section_is_writable(flags) {
        return None;
    }
    match kind {
        SectionKind::Text => Some(true),
        SectionKind::ReadOnlyData
        | SectionKind::ReadOnlyString
        | SectionKind::ReadOnlyDataWithRel => Some(false),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct MappedSectionInfo {
    image_offset: usize,
    len: usize,
    is_text: bool,
}

/// 对 `cranelift-object` 或外部传入的 COFF / ELF 目标字节执行全量纯安全只读审计。
pub fn validate_aot_object_bytes(
    obj_bytes: &[u8],
    expected_arch: AotTargetArch,
    expected_os: AotTargetOs,
    compiled_fns: &[CompiledFnRecord],
) -> Result<ValidatedAotImage, JitCompileError> {
    if !(MIN_AOT_OBJ_BYTES..=MAX_AOT_OBJ_BYTES).contains(&obj_bytes.len()) {
        return Err(JitCompileError::AotInvalid(format!(
            "object byte size {} out of bounds",
            obj_bytes.len()
        )));
    }

    // Step 3A 支持矩阵：严格限定 x86_64 Windows COFF 与 x86_64 Linux ELF
    let expected_format = match (expected_arch, expected_os) {
        (AotTargetArch::X86_64, AotTargetOs::Windows) => BinaryFormat::Coff,
        (AotTargetArch::X86_64, AotTargetOs::Linux) => BinaryFormat::Elf,
        _ => {
            return Err(JitCompileError::AotInvalid(format!(
                "unsupported AOT loader target ({expected_arch:?}, {expected_os:?})"
            )));
        }
    };

    let file = object::File::parse(obj_bytes)
        .map_err(|e| JitCompileError::AotInvalid(format!("failed to parse object file: {e}")))?;

    if file.format() != expected_format {
        return Err(JitCompileError::AotInvalid(format!(
            "object format {:?} mismatches expected {expected_format:?}",
            file.format()
        )));
    }
    if file.architecture() != object::Architecture::X86_64 {
        return Err(JitCompileError::AotInvalid(format!(
            "unsupported object architecture {:?}",
            file.architecture()
        )));
    }

    // 阶段 1：严格节区白名单扫描并拼装 16 字节对齐平坦镜像
    let mut image_bytes: Vec<u8> = Vec::new();
    let mut mapped_sections: HashMap<SectionIndex, MappedSectionInfo> = HashMap::new();

    for sec in file.sections() {
        let name = sec
            .name()
            .map_err(|e| JitCompileError::AotInvalid(format!("invalid section name: {e}")))?;
        let kind = sec.kind();
        let flags = sec.flags();
        let data = sec
            .data()
            .map_err(|e| JitCompileError::AotInvalid(format!("failed to read section '{name}': {e}")))?;

        if let Some(is_text) = classify_mapped_section(kind, flags) {
            if sec.address() != 0 {
                return Err(JitCompileError::AotInvalid(format!(
                    "relocatable section '{name}' must have zero base address, got 0x{:x}",
                    sec.address()
                )));
            }
            if sec.size() != data.len() as u64 {
                return Err(JitCompileError::AotInvalid(format!(
                    "section '{name}' virtual size {} != raw data len {}",
                    sec.size(),
                    data.len()
                )));
            }
            let align = usize::try_from(sec.align())
                .unwrap_or(16)
                .clamp(16, 4096);
            if !align.is_power_of_two() {
                return Err(JitCompileError::AotInvalid(format!(
                    "section '{name}' non-power-of-two align {align}"
                )));
            }
            let offset = align_up(image_bytes.len(), align)
                .ok_or_else(|| JitCompileError::AotInvalid("image offset overflow".to_string()))?;
            let end = offset
                .checked_add(data.len())
                .ok_or_else(|| JitCompileError::AotInvalid("image size overflow".to_string()))?;
            if end > MAX_AOT_OBJ_BYTES {
                return Err(JitCompileError::AotInvalid(format!(
                    "mapped image size {end} exceeds {MAX_AOT_OBJ_BYTES}"
                )));
            }
            image_bytes.resize(offset, 0);
            image_bytes.extend_from_slice(data);
            mapped_sections.insert(
                sec.index(),
                MappedSectionInfo {
                    image_offset: offset,
                    len: data.len(),
                    is_text,
                },
            );
        } else if is_ignorable_metadata_section(name, kind, flags) {
            continue;
        } else if data.is_empty() && sec.size() == 0 && !section_is_writable(flags) && matches!(kind, SectionKind::Data | SectionKind::UninitializedData | SectionKind::Unknown) {
            // 部分工具链会发出 0 字节不可写空占位节，严格要求 size == 0 且无数据方可跳过
            continue;
        } else if data.is_empty() && sec.size() == 0 && matches!(name, ".data" | ".bss") && matches!(kind, SectionKind::Data | SectionKind::UninitializedData) {
            // 部分平台默认生成 0 字节空 `.data`/`.bss` 占位节，严格要求 size == 0 且 0 字节数据
            continue;
        } else {
            return Err(JitCompileError::AotInvalid(format!(
                "forbidden writable or unrecognized section '{name}' (kind={kind:?}, size={})",
                sec.size()
            )));
        }
    }

    if image_bytes.is_empty() && !compiled_fns.is_empty() {
        return Err(JitCompileError::AotInvalid(
            "object contains no executable code sections".to_string(),
        ));
    }

    // 阶段 2：零外部未定义符号审查 & 构建已定义代码符号索引
    let mut text_symbols: HashMap<String, (SectionIndex, usize, usize)> = HashMap::new();
    for sym in file.symbols() {
        let kind = sym.kind();
        let name = sym.name().unwrap_or("");
        if sym.is_undefined() {
            // 仅跳过对象格式自身占位空符号/文件名元数据，严拒任何外部未定义导入符号
            if !matches!(kind, SymbolKind::Unknown | SymbolKind::File | SymbolKind::Section)
                || !name.is_empty()
            {
                return Err(JitCompileError::AotInvalid(format!(
                    "forbidden undefined external symbol '{name}' (kind={kind:?})"
                )));
            }
            continue;
        }
        if let Some(sec_idx) = sym.section_index() {
            if let Some(info) = mapped_sections.get(&sec_idx) {
                let sec_off = usize::try_from(sym.address()).map_err(|_| {
                    JitCompileError::AotInvalid(format!("symbol '{name}' address overflow"))
                })?;
                if sec_off > info.len {
                    return Err(JitCompileError::AotInvalid(format!(
                        "symbol '{name}' offset {sec_off} exceeds section length {}",
                        info.len
                    )));
                }
                if info.is_text && !name.is_empty() && kind != SymbolKind::Section {
                    let img_off = info.image_offset.checked_add(sec_off).ok_or_else(|| {
                        JitCompileError::AotInvalid("symbol image offset overflow".to_string())
                    })?;
                    if text_symbols
                        .insert(name.to_string(), (sec_idx, sec_off, img_off))
                        .is_some()
                    {
                        return Err(JitCompileError::AotInvalid(format!(
                            "duplicate text symbol '{name}'"
                        )));
                    }
                }
            }
        }
    }

    // 阶段 3：核验所有 `CompiledFnRecord` 符号存在、`sym_off + code_len <= sec_len` 且区间互不重叠（闭环 C-05）
    let mut functions = Vec::with_capacity(compiled_fns.len());
    let mut ranges: Vec<(usize, usize, u32)> = Vec::with_capacity(compiled_fns.len());
    for rec in compiled_fns {
        let &(sec_idx, sec_off, img_off) = text_symbols.get(&rec.sym_name).ok_or_else(|| {
            JitCompileError::AotInvalid(format!(
                "missing text symbol '{}' for fn_id={}",
                rec.sym_name, rec.fn_id
            ))
        })?;
        let sec_info = mapped_sections[&sec_idx];
        let code_len = rec.code_len as usize;
        let sec_end = sec_off.checked_add(code_len).ok_or_else(|| {
            JitCompileError::AotInvalid(format!("code_len overflow for fn_id={}", rec.fn_id))
        })?;
        if sec_end > sec_info.len {
            return Err(JitCompileError::AotInvalid(format!(
                "symbol '{}' end {sec_end} (off={sec_off} + code_len={code_len}) exceeds section len {}",
                rec.sym_name, sec_info.len
            )));
        }
        let img_end = img_off + code_len;
        ranges.push((img_off, img_end, rec.fn_id));
        functions.push(ResolvedAotFn {
            fn_id: rec.fn_id,
            is_coro: rec.is_coro,
            image_offset: img_off,
            code_len: rec.code_len,
            spans: rec.spans.clone(),
        });
    }
    ranges.sort_by_key(|&(s, _, _)| s);
    for w in ranges.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(JitCompileError::AotInvalid(format!(
                "overlapping AOT function ranges: F{} [{}..{}) overlaps F{} [{}..{})",
                w[0].2, w[0].0, w[0].1, w[1].2, w[1].0, w[1].1
            )));
        }
    }

    // 阶段 4：严格重定位白名单审计（闭环 C-04：COFF 移除 ADDR32NB；ELF 拒绝 GOT/未知类型）
    let mut relocs = Vec::new();
    for sec in file.sections() {
        let Some(&sec_info) = mapped_sections.get(&sec.index()) else {
            continue;
        };
        let sec_name = sec.name().unwrap_or("");
        for (rel_off_u64, rel) in sec.relocations() {
            let rel_off = usize::try_from(rel_off_u64).map_err(|_| {
                JitCompileError::AotInvalid("relocation offset overflow".to_string())
            })?;

            let target_offset = match rel.target() {
                RelocationTarget::Symbol(sym_idx) => {
                    let sym = file.symbol_by_index(sym_idx).map_err(|e| {
                        JitCompileError::AotInvalid(format!(
                            "invalid relocation target symbol in '{sec_name}': {e}"
                        ))
                    })?;
                    if sym.is_undefined() {
                        return Err(JitCompileError::AotInvalid(format!(
                            "relocation in '{sec_name}' references undefined symbol '{}'",
                            sym.name().unwrap_or("")
                        )));
                    }
                    let t_sec = sym.section_index().ok_or_else(|| {
                        JitCompileError::AotInvalid(format!(
                            "relocation target symbol '{}' has no section",
                            sym.name().unwrap_or("")
                        ))
                    })?;
                    let t_info = mapped_sections.get(&t_sec).ok_or_else(|| {
                        JitCompileError::AotInvalid(format!(
                            "relocation target symbol '{}' points to unmapped section",
                            sym.name().unwrap_or("")
                        ))
                    })?;
                    let t_off = usize::try_from(sym.address()).map_err(|_| {
                        JitCompileError::AotInvalid("relocation target address overflow".to_string())
                    })?;
                    if t_off > t_info.len {
                        return Err(JitCompileError::AotInvalid(format!(
                            "relocation target symbol offset {t_off} exceeds section len {}",
                            t_info.len
                        )));
                    }
                    t_info.image_offset.checked_add(t_off).ok_or_else(|| {
                        JitCompileError::AotInvalid("relocation target offset overflow".to_string())
                    })?
                }
                RelocationTarget::Section(t_sec) => {
                    let t_info = mapped_sections.get(&t_sec).ok_or_else(|| {
                        JitCompileError::AotInvalid(format!(
                            "relocation in '{sec_name}' targets unmapped section"
                        ))
                    })?;
                    t_info.image_offset
                }
                other => {
                    return Err(JitCompileError::AotInvalid(format!(
                        "unsupported relocation target {other:?} in '{sec_name}'"
                    )));
                }
            };

            let kind = match (expected_format, rel.flags()) {
                (BinaryFormat::Coff, RelocationFlags::Coff { typ }) => {
                    // PE/COFF 格式无显式加数字段；`object` 会把 `-adjust` (-4..-9) 预填进 `rel.addend()`，
                    // 此处必须固定 `addend: 0` 并仅使用规范 `adjust` 与隐式字节槽，防止双扣 4..9 字节！
                    let implicit = rel.has_implicit_addend();
                    match typ.0 {
                        IMAGE_REL_AMD64_ADDR64 => ValidatedRelocKind::Abs64 {
                            addend: 0,
                            implicit,
                        },
                        IMAGE_REL_AMD64_REL32 => ValidatedRelocKind::PcRel32 {
                            addend: 0,
                            adjust: 4,
                            implicit,
                        },
                        IMAGE_REL_AMD64_REL32_1 => ValidatedRelocKind::PcRel32 {
                            addend: 0,
                            adjust: 5,
                            implicit,
                        },
                        IMAGE_REL_AMD64_REL32_2 => ValidatedRelocKind::PcRel32 {
                            addend: 0,
                            adjust: 6,
                            implicit,
                        },
                        IMAGE_REL_AMD64_REL32_3 => ValidatedRelocKind::PcRel32 {
                            addend: 0,
                            adjust: 7,
                            implicit,
                        },
                        IMAGE_REL_AMD64_REL32_4 => ValidatedRelocKind::PcRel32 {
                            addend: 0,
                            adjust: 8,
                            implicit,
                        },
                        IMAGE_REL_AMD64_REL32_5 => ValidatedRelocKind::PcRel32 {
                            addend: 0,
                            adjust: 9,
                            implicit,
                        },
                        other => {
                            return Err(JitCompileError::AotInvalid(format!(
                                "disallowed COFF x86_64 relocation type 0x{other:x} in '{sec_name}'"
                            )));
                        }
                    }
                }
                (BinaryFormat::Elf, RelocationFlags::Elf { r_type }) => {
                    if rel.has_implicit_addend() {
                        return Err(JitCompileError::AotInvalid(format!(
                            "ELF x86_64 relocation must use RELA explicit addend in '{sec_name}'"
                        )));
                    }
                    let addend = rel.addend();
                    match r_type.0 {
                        R_X86_64_64 => ValidatedRelocKind::Abs64 {
                            addend,
                            implicit: false,
                        },
                        R_X86_64_PC32 | R_X86_64_PLT32 => ValidatedRelocKind::PcRel32 {
                            addend,
                            adjust: 0,
                            implicit: false,
                        },
                        R_X86_64_PC64 => ValidatedRelocKind::PcRel64 { addend },
                        R_X86_64_32 => ValidatedRelocKind::Abs32Unsigned { addend },
                        R_X86_64_32S => ValidatedRelocKind::Abs32Signed { addend },
                        other => {
                            return Err(JitCompileError::AotInvalid(format!(
                                "disallowed ELF x86_64 relocation type {other} in '{sec_name}'"
                            )));
                        }
                    }
                }
                (_, other) => {
                    return Err(JitCompileError::AotInvalid(format!(
                        "unexpected relocation flags {other:?} in '{sec_name}'"
                    )));
                }
            };

            let width = kind.patch_width();
            let rel_end = rel_off.checked_add(width).ok_or_else(|| {
                JitCompileError::AotInvalid("relocation patch end overflow".to_string())
            })?;
            if rel_end > sec_info.len {
                return Err(JitCompileError::AotInvalid(format!(
                    "relocation patch [{rel_off}..{rel_end}) out of section '{sec_name}' bounds ({})",
                    sec_info.len
                )));
            }
            let patch_offset = sec_info.image_offset + rel_off;
            let reloc = ValidatedReloc {
                patch_offset,
                target_offset,
                kind,
            };
            verify_reloc_effective_target(&image_bytes, &reloc)?;
            relocs.push(reloc);
        }
    }

    Ok(ValidatedAotImage {
        image_bytes,
        relocs,
        functions,
    })
}

/// 校核单条重定位在叠加 `addend` 与隐式加数后的有效目标偏移是否严格落在本镜像边界内（闭环 Major-01）。
fn verify_reloc_effective_target(
    buf: &[u8],
    r: &ValidatedReloc,
) -> Result<(), JitCompileError> {
    let width = r.kind.patch_width();
    let end = r
        .patch_offset
        .checked_add(width)
        .ok_or_else(|| JitCompileError::AotInvalid("reloc patch_offset overflow".to_string()))?;
    if end > buf.len() || r.target_offset > buf.len() {
        return Err(JitCompileError::AotInvalid(format!(
            "reloc out of buffer bounds: patch=[{}..{}), target={}, len={}",
            r.patch_offset,
            end,
            r.target_offset,
            buf.len()
        )));
    }
    let buf_len_i = buf.len() as i128;
    let t_off = r.target_offset as i128;
    match r.kind {
        ValidatedRelocKind::Abs64 { addend, implicit } => {
            let imp = if implicit {
                i64::from_le_bytes(buf[r.patch_offset..end].try_into().unwrap()) as i128
            } else {
                0i128
            };
            let eff = t_off + (addend as i128) + imp;
            if eff < 0 || eff > buf_len_i {
                return Err(JitCompileError::AotInvalid(format!(
                    "Abs64 effective target offset {eff} out of image bounds [0..={buf_len_i}]"
                )));
            }
        }
        ValidatedRelocKind::PcRel32 {
            addend,
            implicit,
            ..
        } => {
            if implicit {
                let imp = i32::from_le_bytes(buf[r.patch_offset..end].try_into().unwrap()) as i128;
                let eff = t_off + (addend as i128) + imp;
                if eff < 0 || eff > buf_len_i {
                    return Err(JitCompileError::AotInvalid(format!(
                        "COFF PcRel32 effective target offset {eff} out of image bounds [0..={buf_len_i}]"
                    )));
                }
            } else {
                // ELF RELA: A = target_inner - rip_tail（x86_64 指令尾长 rip_tail ∈ [4, 8]）
                let eff_at_4 = t_off + (addend as i128) + 4;
                if eff_at_4 < -4 || eff_at_4 > buf_len_i {
                    return Err(JitCompileError::AotInvalid(format!(
                        "ELF PcRel32 effective target offset {eff_at_4} out of image bounds [-4..={buf_len_i}]"
                    )));
                }
            }
        }
        ValidatedRelocKind::PcRel64 { addend }
        | ValidatedRelocKind::Abs32Unsigned { addend }
        | ValidatedRelocKind::Abs32Signed { addend } => {
            let eff = t_off + (addend as i128);
            if eff < 0 || eff > buf_len_i {
                return Err(JitCompileError::AotInvalid(format!(
                    "relocation effective target offset {eff} out of image bounds [0..={buf_len_i}]"
                )));
            }
        }
    }
    Ok(())
}

/// 纯安全重定位修补核：在 RW 字节切片上按 `base_addr` 应用全部已审计重定位并严检有效目标及 32 位范围不溢出。
pub fn apply_relocations_to_buffer(
    buf: &mut [u8],
    base_addr: usize,
    relocs: &[ValidatedReloc],
) -> Result<(), JitCompileError> {
    let base = base_addr as u128;
    for r in relocs {
        verify_reloc_effective_target(buf, r)?;
        let width = r.kind.patch_width();
        let end = r.patch_offset + width;

        let s_addr = base
            .checked_add(r.target_offset as u128)
            .ok_or_else(|| JitCompileError::AotInvalid("target addr overflow".to_string()))?
            as i128;
        let p_addr = base
            .checked_add(r.patch_offset as u128)
            .ok_or_else(|| JitCompileError::AotInvalid("patch addr overflow".to_string()))?
            as i128;

        match r.kind {
            ValidatedRelocKind::Abs64 { addend, implicit } => {
                let imp = if implicit {
                    i64::from_le_bytes(buf[r.patch_offset..end].try_into().unwrap()) as i128
                } else {
                    0i128
                };
                let val = s_addr
                    .wrapping_add(addend as i128)
                    .wrapping_add(imp);
                let out = u64::try_from(val).map_err(|_| {
                    JitCompileError::AotInvalid("Abs64 relocation out of u64 range".to_string())
                })?;
                buf[r.patch_offset..end].copy_from_slice(&out.to_le_bytes());
            }
            ValidatedRelocKind::PcRel32 {
                addend,
                adjust,
                implicit,
            } => {
                let imp = if implicit {
                    i32::from_le_bytes(buf[r.patch_offset..end].try_into().unwrap()) as i128
                } else {
                    0i128
                };
                let delta = s_addr + (addend as i128) + imp - (p_addr + (adjust as i128));
                let disp = i32::try_from(delta).map_err(|_| {
                    JitCompileError::AotInvalid(format!(
                        "PcRel32 relocation overflow: delta={delta}"
                    ))
                })?;
                buf[r.patch_offset..end].copy_from_slice(&disp.to_le_bytes());
            }
            ValidatedRelocKind::PcRel64 { addend } => {
                let delta = s_addr + (addend as i128) - p_addr;
                let disp = i64::try_from(delta).map_err(|_| {
                    JitCompileError::AotInvalid(format!(
                        "PcRel64 relocation overflow: delta={delta}"
                    ))
                })?;
                buf[r.patch_offset..end].copy_from_slice(&disp.to_le_bytes());
            }
            ValidatedRelocKind::Abs32Unsigned { addend } => {
                let val = s_addr + (addend as i128);
                let out = u32::try_from(val).map_err(|_| {
                    JitCompileError::AotInvalid(format!(
                        "Abs32Unsigned relocation overflow: val={val}"
                    ))
                })?;
                buf[r.patch_offset..end].copy_from_slice(&out.to_le_bytes());
            }
            ValidatedRelocKind::Abs32Signed { addend } => {
                let val = s_addr + (addend as i128);
                let out = i32::try_from(val).map_err(|_| {
                    JitCompileError::AotInvalid(format!(
                        "Abs32Signed relocation overflow: val={val}"
                    ))
                })?;
                buf[r.patch_offset..end].copy_from_slice(&out.to_le_bytes());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_relocations_pure_arithmetic_and_overflow_rejection() {
        let mut buf = vec![0u8; 64];
        // 写入 COFF 隐式加数 +8
        buf[8..12].copy_from_slice(&8i32.to_le_bytes());
        let relocs = vec![
            ValidatedReloc {
                patch_offset: 8,
                target_offset: 32,
                kind: ValidatedRelocKind::PcRel32 {
                    addend: 0,
                    adjust: 4,
                    implicit: true,
                },
            },
            ValidatedReloc {
                patch_offset: 16,
                target_offset: 40,
                kind: ValidatedRelocKind::Abs64 {
                    addend: 4,
                    implicit: false,
                },
            },
        ];
        apply_relocations_to_buffer(&mut buf, 0x1000_0000, &relocs).expect("apply ok");
        // S(0x1000_0020) + 8 - (P(0x1000_0008) + 4) = 0x20 + 8 - 0x0c = 28
        assert_eq!(i32::from_le_bytes(buf[8..12].try_into().unwrap()), 28);
        assert_eq!(
            u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            0x1000_002C
        );

        // 32 位有符号溢出（高地址 Abs32Signed）必被 Fail-Closed 拒绝
        let bad = vec![ValidatedReloc {
            patch_offset: 0,
            target_offset: 0,
            kind: ValidatedRelocKind::Abs32Signed { addend: 0 },
        }];
        assert!(apply_relocations_to_buffer(&mut buf, 0x0001_0000_0000, &bad).is_err());

        // 越界 patch_offset 必被拒绝
        let oob = vec![ValidatedReloc {
            patch_offset: 62,
            target_offset: 0,
            kind: ValidatedRelocKind::PcRel32 {
                addend: 0,
                adjust: 0,
                implicit: false,
            },
        }];
        assert!(apply_relocations_to_buffer(&mut buf, 0x1000, &oob).is_err());
    }
}
