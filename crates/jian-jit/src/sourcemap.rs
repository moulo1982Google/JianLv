//! 硬件精确 `JitSourceMap` 采集、归并、序列化与绝对地址反查（Step 3A §6，闭环 C-05）。
//!
//! 关键不变量：
//! - 严格遵从 Cranelift `0.138` `MaybeRelSourceLoc` 语义：`if loc.is_abs() { loc.as_abs() } else { loc.relocate(base) }`；
//! - `code_len` 统一源自 `CompiledCode::buffer.total_size()` 并持久化进 `JIAN_AOT_V1`（绝不依赖 COFF 恒为 0 的 `Symbol::size()`）；
//! - `resolve_addr_in_index` 对函数体内未映射的序言/尾声空洞兜底返回 `(jbc_pc = 0, fallback_line)`，越界返回 `None`。

use cranelift_codegen::ir::SourceLoc;
use cranelift_codegen::{CompiledCode, MachSrcLoc};
use jian_vm::jbc::JbcFunc;
use jian_vm::jit_hook::{JitSourceMap, NativePcSpan, ResolvedJitLocation};

/// 从 `define_function` 刚定型的 `CompiledCode` 精确提取并归并单函数 `JitSourceMap`。
pub fn extract_sourcemap_from_compiled(
    fn_id: usize,
    jbc_func: &JbcFunc,
    base_srcloc: SourceLoc,
    compiled: &CompiledCode,
) -> JitSourceMap {
    let code_len = compiled.buffer.total_size();
    let raw_locs: &[MachSrcLoc] = compiled.buffer.get_srclocs_sorted();
    let mut spans: Vec<NativePcSpan> = Vec::with_capacity(raw_locs.len());

    for &MachSrcLoc { start, end, loc } in raw_locs {
        let srcloc = if loc.is_abs() {
            loc.as_abs()
        } else {
            loc.relocate(base_srcloc)
        };
        if srcloc.is_default() || start >= end || end > code_len {
            continue;
        }
        let jbc_pc = srcloc.bits();
        let source_line = jbc_func.lookup_line(jbc_pc as usize);

        if let Some(last) = spans.last_mut() {
            if last.native_end == start && last.jbc_pc == jbc_pc && last.source_line == source_line
            {
                last.native_end = end;
                continue;
            }
            // 防御性保证严格非重叠升序
            if start < last.native_end {
                continue;
            }
        }
        spans.push(NativePcSpan {
            native_start: start,
            native_end: end,
            jbc_pc,
            source_line,
        });
    }

    JitSourceMap {
        fn_id: fn_id as u32,
        fn_name: jbc_func.name.clone(),
        file: jbc_func.file.clone(),
        code_len,
        spans,
    }
}

/// 已定型函数在虚拟地址空间的有序索引项（按 `start_addr` 严格升序且互不重叠）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddrIndexEntry {
    pub start_addr: usize,
    pub end_addr: usize,
    pub fn_id: usize,
    pub entry_line: u32,
}

/// 在升序不重叠 `addr_index` 中按绝对机器码地址 `O(log F + log S)` 反查源码位置。
///
/// 若地址落于 `[start_addr, end_addr)` 内的未映射序言/尾声空洞，兜底返回 `(jbc_pc = 0, entry_line)`。
pub fn resolve_addr_in_index(
    addr_index: &[AddrIndexEntry],
    maps: &[Option<JitSourceMap>],
    addr: usize,
) -> Option<ResolvedJitLocation> {
    if addr_index.is_empty() {
        return None;
    }
    let idx = addr_index.partition_point(|e| e.start_addr <= addr);
    if idx == 0 {
        return None;
    }
    let entry = addr_index[idx - 1];
    if addr < entry.start_addr || addr >= entry.end_addr {
        return None;
    }
    let native_offset = u32::try_from(addr - entry.start_addr).ok()?;
    let map = maps.get(entry.fn_id)?.as_ref()?;
    let (jbc_pc, source_line) = match map.lookup_offset(native_offset) {
        Some(span) => (span.jbc_pc, span.source_line),
        None => (0, entry.entry_line),
    };
    Some(ResolvedJitLocation {
        fn_id: map.fn_id,
        fn_name: map.fn_name.clone(),
        file: map.file.clone(),
        native_offset,
        jbc_pc,
        source_line,
    })
}

/// 按确定性小端格式序列化 `JitSourceMap` 的 `code_len` 与 `spans`（供 `JIAN_AOT_V1` 持久化）。
pub fn encode_sourcemap_spans(map: &JitSourceMap, out: &mut Vec<u8>) {
    out.extend_from_slice(&map.code_len.to_le_bytes());
    out.extend_from_slice(&(map.spans.len() as u32).to_le_bytes());
    for s in &map.spans {
        out.extend_from_slice(&s.native_start.to_le_bytes());
        out.extend_from_slice(&s.native_end.to_le_bytes());
        out.extend_from_slice(&s.jbc_pc.to_le_bytes());
        out.extend_from_slice(&s.source_line.to_le_bytes());
    }
}

/// 反序列化并严格校验 `code_len` 与升序不重叠 `spans`（防止恶意 `.jaot` 注入非法区间或 OOM）。
pub fn decode_sourcemap_spans(
    fn_id: u32,
    fn_name: String,
    file: String,
    data: &[u8],
    pos: &mut usize,
) -> Result<JitSourceMap, String> {
    const MAX_SPANS_PER_FN: usize = 262_144;
    let read_u32 = |buf: &[u8], p: &mut usize| -> Result<u32, String> {
        let end = p
            .checked_add(4)
            .ok_or_else(|| "sourcemap cursor overflow".to_string())?;
        let slice = buf
            .get(*p..end)
            .ok_or_else(|| "unexpected EOF in sourcemap".to_string())?;
        *p = end;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };

    let code_len = read_u32(data, pos)?;
    if code_len == 0 {
        return Err(format!("F{fn_id}: sourcemap code_len must be > 0"));
    }
    let span_count = read_u32(data, pos)? as usize;
    if span_count > MAX_SPANS_PER_FN {
        return Err(format!(
            "F{fn_id}: sourcemap span_count {span_count} exceeds limit {MAX_SPANS_PER_FN}"
        ));
    }
    let bytes_needed = span_count
        .checked_mul(16)
        .ok_or_else(|| "sourcemap span byte length overflow".to_string())?;
    if data.len().saturating_sub(*pos) < bytes_needed {
        return Err(format!("F{fn_id}: truncated sourcemap spans"));
    }

    let mut spans = Vec::with_capacity(span_count);
    let mut prev_end = 0u32;
    for _ in 0..span_count {
        let native_start = read_u32(data, pos)?;
        let native_end = read_u32(data, pos)?;
        let jbc_pc = read_u32(data, pos)?;
        let source_line = read_u32(data, pos)?;
        if native_start >= native_end || native_end > code_len || native_start < prev_end {
            return Err(format!(
                "F{fn_id}: invalid or overlapping sourcemap span [{native_start}, {native_end}) (prev_end={prev_end}, code_len={code_len})"
            ));
        }
        prev_end = native_end;
        spans.push(NativePcSpan {
            native_start,
            native_end,
            jbc_pc,
            source_line,
        });
    }

    Ok(JitSourceMap {
        fn_id,
        fn_name,
        file,
        code_len,
        spans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sourcemap_binary_roundtrip_and_prologue_hole_fallback() {
        let map = JitSourceMap {
            fn_id: 0,
            fn_name: "demo".to_string(),
            file: "demo.jian".to_string(),
            code_len: 64,
            spans: vec![
                NativePcSpan {
                    native_start: 8,
                    native_end: 24,
                    jbc_pc: 2,
                    source_line: 10,
                },
                NativePcSpan {
                    native_start: 24,
                    native_end: 56,
                    jbc_pc: 5,
                    source_line: 14,
                },
            ],
        };
        let mut buf = Vec::new();
        encode_sourcemap_spans(&map, &mut buf);
        let mut pos = 0;
        let decoded =
            decode_sourcemap_spans(0, "demo".into(), "demo.jian".into(), &buf, &mut pos).unwrap();
        assert_eq!(pos, buf.len());
        assert_eq!(decoded, map);

        let index = vec![AddrIndexEntry {
            start_addr: 0x1000,
            end_addr: 0x1040,
            fn_id: 0,
            entry_line: 7,
        }];
        let maps = vec![Some(decoded)];
        // 序言空洞（offset 0）兜底返回 jbc_pc = 0, entry_line = 7
        let pro = resolve_addr_in_index(&index, &maps, 0x1000).unwrap();
        assert_eq!(pro.jbc_pc, 0);
        assert_eq!(pro.source_line, 7);
        // 精准命中第二区间
        let mid = resolve_addr_in_index(&index, &maps, 0x1020).unwrap();
        assert_eq!(mid.jbc_pc, 5);
        assert_eq!(mid.source_line, 14);
        // 尾声空洞（offset 60）兜底
        let epi = resolve_addr_in_index(&index, &maps, 0x103C).unwrap();
        assert_eq!(epi.jbc_pc, 0);
        assert_eq!(epi.source_line, 7);
        // 函数边界外返回 None
        assert!(resolve_addr_in_index(&index, &maps, 0x0FFF).is_none());
        assert!(resolve_addr_in_index(&index, &maps, 0x1040).is_none());
    }

    #[test]
    fn sourcemap_decode_rejects_overlapping_and_zero_code_len() {
        let bad_zero = 0u32.to_le_bytes().repeat(2);
        let mut pos = 0;
        assert!(decode_sourcemap_spans(0, "f".into(), "f.jian".into(), &bad_zero, &mut pos).is_err());

        let mut bad_overlap = Vec::new();
        bad_overlap.extend_from_slice(&64u32.to_le_bytes());
        bad_overlap.extend_from_slice(&2u32.to_le_bytes());
        for &v in &[4u32, 20, 1, 10, 16, 32, 2, 11] {
            bad_overlap.extend_from_slice(&v.to_le_bytes());
        }
        let mut pos2 = 0;
        assert!(
            decode_sourcemap_spans(0, "f".into(), "f.jian".into(), &bad_overlap, &mut pos2)
                .is_err()
        );
    }
}
