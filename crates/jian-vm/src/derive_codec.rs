//! 简律 (`jian-vm`) Step 3B 纯安全单源 `@derive(Debug, Bytes, Json)` 与 `format` 运行期编解码器。
//!
//! 设计约束：
//! - 严格 `#![forbid(unsafe_code)]`、零外部依赖，Tier-0、Tier-1 JIT、AOT 与 `const fn` 沙盒 100% 共用；
//! - `encode_layout_bytes` / `decode_layout_bytes` 成功路径全程原地操作 `stack_mem` / `cold_mem` 切片，零堆分配；
//! - `decode_layout_json` 完整实现 RFC 8259 严格子集（含 UTF-16 代理对、精确大整数与定点字符串、最大递归深度 64、全量 `FieldDesc::refinement` 校验），任何畸形输入均返回 `Err(String)` 绝不 panic。

use crate::abi::IntWidth;
use crate::hot_heap::HotHeap;
use crate::layout::{compute_wire_bytes, FieldDesc, LayoutId, LayoutKind, TypeLayout};
use crate::vm::decode_ptr;
use std::fmt::Write as _;

/// 单次 `Debug` / `Json` / `StrConcat` / `StrOp` 输出字节硬上限（8 MiB）。
pub const MAX_SINGLE_STR_BYTES: usize = 8 * 1024 * 1024;
/// JSON 解析输入字节硬上限（8 MiB）。
pub const MAX_JSON_INPUT_BYTES: usize = 8 * 1024 * 1024;
/// JSON 解析最大嵌套深度（防栈溢出 DoS）。
pub const MAX_JSON_DEPTH: usize = 64;

/// 写入单个标量精化区间校核（失败返回带范围信息的可读错误）。
fn check_field_refinement(
    field_name: &str,
    refinement: Option<(i128, i128)>,
    val: i128,
) -> Result<(), String> {
    if let Some((lo, hi)) = refinement {
        if val < lo || val > hi {
            return Err(format!(
                "field '{field_name}' value {val} out of refinement range {lo}..={hi}"
            ));
        }
    }
    Ok(())
}

/// 从内存切片提取整型 / 定点 / `Bps` 标量的精确 `i128` 数值（供精化校验使用）。
fn read_scalar_i128_from_mem(kind: &LayoutKind, mem: &[u8]) -> Option<i128> {
    match kind {
        LayoutKind::Int(IntWidth::I8) => Some(i8::from_le_bytes([*mem.first()?]) as i128),
        LayoutKind::Int(IntWidth::I16) => {
            Some(i16::from_le_bytes(mem.get(0..2)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::I32) => {
            Some(i32::from_le_bytes(mem.get(0..4)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::I64) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            Some(i64::from_le_bytes(mem.get(0..8)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::I128) => {
            Some(i128::from_le_bytes(mem.get(0..16)?.try_into().ok()?))
        }
        LayoutKind::Int(IntWidth::U8) => Some(*mem.first()? as i128),
        LayoutKind::Int(IntWidth::U16) => {
            Some(u16::from_le_bytes(mem.get(0..2)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::U32) => {
            Some(u32::from_le_bytes(mem.get(0..4)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::U64) => {
            Some(u64::from_le_bytes(mem.get(0..8)?.try_into().ok()?) as i128)
        }
        _ => None,
    }
}

/// 读取 `tag_bytes`（1/2/4 字节小端）变体标签。
fn read_tag_le(mem: &[u8], tag_bytes: u8) -> Option<usize> {
    match tag_bytes {
        0 => Some(0),
        1 => Some(*mem.first()? as usize),
        2 => Some(u16::from_le_bytes(mem.get(0..2)?.try_into().ok()?) as usize),
        4 => Some(u32::from_le_bytes(mem.get(0..4)?.try_into().ok()?) as usize),
        _ => None,
    }
}

/// 写入 `tag_bytes`（1/2/4 字节小端）变体标签。
fn write_tag_le(dst: &mut [u8], tag_bytes: u8, tag: usize) -> Result<(), String> {
    match tag_bytes {
        0 => Ok(()),
        1 => {
            let b = u8::try_from(tag).map_err(|_| "tag overflow u8".to_string())?;
            if let Some(slot) = dst.first_mut() {
                *slot = b;
                Ok(())
            } else {
                Err("tag buffer too small".to_string())
            }
        }
        2 => {
            let v = u16::try_from(tag).map_err(|_| "tag overflow u16".to_string())?;
            let s = dst
                .get_mut(0..2)
                .ok_or_else(|| "tag buffer too small".to_string())?;
            s.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        4 => {
            let v = u32::try_from(tag).map_err(|_| "tag overflow u32".to_string())?;
            let s = dst
                .get_mut(0..4)
                .ok_or_else(|| "tag buffer too small".to_string())?;
            s.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        _ => Err(format!("invalid tag_bytes {tag_bytes}")),
    }
}

/// 将 `Fixed<scale>` 原始 `i64` 经 `i128` 格式化为精确十进制（`i64::MIN` 零溢出）。
fn format_fixed_decimal(raw: i64, scale: u8, out: &mut String) {
    let neg = raw < 0;
    let mag = (raw as i128).unsigned_abs();
    if neg {
        out.push('-');
    }
    if scale == 0 {
        let _ = write!(out, "{mag}");
        return;
    }
    let factor = 10_u128.pow(scale as u32);
    let whole = mag / factor;
    let frac = mag % factor;
    let width = scale as usize;
    let _ = write!(out, "{whole}.{frac:0width$}");
}

/// 剥离多包规范前缀（`pkg@1::mod::Name` -> `Name`），保证单文件与多包 `Debug` 输出一致。
fn short_type_name(canonical: &str) -> &str {
    canonical.rsplit("::").next().unwrap_or(canonical)
}

/// 写入 Debug 引号转义字符串。
fn write_debug_escaped_str(s: &str, out: &mut String, max_bytes: usize) -> Result<(), String> {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{{{:04x}}}", c as u32);
            }
            c => out.push(c),
        }
        if out.len() > max_bytes {
            return Err("formatted string exceeds size limit".to_string());
        }
    }
    out.push('"');
    if out.len() > max_bytes {
        return Err("formatted string exceeds size limit".to_string());
    }
    Ok(())
}

/// 写入严格 RFC 8259 JSON 转义字符串。
fn write_json_escaped_str(s: &str, out: &mut String, max_bytes: usize) -> Result<(), String> {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
        if out.len() > max_bytes {
            return Err("json output exceeds size limit".to_string());
        }
    }
    out.push('"');
    if out.len() > max_bytes {
        return Err("json output exceeds size limit".to_string());
    }
    Ok(())
}

/// 按指针编码从冷/栈区获取只读字节视图。
fn slice_from_ptr<'a>(
    cold_mem: &'a [u8],
    stack_mem: &'a [u8],
    ptr_word: u64,
    size: usize,
) -> Result<&'a [u8], String> {
    let (region, off) = decode_ptr(ptr_word).map_err(|_| "invalid pointer bits".to_string())?;
    let mem = if region == crate::abi::REGION_STACK {
        stack_mem
    } else if region == crate::abi::REGION_COLD {
        cold_mem
    } else {
        return Err("invalid memory region".to_string());
    };
    let end = off
        .checked_add(size)
        .ok_or_else(|| "pointer range overflow".to_string())?;
    mem.get(off..end)
        .ok_or_else(|| "pointer out of bounds".to_string())
}

// ==================== 1. Debug / Display 格式化 ====================

/// 顶层 `LayoutDebug (0x9E)` 兼容入口（无热堆上下文，保留 8 参数签名供旧测试调用）。
#[allow(clippy::too_many_arguments)]
pub fn format_layout_debug_entry(
    layouts: &[TypeLayout],
    strings: &[String],
    cold_mem: &[u8],
    stack_mem: &[u8],
    lid: LayoutId,
    src_lo: u64,
    src_hi: u64,
    display_mode: bool,
) -> Result<String, String> {
    format_layout_debug_entry_with_hot_heap(
        layouts,
        strings,
        cold_mem,
        stack_mem,
        None,
        lid,
        src_lo,
        src_hi,
        display_mode,
    )
}

/// 顶层 `LayoutDebug (0x9E)` 入口：`display_mode == true` 时对顶层 `Str`/`FixedStr`/`HotStrBuf` 去引号直出。
#[allow(clippy::too_many_arguments)]
pub fn format_layout_debug_entry_with_hot_heap(
    layouts: &[TypeLayout],
    strings: &[String],
    cold_mem: &[u8],
    stack_mem: &[u8],
    hot_heap: Option<&HotHeap>,
    lid: LayoutId,
    src_lo: u64,
    src_hi: u64,
    display_mode: bool,
) -> Result<String, String> {
    let lay = layouts
        .get(lid as usize)
        .ok_or_else(|| format!("invalid layout L{lid}"))?;
    let mut out = String::new();
    match &lay.kind {
        LayoutKind::Unit => out.push_str("()"),
        LayoutKind::Bool => {
            if src_lo > 1 {
                return Err("invalid Bool value".to_string());
            }
            out.push_str(if src_lo != 0 { "true" } else { "false" });
        }
        LayoutKind::Int(w) => format_int_reg(*w, src_lo, src_hi, &mut out),
        LayoutKind::Fixed { scale, .. } => format_fixed_decimal(src_lo as i64, *scale, &mut out),
        LayoutKind::Bps => {
            let _ = write!(out, "{}_bps", src_lo as i64);
        }
        LayoutKind::Str => {
            let s = strings
                .get(src_lo as usize)
                .ok_or_else(|| "invalid Str handle".to_string())?;
            if display_mode {
                if s.len() > MAX_SINGLE_STR_BYTES {
                    return Err("formatted string exceeds size limit".to_string());
                }
                out.push_str(s);
            } else {
                write_debug_escaped_str(s, &mut out, MAX_SINGLE_STR_BYTES)?;
            }
        }
        LayoutKind::FixedStr { cap } => {
            let bytes = slice_from_ptr(cold_mem, stack_mem, src_lo, lay.size as usize)?;
            let s = read_fixed_str_slice(bytes, *cap as usize)?;
            if display_mode {
                out.push_str(s);
            } else {
                write_debug_escaped_str(s, &mut out, MAX_SINGLE_STR_BYTES)?;
            }
        }
        LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => {
            let heap = hot_heap.ok_or_else(|| "hot heap unavailable for Debug".to_string())?;
            heap.format_handle_debug(layouts, lid, src_lo, &mut out, 0, display_mode)?;
        }
        _ => {
            let bytes = slice_from_ptr(cold_mem, stack_mem, src_lo, lay.size as usize)?;
            format_layout_debug_mem(layouts, strings, hot_heap, lid, bytes, &mut out, 0)?;
        }
    }
    if out.len() > MAX_SINGLE_STR_BYTES {
        return Err("formatted string exceeds size limit".to_string());
    }
    Ok(out)
}

fn format_int_reg(w: IntWidth, lo: u64, hi: u64, out: &mut String) {
    match w {
        IntWidth::I8 => {
            let _ = write!(out, "{}", lo as i8);
        }
        IntWidth::I16 => {
            let _ = write!(out, "{}", lo as i16);
        }
        IntWidth::I32 => {
            let _ = write!(out, "{}", lo as i32);
        }
        IntWidth::I64 => {
            let _ = write!(out, "{}", lo as i64);
        }
        IntWidth::I128 => {
            let v = ((hi as u128) << 64 | (lo as u128)) as i128;
            let _ = write!(out, "{v}");
        }
        IntWidth::U8 => {
            let _ = write!(out, "{}", lo as u8);
        }
        IntWidth::U16 => {
            let _ = write!(out, "{}", lo as u16);
        }
        IntWidth::U32 => {
            let _ = write!(out, "{}", lo as u32);
        }
        IntWidth::U64 => {
            let _ = write!(out, "{lo}");
        }
    }
}

fn read_fixed_str_slice(bytes: &[u8], cap: usize) -> Result<&str, String> {
    let len_bytes: [u8; 8] = bytes
        .get(0..8)
        .ok_or_else(|| "FixedStr header truncated".to_string())?
        .try_into()
        .map_err(|_| "FixedStr header invalid".to_string())?;
    let len = u64::from_le_bytes(len_bytes) as usize;
    if len > cap || 8 + len > bytes.len() {
        return Err(format!("FixedStr len {len} exceeds cap {cap}"));
    }
    std::str::from_utf8(&bytes[8..8 + len]).map_err(|_| "FixedStr invalid UTF-8".to_string())
}

fn format_layout_debug_mem(
    layouts: &[TypeLayout],
    strings: &[String],
    hot_heap: Option<&HotHeap>,
    lid: LayoutId,
    bytes: &[u8],
    out: &mut String,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_JSON_DEPTH {
        return Err("format nesting depth exceeded".to_string());
    }
    let lay = layouts
        .get(lid as usize)
        .ok_or_else(|| format!("invalid layout L{lid}"))?;
    if bytes.len() < lay.size as usize {
        return Err("layout memory slice truncated".to_string());
    }
    match &lay.kind {
        LayoutKind::Unit => out.push_str("()"),
        LayoutKind::Bool => {
            let b = bytes[0];
            if b > 1 {
                return Err("invalid Bool byte".to_string());
            }
            out.push_str(if b != 0 { "true" } else { "false" });
        }
        LayoutKind::Int(w) => {
            let v = read_scalar_i128_from_mem(&LayoutKind::Int(*w), bytes)
                .ok_or_else(|| "int bytes truncated".to_string())?;
            let _ = write!(out, "{v}");
        }
        LayoutKind::Fixed { scale, .. } => {
            let raw = i64::from_le_bytes(bytes[0..8].try_into().unwrap());
            format_fixed_decimal(raw, *scale, out);
        }
        LayoutKind::Bps => {
            let raw = i64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let _ = write!(out, "{raw}_bps");
        }
        LayoutKind::Str => {
            let h = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
            let s = strings
                .get(h)
                .ok_or_else(|| "invalid Str handle".to_string())?;
            write_debug_escaped_str(s, out, MAX_SINGLE_STR_BYTES)?;
        }
        LayoutKind::FixedStr { cap } => {
            let s = read_fixed_str_slice(bytes, *cap as usize)?;
            write_debug_escaped_str(s, out, MAX_SINGLE_STR_BYTES)?;
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            let name = short_type_name(&lay.canonical_name);
            out.push_str(name);
            if fields.is_empty() {
                out.push_str(" {}");
            } else {
                out.push_str(" { ");
                for (i, f) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&f.name);
                    out.push_str(": ");
                    let fl = &layouts[f.layout_id as usize];
                    let fo = f.offset as usize;
                    format_layout_debug_mem(
                        layouts,
                        strings,
                        hot_heap,
                        f.layout_id,
                        &bytes[fo..fo + fl.size as usize],
                        out,
                        depth + 1,
                    )?;
                }
                out.push_str(" }");
            }
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        }
        | LayoutKind::StateMachine {
            tag_bytes,
            payload_off,
            variants,
            ..
        }
        | LayoutKind::StateMachineEvent {
            tag_bytes,
            payload_off,
            variants,
        } => {
            let tag = read_tag_le(bytes, *tag_bytes)
                .ok_or_else(|| "sum tag truncated".to_string())?;
            let var = variants
                .get(tag)
                .ok_or_else(|| format!("invalid sum tag {tag}"))?;
            let name = short_type_name(&lay.canonical_name);
            let _ = write!(out, "{name}::{}", var.name);
            let base = *payload_off as usize;
            if var.fields.is_empty() {
                // 单元变体无括号
            } else if var.fields[0].name == "0" {
                out.push('(');
                for (i, f) in var.fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let fl = &layouts[f.layout_id as usize];
                    let fo = base + f.offset as usize;
                    format_layout_debug_mem(
                        layouts,
                        strings,
                        hot_heap,
                        f.layout_id,
                        &bytes[fo..fo + fl.size as usize],
                        out,
                        depth + 1,
                    )?;
                }
                out.push(')');
            } else {
                out.push_str(" { ");
                for (i, f) in var.fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&f.name);
                    out.push_str(": ");
                    let fl = &layouts[f.layout_id as usize];
                    let fo = base + f.offset as usize;
                    format_layout_debug_mem(
                        layouts,
                        strings,
                        hot_heap,
                        f.layout_id,
                        &bytes[fo..fo + fl.size as usize],
                        out,
                        depth + 1,
                    )?;
                }
                out.push_str(" }");
            }
        }
        LayoutKind::StateMachineError { str_layout } => {
            let tag = bytes[0];
            let s1_h = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
            let _ = str_layout;
            let s1 = strings.get(s1_h).ok_or_else(|| "invalid Str".to_string())?;
            let name = short_type_name(&lay.canonical_name);
            match tag {
                0 => {
                    let s2_h = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
                    let s2 = strings.get(s2_h).ok_or_else(|| "invalid Str".to_string())?;
                    let _ = write!(out, "{name}::Denied {{ state: ");
                    write_debug_escaped_str(s1, out, MAX_SINGLE_STR_BYTES)?;
                    out.push_str(", event: ");
                    write_debug_escaped_str(s2, out, MAX_SINGLE_STR_BYTES)?;
                    out.push_str(" }");
                }
                1 => {
                    let _ = write!(out, "{name}::TerminalState {{ state: ");
                    write_debug_escaped_str(s1, out, MAX_SINGLE_STR_BYTES)?;
                    out.push_str(" }");
                }
                2 => {
                    let s2_h = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
                    let s2 = strings.get(s2_h).ok_or_else(|| "invalid Str".to_string())?;
                    let _ = write!(out, "{name}::NoMatchingGuard {{ state: ");
                    write_debug_escaped_str(s1, out, MAX_SINGLE_STR_BYTES)?;
                    out.push_str(", event: ");
                    write_debug_escaped_str(s2, out, MAX_SINGLE_STR_BYTES)?;
                    out.push_str(" }");
                }
                _ => return Err(format!("invalid sm error tag {tag}")),
            }
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            let tag = bytes[0];
            match tag {
                0 => out.push_str("Option::None"),
                1 => {
                    out.push_str("Option::Some(");
                    let sl = &layouts[*some_layout as usize];
                    let po = *payload_off as usize;
                    format_layout_debug_mem(
                        layouts,
                        strings,
                        hot_heap,
                        *some_layout,
                        &bytes[po..po + sl.size as usize],
                        out,
                        depth + 1,
                    )?;
                    out.push(')');
                }
                _ => return Err(format!("invalid Option tag {tag}")),
            }
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            let tag = bytes[0];
            let po = *payload_off as usize;
            match tag {
                0 => {
                    out.push_str("Result::Ok(");
                    let ol = &layouts[*ok_layout as usize];
                    format_layout_debug_mem(
                        layouts,
                        strings,
                        hot_heap,
                        *ok_layout,
                        &bytes[po..po + ol.size as usize],
                        out,
                        depth + 1,
                    )?;
                    out.push(')');
                }
                1 => {
                    out.push_str("Result::Err(");
                    let el = &layouts[*err_layout as usize];
                    format_layout_debug_mem(
                        layouts,
                        strings,
                        hot_heap,
                        *err_layout,
                        &bytes[po..po + el.size as usize],
                        out,
                        depth + 1,
                    )?;
                    out.push(')');
                }
                _ => return Err(format!("invalid Result tag {tag}")),
            }
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            out.push('[');
            let el = &layouts[*elem_layout as usize];
            for i in 0..(*cap as usize) {
                if i > 0 {
                    out.push_str(", ");
                }
                let eo = i * (*stride as usize);
                format_layout_debug_mem(
                    layouts,
                    strings,
                    hot_heap,
                    *elem_layout,
                    &bytes[eo..eo + el.size as usize],
                    out,
                    depth + 1,
                )?;
            }
            out.push(']');
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            let head = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let len = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            let cap_u = *cap as u64;
            if len > cap_u || cap_u == 0 {
                return Err(format!("invalid RingBuf len={len} cap={cap_u}"));
            }
            out.push('[');
            let el = &layouts[*elem_layout as usize];
            for i in 0..len {
                if i > 0 {
                    out.push_str(", ");
                }
                let slot = (((head % cap_u) + i) % cap_u) as usize;
                let eo = (*slots_off as usize) + slot * (*stride as usize);
                format_layout_debug_mem(
                    layouts,
                    strings,
                    hot_heap,
                    *elem_layout,
                    &bytes[eo..eo + el.size as usize],
                    out,
                    depth + 1,
                )?;
            }
            out.push(']');
        }
        LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => {
            let h = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let heap = hot_heap.ok_or_else(|| "hot heap unavailable for Debug".to_string())?;
            heap.format_handle_debug(layouts, lid, h, out, depth, false)?;
        }
    }
    if out.len() > MAX_SINGLE_STR_BYTES {
        return Err("formatted string exceeds size limit".to_string());
    }
    Ok(())
}

// ==================== 2. 确定性无损 Bytes 编解码（零堆分配） ====================

/// 顶层 `LayoutToBytes (0xAC)` 入口：原地写入 `dst_buf`（零堆分配）。
#[allow(clippy::too_many_arguments)]
pub fn encode_layout_bytes_entry(
    layouts: &[TypeLayout],
    cold_mem: &[u8],
    stack_mem: &mut [u8],
    dst_off: usize,
    dst_len: usize,
    lid: LayoutId,
    src_lo: u64,
    src_hi: u64,
) -> Result<(), String> {
    let raw_wire = compute_wire_bytes(layouts, lid)
        .ok_or_else(|| format!("layout L{lid} does not support Bytes encoding"))?;
    let expected = raw_wire.max(1);
    if dst_len != expected {
        return Err(format!(
            "LayoutToBytes dst len {dst_len} != expected {expected}"
        ));
    }
    if dst_off
        .checked_add(dst_len)
        .is_none_or(|e| e > stack_mem.len())
    {
        return Err("LayoutToBytes dst out of stack bounds".to_string());
    }

    let lay = &layouts[lid as usize];
    if raw_wire == 0 {
        // 合法非空零字节结构体（如 `struct Empty {}`）：顶层固定写 1 字节 0x00
        stack_mem[dst_off] = 0;
        return Ok(());
    }

    match &lay.kind {
        LayoutKind::Bool => {
            if src_lo > 1 {
                return Err("invalid Bool value".to_string());
            }
            stack_mem[dst_off] = src_lo as u8;
            Ok(())
        }
        LayoutKind::Int(w) => {
            write_scalar_reg_bytes(*w, src_lo, src_hi, &mut stack_mem[dst_off..dst_off + dst_len]);
            Ok(())
        }
        LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            stack_mem[dst_off..dst_off + 8].copy_from_slice(&(src_lo as i64).to_le_bytes());
            Ok(())
        }
        _ => {
            // 聚合源可能在 stack_mem 或 cold_mem；用 split_at_mut 防借用冲突且绝不分配堆
            let (region, src_off) =
                decode_ptr(src_lo).map_err(|_| "invalid src pointer".to_string())?;
            let src_size = lay.size as usize;
            if region == crate::abi::REGION_COLD {
                let src_end = src_off
                    .checked_add(src_size)
                    .ok_or_else(|| "src range overflow".to_string())?;
                let src = cold_mem
                    .get(src_off..src_end)
                    .ok_or_else(|| "src cold out of bounds".to_string())?;
                let dst = &mut stack_mem[dst_off..dst_off + dst_len];
                let mut cur = 0usize;
                encode_bytes_from_mem(layouts, lid, src, dst, &mut cur, 0)?;
                if cur != dst_len {
                    return Err("LayoutToBytes length mismatch".to_string());
                }
                Ok(())
            } else if region == crate::abi::REGION_STACK {
                let src_end = src_off
                    .checked_add(src_size)
                    .ok_or_else(|| "src range overflow".to_string())?;
                if src_end > stack_mem.len() {
                    return Err("src stack out of bounds".to_string());
                }
                let dst_end = dst_off + dst_len;
                // 栈区源与目标栈槽互不重叠（由编译器帧布局担保），显式断言重叠防越界
                if src_end <= dst_off {
                    let (left, right) = stack_mem.split_at_mut(dst_off);
                    let src = &left[src_off..src_end];
                    let dst = &mut right[..dst_len];
                    let mut cur = 0usize;
                    encode_bytes_from_mem(layouts, lid, src, dst, &mut cur, 0)?;
                    if cur != dst_len {
                        return Err("LayoutToBytes length mismatch".to_string());
                    }
                    Ok(())
                } else if dst_end <= src_off {
                    let (left, right) = stack_mem.split_at_mut(src_off);
                    let dst = &mut left[dst_off..dst_end];
                    let src = &right[..src_size];
                    let mut cur = 0usize;
                    encode_bytes_from_mem(layouts, lid, src, dst, &mut cur, 0)?;
                    if cur != dst_len {
                        return Err("LayoutToBytes length mismatch".to_string());
                    }
                    Ok(())
                } else {
                    Err("LayoutToBytes overlapping src and dst stack slots".to_string())
                }
            } else {
                Err("invalid src memory region".to_string())
            }
        }
    }
}

fn write_scalar_reg_bytes(w: IntWidth, lo: u64, hi: u64, dst: &mut [u8]) {
    match w {
        IntWidth::I8 | IntWidth::U8 => dst[0] = lo as u8,
        IntWidth::I16 | IntWidth::U16 => dst[0..2].copy_from_slice(&(lo as u16).to_le_bytes()),
        IntWidth::I32 | IntWidth::U32 => dst[0..4].copy_from_slice(&(lo as u32).to_le_bytes()),
        IntWidth::I64 | IntWidth::U64 => dst[0..8].copy_from_slice(&lo.to_le_bytes()),
        IntWidth::I128 => {
            dst[0..8].copy_from_slice(&lo.to_le_bytes());
            dst[8..16].copy_from_slice(&hi.to_le_bytes());
        }
    }
}

fn encode_bytes_from_mem(
    layouts: &[TypeLayout],
    lid: LayoutId,
    src: &[u8],
    dst: &mut [u8],
    cur: &mut usize,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_JSON_DEPTH {
        return Err("Bytes encode depth exceeded".to_string());
    }
    let lay = &layouts[lid as usize];
    match &lay.kind {
        LayoutKind::Unit => Ok(()),
        LayoutKind::Bool => {
            let b = src[0];
            if b > 1 {
                return Err("invalid Bool byte".to_string());
            }
            dst[*cur] = b;
            *cur += 1;
            Ok(())
        }
        LayoutKind::Int(_) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            let sz = lay.size as usize;
            dst[*cur..*cur + sz].copy_from_slice(&src[0..sz]);
            *cur += sz;
            Ok(())
        }
        LayoutKind::FixedStr { cap } => {
            let cap_u = *cap as usize;
            let len = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
            if len > cap_u {
                return Err(format!("FixedStr len {len} > cap {cap_u}"));
            }
            dst[*cur..*cur + 4].copy_from_slice(&(len as u32).to_le_bytes());
            *cur += 4;
            dst[*cur..*cur + len].copy_from_slice(&src[8..8 + len]);
            if len < cap_u {
                dst[*cur + len..*cur + cap_u].fill(0);
            }
            *cur += cap_u;
            Ok(())
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            for f in fields {
                let fl = &layouts[f.layout_id as usize];
                let fo = f.offset as usize;
                encode_bytes_from_mem(
                    layouts,
                    f.layout_id,
                    &src[fo..fo + fl.size as usize],
                    dst,
                    cur,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        } => {
            if variants.is_empty() {
                return Err("cannot encode empty 0-variant enum".to_string());
            }
            let tag = read_tag_le(src, *tag_bytes).ok_or_else(|| "enum tag error".to_string())?;
            let var = variants
                .get(tag)
                .ok_or_else(|| format!("invalid enum tag {tag}"))?;
            let mut max_pay = 0usize;
            for v in variants {
                let mut sum = 0usize;
                for f in &v.fields {
                    sum += compute_wire_bytes(layouts, f.layout_id)
                        .ok_or_else(|| "unsupported enum field for Bytes".to_string())?;
                }
                max_pay = max_pay.max(sum);
            }
            let tb = *tag_bytes as usize;
            write_tag_le(&mut dst[*cur..*cur + tb], *tag_bytes, tag)?;
            *cur += tb;
            let pay_start = *cur;
            let base = *payload_off as usize;
            for f in &var.fields {
                let fl = &layouts[f.layout_id as usize];
                let fo = base + f.offset as usize;
                encode_bytes_from_mem(
                    layouts,
                    f.layout_id,
                    &src[fo..fo + fl.size as usize],
                    dst,
                    cur,
                    depth + 1,
                )?;
            }
            let written = *cur - pay_start;
            if written < max_pay {
                dst[*cur..pay_start + max_pay].fill(0);
                *cur = pay_start + max_pay;
            }
            Ok(())
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            let tag = src[0];
            let some_w = compute_wire_bytes(layouts, *some_layout)
                .ok_or_else(|| "unsupported Option inner for Bytes".to_string())?;
            match tag {
                0 => {
                    dst[*cur] = 0;
                    *cur += 1;
                    dst[*cur..*cur + some_w].fill(0);
                    *cur += some_w;
                    Ok(())
                }
                1 => {
                    dst[*cur] = 1;
                    *cur += 1;
                    let sl = &layouts[*some_layout as usize];
                    let po = *payload_off as usize;
                    encode_bytes_from_mem(
                        layouts,
                        *some_layout,
                        &src[po..po + sl.size as usize],
                        dst,
                        cur,
                        depth + 1,
                    )
                }
                _ => Err(format!("invalid Option tag {tag}")),
            }
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            let tag = src[0];
            let ok_w = compute_wire_bytes(layouts, *ok_layout)
                .ok_or_else(|| "unsupported Result ok for Bytes".to_string())?;
            let err_w = compute_wire_bytes(layouts, *err_layout)
                .ok_or_else(|| "unsupported Result err for Bytes".to_string())?;
            let max_pay = ok_w.max(err_w);
            let po = *payload_off as usize;
            match tag {
                0 => {
                    dst[*cur] = 0;
                    *cur += 1;
                    let pay_start = *cur;
                    let ol = &layouts[*ok_layout as usize];
                    encode_bytes_from_mem(
                        layouts,
                        *ok_layout,
                        &src[po..po + ol.size as usize],
                        dst,
                        cur,
                        depth + 1,
                    )?;
                    if *cur < pay_start + max_pay {
                        dst[*cur..pay_start + max_pay].fill(0);
                        *cur = pay_start + max_pay;
                    }
                    Ok(())
                }
                1 => {
                    dst[*cur] = 1;
                    *cur += 1;
                    let pay_start = *cur;
                    let el = &layouts[*err_layout as usize];
                    encode_bytes_from_mem(
                        layouts,
                        *err_layout,
                        &src[po..po + el.size as usize],
                        dst,
                        cur,
                        depth + 1,
                    )?;
                    if *cur < pay_start + max_pay {
                        dst[*cur..pay_start + max_pay].fill(0);
                        *cur = pay_start + max_pay;
                    }
                    Ok(())
                }
                _ => Err(format!("invalid Result tag {tag}")),
            }
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            let el = &layouts[*elem_layout as usize];
            for i in 0..(*cap as usize) {
                let eo = i * (*stride as usize);
                encode_bytes_from_mem(
                    layouts,
                    *elem_layout,
                    &src[eo..eo + el.size as usize],
                    dst,
                    cur,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            let head = u64::from_le_bytes(src[0..8].try_into().unwrap());
            let len = u64::from_le_bytes(src[8..16].try_into().unwrap());
            let cap_u = *cap as u64;
            if len > cap_u || cap_u == 0 {
                return Err(format!("invalid RingBuf len={len} cap={cap_u}"));
            }
            let elem_w = compute_wire_bytes(layouts, *elem_layout)
                .ok_or_else(|| "unsupported RingBuf elem for Bytes".to_string())?;
            dst[*cur..*cur + 4].copy_from_slice(&(len as u32).to_le_bytes());
            *cur += 4;
            let el = &layouts[*elem_layout as usize];
            for i in 0..len {
                let slot = (((head % cap_u) + i) % cap_u) as usize;
                let eo = (*slots_off as usize) + slot * (*stride as usize);
                encode_bytes_from_mem(
                    layouts,
                    *elem_layout,
                    &src[eo..eo + el.size as usize],
                    dst,
                    cur,
                    depth + 1,
                )?;
            }
            let rem_bytes = ((cap_u - len) as usize) * elem_w;
            if rem_bytes > 0 {
                dst[*cur..*cur + rem_bytes].fill(0);
                *cur += rem_bytes;
            }
            Ok(())
        }
        LayoutKind::Str
        | LayoutKind::StateMachine { .. }
        | LayoutKind::StateMachineEvent { .. }
        | LayoutKind::StateMachineError { .. }
        | LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => {
            Err("layout kind unsupported for Bytes".to_string())
        }
    }
}

/// 顶层 `LayoutFromBytes (0xAD)` 解码核：原地写入 `dst_payload`，成功路径 0 堆分配。
pub fn decode_layout_bytes_into(
    layouts: &[TypeLayout],
    target_lid: LayoutId,
    src: &[u8],
    dst_payload: &mut [u8],
) -> Result<(), String> {
    let raw_wire = compute_wire_bytes(layouts, target_lid)
        .ok_or_else(|| format!("layout L{target_lid} does not support Bytes decoding"))?;
    let expected = raw_wire.max(1);
    if src.len() != expected {
        return Err(format!(
            "byte length mismatch: expected {expected} bytes, got {}",
            src.len()
        ));
    }
    let lay = &layouts[target_lid as usize];
    if dst_payload.len() < lay.size as usize {
        return Err("destination payload buffer too small".to_string());
    }
    dst_payload[..lay.size as usize].fill(0);
    if raw_wire == 0 {
        if src[0] != 0 {
            return Err(format!("non-zero padding byte 0x{:02x} for empty layout", src[0]));
        }
        return Ok(());
    }
    let mut cur = 0usize;
    decode_bytes_to_mem(
        layouts,
        target_lid,
        src,
        &mut cur,
        &mut dst_payload[..lay.size as usize],
        0,
    )?;
    if cur != src.len() {
        return Err(format!(
            "trailing unconsumed bytes: consumed {cur} of {}",
            src.len()
        ));
    }
    Ok(())
}

fn verify_all_zero(slice: &[u8], ctx: &str) -> Result<(), String> {
    if slice.iter().any(|&b| b != 0) {
        Err(format!("non-zero padding byte in {ctx}"))
    } else {
        Ok(())
    }
}

fn decode_bytes_to_mem(
    layouts: &[TypeLayout],
    lid: LayoutId,
    src: &[u8],
    cur: &mut usize,
    dst: &mut [u8],
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_JSON_DEPTH {
        return Err("Bytes decode depth exceeded".to_string());
    }
    let lay = &layouts[lid as usize];
    match &lay.kind {
        LayoutKind::Unit => Ok(()),
        LayoutKind::Bool => {
            let b = *src.get(*cur).ok_or_else(|| "truncated Bool".to_string())?;
            if b > 1 {
                return Err(format!("invalid Bool byte {b}"));
            }
            dst[0] = b;
            *cur += 1;
            Ok(())
        }
        LayoutKind::Int(_) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            let sz = lay.size as usize;
            let s = src
                .get(*cur..*cur + sz)
                .ok_or_else(|| "truncated scalar bytes".to_string())?;
            dst[0..sz].copy_from_slice(s);
            *cur += sz;
            Ok(())
        }
        LayoutKind::FixedStr { cap } => {
            let cap_u = *cap as usize;
            let len_s = src
                .get(*cur..*cur + 4)
                .ok_or_else(|| "truncated FixedStr len".to_string())?;
            let len = u32::from_le_bytes(len_s.try_into().unwrap()) as usize;
            *cur += 4;
            if len > cap_u {
                return Err(format!("FixedStr len {len} exceeds cap {cap_u}"));
            }
            let body = src
                .get(*cur..*cur + cap_u)
                .ok_or_else(|| "truncated FixedStr body".to_string())?;
            *cur += cap_u;
            if std::str::from_utf8(&body[..len]).is_err() {
                return Err("FixedStr contains invalid UTF-8".to_string());
            }
            verify_all_zero(&body[len..], "FixedStr tail")?;
            dst[0..8].copy_from_slice(&(len as u64).to_le_bytes());
            dst[8..8 + len].copy_from_slice(&body[..len]);
            Ok(())
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            decode_fields_bytes(layouts, fields, src, cur, dst, 0, depth + 1)
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        } => {
            if variants.is_empty() {
                return Err("cannot decode empty 0-variant enum".to_string());
            }
            let tb = *tag_bytes as usize;
            let tag_slice = src
                .get(*cur..*cur + tb)
                .ok_or_else(|| "truncated enum tag".to_string())?;
            let tag = read_tag_le(tag_slice, *tag_bytes)
                .ok_or_else(|| "invalid enum tag bytes".to_string())?;
            *cur += tb;
            let var = variants
                .get(tag)
                .ok_or_else(|| format!("enum tag {tag} out of bounds (variants={})", variants.len()))?;
            let mut max_pay = 0usize;
            for v in variants {
                let mut sum = 0usize;
                for f in &v.fields {
                    sum += compute_wire_bytes(layouts, f.layout_id)
                        .ok_or_else(|| "unsupported enum field".to_string())?;
                }
                max_pay = max_pay.max(sum);
            }
            write_tag_le(dst, *tag_bytes, tag)?;
            let pay_start = *cur;
            decode_fields_bytes(
                layouts,
                &var.fields,
                src,
                cur,
                dst,
                *payload_off as usize,
                depth + 1,
            )?;
            let used = *cur - pay_start;
            if used > max_pay {
                return Err("enum payload overflow".to_string());
            }
            let pad = src
                .get(*cur..pay_start + max_pay)
                .ok_or_else(|| "truncated enum padding".to_string())?;
            verify_all_zero(pad, "enum payload tail")?;
            *cur = pay_start + max_pay;
            Ok(())
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            let tag = *src
                .get(*cur)
                .ok_or_else(|| "truncated Option tag".to_string())?;
            *cur += 1;
            let some_w = compute_wire_bytes(layouts, *some_layout)
                .ok_or_else(|| "unsupported Option inner".to_string())?;
            match tag {
                0 => {
                    dst[0] = 0;
                    let pad = src
                        .get(*cur..*cur + some_w)
                        .ok_or_else(|| "truncated Option::None padding".to_string())?;
                    verify_all_zero(pad, "Option::None payload")?;
                    *cur += some_w;
                    Ok(())
                }
                1 => {
                    dst[0] = 1;
                    let sl = &layouts[*some_layout as usize];
                    let po = *payload_off as usize;
                    decode_bytes_to_mem(
                        layouts,
                        *some_layout,
                        src,
                        cur,
                        &mut dst[po..po + sl.size as usize],
                        depth + 1,
                    )
                }
                _ => Err(format!("invalid Option tag {tag}")),
            }
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            let tag = *src
                .get(*cur)
                .ok_or_else(|| "truncated Result tag".to_string())?;
            *cur += 1;
            let ok_w = compute_wire_bytes(layouts, *ok_layout)
                .ok_or_else(|| "unsupported Result ok".to_string())?;
            let err_w = compute_wire_bytes(layouts, *err_layout)
                .ok_or_else(|| "unsupported Result err".to_string())?;
            let max_pay = ok_w.max(err_w);
            let po = *payload_off as usize;
            let pay_start = *cur;
            match tag {
                0 => {
                    dst[0] = 0;
                    let ol = &layouts[*ok_layout as usize];
                    decode_bytes_to_mem(
                        layouts,
                        *ok_layout,
                        src,
                        cur,
                        &mut dst[po..po + ol.size as usize],
                        depth + 1,
                    )?;
                }
                1 => {
                    dst[0] = 1;
                    let el = &layouts[*err_layout as usize];
                    decode_bytes_to_mem(
                        layouts,
                        *err_layout,
                        src,
                        cur,
                        &mut dst[po..po + el.size as usize],
                        depth + 1,
                    )?;
                }
                _ => return Err(format!("invalid Result tag {tag}")),
            }
            let pad = src
                .get(*cur..pay_start + max_pay)
                .ok_or_else(|| "truncated Result padding".to_string())?;
            verify_all_zero(pad, "Result payload tail")?;
            *cur = pay_start + max_pay;
            Ok(())
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            let el = &layouts[*elem_layout as usize];
            for i in 0..(*cap as usize) {
                let eo = i * (*stride as usize);
                decode_bytes_to_mem(
                    layouts,
                    *elem_layout,
                    src,
                    cur,
                    &mut dst[eo..eo + el.size as usize],
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            let cap_u = *cap as usize;
            let len_s = src
                .get(*cur..*cur + 4)
                .ok_or_else(|| "truncated RingBuf len".to_string())?;
            let len = u32::from_le_bytes(len_s.try_into().unwrap()) as usize;
            *cur += 4;
            if len > cap_u {
                return Err(format!("RingBuf len {len} exceeds cap {cap_u}"));
            }
            let elem_w = compute_wire_bytes(layouts, *elem_layout)
                .ok_or_else(|| "unsupported RingBuf elem".to_string())?;
            // 规范解码还原为 head = 0, len = len
            dst[0..8].copy_from_slice(&0u64.to_le_bytes());
            dst[8..16].copy_from_slice(&(len as u64).to_le_bytes());
            let el = &layouts[*elem_layout as usize];
            for i in 0..len {
                let eo = (*slots_off as usize) + i * (*stride as usize);
                decode_bytes_to_mem(
                    layouts,
                    *elem_layout,
                    src,
                    cur,
                    &mut dst[eo..eo + el.size as usize],
                    depth + 1,
                )?;
            }
            let rem_bytes = (cap_u - len) * elem_w;
            if rem_bytes > 0 {
                let pad = src
                    .get(*cur..*cur + rem_bytes)
                    .ok_or_else(|| "truncated RingBuf tail".to_string())?;
                verify_all_zero(pad, "RingBuf tail")?;
                *cur += rem_bytes;
            }
            Ok(())
        }
        LayoutKind::Str
        | LayoutKind::StateMachine { .. }
        | LayoutKind::StateMachineEvent { .. }
        | LayoutKind::StateMachineError { .. }
        | LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => {
            Err("layout kind unsupported for Bytes".to_string())
        }
    }
}

fn decode_fields_bytes(
    layouts: &[TypeLayout],
    fields: &[FieldDesc],
    src: &[u8],
    cur: &mut usize,
    dst: &mut [u8],
    base_off: usize,
    depth: usize,
) -> Result<(), String> {
    for f in fields {
        let fl = &layouts[f.layout_id as usize];
        let fo = base_off + f.offset as usize;
        let slice = &mut dst[fo..fo + fl.size as usize];
        decode_bytes_to_mem(layouts, f.layout_id, src, cur, slice, depth)?;
        if let Some(val) = read_scalar_i128_from_mem(&fl.kind, slice) {
            check_field_refinement(&f.name, f.refinement, val)?;
        }
    }
    Ok(())
}

// ==================== 3. 确定性无损 JSON 编解码（RFC 8259 严格子集） ====================

/// 顶层 `LayoutToJson (0x9F)` 入口。
#[allow(clippy::too_many_arguments)]
pub fn encode_layout_json_entry(
    layouts: &[TypeLayout],
    strings: &[String],
    cold_mem: &[u8],
    stack_mem: &[u8],
    lid: LayoutId,
    src_lo: u64,
    src_hi: u64,
) -> Result<String, String> {
    let lay = layouts
        .get(lid as usize)
        .ok_or_else(|| format!("invalid layout L{lid}"))?;
    if lay.contains_hot_handle() {
        return Err(format!(
            "layout L{lid} with hot handle does not support Json encoding"
        ));
    }
    let mut out = String::new();
    match &lay.kind {
        LayoutKind::Unit => out.push_str("null"),
        LayoutKind::Bool => {
            if src_lo > 1 {
                return Err("invalid Bool value".to_string());
            }
            out.push_str(if src_lo != 0 { "true" } else { "false" });
        }
        LayoutKind::Int(w) => format_int_reg(*w, src_lo, src_hi, &mut out),
        LayoutKind::Bps => {
            let _ = write!(out, "{}", src_lo as i64);
        }
        LayoutKind::Fixed { scale, .. } => {
            out.push('"');
            format_fixed_decimal(src_lo as i64, *scale, &mut out);
            out.push('"');
        }
        LayoutKind::Str => {
            let s = strings
                .get(src_lo as usize)
                .ok_or_else(|| "invalid Str handle".to_string())?;
            write_json_escaped_str(s, &mut out, MAX_SINGLE_STR_BYTES)?;
        }
        _ => {
            let bytes = slice_from_ptr(cold_mem, stack_mem, src_lo, lay.size as usize)?;
            encode_json_from_mem(layouts, strings, lid, bytes, &mut out, 0)?;
        }
    }
    if out.len() > MAX_SINGLE_STR_BYTES {
        return Err("json output exceeds size limit".to_string());
    }
    Ok(out)
}

fn option_uses_explicit_json_tag(layouts: &[TypeLayout], some_layout: LayoutId) -> bool {
    layouts
        .get(some_layout as usize)
        .is_some_and(|l| matches!(l.kind, LayoutKind::Option { .. } | LayoutKind::Unit))
}

fn encode_json_from_mem(
    layouts: &[TypeLayout],
    strings: &[String],
    lid: LayoutId,
    bytes: &[u8],
    out: &mut String,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_JSON_DEPTH {
        return Err("json encode depth exceeded".to_string());
    }
    let lay = &layouts[lid as usize];
    match &lay.kind {
        LayoutKind::Unit => out.push_str("null"),
        LayoutKind::Bool => {
            if bytes[0] > 1 {
                return Err("invalid Bool byte".to_string());
            }
            out.push_str(if bytes[0] != 0 { "true" } else { "false" });
        }
        LayoutKind::Int(w) => {
            let v = read_scalar_i128_from_mem(&LayoutKind::Int(*w), bytes)
                .ok_or_else(|| "truncated int".to_string())?;
            let _ = write!(out, "{v}");
        }
        LayoutKind::Bps => {
            let raw = i64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let _ = write!(out, "{raw}");
        }
        LayoutKind::Fixed { scale, .. } => {
            let raw = i64::from_le_bytes(bytes[0..8].try_into().unwrap());
            out.push('"');
            format_fixed_decimal(raw, *scale, out);
            out.push('"');
        }
        LayoutKind::Str => {
            let h = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
            let s = strings
                .get(h)
                .ok_or_else(|| "invalid Str handle".to_string())?;
            write_json_escaped_str(s, out, MAX_SINGLE_STR_BYTES)?;
        }
        LayoutKind::FixedStr { cap } => {
            let s = read_fixed_str_slice(bytes, *cap as usize)?;
            write_json_escaped_str(s, out, MAX_SINGLE_STR_BYTES)?;
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            out.push('{');
            for (i, f) in fields.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_escaped_str(&f.name, out, MAX_SINGLE_STR_BYTES)?;
                out.push(':');
                let fl = &layouts[f.layout_id as usize];
                let fo = f.offset as usize;
                encode_json_from_mem(
                    layouts,
                    strings,
                    f.layout_id,
                    &bytes[fo..fo + fl.size as usize],
                    out,
                    depth + 1,
                )?;
            }
            out.push('}');
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        } => {
            if variants.is_empty() {
                return Err("cannot encode empty 0-variant enum to json".to_string());
            }
            let tag = read_tag_le(bytes, *tag_bytes).ok_or_else(|| "invalid enum tag".to_string())?;
            let var = variants
                .get(tag)
                .ok_or_else(|| format!("enum tag {tag} out of bounds"))?;
            let base = *payload_off as usize;
            if var.fields.is_empty() {
                write_json_escaped_str(&var.name, out, MAX_SINGLE_STR_BYTES)?;
            } else if var.fields[0].name == "0" {
                out.push('{');
                write_json_escaped_str(&var.name, out, MAX_SINGLE_STR_BYTES)?;
                out.push_str(":[");
                for (i, f) in var.fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let fl = &layouts[f.layout_id as usize];
                    let fo = base + f.offset as usize;
                    encode_json_from_mem(
                        layouts,
                        strings,
                        f.layout_id,
                        &bytes[fo..fo + fl.size as usize],
                        out,
                        depth + 1,
                    )?;
                }
                out.push_str("]}");
            } else {
                out.push('{');
                write_json_escaped_str(&var.name, out, MAX_SINGLE_STR_BYTES)?;
                out.push_str(":{");
                for (i, f) in var.fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_escaped_str(&f.name, out, MAX_SINGLE_STR_BYTES)?;
                    out.push(':');
                    let fl = &layouts[f.layout_id as usize];
                    let fo = base + f.offset as usize;
                    encode_json_from_mem(
                        layouts,
                        strings,
                        f.layout_id,
                        &bytes[fo..fo + fl.size as usize],
                        out,
                        depth + 1,
                    )?;
                }
                out.push_str("}}");
            }
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            let explicit = option_uses_explicit_json_tag(layouts, *some_layout);
            match bytes[0] {
                0 => out.push_str(if explicit { "\"None\"" } else { "null" }),
                1 => {
                    let sl = &layouts[*some_layout as usize];
                    let po = *payload_off as usize;
                    if explicit {
                        out.push_str("{\"Some\":");
                        encode_json_from_mem(
                            layouts,
                            strings,
                            *some_layout,
                            &bytes[po..po + sl.size as usize],
                            out,
                            depth + 1,
                        )?;
                        out.push('}');
                    } else {
                        encode_json_from_mem(
                            layouts,
                            strings,
                            *some_layout,
                            &bytes[po..po + sl.size as usize],
                            out,
                            depth + 1,
                        )?;
                    }
                }
                t => return Err(format!("invalid Option tag {t}")),
            }
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            let po = *payload_off as usize;
            match bytes[0] {
                0 => {
                    out.push_str("{\"Ok\":");
                    let ol = &layouts[*ok_layout as usize];
                    encode_json_from_mem(
                        layouts,
                        strings,
                        *ok_layout,
                        &bytes[po..po + ol.size as usize],
                        out,
                        depth + 1,
                    )?;
                    out.push('}');
                }
                1 => {
                    out.push_str("{\"Err\":");
                    let el = &layouts[*err_layout as usize];
                    encode_json_from_mem(
                        layouts,
                        strings,
                        *err_layout,
                        &bytes[po..po + el.size as usize],
                        out,
                        depth + 1,
                    )?;
                    out.push('}');
                }
                t => return Err(format!("invalid Result tag {t}")),
            }
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            out.push('[');
            let el = &layouts[*elem_layout as usize];
            for i in 0..(*cap as usize) {
                if i > 0 {
                    out.push(',');
                }
                let eo = i * (*stride as usize);
                encode_json_from_mem(
                    layouts,
                    strings,
                    *elem_layout,
                    &bytes[eo..eo + el.size as usize],
                    out,
                    depth + 1,
                )?;
            }
            out.push(']');
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            let head = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let len = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            let cap_u = *cap as u64;
            if len > cap_u || cap_u == 0 {
                return Err(format!("invalid RingBuf len={len} cap={cap_u}"));
            }
            out.push('[');
            let el = &layouts[*elem_layout as usize];
            for i in 0..len {
                if i > 0 {
                    out.push(',');
                }
                let slot = (((head % cap_u) + i) % cap_u) as usize;
                let eo = (*slots_off as usize) + slot * (*stride as usize);
                encode_json_from_mem(
                    layouts,
                    strings,
                    *elem_layout,
                    &bytes[eo..eo + el.size as usize],
                    out,
                    depth + 1,
                )?;
            }
            out.push(']');
        }
        LayoutKind::StateMachine { .. }
        | LayoutKind::StateMachineEvent { .. }
        | LayoutKind::StateMachineError { .. }
        | LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => {
            return Err("StateMachine or hot handle does not support Json encoding".to_string());
        }
    }
    if out.len() > MAX_SINGLE_STR_BYTES {
        return Err("json output exceeds size limit".to_string());
    }
    Ok(())
}

struct JsonDec<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonDec<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, exp: u8) -> Result<(), String> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b) if b == exp => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "json expected '{}', found {:?}",
                exp as char,
                other.map(|c| c as char)
            )),
        }
    }

    fn eat_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!(
                "json expected '{}'",
                std::str::from_utf8(lit).unwrap_or("?")
            ))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("json truncated \\uXXXX escape".to_string());
        }
        let mut val: u16 = 0;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err("json invalid hex digit in \\uXXXX".to_string()),
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err("json unescaped control char in string".to_string());
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "json unterminated escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // 高代理项后必紧跟 \uDC00..=\uDFFF 低代理项
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err("json lone high UTF-16 surrogate".to_string());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("json invalid low UTF-16 surrogate".to_string());
                            }
                            let cp = 0x10000
                                + (((code as u32) - 0xD800) << 10)
                                + ((low as u32) - 0xDC00);
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "json invalid unicode scalar".to_string())?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("json lone low UTF-16 surrogate".to_string());
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "json invalid unicode codepoint".to_string())?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(format!("json invalid escape '\\{}'", esc as char)),
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "json invalid UTF-8".to_string())?;
                let ch = s.chars().next().ok_or_else(|| "json eof".to_string())?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
            if out.len() > MAX_SINGLE_STR_BYTES {
                return Err("json decoded string exceeds size limit".to_string());
            }
        }
        Err("json unterminated string".to_string())
    }

    fn parse_exact_int_token(&mut self) -> Result<(bool, &str), String> {
        self.skip_ws();
        let neg = if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        let start = self.pos;
        match self.bytes.get(self.pos).copied() {
            Some(b'0') => {
                self.pos += 1;
                if self
                    .bytes
                    .get(self.pos)
                    .is_some_and(|c| c.is_ascii_digit())
                {
                    return Err("json leading zero not allowed".to_string());
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self
                    .bytes
                    .get(self.pos)
                    .is_some_and(|c| c.is_ascii_digit())
                {
                    self.pos += 1;
                }
            }
            _ => return Err("json expected integer".to_string()),
        }
        if matches!(
            self.bytes.get(self.pos).copied(),
            Some(b'.' | b'e' | b'E')
        ) {
            return Err("json floating/scientific number not allowed for integer".to_string());
        }
        let digits = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid digits".to_string())?;
        Ok((neg, digits))
    }

    fn parse_i128(&mut self) -> Result<i128, String> {
        let (neg, digits) = self.parse_exact_int_token()?;
        let mut mag: u128 = 0;
        for b in digits.bytes() {
            let d = (b - b'0') as u128;
            mag = mag
                .checked_mul(10)
                .and_then(|v| v.checked_add(d))
                .ok_or_else(|| "json integer overflow i128".to_string())?;
        }
        if neg {
            if mag == (i128::MAX as u128) + 1 {
                Ok(i128::MIN)
            } else if mag <= i128::MAX as u128 {
                Ok(-(mag as i128))
            } else {
                Err("json integer underflow i128".to_string())
            }
        } else if mag <= i128::MAX as u128 {
            Ok(mag as i128)
        } else {
            Err("json integer overflow i128".to_string())
        }
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        let (neg, digits) = self.parse_exact_int_token()?;
        if neg {
            return Err("json negative integer for unsigned type".to_string());
        }
        digits
            .parse::<u64>()
            .map_err(|_| "json integer overflow u64".to_string())
    }
}

/// 解析精确十进制字符串为 `Fixed<scale>` 原始 `i64`（接受 `0..=scale` 位小数，拒绝 `> scale` 与科学计数法）。
fn parse_fixed_decimal_str(s: &str, scale: u8) -> Result<i64, String> {
    if s.is_empty() {
        return Err("empty Fixed decimal string".to_string());
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else {
        (false, s)
    };
    if rest.is_empty() {
        return Err("missing digits in Fixed decimal string".to_string());
    }
    let (int_part, frac_part) = match rest.split_once('.') {
        Some((i, f)) => {
            if f.contains('.') || f.is_empty() {
                return Err(format!("invalid Fixed decimal syntax '{s}'"));
            }
            (i, f)
        }
        None => (rest, ""),
    };
    if int_part.is_empty()
        || !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!("invalid Fixed decimal digits '{s}'"));
    }
    if int_part.len() > 1 && int_part.starts_with('0') {
        return Err(format!("leading zero not allowed in Fixed '{s}'"));
    }
    if frac_part.len() > scale as usize {
        return Err(format!(
            "Fixed '{s}' has {} fractional digits exceeding scale {scale}",
            frac_part.len()
        ));
    }
    let factor = 10_u128.pow(scale as u32);
    let mut whole: u128 = 0;
    for b in int_part.bytes() {
        whole = whole
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as u128))
            .ok_or_else(|| "Fixed integer overflow".to_string())?;
    }
    let mut frac: u128 = 0;
    for b in frac_part.bytes() {
        frac = frac * 10 + (b - b'0') as u128;
    }
    let pad = (scale as usize) - frac_part.len();
    for _ in 0..pad {
        frac *= 10;
    }
    let mag = whole
        .checked_mul(factor)
        .and_then(|v| v.checked_add(frac))
        .ok_or_else(|| "Fixed scaled overflow".to_string())?;
    if neg {
        if mag == (i64::MAX as u128) + 1 {
            Ok(i64::MIN)
        } else if mag <= i64::MAX as u128 {
            Ok(-(mag as i64))
        } else {
            Err("Fixed underflow i64".to_string())
        }
    } else if mag <= i64::MAX as u128 {
        Ok(mag as i64)
    } else {
        Err("Fixed overflow i64".to_string())
    }
}

/// 顶层 `LayoutFromJson (0xAB)` 解码核：严格 RFC 8259 解析并原地写入 `dst_payload`。
pub fn decode_layout_json_into<F>(
    layouts: &[TypeLayout],
    target_lid: LayoutId,
    input: &str,
    dst_payload: &mut [u8],
    mut intern_str: F,
) -> Result<(), String>
where
    F: FnMut(String) -> Result<u64, String>,
{
    if input.len() > MAX_JSON_INPUT_BYTES {
        return Err(format!(
            "json input len {} exceeds max {MAX_JSON_INPUT_BYTES}",
            input.len()
        ));
    }
    let lay = layouts
        .get(target_lid as usize)
        .ok_or_else(|| format!("invalid layout L{target_lid}"))?;
    if lay.contains_hot_handle() {
        return Err(format!(
            "layout L{target_lid} with hot handle does not support Json decoding"
        ));
    }
    if dst_payload.len() < lay.size as usize {
        return Err("destination payload buffer too small".to_string());
    }
    dst_payload[..lay.size as usize].fill(0);

    let mut dec = JsonDec::new(input);
    decode_json_to_mem(
        layouts,
        target_lid,
        &mut dec,
        &mut dst_payload[..lay.size as usize],
        &mut intern_str,
        0,
    )?;
    dec.skip_ws();
    if dec.pos != dec.bytes.len() {
        return Err("json trailing garbage after root value".to_string());
    }
    Ok(())
}

fn decode_json_to_mem<F>(
    layouts: &[TypeLayout],
    lid: LayoutId,
    dec: &mut JsonDec<'_>,
    dst: &mut [u8],
    intern_str: &mut F,
    depth: usize,
) -> Result<(), String>
where
    F: FnMut(String) -> Result<u64, String>,
{
    if depth > MAX_JSON_DEPTH {
        return Err(format!("json nesting depth exceeds {MAX_JSON_DEPTH}"));
    }
    let lay = &layouts[lid as usize];
    match &lay.kind {
        LayoutKind::Unit => dec.eat_literal(b"null"),
        LayoutKind::Bool => match dec.peek() {
            Some(b't') => {
                dec.eat_literal(b"true")?;
                dst[0] = 1;
                Ok(())
            }
            Some(b'f') => {
                dec.eat_literal(b"false")?;
                dst[0] = 0;
                Ok(())
            }
            _ => Err("json expected boolean".to_string()),
        },
        LayoutKind::Int(w) => match w {
            IntWidth::I8 => {
                let v = i8::try_from(dec.parse_i128()?)
                    .map_err(|_| "json integer out of I8 range".to_string())?;
                dst[0] = v as u8;
                Ok(())
            }
            IntWidth::I16 => {
                let v = i16::try_from(dec.parse_i128()?)
                    .map_err(|_| "json integer out of I16 range".to_string())?;
                dst[0..2].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            IntWidth::I32 => {
                let v = i32::try_from(dec.parse_i128()?)
                    .map_err(|_| "json integer out of I32 range".to_string())?;
                dst[0..4].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            IntWidth::I64 => {
                let v = i64::try_from(dec.parse_i128()?)
                    .map_err(|_| "json integer out of I64 range".to_string())?;
                dst[0..8].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            IntWidth::I128 => {
                let v = dec.parse_i128()?;
                dst[0..16].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            IntWidth::U8 => {
                let v = u8::try_from(dec.parse_u64()?)
                    .map_err(|_| "json integer out of U8 range".to_string())?;
                dst[0] = v;
                Ok(())
            }
            IntWidth::U16 => {
                let v = u16::try_from(dec.parse_u64()?)
                    .map_err(|_| "json integer out of U16 range".to_string())?;
                dst[0..2].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            IntWidth::U32 => {
                let v = u32::try_from(dec.parse_u64()?)
                    .map_err(|_| "json integer out of U32 range".to_string())?;
                dst[0..4].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            IntWidth::U64 => {
                let v = dec.parse_u64()?;
                dst[0..8].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
        },
        LayoutKind::Bps => {
            let v = i64::try_from(dec.parse_i128()?)
                .map_err(|_| "json integer out of Bps range".to_string())?;
            dst[0..8].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        LayoutKind::Fixed { scale, .. } => {
            let s = dec.parse_string()?;
            let raw = parse_fixed_decimal_str(&s, *scale)?;
            dst[0..8].copy_from_slice(&raw.to_le_bytes());
            Ok(())
        }
        LayoutKind::Str => {
            let s = dec.parse_string()?;
            let h = intern_str(s)?;
            dst[0..8].copy_from_slice(&h.to_le_bytes());
            Ok(())
        }
        LayoutKind::FixedStr { cap } => {
            let s = dec.parse_string()?;
            let cap_u = *cap as usize;
            if s.len() > cap_u {
                return Err(format!(
                    "json string byte len {} exceeds FixedStr<{cap_u}>",
                    s.len()
                ));
            }
            dst[0..8].copy_from_slice(&(s.len() as u64).to_le_bytes());
            dst[8..8 + s.len()].copy_from_slice(s.as_bytes());
            Ok(())
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            decode_json_object_fields(layouts, fields, dec, dst, 0, intern_str, depth + 1)
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        } => {
            if variants.is_empty() {
                return Err("cannot decode empty 0-variant enum from json".to_string());
            }
            match dec.peek() {
                Some(b'"') => {
                    let vname = dec.parse_string()?;
                    let (tag, var) = variants
                        .iter()
                        .enumerate()
                        .find(|(_, v)| v.name == vname)
                        .ok_or_else(|| format!("json unknown enum variant '{vname}'"))?;
                    if !var.fields.is_empty() {
                        return Err(format!(
                            "json enum variant '{vname}' expects payload, found string"
                        ));
                    }
                    write_tag_le(dst, *tag_bytes, tag)
                }
                Some(b'{') => {
                    dec.expect_byte(b'{')?;
                    let vname = dec.parse_string()?;
                    dec.expect_byte(b':')?;
                    let (tag, var) = variants
                        .iter()
                        .enumerate()
                        .find(|(_, v)| v.name == vname)
                        .ok_or_else(|| format!("json unknown enum variant '{vname}'"))?;
                    if var.fields.is_empty() {
                        return Err(format!(
                            "json unit enum variant '{vname}' expects string, found object"
                        ));
                    }
                    write_tag_le(dst, *tag_bytes, tag)?;
                    let base = *payload_off as usize;
                    if var.fields[0].name == "0" {
                        dec.expect_byte(b'[')?;
                        for (i, f) in var.fields.iter().enumerate() {
                            if i > 0 {
                                dec.expect_byte(b',')?;
                            }
                            let fl = &layouts[f.layout_id as usize];
                            let fo = base + f.offset as usize;
                            let slice = &mut dst[fo..fo + fl.size as usize];
                            decode_json_to_mem(
                                layouts,
                                f.layout_id,
                                dec,
                                slice,
                                intern_str,
                                depth + 1,
                            )?;
                            if let Some(val) = read_scalar_i128_from_mem(&fl.kind, slice) {
                                check_field_refinement(&f.name, f.refinement, val)?;
                            }
                        }
                        dec.expect_byte(b']')?;
                    } else {
                        decode_json_object_fields(
                            layouts,
                            &var.fields,
                            dec,
                            dst,
                            base,
                            intern_str,
                            depth + 1,
                        )?;
                    }
                    dec.expect_byte(b'}')
                }
                _ => Err("json expected enum string or single-key object".to_string()),
            }
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            let explicit = option_uses_explicit_json_tag(layouts, *some_layout);
            let po = *payload_off as usize;
            let sl = &layouts[*some_layout as usize];
            if explicit {
                match dec.peek() {
                    Some(b'"') => {
                        let s = dec.parse_string()?;
                        if s == "None" {
                            dst[0] = 0;
                            Ok(())
                        } else {
                            Err(format!("json expected \"None\", found \"{s}\""))
                        }
                    }
                    Some(b'{') => {
                        dec.expect_byte(b'{')?;
                        let k = dec.parse_string()?;
                        if k != "Some" {
                            return Err(format!("json expected \"Some\" key, found \"{k}\""));
                        }
                        dec.expect_byte(b':')?;
                        dst[0] = 1;
                        decode_json_to_mem(
                            layouts,
                            *some_layout,
                            dec,
                            &mut dst[po..po + sl.size as usize],
                            intern_str,
                            depth + 1,
                        )?;
                        dec.expect_byte(b'}')
                    }
                    _ => Err("json expected \"None\" or {\"Some\": ...}".to_string()),
                }
            } else if dec.peek() == Some(b'n') {
                dec.eat_literal(b"null")?;
                dst[0] = 0;
                Ok(())
            } else {
                dst[0] = 1;
                decode_json_to_mem(
                    layouts,
                    *some_layout,
                    dec,
                    &mut dst[po..po + sl.size as usize],
                    intern_str,
                    depth + 1,
                )
            }
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            dec.expect_byte(b'{')?;
            let key = dec.parse_string()?;
            dec.expect_byte(b':')?;
            let po = *payload_off as usize;
            match key.as_str() {
                "Ok" => {
                    dst[0] = 0;
                    let ol = &layouts[*ok_layout as usize];
                    decode_json_to_mem(
                        layouts,
                        *ok_layout,
                        dec,
                        &mut dst[po..po + ol.size as usize],
                        intern_str,
                        depth + 1,
                    )?;
                }
                "Err" => {
                    dst[0] = 1;
                    let el = &layouts[*err_layout as usize];
                    decode_json_to_mem(
                        layouts,
                        *err_layout,
                        dec,
                        &mut dst[po..po + el.size as usize],
                        intern_str,
                        depth + 1,
                    )?;
                }
                other => return Err(format!("json Result expected Ok/Err, found '{other}'")),
            }
            dec.expect_byte(b'}')
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            dec.expect_byte(b'[')?;
            let el = &layouts[*elem_layout as usize];
            let target_len = *cap as usize;
            if target_len == 0 {
                dec.expect_byte(b']')?;
                return Ok(());
            }
            for i in 0..target_len {
                if i > 0 {
                    dec.expect_byte(b',')?;
                }
                let eo = i * (*stride as usize);
                decode_json_to_mem(
                    layouts,
                    *elem_layout,
                    dec,
                    &mut dst[eo..eo + el.size as usize],
                    intern_str,
                    depth + 1,
                )?;
            }
            dec.expect_byte(b']')
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            dec.expect_byte(b'[')?;
            let cap_u = *cap as usize;
            let el = &layouts[*elem_layout as usize];
            let mut count = 0usize;
            if dec.peek() != Some(b']') {
                loop {
                    if count >= cap_u {
                        return Err(format!("json array exceeds RingBuf cap {cap_u}"));
                    }
                    let eo = (*slots_off as usize) + count * (*stride as usize);
                    decode_json_to_mem(
                        layouts,
                        *elem_layout,
                        dec,
                        &mut dst[eo..eo + el.size as usize],
                        intern_str,
                        depth + 1,
                    )?;
                    count += 1;
                    if dec.peek() == Some(b',') {
                        dec.expect_byte(b',')?;
                    } else {
                        break;
                    }
                }
            }
            dec.expect_byte(b']')?;
            dst[0..8].copy_from_slice(&0u64.to_le_bytes());
            dst[8..16].copy_from_slice(&(count as u64).to_le_bytes());
            Ok(())
        }
        LayoutKind::StateMachine { .. }
        | LayoutKind::StateMachineEvent { .. }
        | LayoutKind::StateMachineError { .. }
        | LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => {
            Err("StateMachine or hot handle does not support Json decoding".to_string())
        }
    }
}

fn decode_json_object_fields<F>(
    layouts: &[TypeLayout],
    fields: &[FieldDesc],
    dec: &mut JsonDec<'_>,
    dst: &mut [u8],
    base_off: usize,
    intern_str: &mut F,
    depth: usize,
) -> Result<(), String>
where
    F: FnMut(String) -> Result<u64, String>,
{
    dec.expect_byte(b'{')?;
    let mut seen = vec![false; fields.len()];
    if dec.peek() != Some(b'}') {
        loop {
            let key = dec.parse_string()?;
            dec.expect_byte(b':')?;
            let idx = fields
                .iter()
                .position(|f| f.name == key)
                .ok_or_else(|| format!("json unknown field '{key}'"))?;
            if seen[idx] {
                return Err(format!("json duplicate field '{key}'"));
            }
            seen[idx] = true;
            let f = &fields[idx];
            let fl = &layouts[f.layout_id as usize];
            let fo = base_off + f.offset as usize;
            let slice = &mut dst[fo..fo + fl.size as usize];
            decode_json_to_mem(layouts, f.layout_id, dec, slice, intern_str, depth)?;
            if let Some(val) = read_scalar_i128_from_mem(&fl.kind, slice) {
                check_field_refinement(&f.name, f.refinement, val)?;
            }
            if dec.peek() == Some(b',') {
                dec.expect_byte(b',')?;
            } else {
                break;
            }
        }
    }
    dec.expect_byte(b'}')?;
    for (idx, ok) in seen.iter().enumerate() {
        if !ok {
            return Err(format!("json missing required field '{}'", fields[idx].name));
        }
    }
    Ok(())
}
