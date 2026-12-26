//! 结构化 `HostVal` 与扁平 `.jbc` `repr(C)` 内存布局的双向递归封送与校验。
//!
//! 闭环 Step 2B Critical-01：
//! - VM → Host：当布局含 `Str` 时自动递归解封为 `Record`/`Sum`/`Array` 并还原真实 UTF-8 字符串，
//!   纯 POD 无 `Str` 布局保留 `HostVal::Bytes` 以保持 Step 2A 零拷贝兼容；
//! - Host → VM：同时接受结构化 `HostVal` 与纯 POD `HostVal::Bytes`，动态字符串自动驻留进 `vm.strings`，
//!   并逐字段严格校核 `Bool <= 1`、UTF-8、`FixedStr` 容量、`RingBuf` 上限、和类型 `tag` 及全部 `FieldDesc.refinement`。

use crate::abi::IntWidth;
use crate::layout::{FieldDesc, LayoutId, LayoutKind, TypeLayout};
use crate::vm::{
    combine_i128, read_u64_le, validate_external_bytes_for_layouts, HostVal, VmCore, VmTrap,
};

impl VmCore {
    /// 将指定布局的扁平字节按需解封为 `HostVal`：含 `Str` 走结构化递归解封，纯 POD 沿用 `HostVal::Bytes`。
    pub(crate) fn unmarshal_layout_to_host_val(
        &self,
        lid: LayoutId,
        bytes: &[u8],
    ) -> Result<HostVal, VmTrap> {
        let lay = self
            .module
            .module()
            .layouts
            .get(lid as usize)
            .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?;
        if bytes.len() != lay.size as usize {
            return Err(VmTrap::HostError(format!(
                "unmarshal L{lid}: len {} != size {}",
                bytes.len(),
                lay.size
            )));
        }
        if !lay.contains_str() && !lay.contains_hot_handle() {
            return Ok(HostVal::Bytes(bytes.to_vec()));
        }
        self.unmarshal_layout_structured_at(lid, bytes, 0)
    }

    /// 始终以自包含结构化 `HostVal` 形式解封扁平字节（供 `JWAL_V1` 与嵌套 `Str` 场景使用）。
    pub fn unmarshal_layout_structured(
        &self,
        lid: LayoutId,
        bytes: &[u8],
    ) -> Result<HostVal, VmTrap> {
        let lay = self
            .module
            .module()
            .layouts
            .get(lid as usize)
            .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?;
        if bytes.len() != lay.size as usize {
            return Err(VmTrap::HostError(format!(
                "unmarshal_structured L{lid}: len {} != size {}",
                bytes.len(),
                lay.size
            )));
        }
        self.unmarshal_layout_structured_at(lid, bytes, 0)
    }

    fn unmarshal_layout_structured_at(
        &self,
        lid: LayoutId,
        buf: &[u8],
        base: usize,
    ) -> Result<HostVal, VmTrap> {
        let layouts = &self.module.module().layouts;
        let lay = layouts
            .get(lid as usize)
            .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?;
        let sz = lay.size as usize;
        let end = base
            .checked_add(sz)
            .ok_or_else(|| VmTrap::HostError("unmarshal offset overflow".to_string()))?;
        let slice = buf
            .get(base..end)
            .ok_or_else(|| VmTrap::HostError(format!("unmarshal L{lid} OOB")))?;

        match &lay.kind {
            LayoutKind::Unit => Ok(HostVal::Unit),
            LayoutKind::Bool => Ok(HostVal::Bool(slice[0] != 0)),
            LayoutKind::Int(w) => match w {
                IntWidth::I8 => Ok(HostVal::I8(slice[0] as i8)),
                IntWidth::I16 => Ok(HostVal::I16(i16::from_le_bytes([slice[0], slice[1]]))),
                IntWidth::I32 => Ok(HostVal::I32(i32::from_le_bytes([
                    slice[0], slice[1], slice[2], slice[3],
                ]))),
                IntWidth::I64 => Ok(HostVal::I64(read_u64_le(slice) as i64)),
                IntWidth::I128 => {
                    let lo = read_u64_le(&slice[0..8]);
                    let hi = read_u64_le(&slice[8..16]);
                    Ok(HostVal::I128(combine_i128(lo, hi)))
                }
                IntWidth::U8 => Ok(HostVal::U8(slice[0])),
                IntWidth::U16 => Ok(HostVal::U16(u16::from_le_bytes([slice[0], slice[1]]))),
                IntWidth::U32 => Ok(HostVal::U32(u32::from_le_bytes([
                    slice[0], slice[1], slice[2], slice[3],
                ]))),
                IntWidth::U64 => Ok(HostVal::U64(read_u64_le(slice))),
            },
            LayoutKind::Fixed { .. } | LayoutKind::Bps => {
                Ok(HostVal::I64(read_u64_le(slice) as i64))
            }
            LayoutKind::Str => {
                let h = usize::try_from(read_u64_le(slice))
                    .map_err(|_| VmTrap::HostError("Str handle exceeds usize".to_string()))?;
                let s = self
                    .strings
                    .get(h)
                    .ok_or_else(|| VmTrap::HostError(format!("invalid Str handle {h}")))?;
                Ok(HostVal::Str(s.clone()))
            }
            LayoutKind::FixedStr { cap } => {
                let len = usize::try_from(read_u64_le(&slice[0..8]))
                    .map_err(|_| VmTrap::HostError("FixedStr len exceeds usize".to_string()))?;
                if len > *cap as usize || 8 + len > sz {
                    return Err(VmTrap::HostError(format!("FixedStr len={len} > cap={cap}")));
                }
                let s = std::str::from_utf8(&slice[8..8 + len])
                    .map_err(|_| VmTrap::HostError("FixedStr invalid UTF-8".to_string()))?;
                Ok(HostVal::FixedStr(s.to_string()))
            }
            LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
                let mut vals = Vec::with_capacity(fields.len());
                for f in fields {
                    let foff = base
                        .checked_add(f.offset as usize)
                        .ok_or_else(|| VmTrap::HostError("field offset overflow".to_string()))?;
                    vals.push(self.unmarshal_layout_structured_at(f.layout_id, buf, foff)?);
                }
                Ok(HostVal::Record(vals))
            }
            LayoutKind::Array {
                elem_layout,
                cap,
                stride,
            } => {
                let st = *stride as usize;
                let mut items = Vec::with_capacity(*cap as usize);
                for i in 0..(*cap as usize) {
                    let eoff = base
                        .checked_add(i.saturating_mul(st))
                        .ok_or_else(|| VmTrap::HostError("array offset overflow".to_string()))?;
                    items.push(self.unmarshal_layout_structured_at(*elem_layout, buf, eoff)?);
                }
                Ok(HostVal::Array(items))
            }
            LayoutKind::RingBuf {
                elem_layout,
                cap,
                stride,
                slots_off,
            } => {
                let cap_u = *cap as usize;
                if cap_u == 0 {
                    return Err(VmTrap::HostError("RingBuf cap == 0".to_string()));
                }
                let head = usize::try_from(read_u64_le(&slice[0..8]))
                    .map_err(|_| VmTrap::HostError("RingBuf head exceeds usize".to_string()))?;
                let len = usize::try_from(read_u64_le(&slice[8..16]))
                    .map_err(|_| VmTrap::HostError("RingBuf len exceeds usize".to_string()))?;
                if head >= cap_u || len > cap_u {
                    return Err(VmTrap::HostError(format!(
                        "RingBuf head={head}, len={len}, cap={cap_u}"
                    )));
                }
                let st = *stride as usize;
                let so = *slots_off as usize;
                let mut items = Vec::with_capacity(len);
                for k in 0..len {
                    let slot = (head + k) % cap_u;
                    let eoff = base
                        .checked_add(so)
                        .and_then(|v| v.checked_add(slot.checked_mul(st)?))
                        .ok_or_else(|| VmTrap::HostError("RingBuf offset overflow".to_string()))?;
                    items.push(self.unmarshal_layout_structured_at(*elem_layout, buf, eoff)?);
                }
                Ok(HostVal::RingBuf(items))
            }
            LayoutKind::Option {
                payload_off,
                some_layout,
            } => {
                let tag = slice[0] as u16;
                match tag {
                    0 => Ok(HostVal::Sum {
                        tag: 0,
                        fields: Vec::new(),
                    }),
                    1 => {
                        let poff = base
                            .checked_add(*payload_off as usize)
                            .ok_or_else(|| VmTrap::HostError("Option offset overflow".to_string()))?;
                        let inner = self.unmarshal_layout_structured_at(*some_layout, buf, poff)?;
                        Ok(HostVal::Sum {
                            tag: 1,
                            fields: vec![inner],
                        })
                    }
                    _ => Err(VmTrap::HostError(format!("invalid Option tag {tag}"))),
                }
            }
            LayoutKind::Result {
                payload_off,
                ok_layout,
                err_layout,
            } => {
                let tag = slice[0] as u16;
                let poff = base
                    .checked_add(*payload_off as usize)
                    .ok_or_else(|| VmTrap::HostError("Result offset overflow".to_string()))?;
                match tag {
                    0 => Ok(HostVal::Sum {
                        tag: 0,
                        fields: vec![self.unmarshal_layout_structured_at(*ok_layout, buf, poff)?],
                    }),
                    1 => Ok(HostVal::Sum {
                        tag: 1,
                        fields: vec![self.unmarshal_layout_structured_at(*err_layout, buf, poff)?],
                    }),
                    _ => Err(VmTrap::HostError(format!("invalid Result tag {tag}"))),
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
                let tag = match *tag_bytes {
                    0 => 0u16,
                    1 => slice[0] as u16,
                    2 => u16::from_le_bytes([slice[0], slice[1]]),
                    other => return Err(VmTrap::HostError(format!("invalid tag_bytes {other}"))),
                };
                let Some(v) = variants.get(tag as usize) else {
                    return Err(VmTrap::HostError(format!("sum tag {tag} out of bounds")));
                };
                let pbase = base
                    .checked_add(*payload_off as usize)
                    .ok_or_else(|| VmTrap::HostError("sum payload offset overflow".to_string()))?;
                let mut fields = Vec::with_capacity(v.fields.len());
                for f in &v.fields {
                    let foff = pbase
                        .checked_add(f.offset as usize)
                        .ok_or_else(|| VmTrap::HostError("variant field offset overflow".to_string()))?;
                    fields.push(self.unmarshal_layout_structured_at(f.layout_id, buf, foff)?);
                }
                Ok(HostVal::Sum { tag, fields })
            }
            LayoutKind::StateMachineError { str_layout } => {
                let tag = slice[0] as u16;
                if tag > 2 {
                    return Err(VmTrap::HostError(format!("invalid StateMachineError tag {tag}")));
                }
                let s1 = self.unmarshal_layout_structured_at(*str_layout, buf, base + 8)?;
                let s2 = self.unmarshal_layout_structured_at(*str_layout, buf, base + 16)?;
                Ok(HostVal::Sum {
                    tag,
                    fields: vec![s1, s2],
                })
            }
            LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                let h = read_u64_le(slice);
                self.hot_heap.validate_handle(h, Some(lid))?;
                Ok(HostVal::HotHandle(h))
            }
        }
    }

    /// 将宿主提供的 `HostVal`（`Bytes` 或结构化值树）封送并深度校验为目标布局的扁平字节。
    pub(crate) fn marshal_host_val_to_layout(
        &mut self,
        lid: LayoutId,
        hv: &HostVal,
    ) -> Result<Vec<u8>, VmTrap> {
        if let HostVal::Bytes(b) = hv {
            self.validate_external_bytes(lid, b)?;
            return Ok(b.clone());
        }
        let sz = self
            .module
            .module()
            .layouts
            .get(lid as usize)
            .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?
            .size as usize;
        let mut buf = vec![0u8; sz];
        self.marshal_host_val_at(lid, hv, &mut buf, 0)?;
        self.validate_external_bytes(lid, &buf)?;
        Ok(buf)
    }

    fn check_field_refinement_i128(field: &FieldDesc, kind: &LayoutKind, slice: &[u8]) -> Result<(), VmTrap> {
        if let Some((lo, hi)) = field.refinement {
            if let Some(val) = Self::read_scalar_i128_from_slice(kind, slice) {
                if val < lo || val > hi {
                    return Err(VmTrap::RefinementViolation);
                }
            }
        }
        Ok(())
    }

    fn marshal_host_val_at(
        &mut self,
        lid: LayoutId,
        hv: &HostVal,
        buf: &mut [u8],
        base: usize,
    ) -> Result<(), VmTrap> {
        let lay = self
            .module
            .module()
            .layouts
            .get(lid as usize)
            .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?
            .clone();
        let sz = lay.size as usize;
        let end = base
            .checked_add(sz)
            .ok_or_else(|| VmTrap::HostError("marshal offset overflow".to_string()))?;
        if end > buf.len() {
            return Err(VmTrap::HostError(format!("marshal L{lid} OOB")));
        }

        if let HostVal::Bytes(b) = hv {
            if b.len() != sz {
                return Err(VmTrap::HostError(format!(
                    "marshal L{lid} Bytes len {} != {sz}",
                    b.len()
                )));
            }
            self.validate_external_bytes(lid, b)?;
            buf[base..end].copy_from_slice(b);
            return Ok(());
        }

        match (&lay.kind, hv) {
            (LayoutKind::Unit, HostVal::Unit) => Ok(()),
            (LayoutKind::Bool, HostVal::Bool(b)) => {
                buf[base] = u8::from(*b);
                Ok(())
            }
            (LayoutKind::Int(IntWidth::I8), HostVal::I8(v)) => {
                buf[base] = *v as u8;
                Ok(())
            }
            (LayoutKind::Int(IntWidth::I16), HostVal::I16(v)) => {
                buf[base..base + 2].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            (LayoutKind::Int(IntWidth::I32), HostVal::I32(v)) => {
                buf[base..base + 4].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            (LayoutKind::Int(IntWidth::I64) | LayoutKind::Fixed { .. } | LayoutKind::Bps, HostVal::I64(v)) => {
                buf[base..base + 8].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            (LayoutKind::Int(IntWidth::U8), HostVal::U8(v)) => {
                buf[base] = *v;
                Ok(())
            }
            (LayoutKind::Int(IntWidth::U16), HostVal::U16(v)) => {
                buf[base..base + 2].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            (LayoutKind::Int(IntWidth::U32), HostVal::U32(v)) => {
                buf[base..base + 4].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            (LayoutKind::Int(IntWidth::U64), HostVal::U64(v)) => {
                buf[base..base + 8].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            (LayoutKind::Int(IntWidth::I128), HostVal::I128(v)) => {
                buf[base..base + 16].copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            (LayoutKind::Str, HostVal::Str(s)) => {
                let h = self.intern_dynamic_str_checked(s.clone())?;
                buf[base..base + 8].copy_from_slice(&h.to_le_bytes());
                Ok(())
            }
            (LayoutKind::FixedStr { cap }, HostVal::FixedStr(s) | HostVal::Str(s)) => {
                let b = s.as_bytes();
                if b.len() > *cap as usize || 8 + b.len() > sz {
                    return Err(VmTrap::HostError(format!(
                        "FixedStr len {} exceeds cap {cap}",
                        b.len()
                    )));
                }
                buf[base..end].fill(0);
                buf[base..base + 8].copy_from_slice(&(b.len() as u64).to_le_bytes());
                buf[base + 8..base + 8 + b.len()].copy_from_slice(b);
                Ok(())
            }
            (LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields }, HostVal::Record(vals)) => {
                if vals.len() != fields.len() {
                    return Err(VmTrap::HostError(format!(
                        "Record field count {} != expected {}",
                        vals.len(),
                        fields.len()
                    )));
                }
                for (f, fv) in fields.iter().zip(vals) {
                    let foff = base
                        .checked_add(f.offset as usize)
                        .ok_or_else(|| VmTrap::HostError("field offset overflow".to_string()))?;
                    self.marshal_host_val_at(f.layout_id, fv, buf, foff)?;
                    let flay = &self.module.module().layouts[f.layout_id as usize];
                    Self::check_field_refinement_i128(f, &flay.kind, &buf[foff..foff + flay.size as usize])?;
                }
                Ok(())
            }
            (
                LayoutKind::Array {
                    elem_layout,
                    cap,
                    stride,
                },
                HostVal::Array(items),
            ) => {
                if items.len() != *cap as usize {
                    return Err(VmTrap::HostError(format!(
                        "Array len {} != cap {cap}",
                        items.len()
                    )));
                }
                let st = *stride as usize;
                for (i, iv) in items.iter().enumerate() {
                    let eoff = base
                        .checked_add(i.saturating_mul(st))
                        .ok_or_else(|| VmTrap::HostError("array offset overflow".to_string()))?;
                    self.marshal_host_val_at(*elem_layout, iv, buf, eoff)?;
                }
                Ok(())
            }
            (
                LayoutKind::RingBuf {
                    elem_layout,
                    cap,
                    stride,
                    slots_off,
                },
                HostVal::RingBuf(items),
            ) => {
                let cap_u = *cap as usize;
                if items.len() > cap_u {
                    return Err(VmTrap::HostError(format!(
                        "RingBuf len {} > cap {cap_u}",
                        items.len()
                    )));
                }
                buf[base..base + 8].copy_from_slice(&0u64.to_le_bytes()); // head = 0
                buf[base + 8..base + 16].copy_from_slice(&(items.len() as u64).to_le_bytes());
                let st = *stride as usize;
                let so = *slots_off as usize;
                for (k, iv) in items.iter().enumerate() {
                    let eoff = base
                        .checked_add(so)
                        .and_then(|v| v.checked_add(k.checked_mul(st)?))
                        .ok_or_else(|| VmTrap::HostError("RingBuf offset overflow".to_string()))?;
                    self.marshal_host_val_at(*elem_layout, iv, buf, eoff)?;
                }
                Ok(())
            }
            (
                LayoutKind::Option {
                    payload_off,
                    some_layout,
                },
                HostVal::Sum { tag, fields },
            ) => match *tag {
                0 => {
                    if !fields.is_empty() {
                        return Err(VmTrap::HostError("Option::None expects 0 fields".to_string()));
                    }
                    buf[base] = 0;
                    Ok(())
                }
                1 => {
                    if fields.len() != 1 {
                        return Err(VmTrap::HostError("Option::Some expects 1 field".to_string()));
                    }
                    buf[base] = 1;
                    let poff = base
                        .checked_add(*payload_off as usize)
                        .ok_or_else(|| VmTrap::HostError("Option offset overflow".to_string()))?;
                    self.marshal_host_val_at(*some_layout, &fields[0], buf, poff)
                }
                other => Err(VmTrap::HostError(format!("invalid Option tag {other}"))),
            },
            (
                LayoutKind::Result {
                    payload_off,
                    ok_layout,
                    err_layout,
                },
                HostVal::Sum { tag, fields },
            ) => {
                if fields.len() != 1 {
                    return Err(VmTrap::HostError("Result expects 1 payload field".to_string()));
                }
                let poff = base
                    .checked_add(*payload_off as usize)
                    .ok_or_else(|| VmTrap::HostError("Result offset overflow".to_string()))?;
                match *tag {
                    0 => {
                        buf[base] = 0;
                        self.marshal_host_val_at(*ok_layout, &fields[0], buf, poff)
                    }
                    1 => {
                        buf[base] = 1;
                        self.marshal_host_val_at(*err_layout, &fields[0], buf, poff)
                    }
                    other => Err(VmTrap::HostError(format!("invalid Result tag {other}"))),
                }
            }
            (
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
                },
                HostVal::Sum { tag, fields },
            ) => {
                let Some(v) = variants.get(*tag as usize) else {
                    return Err(VmTrap::HostError(format!("sum tag {tag} out of bounds")));
                };
                if fields.len() != v.fields.len() {
                    return Err(VmTrap::HostError(format!(
                        "variant '{}' field count {} != expected {}",
                        v.name,
                        fields.len(),
                        v.fields.len()
                    )));
                }
                match *tag_bytes {
                    0 => {}
                    1 => buf[base] = *tag as u8,
                    2 => buf[base..base + 2].copy_from_slice(&tag.to_le_bytes()),
                    other => return Err(VmTrap::HostError(format!("invalid tag_bytes {other}"))),
                }
                let pbase = base
                    .checked_add(*payload_off as usize)
                    .ok_or_else(|| VmTrap::HostError("sum payload offset overflow".to_string()))?;
                for (f, fv) in v.fields.iter().zip(fields) {
                    let foff = pbase
                        .checked_add(f.offset as usize)
                        .ok_or_else(|| VmTrap::HostError("variant field offset overflow".to_string()))?;
                    self.marshal_host_val_at(f.layout_id, fv, buf, foff)?;
                    let flay = &self.module.module().layouts[f.layout_id as usize];
                    Self::check_field_refinement_i128(f, &flay.kind, &buf[foff..foff + flay.size as usize])?;
                }
                Ok(())
            }
            (LayoutKind::StateMachineError { str_layout }, HostVal::Sum { tag, fields }) => {
                if *tag > 2 || fields.len() != 2 {
                    return Err(VmTrap::HostError(format!(
                        "invalid StateMachineError tag={tag} fields={}",
                        fields.len()
                    )));
                }
                buf[base] = *tag as u8;
                self.marshal_host_val_at(*str_layout, &fields[0], buf, base + 8)?;
                self.marshal_host_val_at(*str_layout, &fields[1], buf, base + 16)
            }
            (
                LayoutKind::HotStrBuf
                | LayoutKind::HotList { .. }
                | LayoutKind::HotMap { .. }
                | LayoutKind::HotSet { .. }
                | LayoutKind::HotJson,
                HostVal::HotHandle(h),
            ) => {
                self.hot_heap.validate_handle(*h, Some(lid))?;
                buf[base..base + 8].copy_from_slice(&h.to_le_bytes());
                Ok(())
            }
            _ => Err(VmTrap::HostError(format!(
                "HostVal mismatch for layout L{lid} ({:?})",
                lay.canonical_name
            ))),
        }
    }
}

/// 无状态冷态/无 `Str` 布局封送与完整校验（供 Tier-1 `JitSmokeEngine::execute` 复用，与 `Vm::call` 严格同源）。
///
/// 支持 `HostVal::Bytes` 与零 `Str` 的结构化 `HostVal`（`Record`/`Sum`/`Array`/`FixedStr`/`RingBuf`/标量），
/// 完整校验字节长度、`Bool <= 1`、UTF-8、和类型 `tag` 及每个 `FieldDesc.refinement` 精化区间。
pub fn marshal_cold_host_val_for_layouts(
    layouts: &[TypeLayout],
    lid: LayoutId,
    hv: &HostVal,
) -> Result<Vec<u8>, VmTrap> {
    if let HostVal::Bytes(b) = hv {
        validate_external_bytes_for_layouts(layouts, 0, lid, b)?;
        return Ok(b.clone());
    }
    let lay = layouts
        .get(lid as usize)
        .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?;
    let mut buf = vec![0u8; lay.size as usize];
    marshal_cold_at(layouts, lid, hv, &mut buf, 0)?;
    validate_external_bytes_for_layouts(layouts, 0, lid, &buf)?;
    Ok(buf)
}

fn marshal_cold_at(
    layouts: &[TypeLayout],
    lid: LayoutId,
    hv: &HostVal,
    buf: &mut [u8],
    base: usize,
) -> Result<(), VmTrap> {
    let lay = layouts
        .get(lid as usize)
        .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?;
    let sz = lay.size as usize;
    let end = base
        .checked_add(sz)
        .ok_or_else(|| VmTrap::HostError("marshal offset overflow".to_string()))?;
    if end > buf.len() {
        return Err(VmTrap::HostError(format!("marshal L{lid} OOB")));
    }
    if let HostVal::Bytes(b) = hv {
        validate_external_bytes_for_layouts(layouts, 0, lid, b)?;
        buf[base..end].copy_from_slice(b);
        return Ok(());
    }
    match (&lay.kind, hv) {
        (LayoutKind::Unit, HostVal::Unit) => Ok(()),
        (LayoutKind::Bool, HostVal::Bool(b)) => {
            buf[base] = u8::from(*b);
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I8), HostVal::I8(v)) => {
            buf[base] = *v as u8;
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I16), HostVal::I16(v)) => {
            buf[base..base + 2].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I32), HostVal::I32(v)) => {
            buf[base..base + 4].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (
            LayoutKind::Int(IntWidth::I64) | LayoutKind::Fixed { .. } | LayoutKind::Bps,
            HostVal::I64(v),
        ) => {
            buf[base..base + 8].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (LayoutKind::Int(IntWidth::U8), HostVal::U8(v)) => {
            buf[base] = *v;
            Ok(())
        }
        (LayoutKind::Int(IntWidth::U16), HostVal::U16(v)) => {
            buf[base..base + 2].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (LayoutKind::Int(IntWidth::U32), HostVal::U32(v)) => {
            buf[base..base + 4].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (LayoutKind::Int(IntWidth::U64), HostVal::U64(v)) => {
            buf[base..base + 8].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I128), HostVal::I128(v)) => {
            buf[base..base + 16].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (LayoutKind::FixedStr { cap }, HostVal::FixedStr(s) | HostVal::Str(s)) => {
            let b = s.as_bytes();
            if b.len() > *cap as usize || 8 + b.len() > sz {
                return Err(VmTrap::HostError(format!(
                    "FixedStr len {} exceeds cap {cap}",
                    b.len()
                )));
            }
            buf[base..end].fill(0);
            buf[base..base + 8].copy_from_slice(&(b.len() as u64).to_le_bytes());
            buf[base + 8..base + 8 + b.len()].copy_from_slice(b);
            Ok(())
        }
        (
            LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields },
            HostVal::Record(vals),
        ) => {
            if vals.len() != fields.len() {
                return Err(VmTrap::HostError(format!(
                    "Record field count {} != expected {}",
                    vals.len(),
                    fields.len()
                )));
            }
            for (f, fv) in fields.iter().zip(vals) {
                let foff = base
                    .checked_add(f.offset as usize)
                    .ok_or_else(|| VmTrap::HostError("field offset overflow".to_string()))?;
                marshal_cold_at(layouts, f.layout_id, fv, buf, foff)?;
            }
            Ok(())
        }
        (
            LayoutKind::Array {
                elem_layout,
                cap,
                stride,
            },
            HostVal::Array(items),
        ) => {
            if items.len() != *cap as usize {
                return Err(VmTrap::HostError(format!(
                    "Array len {} != cap {cap}",
                    items.len()
                )));
            }
            let st = *stride as usize;
            for (i, iv) in items.iter().enumerate() {
                let eoff = base
                    .checked_add(i.saturating_mul(st))
                    .ok_or_else(|| VmTrap::HostError("array offset overflow".to_string()))?;
                marshal_cold_at(layouts, *elem_layout, iv, buf, eoff)?;
            }
            Ok(())
        }
        (
            LayoutKind::RingBuf {
                elem_layout,
                cap,
                stride,
                slots_off,
            },
            HostVal::RingBuf(items),
        ) => {
            let cap_u = *cap as usize;
            if items.len() > cap_u {
                return Err(VmTrap::HostError(format!(
                    "RingBuf len {} > cap {cap_u}",
                    items.len()
                )));
            }
            buf[base..base + 8].copy_from_slice(&0u64.to_le_bytes());
            buf[base + 8..base + 16].copy_from_slice(&(items.len() as u64).to_le_bytes());
            let st = *stride as usize;
            let so = *slots_off as usize;
            for (k, iv) in items.iter().enumerate() {
                let eoff = base
                    .checked_add(so)
                    .and_then(|v| v.checked_add(k.checked_mul(st)?))
                    .ok_or_else(|| VmTrap::HostError("RingBuf offset overflow".to_string()))?;
                marshal_cold_at(layouts, *elem_layout, iv, buf, eoff)?;
            }
            Ok(())
        }
        (
            LayoutKind::Option {
                payload_off,
                some_layout,
            },
            HostVal::Sum { tag, fields },
        ) => match *tag {
            0 => {
                if !fields.is_empty() {
                    return Err(VmTrap::HostError(
                        "Option::None expects 0 fields".to_string(),
                    ));
                }
                buf[base] = 0;
                Ok(())
            }
            1 => {
                if fields.len() != 1 {
                    return Err(VmTrap::HostError(
                        "Option::Some expects 1 field".to_string(),
                    ));
                }
                buf[base] = 1;
                let poff = base
                    .checked_add(*payload_off as usize)
                    .ok_or_else(|| VmTrap::HostError("Option offset overflow".to_string()))?;
                marshal_cold_at(layouts, *some_layout, &fields[0], buf, poff)
            }
            other => Err(VmTrap::HostError(format!("invalid Option tag {other}"))),
        },
        (
            LayoutKind::Result {
                payload_off,
                ok_layout,
                err_layout,
            },
            HostVal::Sum { tag, fields },
        ) => {
            if fields.len() != 1 {
                return Err(VmTrap::HostError(
                    "Result expects 1 payload field".to_string(),
                ));
            }
            let poff = base
                .checked_add(*payload_off as usize)
                .ok_or_else(|| VmTrap::HostError("Result offset overflow".to_string()))?;
            match *tag {
                0 => {
                    buf[base] = 0;
                    marshal_cold_at(layouts, *ok_layout, &fields[0], buf, poff)
                }
                1 => {
                    buf[base] = 1;
                    marshal_cold_at(layouts, *err_layout, &fields[0], buf, poff)
                }
                other => Err(VmTrap::HostError(format!("invalid Result tag {other}"))),
            }
        }
        (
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
            },
            HostVal::Sum { tag, fields },
        ) => {
            let Some(v) = variants.get(*tag as usize) else {
                return Err(VmTrap::HostError(format!("sum tag {tag} out of bounds")));
            };
            if fields.len() != v.fields.len() {
                return Err(VmTrap::HostError(format!(
                    "variant '{}' field count {} != expected {}",
                    v.name,
                    fields.len(),
                    v.fields.len()
                )));
            }
            match *tag_bytes {
                0 => {}
                1 => buf[base] = *tag as u8,
                2 => buf[base..base + 2].copy_from_slice(&tag.to_le_bytes()),
                other => return Err(VmTrap::HostError(format!("invalid tag_bytes {other}"))),
            }
            let pbase = base
                .checked_add(*payload_off as usize)
                .ok_or_else(|| VmTrap::HostError("sum payload offset overflow".to_string()))?;
            for (f, fv) in v.fields.iter().zip(fields) {
                let foff = pbase
                    .checked_add(f.offset as usize)
                    .ok_or_else(|| VmTrap::HostError("variant field offset overflow".to_string()))?;
                marshal_cold_at(layouts, f.layout_id, fv, buf, foff)?;
            }
            Ok(())
        }
        _ => Err(VmTrap::HostError(format!(
            "HostVal mismatch or unsupported Str in cold layout L{lid} ({:?})",
            lay.canonical_name
        ))),
    }
}
