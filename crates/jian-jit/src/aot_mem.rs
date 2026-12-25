//! 薄层平台虚拟页 `W^X` 加载器（Step 3A §5.4，严格遵循先 `RW` 后 `RX`、绝不申请 `RWX`）。
//!
//! 生命周期与线程安全不变量：
//! - 阶段 1 分配页对齐只读写（不可执行）内存，并立即由 `AotMem` 托管以确保任何失败均在 `Drop` 中自动释放；
//! - 阶段 2 在 `RW` 阶段拷入经 `aot_obj.rs` 审计的节区字节并完成纯安全重定位；
//! - 阶段 3 切换为 `RX`（只读可执行，Windows 上同步调用 `FlushInstructionCache`），此后整块内存不可变；
//! - `Drop` 确定性调用 `VirtualFree` / `munmap` 释放虚拟页。

use crate::aot_obj::{apply_relocations_to_buffer, ValidatedAotImage};
use crate::JitCompileError;
use std::ptr;

#[cfg(windows)]
fn host_page_size() -> Result<usize, JitCompileError> {
    Ok(4096)
}

#[cfg(unix)]
fn host_page_size() -> Result<usize, JitCompileError> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` 为无副作用 POSIX 系统查询。
    let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let ps = usize::try_from(sz).unwrap_or(0);
    if ps < 4096 || !ps.is_power_of_two() {
        return Err(JitCompileError::AotInvalid(format!(
            "invalid host page size {sz}"
        )));
    }
    Ok(ps)
}

#[cfg(not(any(windows, unix)))]
fn host_page_size() -> Result<usize, JitCompileError> {
    Err(JitCompileError::AotInvalid(
        "W^X AOT loader unsupported on this OS".to_string(),
    ))
}

#[cfg(windows)]
mod win_ffi {
    use std::ffi::c_void;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_EXECUTE_READ: u32 = 0x20;

    extern "system" {
        pub fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        pub fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        pub fn VirtualFree(
            lp_address: *mut c_void,
            dw_size: usize,
            dw_free_type: u32,
        ) -> i32;
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn FlushInstructionCache(
            h_process: *mut c_void,
            lp_base_address: *const c_void,
            dw_size: usize,
        ) -> i32;
    }
}

/// 独占拥有的不可变 `RX` 原生代码与只读常量页映射（仅由 `AotEngine` 持有）。
pub struct AotMem {
    ptr: *mut u8,
    alloc_len: usize,
    image_len: usize,
}

// SAFETY: `AotMem` 构造完成后其映射页已永久切换为只读可执行（`RX`）且被本结构体唯一拥有，
// 在 `Drop` 前绝不再写入，跨线程转移所有权满足 `Send` 不变量。
unsafe impl Send for AotMem {}

// SAFETY: `AotMem` 映射页在对外暴露时严格只读可执行（`RX`），无内部可变性，并发读取/执行满足 `Sync` 不变量。
unsafe impl Sync for AotMem {}

impl AotMem {
    /// 按严格 `W^X` 三阶段将已审计的 `ValidatedAotImage` 装载至只读可执行虚拟页。
    pub fn from_validated_image(plan: &ValidatedAotImage) -> Result<Self, JitCompileError> {
        let page_align = host_page_size()?;
        let image_len = plan.image_bytes.len();
        let raw_len = image_len.max(1);
        let alloc_len = raw_len
            .checked_add(page_align - 1)
            .map(|v| v & !(page_align - 1))
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                JitCompileError::AotInvalid("AOT virtual allocation size overflow".to_string())
            })?;

        // 阶段 1：分配页对齐 RW（不可执行）虚拟页
        let ptr = alloc_rw_pages(alloc_len)?;
        // 立刻交由 RAII 守卫托管：后续任何重定位或切 RX 失败均在 Drop 时自动释放虚拟页，零泄漏
        let mem = Self {
            ptr,
            alloc_len,
            image_len,
        };

        // 阶段 2：在 RW 切片上拷入镜像并运行纯安全重定位算术核
        if image_len > 0 {
            // SAFETY: `mem.ptr` 指向刚分配且独占的 `alloc_len >= image_len` 字节可读可写内存。
            let rw_slice = unsafe { std::slice::from_raw_parts_mut(mem.ptr, image_len) };
            rw_slice.copy_from_slice(&plan.image_bytes);
            apply_relocations_to_buffer(rw_slice, mem.ptr as usize, &plan.relocs)?;
        }

        // 阶段 3：切换整块页保护为 RX（只读可执行，绝不使用 RWX）
        protect_rx_pages(mem.ptr, mem.alloc_len)?;
        Ok(mem)
    }

    #[inline]
    pub fn base_addr(&self) -> usize {
        self.ptr as usize
    }

    /// 返回镜像内 `offset` 处的只读可执行指针（越界返回 `None`）。
    #[inline]
    pub fn ptr_at(&self, offset: usize) -> Option<*const u8> {
        if offset >= self.image_len {
            return None;
        }
        // SAFETY: 已校验 `offset < self.image_len <= self.alloc_len`，指针严格落在本映射分配对象内。
        Some(unsafe { self.ptr.add(offset) as *const u8 })
    }
}

impl Drop for AotMem {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.alloc_len > 0 {
            free_pages(self.ptr, self.alloc_len);
            self.ptr = ptr::null_mut();
        }
    }
}

#[cfg(windows)]
fn alloc_rw_pages(alloc_len: usize) -> Result<*mut u8, JitCompileError> {
    // SAFETY: 经 OS `VirtualAlloc` 申请匿名私有 `PAGE_READWRITE` 虚拟页，参数均已校验非零且页对齐。
    let p = unsafe {
        win_ffi::VirtualAlloc(
            ptr::null_mut(),
            alloc_len,
            win_ffi::MEM_COMMIT | win_ffi::MEM_RESERVE,
            win_ffi::PAGE_READWRITE,
        )
    };
    if p.is_null() {
        return Err(JitCompileError::AotInvalid(
            "VirtualAlloc(PAGE_READWRITE) failed".to_string(),
        ));
    }
    Ok(p as *mut u8)
}

#[cfg(windows)]
fn protect_rx_pages(ptr: *mut u8, alloc_len: usize) -> Result<(), JitCompileError> {
    let mut old_protect = 0u32;
    // SAFETY: `ptr` 与 `alloc_len` 源自本次 `VirtualAlloc` 分配的完整页区域，将其切换为只读可执行并刷新指令缓存。
    let ok = unsafe {
        win_ffi::VirtualProtect(
            ptr as *mut std::ffi::c_void,
            alloc_len,
            win_ffi::PAGE_EXECUTE_READ,
            &mut old_protect,
        )
    };
    if ok == 0 {
        return Err(JitCompileError::AotInvalid(
            "VirtualProtect(PAGE_EXECUTE_READ) failed".to_string(),
        ));
    }
    // SAFETY: 对当前进程刚完成指令写入的页范围刷新指令缓存（在 x86_64 为 no-op，在 ARM64 必须执行）。
    let _ = unsafe {
        win_ffi::FlushInstructionCache(
            win_ffi::GetCurrentProcess(),
            ptr as *const std::ffi::c_void,
            alloc_len,
        )
    };
    Ok(())
}

#[cfg(windows)]
fn free_pages(ptr: *mut u8, _alloc_len: usize) {
    // SAFETY: `ptr` 为本次 `VirtualAlloc` 返回的基址，按 Win32 规范传 `dwSize = 0` 与 `MEM_RELEASE` 完整释放。
    unsafe {
        let _ = win_ffi::VirtualFree(ptr as *mut std::ffi::c_void, 0, win_ffi::MEM_RELEASE);
    }
}

#[cfg(unix)]
fn alloc_rw_pages(alloc_len: usize) -> Result<*mut u8, JitCompileError> {
    // SAFETY: 通过 `mmap` 申请匿名私有 `PROT_READ | PROT_WRITE` 虚拟页，严格检查 `MAP_FAILED`。
    let p = unsafe {
        libc::mmap(
            ptr::null_mut(),
            alloc_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED || p.is_null() {
        return Err(JitCompileError::AotInvalid(
            "mmap(PROT_READ|PROT_WRITE) failed".to_string(),
        ));
    }
    Ok(p as *mut u8)
}

#[cfg(all(unix, target_arch = "x86_64"))]
fn protect_rx_pages(ptr: *mut u8, alloc_len: usize) -> Result<(), JitCompileError> {
    // SAFETY: `ptr` 与 `alloc_len` 源自本次 `mmap` 页对齐映射，将其切换为不可写的 `PROT_READ | PROT_EXEC`；
    // x86_64 具备强一致 I-cache 硬件同步。
    let rc = unsafe {
        libc::mprotect(
            ptr as *mut libc::c_void,
            alloc_len,
            libc::PROT_READ | libc::PROT_EXEC,
        )
    };
    if rc != 0 {
        return Err(JitCompileError::AotInvalid(
            "mprotect(PROT_READ|PROT_EXEC) failed".to_string(),
        ));
    }
    Ok(())
}

#[cfg(all(unix, not(target_arch = "x86_64")))]
fn protect_rx_pages(_ptr: *mut u8, _alloc_len: usize) -> Result<(), JitCompileError> {
    Err(JitCompileError::AotInvalid(
        "W^X AOT loader currently supports x86_64 only on Unix".to_string(),
    ))
}

#[cfg(unix)]
fn free_pages(ptr: *mut u8, alloc_len: usize) {
    // SAFETY: `ptr` 与 `alloc_len` 源自本次 `mmap` 返回的整块映射区域。
    unsafe {
        let _ = libc::munmap(ptr as *mut libc::c_void, alloc_len);
    }
}

#[cfg(not(any(windows, unix)))]
fn alloc_rw_pages(_alloc_len: usize) -> Result<*mut u8, JitCompileError> {
    Err(JitCompileError::AotInvalid(
        "W^X AOT loader unsupported on this OS".to_string(),
    ))
}

#[cfg(not(any(windows, unix)))]
fn protect_rx_pages(_ptr: *mut u8, _alloc_len: usize) -> Result<(), JitCompileError> {
    Err(JitCompileError::AotInvalid(
        "W^X AOT loader unsupported on this OS".to_string(),
    ))
}

#[cfg(not(any(windows, unix)))]
fn free_pages(_ptr: *mut u8, _alloc_len: usize) {}
