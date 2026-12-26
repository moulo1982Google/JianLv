#![forbid(unsafe_code)]

//! 简律 (`jian-vm`) 纯安全零外部依赖运行期底座：
//! 包含跨端 ABI 常量、多语言诊断、FIPS 180-4 SHA-256、平展 `repr(C)` 布局校核、
//! `.jbc` 编解码器、6 阶段强制字节码校验器与 Tier-0 寄存器虚拟机。

pub mod abi;
pub mod derive_codec;
pub mod desktop_update;
pub mod diag;
pub mod ed25519;
pub mod exe_pack;
pub mod hot_heap;
pub mod hotfix_pack;
pub mod i18n;
pub mod jbc;
pub mod jbc_verify;
pub mod jit_hook;
pub mod layout;
pub mod sha256;
pub mod vm;
pub mod vm_coro;
pub mod vm_hotfix;
mod vm_jit_bridge;
mod vm_marshal;
pub mod wal;
