//! 后台线程异步预编译接口（Step 3A §4.2，为 Step 4 `< 5ms` 在线热更预备无锁并发编译跑道）。
//!
//! 约束：
//! - 后台编译线程独占传入的 `VerifiedModule` 克隆，完全不触碰主线程 `&mut VmCore`；
//! - `CraneliftJitEngine: Send`，编译完成后经通道唯一移交主线程挂载；
//! - `Drop for BgCompileHandle` 在未 `join()` 时自动分离清理，不挂死且后台产物离开作用域时正常释放 JIT 页。

use crate::engine::CraneliftJitEngine;
use crate::JitCompileError;
use jian_vm::jbc_verify::VerifiedModule;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};

/// 后台异步 JIT 预编译任务句柄。
pub struct BgCompileHandle {
    rx: Receiver<Result<CraneliftJitEngine, JitCompileError>>,
    handle: Option<JoinHandle<()>>,
    taken: bool,
}

impl BgCompileHandle {
    /// 启动后台线程编译整模块全部合格函数，主线程可继续执行或处理请求。
    pub fn spawn(verified: VerifiedModule) -> Self {
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let res = CraneliftJitEngine::compile_all_eager(&verified);
            let _ = tx.send(res);
        });
        Self {
            rx,
            handle: Some(handle),
            taken: false,
        }
    }

    /// 非阻塞轮询后台编译是否已完成；未完成返回 `None`，完成后返回编译结果（仅可取一次）。
    pub fn try_take(&mut self) -> Option<Result<CraneliftJitEngine, JitCompileError>> {
        if self.taken {
            return None;
        }
        match self.rx.try_recv() {
            Ok(res) => {
                self.taken = true;
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
                Some(res)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.taken = true;
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
                Some(Err(JitCompileError::Backend(
                    "background JIT compile thread exited unexpectedly".to_string(),
                )))
            }
        }
    }

    /// 阻塞等待后台编译完成并接管已编译的 `CraneliftJitEngine`。
    pub fn join(mut self) -> Result<CraneliftJitEngine, JitCompileError> {
        self.taken = true;
        let res = self.rx.recv().unwrap_or_else(|_| {
            Err(JitCompileError::Backend(
                "background JIT compile thread panicked".to_string(),
            ))
        });
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        res
    }
}

impl Drop for BgCompileHandle {
    fn drop(&mut self) {
        // 未显式 join() 即丢弃时：先丢弃接收端（在 drop 结束后自动关闭），线程句柄保持分离不阻塞主线程；
        // 后台线程发送失败时会立即丢弃 `CraneliftJitEngine` 触发 `JITModule::free_memory()` 零泄漏回收。
        let _ = self.handle.take();
    }
}
