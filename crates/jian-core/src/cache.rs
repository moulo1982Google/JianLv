//! 全依赖内容寻址全局 `.jbc` 编译缓存（`~/.jian/cache/` 或 `JIAN_CACHE_DIR`）。
//!
//! 安全与一致性铁律：
//! - 多包工程必须在 `pkg::resolve_package_graph`（含 `--frozen`/`--offline`/MVS/`Jian.toml` 合法性校核）通过后计算缓存键；
//! - 缓存键覆盖全部可达包的 `Jian.toml` 原文哈希、全部源码文件相对路径与内容哈希、依赖边策略及根 `Jian.lock` 哈希；
//! - 仅在编译无任何 Warning（`warnings.is_empty()`）时写入缓存，确保告警绝不被缓存静默吞没；
//! - 命中缓存后强制经过 `verify_jbc_bytes` 零信任复核，校验失败立即删除坏缓存并透明重编；
//! - 采用 `<key>.<pid>.<seq>.tmp` 原子落盘与并发防冲突策略，任意磁盘 IO 异常自动降级直编不阻塞主流程。

use crate::pkg::{normalize_display_path, ResolvedGraph};
use jian_vm::jbc_verify::verify_jbc_bytes;
use jian_vm::sha256::{sha256_bytes, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const CACHE_DOMAIN_SINGLE: &[u8] = b"jian-cache-v0.4.0-jbc0.3-single\0";
const CACHE_DOMAIN_PROJECT: &[u8] = b"jian-cache-v0.4.0-jbc0.3\0";

static CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// 按优先级解析全局 `.jbc` 缓存根目录：`JIAN_CACHE_DIR` > `%USERPROFILE%\.jian\cache` / `$HOME/.jian/cache`。
pub fn resolve_cache_dir() -> Option<PathBuf> {
    if let Some(raw) = env::var_os("JIAN_CACHE_DIR") {
        if !raw.is_empty() {
            return Some(PathBuf::from(raw));
        }
    }
    #[cfg(windows)]
    let home = env::var_os("USERPROFILE");
    #[cfg(not(windows))]
    let home = env::var_os("HOME");
    home.filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".jian").join("cache"))
}

fn feed_str(h: &mut Sha256, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

/// 计算单文件源码的内容寻址缓存键（纳入写入 `JbcFunc.file` 的文件名 `file`，防止跨文件回溯/WAL 哈希串台）。
pub fn compute_single_file_cache_key(file: &str, src_bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(CACHE_DOMAIN_SINGLE);
    feed_str(&mut h, file);
    h.update(&sha256_bytes(src_bytes));
    h.finalize_hex()
}

/// 计算单文件源码（含所有 `embed_bytes` / `embed_str` 原始资产指纹）的缓存键；
/// 若任意嵌入资产缺失、越权或超限则返回 `None` 以跳过缓存并由编译器直出精准诊断。
pub fn compute_single_file_cache_key_with_embeds(
    file: &str,
    src_str: &str,
    base_dir: Option<&Path>,
) -> Option<String> {
    let lits = crate::embed::scan_embed_literals(file, src_str);
    if lits.is_empty() {
        return Some(compute_single_file_cache_key(file, src_str.as_bytes()));
    }
    let mut mod_total = 0usize;
    let mut asset_hashes: std::collections::BTreeMap<String, [u8; 32]> =
        std::collections::BTreeMap::new();
    for lit in lits {
        let callee = if lit.is_str { "embed_str" } else { "embed_bytes" };
        let (norm_rel, _, bytes) = crate::embed::resolve_and_read_embed(
            base_dir,
            callee,
            &lit.raw_path,
            lit.is_str,
            &mut mod_total,
            file,
            lit.span,
        )
        .ok()?;
        asset_hashes
            .entry(norm_rel)
            .or_insert_with(|| sha256_bytes(&bytes));
    }
    let mut h = Sha256::new();
    h.update(CACHE_DOMAIN_SINGLE);
    feed_str(&mut h, file);
    h.update(&sha256_bytes(src_str.as_bytes()));
    h.update(&(asset_hashes.len() as u64).to_le_bytes());
    for (rel, digest) in asset_hashes {
        feed_str(&mut h, &rel);
        h.update(&digest);
    }
    Some(h.finalize_hex())
}

/// 计算已解析多包/工作区包图的全依赖内容寻址缓存键。
pub fn compute_project_cache_key(
    graph: &ResolvedGraph,
    target_kind: &str,
    member_pkg: Option<&str>,
) -> String {
    let mut h = Sha256::new();
    h.update(CACHE_DOMAIN_PROJECT);
    feed_str(&mut h, target_kind);
    feed_str(&mut h, member_pkg.unwrap_or(""));
    feed_str(&mut h, &normalize_display_path(&graph.root_dir));
    feed_str(&mut h, &graph.root_manifest_display);
    h.update(&[
        u8::from(graph.is_virtual_workspace),
        u8::from(graph.deny_duplicate_majors),
    ]);

    // 虚拟工作区或根包清单本身（包含 [workspace] / [override] 等策略字段）
    let root_manifest = graph.root_dir.join("Jian.toml");
    if let Ok(bytes) = fs::read(&root_manifest) {
        h.update(&[1]);
        h.update(&sha256_bytes(&bytes));
    } else {
        h.update(&[0]);
    }

    // 全部可达包按确定性键排序后依次并入清单原文、依赖策略与全部源码指纹
    let mut pkg_indices: Vec<usize> = (0..graph.packages.len()).collect();
    pkg_indices.sort_by(|&a, &b| {
        let pa = &graph.packages[a];
        let pb = &graph.packages[b];
        (pa.name.as_str(), pa.version, pa.bucket, pa.id)
            .cmp(&(pb.name.as_str(), pb.version, pb.bucket, pb.id))
    });
    h.update(&(pkg_indices.len() as u64).to_le_bytes());

    for idx in pkg_indices {
        let pkg = &graph.packages[idx];
        h.update(&(pkg.id as u64).to_le_bytes());
        feed_str(&mut h, &pkg.name);
        feed_str(&mut h, &pkg.version.to_string());
        feed_str(&mut h, &pkg.source_desc);
        feed_str(&mut h, pkg.git_commit.as_deref().unwrap_or(""));
        feed_str(&mut h, &pkg.content_sha256);

        if let Ok(mbytes) = fs::read(&pkg.manifest_path) {
            h.update(&[1]);
            h.update(&sha256_bytes(&mbytes));
        } else {
            h.update(&[0]);
        }

        // 依赖边与 allow_effects 白名单
        let mut deps: Vec<_> = pkg.deps.iter().collect();
        deps.sort_by(|a, b| {
            (a.alias.as_str(), a.target_pkg_id).cmp(&(b.alias.as_str(), b.target_pkg_id))
        });
        h.update(&(deps.len() as u64).to_le_bytes());
        for d in deps {
            feed_str(&mut h, &d.alias);
            h.update(&(d.target_pkg_id as u64).to_le_bytes());
            let mut effs: Vec<&str> = d.allow_effects.iter().map(|(e, _)| e.as_str()).collect();
            effs.sort_unstable();
            h.update(&(effs.len() as u64).to_le_bytes());
            for e in effs {
                feed_str(&mut h, e);
            }
        }

        // 包内全部 `.jian` 源码按规范相对路径排序并哈希
        let mut mods: Vec<_> = pkg.modules.iter().collect();
        mods.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        h.update(&(mods.len() as u64).to_le_bytes());
        for m in mods {
            feed_str(&mut h, &m.rel_path);
            feed_str(&mut h, &m.display_path);
            h.update(&sha256_bytes(m.source.as_bytes()));
        }

        // 包内全部静态嵌入资产按规范相对路径排序并纳入原始字节 SHA-256（闭环 Major-01）
        let mut embeds: Vec<_> = pkg.embedded_assets.iter().collect();
        embeds.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        h.update(&(embeds.len() as u64).to_le_bytes());
        for ea in embeds {
            feed_str(&mut h, &ea.rel_path);
            feed_str(&mut h, &ea.sha256);
        }
    }

    // 根 `Jian.lock` 哈希（若存在）
    if let Ok(lock_bytes) = fs::read(&graph.lock_path) {
        h.update(&[1]);
        h.update(&sha256_bytes(&lock_bytes));
    } else {
        h.update(&[0]);
    }

    h.finalize_hex()
}

/// 构造缓存条目物理路径：`<cache_dir>/jbc/<key[0..2]>/<key>.jbc`。
pub fn cache_entry_path(cache_dir: &Path, key_hex: &str) -> PathBuf {
    let prefix = if key_hex.len() >= 2 {
        &key_hex[..2]
    } else {
        "00"
    };
    cache_dir
        .join("jbc")
        .join(prefix)
        .join(format!("{key_hex}.jbc"))
}

/// 零信任读取缓存：命中后强制执行 `verify_jbc_bytes`，校验失败自动删除损坏文件并返回 `None`。
pub fn read_verified_cache(cache_dir: &Path, key_hex: &str, file_label: &str) -> Option<Vec<u8>> {
    let entry = cache_entry_path(cache_dir, key_hex);
    let bytes = fs::read(&entry).ok()?;
    if verify_jbc_bytes(file_label, &bytes).is_ok() {
        Some(bytes)
    } else {
        let _ = fs::remove_file(&entry);
        None
    }
}

/// 原子写入缓存（任何 IO 错误均静默降级，并发 rename 竞争时若目标已存在则清理 `.tmp` 视为成功）。
pub fn write_cache_atomic(cache_dir: &Path, key_hex: &str, jbc_bytes: &[u8]) {
    let entry = cache_entry_path(cache_dir, key_hex);
    let Some(parent) = entry.parent() else {
        return;
    };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let seq = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!("{key_hex}.{}.{seq}.tmp", std::process::id()));
    if fs::write(&tmp, jbc_bytes).is_err() {
        let _ = fs::remove_file(&tmp);
        return;
    }
    if fs::rename(&tmp, &entry).is_err() {
        // 并发写入或权限受限时清理临时文件，绝不阻塞主流程
        let _ = fs::remove_file(&tmp);
    }
}
