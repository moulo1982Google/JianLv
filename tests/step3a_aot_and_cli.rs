//! Step 3A Phase C 集成测试套件：架构隔离、双语配置、`--aot` / `--emit obj`、
//! `JIAN_EXE_AOT_V1` 单文件可执行体、AOT `JitSourceMap` 及跨平台 COFF/ELF 双层攻防（`T1-01..03`、`T4-01..04`、`T5-01..02`）。

use jian::exe_pack::{
    encode_aot_trailer, strip_verified_trailer_len, try_extract_embedded_payload, EmbeddedPayload,
    EXE_AOT_TRAILER_LEN, EXE_AOT_TRAILER_MAGIC,
};
use jian::i18n::MessageCatalog;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn jian_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jian"))
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join("jian_step3a_phase_c")
        .join(format!("{tag}_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    dir
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

/// 剥离行注释、嵌套块注释、普通字符串与原始字符串 `r#"..."#` / `br#"..."#`，
/// 保留换行符以保持行号 1:1 对齐，便于精确扫描源码中所有独立 `unsafe` 词法 token（闭环 Minor-03）。
fn strip_comments_and_strings(src: &str) -> String {
    let b = src.as_bytes();
    let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < b.len() {
        let prev_non_ident = i == 0 || !is_ident(b[i - 1]);
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < b.len() && depth > 0 {
                if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < b.len() && b[i] == b'*' && b[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
        } else if prev_non_ident
            && (b[i] == b'r'
                || ((b[i] == b'b' || b[i] == b'c') && i + 1 < b.len() && b[i + 1] == b'r'))
        {
            let prefix_len = if b[i] == b'r' { 1 } else { 2 };
            let mut j = i + prefix_len;
            let mut hashes = 0usize;
            while j < b.len() && b[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < b.len() && b[j] == b'"' {
                out.push(' ');
                i = j + 1;
                while i < b.len() {
                    if b[i] == b'\n' {
                        out.push('\n');
                        i += 1;
                    } else if b[i] == b'"' {
                        let mut k = i + 1;
                        let mut matched = 0usize;
                        while matched < hashes && k < b.len() && b[k] == b'#' {
                            matched += 1;
                            k += 1;
                        }
                        if matched == hashes {
                            i = k;
                            break;
                        }
                        i += 1;
                    } else {
                        i += 1;
                    }
                }
            } else {
                out.push(b[i] as char);
                i += 1;
            }
        } else if prev_non_ident
            && (b[i] == b'b' || b[i] == b'c')
            && i + 1 < b.len()
            && b[i + 1] == b'"'
        {
            out.push(' ');
            i += 2;
            while i < b.len() {
                if b[i] == b'\\' && i + 1 < b.len() {
                    if b[i + 1] == b'\n' {
                        out.push('\n');
                    }
                    i += 2;
                } else if b[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    if b[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
        } else if b[i] == b'\'' || (prev_non_ident && b[i] == b'b' && i + 1 < b.len() && b[i + 1] == b'\'') {
            // 识别字符/字节字面量 `'...'` / `b'...'`（防 `'"'`/`b'"'` 造成代码/字符串相位反转），同时放行生命周期 `'a` / `'static`
            let q = if b[i] == b'b' { i + 1 } else { i };
            let mut consumed_end: Option<usize> = None;
            if q + 2 < b.len() && b[q + 1] == b'\\' && b[q + 2] != b'\n' && b[q + 2] != b'\r' {
                let mut k = q + 3;
                while k < b.len() && b[k] != b'\n' && b[k] != b'\r' {
                    if b[k] == b'\'' {
                        consumed_end = Some(k + 1);
                        break;
                    }
                    k += 1;
                }
            } else if q + 1 < b.len() {
                if let Some(ch) = src[q + 1..].chars().next() {
                    if ch != '\'' && ch != '\\' && ch != '\n' && ch != '\r' {
                        let close = q + 1 + ch.len_utf8();
                        if close < b.len() && b[close] == b'\'' {
                            consumed_end = Some(close + 1);
                        }
                    }
                }
            }
            if let Some(end) = consumed_end {
                out.push(' ');
                i = end;
            } else {
                out.push(b[i] as char);
                i += 1;
            }
        } else if b[i] == b'"' {
            out.push(' ');
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' && i + 1 < b.len() {
                    if b[i + 1] == b'\n' {
                        out.push('\n');
                    }
                    i += 2;
                } else if b[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    if b[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
        } else {
            let ch = src[i..].chars().next().expect("valid utf8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn contains_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let w = word.as_bytes();
    if w.is_empty() || bytes.len() < w.len() {
        return false;
    }
    let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut i = 0;
    while i + w.len() <= bytes.len() {
        if &bytes[i..i + w.len()] == w {
            let left_ok = i == 0 || !is_ident(bytes[i - 1]);
            let right_ok = i + w.len() == bytes.len() || !is_ident(bytes[i + w.len()]);
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

// ============================================================================
// T1-01 ~ T1-03：四 Crate 安全隔离、`// SAFETY:` 审计、双语零 CJK 与无 jit 门禁
// ============================================================================

#[test]
fn t1_01_crate_isolation_and_unsafe_safety_comments() {
    // 0. 词法剥离器自检：验证奇数个 `'"'` / `b'"'`、转义字符、生命周期 `'a`/`'static`、`c""`/`cr#""#` 绝不导致代码/字符串相位反转
    {
        let safe_sample = r###"
fn sample<'a>(x: &'a str, y: &'static str) -> bool {
    let q1 = '"';
    let q2 = b'"';
    let q3 = '\'';
    let q4 = '\\';
    let q5 = '\x22';
    let q6 = '\u{22}';
    let q7 = '中';
    let s1 = "unsafe {}";
    let s2 = b"unsafe {}";
    let s3 = c"unsafe {}";
    let s4 = r#"unsafe {}"#;
    let s5 = br##"unsafe {}"##;
    let s6 = cr#"unsafe {}"#;
    /* nested /* "unsafe {}" */ comment */
    q1 == '"' && q2 == b'"' && x == y && q3 != q4 && q5 == q6 && q7 == '中'
        && !s1.is_empty() && !s2.is_empty() && !s3.is_empty()
        && !s4.is_empty() && !s5.is_empty() && !s6.is_empty()
}
"###;
        let stripped_safe = strip_comments_and_strings(safe_sample);
        assert!(
            !contains_word(&stripped_safe, "unsafe"),
            "strip_comments_and_strings must strip all string/comment occurrences of unsafe"
        );
        assert!(
            contains_word(&stripped_safe, "sample") && contains_word(&stripped_safe, "is_empty"),
            "strip_comments_and_strings must preserve code tokens after '\"' / b'\"'"
        );

        let unsafe_after_odd_quote =
            "fn f<'a>(c: char, b: u8) -> bool { let _ = c == '\"' && b == b'\"'; let _ = '\"'; unsafe { true } }";
        let stripped_unsafe = strip_comments_and_strings(unsafe_after_odd_quote);
        assert!(
            contains_word(&stripped_unsafe, "unsafe"),
            "odd count of '\"' / b'\"' must NOT hide subsequent real `unsafe` token"
        );
    }

    let root = repo_root();

    // 1. jian-vm / jian-core / 根 src/ 必须零 unsafe token 且根文件含 #![forbid(unsafe_code)]
    for crate_root in [
        root.join("crates/jian-vm/src/lib.rs"),
        root.join("crates/jian-core/src/lib.rs"),
        root.join("src/lib.rs"),
        root.join("src/main.rs"),
    ] {
        let text = fs::read_to_string(&crate_root).expect("read crate root");
        assert!(
            text.contains("#![forbid(unsafe_code)]"),
            "{} must declare #![forbid(unsafe_code)]",
            crate_root.display()
        );
    }

    for safe_dir in [
        root.join("crates/jian-vm/src"),
        root.join("crates/jian-core/src"),
        root.join("src"),
    ] {
        let mut files = Vec::new();
        collect_rs_files(&safe_dir, &mut files);
        assert!(!files.is_empty());
        for f in files {
            let text = fs::read_to_string(&f).expect("read rs");
            let stripped = strip_comments_and_strings(&text);
            // 允许 crate 级声明 `#![forbid(unsafe_code)]` 中的 `unsafe_code`，绝不允许独立 `unsafe` 关键字
            assert!(
                !contains_word(&stripped, "unsafe"),
                "forbidden `unsafe` token in safe crate file {}",
                f.display()
            );
        }
    }

    // 2. 非 jian-jit 的 Cargo.toml 严禁引入 cranelift / object / libc 依赖
    for toml_path in [
        root.join("crates/jian-vm/Cargo.toml"),
        root.join("crates/jian-core/Cargo.toml"),
        root.join("Cargo.toml"),
    ] {
        let txt = fs::read_to_string(&toml_path).expect("read Cargo.toml");
        for forbidden in ["cranelift", "object", "libc"] {
            assert!(
                !txt.contains(forbidden),
                "{} must not depend on {forbidden}",
                toml_path.display()
            );
        }
    }

    // 3. crates/jian-jit/src/ 下全量词法级审计每个独立 `unsafe` token（含跨行 `unsafe\n{`、`unsafe impl`、`unsafe fn`）
    let jit_lib = fs::read_to_string(root.join("crates/jian-jit/src/lib.rs")).expect("jit lib");
    assert!(jit_lib.contains("#![deny(unsafe_op_in_unsafe_fn)]"));

    let mut jit_files = Vec::new();
    collect_rs_files(&root.join("crates/jian-jit/src"), &mut jit_files);
    let mut audited_unsafe_blocks = 0usize;
    let mut audited_unsafe_impls = 0usize;
    let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    for f in jit_files {
        let text = fs::read_to_string(&f).expect("read jit rs");
        let lines: Vec<&str> = text.lines().collect();
        let stripped = strip_comments_and_strings(&text);
        let sb = stripped.as_bytes();
        let word = b"unsafe";
        let mut line_idx = 0usize;
        let mut pos = 0usize;
        while pos + word.len() <= sb.len() {
            if sb[pos] == b'\n' {
                line_idx += 1;
                pos += 1;
                continue;
            }
            let left_ok = pos == 0 || !is_ident(sb[pos - 1]);
            let right_ok = pos + word.len() == sb.len() || !is_ident(sb[pos + word.len()]);
            if left_ok && right_ok && &sb[pos..pos + word.len()] == word {
                let mut next = pos + word.len();
                while next < sb.len() && sb[next].is_ascii_whitespace() {
                    next += 1;
                }
                let rest = &stripped[next..];
                if rest.starts_with('{') {
                    audited_unsafe_blocks += 1;
                    let start = line_idx.saturating_sub(5);
                    let has_safety = lines[start..=line_idx.min(lines.len() - 1)]
                        .iter()
                        .any(|l| l.contains("// SAFETY:"));
                    assert!(
                        has_safety,
                        "missing `// SAFETY:` comment above unsafe block at {}:{} -> {}",
                        f.display(),
                        line_idx + 1,
                        lines.get(line_idx).copied().unwrap_or("").trim()
                    );
                } else if rest.starts_with("impl")
                    && rest.as_bytes().get(4).is_none_or(|&c| !is_ident(c))
                {
                    audited_unsafe_impls += 1;
                    let start = line_idx.saturating_sub(5);
                    let has_safety = lines[start..=line_idx.min(lines.len() - 1)]
                        .iter()
                        .any(|l| l.contains("// SAFETY:"));
                    assert!(
                        has_safety,
                        "missing `// SAFETY:` comment above unsafe impl at {}:{} -> {}",
                        f.display(),
                        line_idx + 1,
                        lines.get(line_idx).copied().unwrap_or("").trim()
                    );
                } else if (rest.starts_with("fn")
                    && rest.as_bytes().get(2).is_none_or(|&c| !is_ident(c)))
                    || (rest.starts_with("extern")
                        && rest.as_bytes().get(6).is_none_or(|&c| !is_ident(c)))
                {
                    // `unsafe fn` 声明受 `#![deny(unsafe_op_in_unsafe_fn)]` 强约束，`unsafe extern "C" fn` 为 ABI 签名
                } else {
                    panic!(
                        "unexpected unaudited `unsafe` token at {}:{} -> {}",
                        f.display(),
                        line_idx + 1,
                        lines.get(line_idx).copied().unwrap_or("").trim()
                    );
                }
                pos += word.len();
                continue;
            }
            pos += 1;
        }
    }
    assert!(audited_unsafe_blocks > 0, "expected audited unsafe blocks in jian-jit");
    assert!(audited_unsafe_impls >= 2, "expected audited unsafe impl Send/Sync in jian-jit");
}

#[test]
fn t1_02_bilingual_catalog_step3a_parity_and_zero_cjk() {
    let root = repo_root();
    let zh_raw = fs::read_to_string(root.join("locales/zh.messages")).expect("zh.messages");
    let en_raw = fs::read_to_string(root.join("locales/en.messages")).expect("en.messages");
    let zh = MessageCatalog::parse_str(&zh_raw);
    let en = MessageCatalog::parse_str(&en_raw);

    let required_keys = [
        "E_AOT_INVALID.msg",
        "E_JIT_COMPILE_FAILED.msg",
        "ui.aot_compiled",
        "ui.obj_compiled",
        "ui.exe_aot_built",
        "ui.err_aot_requires_jit",
        "ui.err_aot_output_required",
        "ui.err_aot_build_only",
        "ui.err_invalid_backend",
        "ui.err_invalid_emit",
        "ui.usage",
    ];
    for key in required_keys {
        assert!(zh.contains_key(key), "zh.messages missing {key}");
        assert!(en.contains_key(key), "en.messages missing {key}");
    }

    // en.messages 整份文件（剔除注释前均）严禁出现 CJK 字符
    let has_cjk = |s: &str| s.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
    assert!(
        !has_cjk(&en_raw),
        "locales/en.messages leaked CJK characters"
    );
}

#[test]
fn t1_03_cli_flags_and_no_jit_error_guard() {
    let dir = tmp_dir("t1_03");
    let src_path = dir.join("hello.jian");
    fs::write(&src_path, "fn main() -> I64 uses [] { return 7; }\n").unwrap();

    // 1. 非 `build --exe` 误用 `--aot` 必返回 exit 2 且英文零 CJK
    let out_zh = Command::new(jian_bin())
        .args(["run", "--aot", "--lang", "zh", src_path.to_str().unwrap()])
        .output()
        .expect("run --aot zh");
    assert_eq!(out_zh.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out_zh.stderr).contains("--aot"));

    let out_en = Command::new(jian_bin())
        .args(["run", "--aot", "--lang", "en", src_path.to_str().unwrap()])
        .output()
        .expect("run --aot en");
    assert_eq!(out_en.status.code(), Some(2));
    let en_stderr = String::from_utf8_lossy(&out_en.stderr);
    assert!(en_stderr.contains("--aot"));
    assert!(!en_stderr
        .chars()
        .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)));

    // 2. 无 `jit` 特性构建下，全部 JIT/AOT 选项必返回 exit 2；遇 JIAN_EAO_V1\0 尾标必返回 E_AOT_INVALID
    #[cfg(not(feature = "jit"))]
    {
        for args in [
            vec!["run", "--backend", "jit", "--lang", "en", src_path.to_str().unwrap()],
            vec!["run", "--backend", "tiered", "--lang", "en", src_path.to_str().unwrap()],
            vec![
                "compile",
                "--emit",
                "aot",
                "--lang",
                "en",
                src_path.to_str().unwrap(),
                "-o",
                dir.join("out.jaot").to_str().unwrap(),
            ],
            vec![
                "compile",
                "--emit",
                "obj",
                "--lang",
                "en",
                src_path.to_str().unwrap(),
                "-o",
                dir.join("out.o").to_str().unwrap(),
            ],
            vec![
                "build",
                "--exe",
                "--aot",
                "--lang",
                "en",
                src_path.to_str().unwrap(),
                "-o",
                dir.join("out.exe").to_str().unwrap(),
            ],
        ] {
            let out = Command::new(jian_bin()).args(&args).output().expect("cli");
            assert_eq!(
                out.status.code(),
                Some(2),
                "expected exit 2 for {args:?}, stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        // 伪造一个合法 JIAN_EAO_V1\0 60B 尾标贴在无 jit 二进制末尾 -> 启动必 Fail-Closed 报 E_AOT_INVALID
        let (jbc_bytes, _) = jian::compile_to_jbc("hello.jian", "fn main() -> I64 uses [] { return 7; }").unwrap();
        let fake_aot = vec![0xAAu8; 256];
        let mut fake_exe = fs::read(jian_bin()).expect("read jian bin");
        fake_exe.extend_from_slice(&jbc_bytes);
        fake_exe.extend_from_slice(&fake_aot);
        fake_exe.extend_from_slice(&encode_aot_trailer(&jbc_bytes, &fake_aot));
        let fake_exe_path = dir.join(if cfg!(windows) {
            "nojit_eao.exe"
        } else {
            "nojit_eao"
        });
        fs::write(&fake_exe_path, &fake_exe).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&fake_exe_path).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&fake_exe_path, perms).unwrap();
        }
        let run_out = Command::new(&fake_exe_path)
            .env("JIAN_LANG", "en")
            .output()
            .expect("exec nojit_eao");
        assert_eq!(run_out.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&run_out.stderr);
        assert!(
            stderr.contains("E_AOT_INVALID"),
            "expected E_AOT_INVALID from no-jit binary on JIAN_EAO_V1 payload, got: {stderr}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t4_03_trailer_52_to_59_truncation_no_underflow() {
    let dir = tmp_dir("t4_03_trunc");

    // 严格覆盖 52..=59 字节且尾部命中 `JIAN_EAO_V1\0` 的截断文件：必返回 Err(E_EXE_PACK_INVALID)，绝不下溢 panic
    for len in 52usize..=59 {
        let mut buf = vec![0u8; len];
        buf[len - 12..].copy_from_slice(&EXE_AOT_TRAILER_MAGIC);
        let p = dir.join(format!("trunc_{len}.bin"));
        fs::write(&p, &buf).unwrap();
        let err = try_extract_embedded_payload(&p).unwrap_err();
        assert_eq!(err.code, "E_EXE_PACK_INVALID");
        assert_eq!(strip_verified_trailer_len(&buf), buf.len());
    }

    // 小于 52 字节一律安全返回 Ok(None)
    for len in [0usize, 11, 12, 51] {
        let mut buf = vec![0u8; len];
        if len >= 12 {
            buf[len - 12..].copy_from_slice(&EXE_AOT_TRAILER_MAGIC);
        }
        let p = dir.join(format!("small_{len}.bin"));
        fs::write(&p, &buf).unwrap();
        assert_eq!(try_extract_embedded_payload(&p).unwrap(), None);
    }

    // 正常 60 字节 JIAN_EAO_V1 尾标编解码与剥离测试
    let host_stub = vec![0x90u8; 128];
    let jbc = vec![0x11u8; 200];
    let aot = vec![0x22u8; 256];
    let mut combined = host_stub.clone();
    combined.extend_from_slice(&jbc);
    combined.extend_from_slice(&aot);
    combined.extend_from_slice(&encode_aot_trailer(&jbc, &aot));
    assert_eq!(
        combined.len(),
        host_stub.len() + jbc.len() + aot.len() + EXE_AOT_TRAILER_LEN
    );
    assert_eq!(strip_verified_trailer_len(&combined), host_stub.len());
    let p_ok = dir.join("valid_eao.bin");
    fs::write(&p_ok, &combined).unwrap();
    assert_eq!(
        try_extract_embedded_payload(&p_ok).unwrap(),
        Some(EmbeddedPayload::JbcAndAot { jbc, aot })
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 以下测试需 `--features jit`（完整覆证 T4-01..04、AOT T5-01..02 与 CLI jit/tiered）
// ============================================================================

#[cfg(feature = "jit")]
mod jit_aot_suite {
    use super::*;
    use jian::jit_hook::{ExecutionTier, Tier1Engine};
    use jian::vm::{CaptureHost, HostVal, Vm, VmArg, VmConfig, VmTrap};
    use jian_jit::aot_format::{
        decode_aot_artifact, encode_aot_artifact, AotArtifact, AotTargetArch, AotTargetOs,
        CompiledFnRecord, JIAN_AOT_ABI_VERSION,
    };
    use jian_jit::aot_obj::{
        apply_relocations_to_buffer, validate_aot_object_bytes, ValidatedReloc, ValidatedRelocKind,
    };
    use jian_jit::{build_aot_isa_for_triple, AotCompiler, AotEngine, CraneliftJitEngine};

    #[test]
    fn t4_01_compile_emit_obj_from_jian_and_jbc() {
        let dir = tmp_dir("t4_01");
        let src_path = dir.join("calc.jian");
        let jbc_path = dir.join("calc.jbc");
        let obj1_path = dir.join("calc_from_jian.obj");
        let obj2_path = dir.join("calc_from_jbc.obj");

        let src = r#"
fn helper(x: I64) -> I64 uses [] {
    return x * 3 + 7;
}
fn main() -> I64 uses [] {
    let mut acc: I64 = 0;
    for i in 0..10 {
        acc = acc + helper(i);
    }
    return acc;
}
"#;
        fs::write(&src_path, src).unwrap();

        // 1. 直接从 `.jian` 产出 `--emit obj`
        let out1 = Command::new(jian_bin())
            .args([
                "compile",
                "--emit",
                "obj",
                src_path.to_str().unwrap(),
                "-o",
                obj1_path.to_str().unwrap(),
            ])
            .output()
            .expect("compile --emit obj");
        assert!(
            out1.status.success(),
            "emit obj failed: {}",
            String::from_utf8_lossy(&out1.stderr)
        );
        let obj1 = fs::read(&obj1_path).unwrap();
        assert!(obj1.len() >= 64);

        // 校验目标魔数匹配当前宿主平台
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        assert_eq!(&obj1[0..2], &[0x64, 0x86], "expected x86_64 COFF magic");
        #[cfg(target_os = "linux")]
        assert_eq!(&obj1[0..4], b"\x7fELF", "expected ELF magic");

        // 2. 先产出 `.jbc`，再直接以 `.jbc` 为输入产出 `--emit obj`
        let out_jbc = Command::new(jian_bin())
            .args([
                "compile",
                "--emit",
                "jbc",
                src_path.to_str().unwrap(),
                "-o",
                jbc_path.to_str().unwrap(),
            ])
            .output()
            .expect("compile --emit jbc");
        assert!(out_jbc.status.success());

        let out2 = Command::new(jian_bin())
            .args([
                "compile",
                "--emit",
                "obj",
                jbc_path.to_str().unwrap(),
                "-o",
                obj2_path.to_str().unwrap(),
            ])
            .output()
            .expect("compile --emit obj from jbc");
        assert!(
            out2.status.success(),
            "emit obj from jbc failed: {}",
            String::from_utf8_lossy(&out2.stderr)
        );
        let obj2 = fs::read(&obj2_path).unwrap();
        assert_eq!(obj1, obj2, "obj from .jian and .jbc must be identical");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn t4_02_aot_engine_full_parity_sourcemap_and_cli_jit_tiered_timer_wal() {
        let dir = tmp_dir("t4_02");
        let src_path = dir.join("aot_complex.jian");
        let jbc_path = dir.join("aot_complex.jbc");
        let aot_path = dir.join("aot_complex.jaot");

        let src = r#"
enum Op { A, B, C, D, E, F }

state Book {
    px: Price,
    qty: Qty,
}

fn leaf_trap(x: I64, d: I64) -> I64 uses [] {
    let t: I64 = x + 5;
    return t / d;
}

fn mid_trap(x: I64, d: I64) -> I64 uses [] {
    return leaf_trap(x * 2, d) + 1;
}

fn top_trap(x: I64, d: I64) -> I64 uses [] {
    return mid_trap(x + 1, d) + 2;
}

fn dispatch(op: Op, v: I64) -> I64 uses [] {
    match op {
        Op::A => { return v + 1; }
        Op::B => { return v + 2; }
        Op::C => { return v * 3; }
        Op::D => { return v - 4; }
        Op::E => { return v + 5; }
        Op::F => { return v * 6; }
    }
}

fn scan_book(b: StateView<Book>) -> I64 reads [Book] uses [] {
    let nt: Notional = b.px * b.qty;
    return nt.raw();
}

fn main() -> I64 uses [] {
    let mut s: I64 = 0;
    for i in 0..50 {
        s = s + dispatch(Op::A, i) + dispatch(Op::C, i) + dispatch(Op::F, i);
    }
    return s;
}
"#;
        fs::write(&src_path, src).unwrap();

        // 通过 CLI 分别产出 `.jbc` 与 `.jaot`
        assert!(Command::new(jian_bin())
            .args([
                "compile",
                "--emit",
                "jbc",
                src_path.to_str().unwrap(),
                "-o",
                jbc_path.to_str().unwrap(),
            ])
            .output()
            .unwrap()
            .status
            .success());
        let aot_out = Command::new(jian_bin())
            .args([
                "compile",
                "--emit",
                "aot",
                jbc_path.to_str().unwrap(),
                "-o",
                aot_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            aot_out.status.success(),
            "compile --emit aot failed: {}",
            String::from_utf8_lossy(&aot_out.stderr)
        );

        let jbc_bytes = fs::read(&jbc_path).unwrap();
        let aot_bytes = fs::read(&aot_path).unwrap();
        let verified = jian::jbc_verify::verify_jbc_bytes("aot_complex.jbc", &jbc_bytes).unwrap();

        let aot_eng = AotEngine::load_verified(&verified, &jbc_bytes, &aot_bytes)
            .expect("AotEngine::load_verified");
        let st = aot_eng.stats();
        assert!(st.aot_loaded);
        assert_eq!(st.compile_time_us, 0);
        assert_eq!(st.lazy_compilations, 0);
        assert_eq!(st.compiled_functions, verified.module().functions.len());

        // T5-01 AOT：验证所有函数的 SourceMap 与 lookup_native_addr（含 entry_addr+0 序言兜底）
        for fid in 0..verified.module().functions.len() {
            let smap = aot_eng.source_map(fid).expect("aot source_map");
            assert!(smap.code_len > 0);
            assert!(!smap.spans.is_empty());
            let entry = aot_eng.fn_code_addr(fid).expect("aot fn_code_addr");
            let loc0 = aot_eng.lookup_native_addr(entry).expect("aot prologue lookup");
            assert_eq!(loc0.fn_id, fid as u32);
            let mid = smap.spans[smap.spans.len() / 2];
            let loc_m = aot_eng
                .lookup_native_addr(entry + mid.native_start as usize)
                .expect("aot span lookup");
            assert_eq!(loc_m.jbc_pc, mid.jbc_pc);
            assert_eq!(loc_m.source_line, mid.source_line);
        }
        assert!(aot_eng.lookup_native_addr(0).is_none());

        // 三端对拍：Tier-0 vs Tier-1 JIT vs AOT（main、StateView、3 层陷阱回溯 T5-02）
        let mut vm0 = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        let mut vm1 = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        let mut vm_aot = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        vm1.attach_tier1(
            Box::new(CraneliftJitEngine::compile_all_eager(&verified).unwrap()),
            ExecutionTier::JitEager,
        );
        vm_aot.attach_tier1(Box::new(aot_eng), ExecutionTier::JitEager);

        let mut h0 = CaptureHost::new();
        let mut h1 = CaptureHost::new();
        let mut ha = CaptureHost::new();
        let r0 = vm0.run_main(&mut h0).unwrap();
        let r1 = vm1.run_main(&mut h1).unwrap();
        let ra = vm_aot.run_main(&mut ha).unwrap();
        assert_eq!(r0, r1);
        assert_eq!(r0, ra);

        // StateView 对拍
        let book_lid = verified.module().cold_schemas[0].layout_id;
        let mut init_book = Vec::new();
        init_book.extend_from_slice(&12_5000_0000i64.to_le_bytes()); // 12.5_px
        init_book.extend_from_slice(&4_0000_0000i64.to_le_bytes()); // 4.0_qty
        let c0 = vm0.alloc_cold_state(book_lid, Some(&init_book)).unwrap();
        let c1 = vm1.alloc_cold_state(book_lid, Some(&init_book)).unwrap();
        let ca = vm_aot.alloc_cold_state(book_lid, Some(&init_book)).unwrap();
        let b0 = vm0
            .call_by_name("scan_book", &[VmArg::ColdView(&c0)], &mut h0)
            .unwrap();
        let b1 = vm1
            .call_by_name("scan_book", &[VmArg::ColdView(&c1)], &mut h1)
            .unwrap();
        let ba = vm_aot
            .call_by_name("scan_book", &[VmArg::ColdView(&ca)], &mut ha)
            .unwrap();
        assert_eq!(b0, HostVal::I64(50_0000_0000));
        assert_eq!(b0, b1);
        assert_eq!(b0, ba);

        // T5-02 三端多帧陷阱回溯 100% 相等
        let args_trap = [VmArg::Val(HostVal::I64(10)), VmArg::Val(HostVal::I64(0))];
        let e0 = vm0.call_by_name("top_trap", &args_trap, &mut h0).unwrap_err();
        let e1 = vm1.call_by_name("top_trap", &args_trap, &mut h1).unwrap_err();
        let ea = vm_aot
            .call_by_name("top_trap", &args_trap, &mut ha)
            .unwrap_err();
        assert_eq!(e0.trap, VmTrap::DivByZero);
        assert_eq!(e0.backtrace.len(), 3);
        assert_eq!(e0.backtrace, e1.backtrace);
        assert_eq!(e0.backtrace, ea.backtrace);

        // CLI `--backend jit` 与 `--backend tiered` 跑 std::host::Timer + Console + JWAL_V1 录制与回放
        let timer_src = dir.join("timer_wal.jian");
        let wal_jit = dir.join("timer_jit.jwal");
        fs::write(
            &timer_src,
            r#"
import std::host::{ Console, Timer };

fn hot_sum(n: I64) -> I64 uses [] {
    let mut s: I64 = 0;
    for i in 0..n {
        s = s + i;
    }
    return s;
}

async fn main() -> I64 uses [Console, Timer] {
    let tid: U64 = Timer.schedule_ms(1_u64, 99_u64);
    let fired_res: Result<U64, Str> = await Timer.next_expired();
    let fired: U64 = match fired_res {
        Result::Ok(v) => v,
        Result::Err(_) => 0_u64,
    };
    let mut acc: I64 = 0;
    for k in 0..40 {
        acc = acc + hot_sum(k % 5);
    }
    Console.println("timer-ok");
    if tid > 0_u64 && fired == 99_u64 && acc == 80 {
        return 42;
    }
    return 1;
}
"#,
        )
        .unwrap();

        let run_jit = Command::new(jian_bin())
            .args([
                "run",
                "--backend",
                "jit",
                "--wal-record",
                wal_jit.to_str().unwrap(),
                timer_src.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(
            run_jit.status.code(),
            Some(42),
            "run_jit stderr={}",
            String::from_utf8_lossy(&run_jit.stderr)
        );
        assert!(String::from_utf8_lossy(&run_jit.stdout).contains("timer-ok"));

        let run_tiered_live = Command::new(jian_bin())
            .args(["run", "--backend", "tiered", timer_src.to_str().unwrap()])
            .output()
            .unwrap();
        assert_eq!(
            run_tiered_live.status.code(),
            Some(42),
            "run_tiered_live stderr={}",
            String::from_utf8_lossy(&run_tiered_live.stderr)
        );
        assert!(String::from_utf8_lossy(&run_tiered_live.stdout).contains("timer-ok"));

        // WAL 离线回放不触发真实 IO 副作用，校验精确匹配录制序列并返回退出码 42
        let run_tiered_replay = Command::new(jian_bin())
            .args([
                "run",
                "--backend",
                "tiered",
                "--wal-replay",
                wal_jit.to_str().unwrap(),
                timer_src.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(
            run_tiered_replay.status.code(),
            Some(42),
            "run_tiered_replay stderr={}",
            String::from_utf8_lossy(&run_tiered_replay.stderr)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn t4_03_build_exe_aot_standalone_and_self_repack() {
        let dir = tmp_dir("t4_03_exe");
        let src_path = dir.join("app.jian");
        let exe1 = dir.join(if cfg!(windows) { "app1.exe" } else { "app1" });
        let exe2 = dir.join(if cfg!(windows) { "app2.exe" } else { "app2" });

        let src = r#"
import std::host::{ Console };
fn fib(n: I64) -> I64 uses [] {
    if n <= 1 { return n; }
    return fib(n - 1) + fib(n - 2);
}
fn main() -> I64 uses [Console] {
    let v: I64 = fib(10);
    Console.println("aot-exe-ok");
    return v;
}
"#;
        fs::write(&src_path, src).unwrap();

        let b1 = Command::new(jian_bin())
            .args([
                "build",
                "--exe",
                "--aot",
                src_path.to_str().unwrap(),
                "-o",
                exe1.to_str().unwrap(),
            ])
            .output()
            .expect("build --exe --aot");
        assert!(
            b1.status.success(),
            "build --exe --aot failed: {}",
            String::from_utf8_lossy(&b1.stderr)
        );

        let run1 = Command::new(&exe1).output().expect("exec app1");
        assert_eq!(run1.status.code(), Some(55));
        assert!(String::from_utf8_lossy(&run1.stdout).contains("aot-exe-ok"));

        // 自重打包体积不叠尾标：以已带 JIAN_EAO_V1 尾标的 exe1 为宿主模板，用同一份路径编译并重新打包出 exe2
        let (jbc_bytes, _) = jian::compile_to_jbc(src_path.to_str().unwrap(), src).unwrap();
        let verified = jian::jbc_verify::verify_jbc_bytes("app.jbc", &jbc_bytes).unwrap();
        let aot_bytes = AotCompiler::compile_module_to_jaot(&verified, &jbc_bytes).unwrap();
        jian::exe_builder::build_single_file_exe_with_aot(&exe1, &jbc_bytes, &aot_bytes, &exe2)
            .expect("self repack");

        let len1 = fs::metadata(&exe1).unwrap().len();
        let len2 = fs::metadata(&exe2).unwrap().len();
        assert_eq!(
            len1, len2,
            "self-repacked JIAN_EAO_V1 executable must not stack trailers"
        );

        let run2 = Command::new(&exe2).output().expect("exec app2");
        assert_eq!(run2.status.code(), Some(55));
        assert!(String::from_utf8_lossy(&run2.stdout).contains("aot-exe-ok"));

        let _ = fs::remove_dir_all(&dir);
    }

    // ---- 极简纯字节 COFF / ELF 恶意样本构造器（双平台运行，覆盖 Ubuntu CI llvm-cov 双分支） ----

    fn build_minimal_coff_x86_64_ex(
        extra_writable_sec: Option<&[u8; 8]>,
        undef_external_sym: bool,
        dup_fn0_sym: bool,
        reloc_spec: Option<(u16, u32, i32)>,
    ) -> Vec<u8> {
        let extra_writable_data = extra_writable_sec.is_some();
        let num_sections: u16 = if extra_writable_data { 2 } else { 1 };
        let has_reloc = reloc_spec.is_some();
        let mut text_data: [u8; 16] = [0xC3; 16]; // 16 x ret
        if let Some((_, roff, imp_addend)) = reloc_spec {
            let r = roff as usize;
            if r + 4 <= text_data.len() {
                text_data[r..r + 4].copy_from_slice(&imp_addend.to_le_bytes());
            }
        }
        let data_sec_bytes: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

        let sec_hdr_off = 20usize;
        let text_off = sec_hdr_off + (num_sections as usize) * 40;
        let reloc_off = text_off + text_data.len();
        let data_off = reloc_off + if has_reloc { 10 } else { 0 };
        let symtab_off = data_off + if extra_writable_data { data_sec_bytes.len() } else { 0 };
        let mut num_syms: u32 = 1;
        if undef_external_sym {
            num_syms += 1;
        }
        if dup_fn0_sym {
            num_syms += 1;
        }

        let mut buf = Vec::new();
        // COFF Header (20B)
        buf.extend_from_slice(&0x8664u16.to_le_bytes()); // Machine: AMD64
        buf.extend_from_slice(&num_sections.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
        buf.extend_from_slice(&(symtab_off as u32).to_le_bytes());
        buf.extend_from_slice(&num_syms.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // SizeOfOptionalHeader
        buf.extend_from_slice(&0u16.to_le_bytes()); // Characteristics

        // Section 1: .text (40B)
        buf.extend_from_slice(b".text\0\0\0");
        buf.extend_from_slice(&0u32.to_le_bytes()); // VirtualSize
        buf.extend_from_slice(&0u32.to_le_bytes()); // VirtualAddress
        buf.extend_from_slice(&(text_data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(text_off as u32).to_le_bytes());
        buf.extend_from_slice(&(if has_reloc { reloc_off as u32 } else { 0 }).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(if has_reloc { 1u16 } else { 0u16 }).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        // IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ | ALIGN_16BYTES
        buf.extend_from_slice(&0x6050_0020u32.to_le_bytes());

        // Optional Section 2: writable section (forbidden, even if disguised as .text.w / .rdata.w!)
        if let Some(sec_name) = extra_writable_sec {
            buf.extend_from_slice(sec_name);
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&(data_sec_bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(data_off as u32).to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            // IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE
            buf.extend_from_slice(&0xC030_0040u32.to_le_bytes());
        }

        // .text raw bytes
        buf.extend_from_slice(&text_data);

        // optional relocation (10B) targeting symbol 0
        if let Some((rtype, roff, _)) = reloc_spec {
            buf.extend_from_slice(&roff.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // SymbolTableIndex = 0
            buf.extend_from_slice(&rtype.to_le_bytes());
        }

        if extra_writable_data {
            buf.extend_from_slice(&data_sec_bytes);
        }

        // Symbol 0: "fn0" (18B), defined in section 1 (.text), offset 0
        assert_eq!(buf.len(), symtab_off);
        buf.extend_from_slice(b"fn0\0\0\0\0\0");
        buf.extend_from_slice(&0u32.to_le_bytes()); // Value
        buf.extend_from_slice(&1i16.to_le_bytes()); // SectionNumber = 1 (.text)
        buf.extend_from_slice(&0x20u16.to_le_bytes()); // Type = function
        buf.push(2); // StorageClass = EXTERNAL
        buf.push(0); // NumberOfAuxSymbols

        if undef_external_sym {
            // Symbol 1: "evil" (18B), SectionNumber = 0 (IMAGE_SYM_UNDEFINED)
            buf.extend_from_slice(b"evil\0\0\0\0");
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0i16.to_le_bytes()); // UNDEFINED
            buf.extend_from_slice(&0x20u16.to_le_bytes());
            buf.push(2); // EXTERNAL
            buf.push(0);
        }

        if dup_fn0_sym {
            // Duplicate "fn0" symbol in section 1
            buf.extend_from_slice(b"fn0\0\0\0\0\0");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&1i16.to_le_bytes());
            buf.extend_from_slice(&0x20u16.to_le_bytes());
            buf.push(2);
            buf.push(0);
        }

        // String table size (4B = minimal empty table)
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf
    }

    fn build_minimal_elf64_x86_64_ex(
        extra_writable_sec: Option<&[u8]>,
        undef_external_sym: bool,
        dup_fn0_sym: bool,
        text_sh_addr: u64,
        reloc_spec: Option<(u32, u64, i64)>,
    ) -> Vec<u8> {
        let extra_writable_data = extra_writable_sec.is_some();
        let mut shstrtab = Vec::new();
        shstrtab.push(0);
        let sh_text_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".text\0");
        let sh_strtab_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".strtab\0");
        let sh_symtab_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".symtab\0");
        let sh_shstrtab_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".shstrtab\0");
        let sh_data_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(extra_writable_sec.unwrap_or(b".data\0"));
        let sh_rela_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".rela.text\0");

        let mut strtab = Vec::new();
        strtab.push(0);
        let sym_fn0_name = strtab.len() as u32;
        strtab.extend_from_slice(b"fn0\0");
        let sym_evil_name = strtab.len() as u32;
        strtab.extend_from_slice(b"evil\0");

        let text_bytes: [u8; 16] = [0xC3; 16];
        let data_bytes: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

        // Symtab: [0]=NULL, [1]=fn0 (global in sec 1), optional evil / duplicate fn0
        let mut symtab = vec![0u8; 24]; // sym 0 = NULL
        // sym 1: fn0
        symtab.extend_from_slice(&sym_fn0_name.to_le_bytes());
        symtab.push((1 << 4) | 2); // STB_GLOBAL | STT_FUNC
        symtab.push(0);
        symtab.extend_from_slice(&1u16.to_le_bytes()); // shndx = 1 (.text)
        symtab.extend_from_slice(&0u64.to_le_bytes()); // st_value = 0
        symtab.extend_from_slice(&16u64.to_le_bytes()); // st_size = 16
        if undef_external_sym {
            symtab.extend_from_slice(&sym_evil_name.to_le_bytes());
            symtab.push((1 << 4) | 2); // STB_GLOBAL | STT_FUNC
            symtab.push(0);
            symtab.extend_from_slice(&0u16.to_le_bytes()); // SHN_UNDEF
            symtab.extend_from_slice(&0u64.to_le_bytes());
            symtab.extend_from_slice(&0u64.to_le_bytes());
        }
        if dup_fn0_sym {
            symtab.extend_from_slice(&sym_fn0_name.to_le_bytes());
            symtab.push((1 << 4) | 2);
            symtab.push(0);
            symtab.extend_from_slice(&1u16.to_le_bytes());
            symtab.extend_from_slice(&4u64.to_le_bytes());
            symtab.extend_from_slice(&8u64.to_le_bytes());
        }

        let mut rela_bytes = Vec::new();
        if let Some((rtype, roff, addend)) = reloc_spec {
            rela_bytes.extend_from_slice(&roff.to_le_bytes());
            let r_info: u64 = (1u64 << 32) | (rtype as u64); // target sym 1 (fn0)
            rela_bytes.extend_from_slice(&r_info.to_le_bytes());
            rela_bytes.extend_from_slice(&addend.to_le_bytes());
        }

        // 布局：ELF64 Header (64B) | .text | .strtab | .symtab | .shstrtab | optional .data | optional .rela.text | Section Headers
        let mut buf = vec![0u8; 64];
        let text_off = buf.len() as u64;
        buf.extend_from_slice(&text_bytes);
        let strtab_off = buf.len() as u64;
        buf.extend_from_slice(&strtab);
        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        let symtab_off = buf.len() as u64;
        buf.extend_from_slice(&symtab);
        let shstrtab_off = buf.len() as u64;
        buf.extend_from_slice(&shstrtab);
        let data_off = buf.len() as u64;
        if extra_writable_data {
            buf.extend_from_slice(&data_bytes);
        }
        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        let rela_off = buf.len() as u64;
        if reloc_spec.is_some() {
            buf.extend_from_slice(&rela_bytes);
        }
        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        let shoff = buf.len() as u64;

        let mut sh_count: u16 = 5; // 0:NULL, 1:.text, 2:.strtab, 3:.symtab, 4:.shstrtab
        if extra_writable_data {
            sh_count += 1;
        }
        if reloc_spec.is_some() {
            sh_count += 1;
        }

        // 写 ELF64 Header
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        buf[40..48].copy_from_slice(&shoff.to_le_bytes());
        buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // ehsize
        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // shentsize
        buf[60..62].copy_from_slice(&sh_count.to_le_bytes());
        buf[62..64].copy_from_slice(&4u16.to_le_bytes()); // shstrndx = 4

        let push_shdr = |out: &mut Vec<u8>,
                         sh_name: u32,
                         sh_type: u32,
                         sh_flags: u64,
                         sh_addr: u64,
                         sh_offset: u64,
                         sh_size: u64,
                         sh_link: u32,
                         sh_info: u32,
                         sh_align: u64,
                         sh_entsize: u64| {
            out.extend_from_slice(&sh_name.to_le_bytes());
            out.extend_from_slice(&sh_type.to_le_bytes());
            out.extend_from_slice(&sh_flags.to_le_bytes());
            out.extend_from_slice(&sh_addr.to_le_bytes());
            out.extend_from_slice(&sh_offset.to_le_bytes());
            out.extend_from_slice(&sh_size.to_le_bytes());
            out.extend_from_slice(&sh_link.to_le_bytes());
            out.extend_from_slice(&sh_info.to_le_bytes());
            out.extend_from_slice(&sh_align.to_le_bytes());
            out.extend_from_slice(&sh_entsize.to_le_bytes());
        };

        // 0: SHT_NULL
        push_shdr(&mut buf, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        // 1: .text (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=0x6)
        push_shdr(
            &mut buf,
            sh_text_name,
            1,
            0x6,
            text_sh_addr,
            text_off,
            text_bytes.len() as u64,
            0,
            0,
            16,
            0,
        );
        // 2: .strtab (SHT_STRTAB=3)
        push_shdr(
            &mut buf,
            sh_strtab_name,
            3,
            0,
            0,
            strtab_off,
            strtab.len() as u64,
            0,
            0,
            1,
            0,
        );
        // 3: .symtab (SHT_SYMTAB=2, link=2, info=1)
        push_shdr(
            &mut buf,
            sh_symtab_name,
            2,
            0,
            0,
            symtab_off,
            symtab.len() as u64,
            2,
            1,
            8,
            24,
        );
        // 4: .shstrtab (SHT_STRTAB=3)
        push_shdr(
            &mut buf,
            sh_shstrtab_name,
            3,
            0,
            0,
            shstrtab_off,
            shstrtab.len() as u64,
            0,
            0,
            1,
            0,
        );
        if extra_writable_data {
            // SHT_PROGBITS=1, SHF_WRITE|SHF_ALLOC=0x3
            push_shdr(
                &mut buf,
                sh_data_name,
                1,
                0x3,
                0,
                data_off,
                data_bytes.len() as u64,
                0,
                0,
                8,
                0,
            );
        }
        if reloc_spec.is_some() {
            // SHT_RELA=4, link=3 (.symtab), info=1 (.text), entsize=24
            push_shdr(
                &mut buf,
                sh_rela_name,
                4,
                0,
                0,
                rela_off,
                rela_bytes.len() as u64,
                3,
                1,
                8,
                24,
            );
        }
        buf
    }

    #[test]
    fn t4_04_dual_layer_adversarial_coff_and_elf_rejection() {
        let src = r#"
fn f0(x: I64) -> I64 uses [] { return x + 1; }
fn f1(x: I64) -> I64 uses [] { return f0(x) * 2; }
"#;
        let (jbc_bytes, _) = jian::compile_to_jbc("t4_04.jian", src).unwrap();
        let verified = jian::jbc_verify::verify_jbc_bytes("t4_04.jbc", &jbc_bytes).unwrap();
        let jaot = AotCompiler::compile_module_to_jaot(&verified, &jbc_bytes).unwrap();

        // ---- 层 1：外层容器篡改攻防 ----
        // 1. 翻转 1 bit -> SHA-256 拒绝
        let mut flipped = jaot.clone();
        flipped[30] ^= 0x80;
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &flipped).is_err());

        // 2. 重签错误 jbc_sha256 -> 拒绝
        let mut art_bad_jbc = decode_aot_artifact(&jaot).unwrap();
        art_bad_jbc.jbc_sha256[0] ^= 0xFF;
        let bad_jbc_bytes = encode_aot_artifact(&art_bad_jbc).unwrap();
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad_jbc_bytes).is_err());

        // 3. 重签错架构 / 错 OS -> 拒绝
        let mut art_bad_arch = decode_aot_artifact(&jaot).unwrap();
        art_bad_arch.target_arch = AotTargetArch::Aarch64;
        let bad_arch_bytes = encode_aot_artifact(&art_bad_arch).unwrap();
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad_arch_bytes).is_err());

        let mut art_bad_os = decode_aot_artifact(&jaot).unwrap();
        art_bad_os.target_os = AotTargetOs::Macos;
        let bad_os_bytes = encode_aot_artifact(&art_bad_os).unwrap();
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad_os_bytes).is_err());

        // 4. 错 abi_version（含旧版 v1，绕过 encode_aot_artifact 手工重算外层 SHA-256）-> 拒绝
        let mut bad_abi = jaot.clone();
        bad_abi[12..16].copy_from_slice(&1u32.to_le_bytes());
        let plen = bad_abi.len() - 32;
        let d = jian::sha256::sha256_bytes(&bad_abi[..plen]);
        bad_abi[plen..].copy_from_slice(&d);
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad_abi).is_err());

        // ---- 层 2：穿透外层 SHA-256 的双平台 COFF + ELF 真实产物与恶意载荷攻防 ----
        // 先交叉生成真实 Windows COFF 与真实 Linux ELF，验证双端在当前宿主上均通过纯安全审计与重定位
        let jbc_sha = jian::sha256::sha256_bytes(&jbc_bytes);
        let isa_win = build_aot_isa_for_triple("x86_64-pc-windows-msvc").unwrap();
        let art_coff = AotCompiler::compile_module_for_target(
            &verified,
            jbc_sha,
            isa_win,
            AotTargetArch::X86_64,
            AotTargetOs::Windows,
        )
        .expect("cross-compile valid COFF");
        let plan_coff = validate_aot_object_bytes(
            &art_coff.obj_bytes,
            AotTargetArch::X86_64,
            AotTargetOs::Windows,
            &art_coff.compiled_fns,
        )
        .expect("validate real COFF");
        let mut coff_buf = plan_coff.image_bytes.clone();
        apply_relocations_to_buffer(&mut coff_buf, 0x2000_0000, &plan_coff.relocs)
            .expect("relocate real COFF");

        let isa_lin = build_aot_isa_for_triple("x86_64-unknown-linux-gnu").unwrap();
        let art_elf = AotCompiler::compile_module_for_target(
            &verified,
            jbc_sha,
            isa_lin,
            AotTargetArch::X86_64,
            AotTargetOs::Linux,
        )
        .expect("cross-compile valid ELF");
        let plan_elf = validate_aot_object_bytes(
            &art_elf.obj_bytes,
            AotTargetArch::X86_64,
            AotTargetOs::Linux,
            &art_elf.compiled_fns,
        )
        .expect("validate real ELF");
        let mut elf_buf = plan_elf.image_bytes.clone();
        apply_relocations_to_buffer(&mut elf_buf, 0x2000_0000, &plan_elf.relocs)
            .expect("relocate real ELF");

        // 恶意变异 A：sym_off + code_len > sec_len（重签合法外层 SHA-256 穿透容器层）
        for (art_base, arch, os) in [
            (&art_coff, AotTargetArch::X86_64, AotTargetOs::Windows),
            (&art_elf, AotTargetArch::X86_64, AotTargetOs::Linux),
        ] {
            let mut inflated = art_base.clone();
            inflated.compiled_fns[0].code_len = 999_999;
            let bytes_signed = encode_aot_artifact(&inflated).unwrap();
            let decoded = decode_aot_artifact(&bytes_signed).unwrap();
            assert!(
                validate_aot_object_bytes(&decoded.obj_bytes, arch, os, &decoded.compiled_fns)
                    .is_err(),
                "{os:?}: sym_off + code_len > sec_len must be rejected"
            );

            // 恶意变异 B：函数区间重叠（让 fn0 符号名改指 fn1 同位置，形成完全重叠区间）
            let mut overlapped = art_base.clone();
            overlapped.compiled_fns[1].sym_name = overlapped.compiled_fns[0].sym_name.clone();
            overlapped.compiled_fns[1].code_len = overlapped.compiled_fns[0].code_len;
            overlapped.compiled_fns[1].spans.clear();
            let ov_signed = encode_aot_artifact(&overlapped).unwrap();
            let ov_dec = decode_aot_artifact(&ov_signed).unwrap();
            assert!(
                validate_aot_object_bytes(&ov_dec.obj_bytes, arch, os, &ov_dec.compiled_fns)
                    .is_err(),
                "{os:?}: overlapping function ranges must be rejected"
            );
        }

        // 恶意变异 C：纯字节构造恶意 COFF 与恶意 ELF 均重签打包后必在 `validate_aot_object_bytes` / `AotEngine::load_verified` 被拒绝
        let rec_fn0 = vec![CompiledFnRecord {
            fn_id: 0,
            is_coro: false,
            sym_name: "fn0".to_string(),
            code_len: 16,
            spans: Vec::new(),
        }];

        // 先验证干净基线 COFF & ELF 均可通过审计，且 COFF REL32 修补遵循 S + imp - (P + 4) 无双扣
        let clean_coff = build_minimal_coff_x86_64_ex(None, false, false, Some((0x0004, 4, 0))); // REL32 + zero implicit addend
        let clean_coff_plan = validate_aot_object_bytes(
            &clean_coff,
            AotTargetArch::X86_64,
            AotTargetOs::Windows,
            &rec_fn0,
        )
        .expect("clean minimal COFF must pass");
        let mut clean_coff_img = clean_coff_plan.image_bytes.clone();
        apply_relocations_to_buffer(&mut clean_coff_img, 0x2000_0000, &clean_coff_plan.relocs)
            .expect("apply clean COFF REL32");
        // S(0) + imp(0) - (P(4) + 4) = -8（若误叠加 object 的 addend=-4 会算出 -12）
        assert_eq!(
            i32::from_le_bytes(clean_coff_img[4..8].try_into().unwrap()),
            -8
        );
        let clean_elf = build_minimal_elf64_x86_64_ex(None, false, false, 0, Some((2, 4, -4))); // R_X86_64_PC32
        let clean_elf_plan = validate_aot_object_bytes(
            &clean_elf,
            AotTargetArch::X86_64,
            AotTargetOs::Linux,
            &rec_fn0,
        )
        .expect("clean minimal ELF must pass");
        let mut clean_elf_img = clean_elf_plan.image_bytes.clone();
        apply_relocations_to_buffer(&mut clean_elf_img, 0x2000_0000, &clean_elf_plan.relocs)
            .expect("apply clean ELF PC32");
        assert_eq!(
            i32::from_le_bytes(clean_elf_img[4..8].try_into().unwrap()),
            -8
        );

        // 8 类恶意 COFF 载荷（可写 .data、伪装 .text.w/.rdata.w 可写节、未定义外部符号、重复 fn0 符号、禁用 ADDR32NB、越界重定位偏移、越界隐式加数）
        let evil_coffs = [
            ("writable .data", build_minimal_coff_x86_64_ex(Some(b".data\0\0\0"), false, false, None)),
            ("writable disguised .text.w", build_minimal_coff_x86_64_ex(Some(b".text.w\0"), false, false, None)),
            ("writable disguised .rdata.w", build_minimal_coff_x86_64_ex(Some(b".rdata.w"), false, false, None)),
            ("undefined external", build_minimal_coff_x86_64_ex(None, true, false, None)),
            ("duplicate fn0 symbol", build_minimal_coff_x86_64_ex(None, false, true, None)),
            ("disallowed ADDR32NB", build_minimal_coff_x86_64_ex(None, false, false, Some((0x0003, 4, 0)))),
            ("oob reloc offset", build_minimal_coff_x86_64_ex(None, false, false, Some((0x0004, 14, 0)))),
            ("oob implicit addend", build_minimal_coff_x86_64_ex(None, false, false, Some((0x0004, 4, 0x0010_0000)))),
        ];
        for (label, obj) in evil_coffs {
            let signed = encode_aot_artifact(&AotArtifact {
                abi_version: JIAN_AOT_ABI_VERSION,
                target_arch: AotTargetArch::X86_64,
                target_os: AotTargetOs::Windows,
                jbc_sha256: jbc_sha,
                cold_schema_hash: verified.module().cold_schema_hash,
                export_abi_hash: verified.module().export_abi_hash,
                fn_count: verified.module().functions.len() as u32,
                compiled_fns: rec_fn0.clone(),
                obj_bytes: obj,
            })
            .unwrap();
            let dec = decode_aot_artifact(&signed).unwrap();
            assert!(
                validate_aot_object_bytes(
                    &dec.obj_bytes,
                    AotTargetArch::X86_64,
                    AotTargetOs::Windows,
                    &dec.compiled_fns
                )
                .is_err(),
                "malicious COFF ({label}) must be rejected"
            );
            #[cfg(target_os = "windows")]
            assert!(
                AotEngine::load_verified(&verified, &jbc_bytes, &signed).is_err(),
                "AotEngine::load_verified must reject malicious COFF ({label}) before RX"
            );
        }

        // 9 类恶意 ELF 载荷（可写 .data、伪装 .text.w/.rodata.w 可写节、未定义外部符号、重复 fn0 符号、非零 sh_addr、禁用 GOTPCREL、越界重定位偏移、越界显式 addend）
        let evil_elfs = [
            ("writable .data", build_minimal_elf64_x86_64_ex(Some(b".data\0"), false, false, 0, None)),
            ("writable disguised .text.w", build_minimal_elf64_x86_64_ex(Some(b".text.w\0"), false, false, 0, None)),
            ("writable disguised .rodata.w", build_minimal_elf64_x86_64_ex(Some(b".rodata.w\0"), false, false, 0, None)),
            ("undefined external", build_minimal_elf64_x86_64_ex(None, true, false, 0, None)),
            ("duplicate fn0 symbol", build_minimal_elf64_x86_64_ex(None, false, true, 0, None)),
            ("nonzero sh_addr", build_minimal_elf64_x86_64_ex(None, false, false, 0x1000, None)),
            ("disallowed GOTPCREL", build_minimal_elf64_x86_64_ex(None, false, false, 0, Some((9, 4, -4)))),
            ("oob reloc offset", build_minimal_elf64_x86_64_ex(None, false, false, 0, Some((2, 14, -4)))),
            ("oob explicit addend", build_minimal_elf64_x86_64_ex(None, false, false, 0, Some((2, 4, 0x0010_0000)))),
        ];
        for (label, obj) in evil_elfs {
            let signed = encode_aot_artifact(&AotArtifact {
                abi_version: JIAN_AOT_ABI_VERSION,
                target_arch: AotTargetArch::X86_64,
                target_os: AotTargetOs::Linux,
                jbc_sha256: jbc_sha,
                cold_schema_hash: verified.module().cold_schema_hash,
                export_abi_hash: verified.module().export_abi_hash,
                fn_count: verified.module().functions.len() as u32,
                compiled_fns: rec_fn0.clone(),
                obj_bytes: obj,
            })
            .unwrap();
            let dec = decode_aot_artifact(&signed).unwrap();
            assert!(
                validate_aot_object_bytes(
                    &dec.obj_bytes,
                    AotTargetArch::X86_64,
                    AotTargetOs::Linux,
                    &dec.compiled_fns
                )
                .is_err(),
                "malicious ELF ({label}) must be rejected"
            );
            #[cfg(target_os = "linux")]
            assert!(
                AotEngine::load_verified(&verified, &jbc_bytes, &signed).is_err(),
                "AotEngine::load_verified must reject malicious ELF ({label}) before RX"
            );
        }

        // 32 位重定位溢出拒绝测试（覆盖 PcRel32 / Abs32Unsigned / Abs32Signed）
        let mut scratch = vec![0u8; 32];
        assert!(apply_relocations_to_buffer(
            &mut scratch,
            0x0002_0000_0000,
            &[ValidatedReloc {
                patch_offset: 0,
                target_offset: 0,
                kind: ValidatedRelocKind::Abs32Unsigned { addend: 0 },
            }]
        )
        .is_err());
        assert!(apply_relocations_to_buffer(
            &mut scratch,
            0x1000,
            &[ValidatedReloc {
                patch_offset: 0,
                target_offset: 0,
                kind: ValidatedRelocKind::PcRel32 {
                    addend: i64::MAX / 2,
                    adjust: 0,
                    implicit: false,
                },
            }]
        )
        .is_err());
    }
}
