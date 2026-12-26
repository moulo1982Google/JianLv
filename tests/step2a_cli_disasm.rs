//! Step 2A 测试套件 T5：CLI 子命令、反汇编、双语与安全守卫（T5-01..T5-09）。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(1);

fn jian_bin() -> &'static str {
    env!("CARGO_BIN_EXE_jian")
}

fn fresh_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "jian_s2a_t5_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn t5_01_run_default_vm_and_backend_rust_on_hello() {
    let hello = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/hello.jian");
    let vm_out = Command::new(jian_bin())
        .arg("run")
        .arg(&hello)
        .output()
        .expect("run default vm");
    assert!(vm_out.status.success(), "stderr: {}", String::from_utf8_lossy(&vm_out.stderr));

    let rust_out = Command::new(jian_bin())
        .args(["run", "--backend", "rust"])
        .arg(&hello)
        .output()
        .expect("run backend rust");
    assert!(rust_out.status.success(), "stderr: {}", String::from_utf8_lossy(&rust_out.stderr));

    assert_eq!(
        String::from_utf8_lossy(&vm_out.stdout).replace("\r\n", "\n"),
        String::from_utf8_lossy(&rust_out.stdout).replace("\r\n", "\n")
    );
}

#[test]
fn t5_02_run_cold_hot_desk_default_vm() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cold_hot_desk");
    let out = Command::new(jian_bin())
        .arg("run")
        .arg(&dir)
        .output()
        .expect("run cold_hot_desk");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("cold_hot_desk v0.2.0 approved"), "stdout: {stdout}");

    // 显式通过 -p desk_app 运行（覆盖 T5-02 工作区成员选择路径）
    let out_p = Command::new(jian_bin())
        .args(["run", "-p", "desk_app"])
        .arg(&dir)
        .output()
        .expect("run -p desk_app");
    assert!(
        out_p.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_p.stderr)
    );
    assert!(String::from_utf8_lossy(&out_p.stdout).contains("cold_hot_desk v0.2.0 approved"));

    // 虚拟工作区成员通过 -p 指定运行
    let ws = fresh_dir("t5_02_ws");
    fs::write(
        ws.join("Jian.toml"),
        "[workspace]\nmembers = [\"lib_a\", \"desk_app\"]\n",
    )
    .unwrap();
    fs::create_dir_all(ws.join("lib_a/src")).unwrap();
    fs::write(
        ws.join("lib_a/Jian.toml"),
        "[package]\nname = \"lib_a\"\nversion = \"0.1.0\"\nkind = \"lib\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("lib_a/src/lib.jian"),
        "pub fn val() -> I64 uses [] { return 77; }\n",
    )
    .unwrap();
    fs::create_dir_all(ws.join("desk_app/src")).unwrap();
    fs::write(
        ws.join("desk_app/Jian.toml"),
        "[package]\nname = \"desk_app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nlib_a = { path = \"../lib_a\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("desk_app/src/main.jian"),
        "import lib_a::val;\nfn main() -> I64 uses [Console] {\n    if val() == 77 { let _: I64 = Console.println(\"ws_desk_ok\"); }\n    return 0;\n}\n",
    )
    .unwrap();
    let ws_out = Command::new(jian_bin())
        .args(["run", "-p", "desk_app"])
        .arg(&ws)
        .output()
        .expect("run virtual workspace -p desk_app");
    assert!(
        ws_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ws_out.stderr)
    );
    assert!(String::from_utf8_lossy(&ws_out.stdout).contains("ws_desk_ok"));
    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn t5_03_and_t5_04_compile_jbc_verify_run_and_disasm() {
    let dir = fresh_dir("t5_03_04");
    let jbc_path = dir.join("quant.jbc");
    let src_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/quant_pipeline.jian");

    // 1. compile --emit jbc -o out.jbc（隔离缓存目录，避免读取宿主历史版本的旧缓存）
    let comp = Command::new(jian_bin())
        .env("JIAN_CACHE_DIR", dir.join("cache"))
        .args(["compile", "--emit", "jbc", "-o"])
        .arg(&jbc_path)
        .arg(&src_path)
        .output()
        .unwrap();
    assert!(comp.status.success(), "compile failed: {}", String::from_utf8_lossy(&comp.stderr));
    assert!(jbc_path.exists());

    // 2. verify out.jbc (text & json)
    let ver_txt = Command::new(jian_bin())
        .arg("verify")
        .arg(&jbc_path)
        .output()
        .unwrap();
    assert!(ver_txt.status.success());
    let ver_json = Command::new(jian_bin())
        .args(["verify", "--format", "json"])
        .arg(&jbc_path)
        .output()
        .unwrap();
    assert!(ver_json.status.success());
    assert!(String::from_utf8_lossy(&ver_json.stdout).contains("\"ok\":true"));

    // 3. run out.jbc 脱离源码独立运行
    let run_out = Command::new(jian_bin())
        .arg("run")
        .arg(&jbc_path)
        .output()
        .unwrap();
    assert!(run_out.status.success(), "run jbc stderr: {}", String::from_utf8_lossy(&run_out.stderr));

    // 4. disasm out.jbc（T5-04）
    let dis = Command::new(jian_bin())
        .arg("disasm")
        .arg(&jbc_path)
        .output()
        .unwrap();
    assert!(dis.status.success());
    let txt = String::from_utf8_lossy(&dis.stdout);
    assert!(txt.contains("JBC v0.4"));
    assert!(txt.contains("cold_schema_hash:"));
    assert!(txt.contains("export_abi_hash:"));
    assert!(txt.contains("Layouts"));
    assert!(txt.contains("Functions"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t5_05_verify_bad_jbc_bilingual_json() {
    let dir = fresh_dir("t5_05_bad_jbc");
    let bad = dir.join("bad.jbc");
    fs::write(&bad, b"BAD!1234567890").unwrap();

    for lang in ["zh", "en"] {
        let out = Command::new(jian_bin())
            .args(["verify", "--format", "json", "--lang", lang])
            .arg(&bad)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));
        let s = String::from_utf8_lossy(&out.stdout);
        assert!(s.contains("\"ok\":false"));
        assert!(s.contains("E_JBC_BAD_MAGIC"));
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t5_06_run_fuel_limit_exit_101_text_and_json_bilingual() {
    let dir = fresh_dir("t5_06_fuel");
    let f = dir.join("loop.jian");
    fs::write(
        &f,
        "fn main() -> I64 uses [] {\n    let mut s: I64 = 0;\n    for i in 0..100000 {\n        s = s + i;\n    }\n    return s;\n}\n",
    )
    .unwrap();

    for (fmt, lang) in [("text", "zh"), ("text", "en"), ("json", "zh"), ("json", "en")] {
        let out = Command::new(jian_bin())
            .args(["run", "--fuel", "500", "--format", fmt, "--lang", lang])
            .arg(&f)
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(101),
            "expected exit 101 for fmt={fmt} lang={lang}"
        );
        let text = if fmt == "json" {
            String::from_utf8_lossy(&out.stdout).to_string()
        } else {
            String::from_utf8_lossy(&out.stderr).to_string()
        };
        assert!(text.contains("E_VM_OUT_OF_FUEL"), "output: {text}");
        if fmt == "json" {
            assert!(text.contains("\"ok\":false"));
        } else {
            assert!(text.contains("main"));
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t5_07_and_t5_08_rust_compile_compat_zero_unsafe_and_zero_deps() {
    // 1. T5-07：既有 `jian compile Jian.toml -o gen.rs` 100% 兼容
    let dir = fresh_dir("t5_07_compat");
    let out_rs = dir.join("gen.rs");
    let desk_toml = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cold_hot_desk/Jian.toml");
    let comp = Command::new(jian_bin())
        .arg("compile")
        .arg(&desk_toml)
        .arg("-o")
        .arg(&out_rs)
        .output()
        .unwrap();
    assert!(comp.status.success());
    let rs = fs::read_to_string(&out_rs).unwrap();
    assert!(rs.contains("#![forbid(unsafe_code)]"));
    let _ = fs::remove_dir_all(&dir);

    // 2. T5-08：Workspace 纯安全边界审计（jian-vm 零依赖、jian-core/根包仅本地 path 依赖、全纯安全 Crate forbid(unsafe_code)）
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let vm_toml = fs::read_to_string(root.join("crates/jian-vm/Cargo.toml")).unwrap();
    let vm_after = vm_toml.split("[dependencies]").nth(1).unwrap_or("").trim();
    assert!(vm_after.is_empty(), "jian-vm must keep zero external deps: {vm_after}");

    let cargo_toml = fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let deps_idx = cargo_toml.find("[dependencies]").expect("Cargo.toml must have [dependencies]");
    let after_deps = &cargo_toml[deps_idx + "[dependencies]".len()..];
    for line in after_deps.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            break;
        }
        assert!(
            trimmed.is_empty() || trimmed.starts_with('#') || trimmed.contains("path = \"crates/"),
            "unexpected external dependency in root Cargo.toml: {trimmed}"
        );
    }

    for rel in [
        "src/lib.rs",
        "src/main.rs",
        "crates/jian-vm/src/lib.rs",
        "crates/jian-core/src/lib.rs",
    ] {
        let src = fs::read_to_string(root.join(rel)).unwrap();
        assert!(src.contains("#![forbid(unsafe_code)]"), "missing forbid(unsafe_code) in {rel}");
    }

    let zh = jian::i18n::MessageCatalog::parse_str(
        &fs::read_to_string(root.join("locales/zh.messages")).unwrap(),
    );
    let en = jian::i18n::MessageCatalog::parse_str(
        &fs::read_to_string(root.join("locales/en.messages")).unwrap(),
    );
    assert_eq!(zh.len(), en.len());
    for k in zh.keys() {
        assert!(en.contains_key(k), "missing key in en.messages: {k}");
    }
}

#[test]
fn t5_09_cli_edge_cases_and_localized_option_errors() {
    let dir = fresh_dir("t5_09_edges");
    let lib_jian = dir.join("lib_only.jian");
    fs::write(&lib_jian, "pub fn add(a: I64, b: I64) -> I64 uses [] { return a + b; }\n").unwrap();
    let lib_jbc = dir.join("lib_only.jbc");

    // 1. compile --emit jbc 缺 -o 禁止向终端倾倒二进制，退出码 2
    let no_o = Command::new(jian_bin())
        .args(["compile", "--emit", "jbc", "--lang", "zh"])
        .arg(&lib_jian)
        .output()
        .unwrap();
    assert_eq!(no_o.status.code(), Some(2));
    assert!(no_o.stdout.is_empty());
    assert!(String::from_utf8_lossy(&no_o.stderr).contains("-o"));

    // 2. 编译无 main 的库为 .jbc 成功，随后 jian run lib.jbc 报 E_NO_MAIN
    let comp_lib = Command::new(jian_bin())
        .args(["compile", "--emit", "jbc", "-o"])
        .arg(&lib_jbc)
        .arg(&lib_jian)
        .output()
        .unwrap();
    assert!(comp_lib.status.success());
    let run_lib = Command::new(jian_bin())
        .args(["run", "--format", "json"])
        .arg(&lib_jbc)
        .output()
        .unwrap();
    assert_eq!(run_lib.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run_lib.stdout).contains("E_NO_MAIN"));

    // 3. 含非 Console 效应的 main 编译为 .jbc 后，jian run 报 E_UNSUPPORTED_MAIN_EFFECT
    let eff_jian = dir.join("eff_main.jian");
    fs::write(
        &eff_jian,
        "effect Clock { fn now() -> I64; }\nfn main() -> I64 uses [Clock] { return Clock.now(); }\n",
    )
    .unwrap();
    let eff_jbc = dir.join("eff_main.jbc");
    let comp_eff = Command::new(jian_bin())
        .args(["compile", "--emit", "jbc", "-o"])
        .arg(&eff_jbc)
        .arg(&eff_jian)
        .output()
        .unwrap();
    assert!(comp_eff.status.success());
    let run_eff = Command::new(jian_bin())
        .args(["run", "--format", "json"])
        .arg(&eff_jbc)
        .output()
        .unwrap();
    assert_eq!(run_eff.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run_eff.stdout).contains("E_UNSUPPORTED_MAIN_EFFECT"));

    // 4. 非法 --backend / --emit / --fuel 输出双语本地化提示（退出码 2）
    for (args, expected_sub) in [
        (vec!["run", "--backend", "foo", "--lang", "en"], "foo"),
        (vec!["run", "--backend", "foo", "--lang", "zh"], "foo"),
        (vec!["compile", "--emit", "wasm", "--lang", "en"], "wasm"),
        (vec!["run", "--fuel", "abc", "--lang", "zh"], "abc"),
        (vec!["run", "--fuel", "0", "--lang", "en"], "0"),
    ] {
        let out = Command::new(jian_bin())
            .args(&args)
            .arg(&lib_jian)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "args={args:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(expected_sub), "args={args:?}, stderr={err}");
        assert!(!err.contains("<missing-i18n-key"), "stderr={err}");
    }

    // 5. M-01 回归：以 .jbc 结尾的目录在 2 参快速路径与带 --lang 常规路径下均干净拒绝
    let fake_jbc_dir = dir.join("dir_named.jbc");
    fs::create_dir_all(&fake_jbc_dir).unwrap();
    let dir_run_fast = Command::new(jian_bin())
        .arg("run")
        .arg(&fake_jbc_dir)
        .output()
        .unwrap();
    assert!(!dir_run_fast.status.success());
    let dir_run = Command::new(jian_bin())
        .args(["run", "--lang", "en"])
        .arg(&fake_jbc_dir)
        .output()
        .unwrap();
    assert!(!dir_run.status.success());

    // 6. M-01 回归：大栈需求 .jbc 在裸快速路径 `jian run foo.jbc` 下享完整默认 4 MiB 栈限（不早崩）
    let big_stack_src = dir.join("big_stack.jian");
    fs::write(
        &big_stack_src,
        "fn use_big() -> I64 uses [] {\n    let a: Array<I64, 10000> = [1; 10000];\n    return a[9999];\n}\nfn main() -> I64 uses [] { return use_big() - 1; }\n",
    )
    .unwrap();
    let big_stack_jbc = dir.join("big_stack.jbc");
    let comp_big = Command::new(jian_bin())
        .args(["compile", "--emit", "jbc", "-o"])
        .arg(&big_stack_jbc)
        .arg(&big_stack_src)
        .output()
        .unwrap();
    assert!(
        comp_big.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&comp_big.stderr)
    );
    let run_big_fast = Command::new(jian_bin())
        .arg("run")
        .arg(&big_stack_jbc)
        .output()
        .unwrap();
    assert!(
        run_big_fast.status.success(),
        "fast path .jbc failed on >64KiB stack: stderr={}",
        String::from_utf8_lossy(&run_big_fast.stderr)
    );

    // 7. M-04 回归：缺失选项参数走双语配置表，且 --lang en 零中文泄露
    for args in [
        vec!["run", "--lang", "en", "--backend"],
        vec!["run", "--lang", "en", "--fuel"],
        vec!["compile", "--lang", "en", "-o"],
        vec!["verify", "--lang", "en", "--format"],
    ] {
        let out = Command::new(jian_bin()).args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "args={args:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!err.contains("<missing-i18n-key"), "stderr={err}");
        assert!(
            !err.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
            "en stderr leaked CJK: {err}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
