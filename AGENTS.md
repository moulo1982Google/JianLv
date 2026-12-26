# `jian`（简律）仓库 AI 协作总规 (`AGENTS.md`)

本仓库为 **Jian (简律)** 编译器与语言规范工程。任何 AI 代理进入本仓库执行编写 `.jian` 代码、修改编译器或更新文档前，必须遵守以下铁律：

1. **先读 `SKILL.md` 再动手**：编写任何 `.jian` 源码或修改编译器前，必须先读取根目录 [`SKILL.md`](./SKILL.md)，严格遵守当前版本的合法语法边界，严禁按 Rust/Go/TS/Python 习惯脑补未实现语法。
2. **诊断信息一律走多语言配置表**：禁止在 `src/*.rs` 中硬编码自然语言报错文案；新增或修改任何诊断码时，必须同步更新 `locales/zh.messages` 与 `locales/en.messages`（受 `zh_and_en_catalogs_have_exact_key_parity` 单测强约束）。
3. **演进遵循路线图与文档同步**：
   - 当前规范以 [`docs/design-0.1.0.md`](./docs/design-0.1.0.md)、[`docs/design/step-1a-core-types-and-fixed-point.md`](./docs/design/step-1a-core-types-and-fixed-point.md)、[`docs/design/step-1b-modules-state-hotfix-and-ui-tests.md`](./docs/design/step-1b-modules-state-hotfix-and-ui-tests.md)、[`docs/design/step-2a-mir-jbc-and-tier0-vm.md`](./docs/design/step-2a-mir-jbc-and-tier0-vm.md)、[`docs/design/step-2b-workspace-coro-host-exe-and-jit-smoke.md`](./docs/design/step-2b-workspace-coro-host-exe-and-jit-smoke.md)、[`docs/design/step-3a-full-tier1-jit-aot-sourcemap-and-l2-l4.md`](./docs/design/step-3a-full-tier1-jit-aot-sourcemap-and-l2-l4.md)、[`docs/design/step-3b-traits-iterators-derive-const-fmt.md`](./docs/design/step-3b-traits-iterators-derive-const-fmt.md) 与 [`docs/design/step-4-hotfix-engine-std-hot-and-l5.md`](./docs/design/step-4-hotfix-engine-std-hot-and-l5.md) 为准；
   - 0.1.0 → 1.0.0 九阶段路线图与硬门槛见 [`docs/roadmap-to-1.0.md`](./docs/roadmap-to-1.0.md)；
   - 凡修改语法、类型、错误码或 CLI，必须同步更新 `SKILL.md` 与对应设计文档。
4. **代码注释与 Git 提交一律使用中文**：本仓新增/修改的代码注释及所有 `git commit` 提交说明均须使用简体中文（Conventional Commits 前缀后跟中文描述，如 `feat: 新增结构体与枚举语法解析`），严禁夹带人设语气。
5. **设计、测试与代码双阶段独立评审门禁**：
   - **设计阶段**：每个里程碑或非平凡特性开工前，必须先产出书面设计文档（落盘至 `docs/design/`），**同步包含完整测试用例设计**（正例、反例诊断码、边界条件与外部对拍向量），并交由独立高强度审卷模型（`Gemini Carbon (High)`）执行对抗评审；设计评审发现的问题须全部闭环后方可写码。
   - **实现阶段**：代码与全部配套测试完成后，必须再次交由独立审卷模型（`Gemini Carbon (High)`）同时评审实现代码与测试用例质量，闭环全部缺陷后方可提交。
6. **提交前全量门禁与发版覆盖率红线**：
   ```powershell
   cargo test --workspace --all-targets
   cargo test --workspace --all-targets --features jit
   cargo clippy --workspace --all-targets -- -D warnings
   cargo clippy --workspace --all-targets --features jit -- -D warnings
   ```
   - 任何改动在全部测试与零警告 Clippy 通过后，须及时执行本地 Git 原子提交以便随时回退。
   - **打 Release Tag（发版）前覆盖率硬门禁**：须核验 `cargo-llvm-cov` / Codecov 报告，满足**全仓行覆盖率 `>= 80%`** 且**编译器/运行时核心模块（`crates/jian-core/src/{lexer,parser,types,checker,checker_pat,checker_move,checker_scope,checker_trait,const_eval,embed,fmt,layout_build,project_check,manifest,pkg,std_host,std_hot,mir,mir_iter,cache,exe_builder,codegen}` 与 `crates/jian-vm/src/{layout,derive_codec,ed25519,hotfix_pack,desktop_update,hot_heap,jbc,jbc_verify,jit_hook,vm,vm_coro,vm_hotfix,vm_jit_bridge,vm_marshal,wal,exe_pack,sha256}` 与 `crates/jian-jit`）行覆盖率 `>= 85%`**；不鼓励为凑全仓 90% 而对纯 CLI/LSP 外壳 IO 异常编写无意义刷数测试。
