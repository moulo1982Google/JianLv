# `jian`（简律）仓库 AI 协作总规 (`AGENTS.md`)

本仓库为 **Jian (简律)** 编译器与语言规范工程。任何 AI 代理进入本仓库执行编写 `.jian` 代码、修改编译器或更新文档前，必须遵守以下铁律：

1. **先读 `SKILL.md` 再动手**：编写任何 `.jian` 源码或修改编译器前，必须先读取根目录 [`SKILL.md`](./SKILL.md)，严格遵守当前版本的合法语法边界，严禁按 Rust/Go/TS/Python 习惯脑补未实现语法。
2. **诊断信息一律走多语言配置表**：禁止在 `src/*.rs` 中硬编码自然语言报错文案；新增或修改任何诊断码时，必须同步更新 `locales/zh.messages` 与 `locales/en.messages`（受 `zh_and_en_catalogs_have_exact_key_parity` 单测强约束）。
3. **演进遵循路线图与文档同步**：
   - 当前版本真实规范见 [`docs/design-0.1.0.md`](./docs/design-0.1.0.md)；
   - 0.1.0 → 1.0.0 九阶段路线图与硬门槛见 [`docs/roadmap-to-1.0.md`](./docs/roadmap-to-1.0.md)；
   - 凡修改语法、类型、错误码或 CLI，必须同步更新 `SKILL.md` 与对应设计文档。
4. **代码注释与 Git 提交一律使用中文**：本仓新增/修改的代码注释及所有 `git commit` 提交说明均须使用简体中文（Conventional Commits 前缀后跟中文描述，如 `feat: 新增结构体与枚举语法解析`），严禁夹带人设语气。
5. **提交前全量门禁**：
   ```powershell
   cargo test
   cargo clippy --all-targets -- -D warnings
   ```
   任何改动在全部测试与零警告 Clippy 通过后，须及时执行本地 Git 原子提交以便随时回退。
