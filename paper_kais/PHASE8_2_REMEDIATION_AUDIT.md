# Phase 8.2 Targeted Remediation Audit Report (`kais-submission`)

## A. 工作区与修改清单
- **分支**: `kais-submission`
- **基线 commit (Phase 8.1)**: `10f6a633d0d137aee24d39a0d093849512ffc4e5`
- **v6.6 冻结文件检查**: `git diff master -- paper/ data/ config/ README_AUDIT.md kaggle_run/` 输出 `0` 行
- **`paper_kais/` 以外文件**: 未作任何修改
- **本阶段修改/新增文件**:
  - `paper_kais/sec4_methodology.tex`（文末新增 §4.8 `Researcher Attribution and AI-Assisted Tooling`）
  - `paper_kais/springer_submission/main.tex`（同步新增 §4.8 `Researcher Attribution and AI-Assisted Tooling`）
  - `paper_kais/references.bib`（修正 `pattichis2026memini` 为 `@misc`、补全 `behrouz2024titans` DOI 与页码）
  - `paper_kais/springer_submission/references.bib`（与 `paper_kais/references.bib` 完全同步）
  - `paper_kais/PHASE8_2_REMEDIATION_AUDIT.md`（本审计报告）
  - `paper_kais/CHANGELOG_KAIS.md`（追加 Phase 8.2 记录）

---

## B. 三项修补任务核验
1. **任务 A（Methods 中补充 AI 使用说明）**：
   - 在 `paper_kais/sec4_methodology.tex` 与 `paper_kais/springer_submission/main.tex` 的 Section 4 末尾新增 `\subsection{Researcher Attribution and AI-Assisted Tooling}`（`\label{subsec:meth_ai}`），明确人类作者负责研究问题提出、实验与统计决策及结果/证明核验，AI 工具仅用于代码实现调试、实验与统计脚本辅助、数学证明核查及英文写作/LaTeX 排版，保留 `[TO BE CONFIRMED BY AUTHOR: specify exact AI tool names and versions]` 占位符，与文末 `Use of AI-assisted tools` 声明完全一致。
2. **任务 B（修正 `pattichis2026memini` 出版类型）**：
   - 核验依据：ICML 2026 Workshop 展示页面（`https://icml.cc/virtual/2026/74619`）与预印本（`arXiv:2605.05097`, DOI `10.48550/ARXIV.2605.05097`）。因尚无正式会议论文集收录证据，将两份 `.bib` 文件中的 `@inproceedings` 改回 `@misc`，如实标注为 Workshop 展示及 arXiv 预印本，未编造页码、出版社或论文集。正文仅在 §2.3 与 §5.1 提及 Memini 作为多时间尺度概念设计对比，无需更改正文引用。
3. **任务 C（补齐 `behrouz2024titans` 信息）**：
   - 在两份 `.bib` 文件中为 `behrouz2024titans` 补齐已核实的 NeurIPS 2025 页码 `125925--125962` 与 DOI `10.52202/085713-3786`。

---

## C. 编译与 PDF 核验
- **编译命令**：在 `/tmp/kais_p8_2_build` 执行 `pdflatex → bibtex → pdflatex → pdflatex`（共 4 遍确认交叉引用稳定），退出码 `0`。
- **BibTeX 检查**：零警告、零错误，20 条文献全部解析无重复 key，两份 `references.bib` 内容逐字节一致（`diff` = 0）。
- **PDF 检查**：35 页 A4（595.276 × 841.89 pts），全部 Type 1 字体已完整嵌入；已通过 `pdftoppm` 渲染并检查第 1、13、14、29、31、33、35 页。
- **尚未由代码提交的作者补充信息（已记录待后续确认授权后写入）**：用户在本轮对话中补充了作者姓名（Chang Tan）、邮箱（`aquars43@foxmail.com`）、单位地址（Dalian University of Technology），以及 Funding、Competing Interests 与标注者知情无报酬、无需伦理审批的说明；依据 Phase 8.2 严格禁止修改作者信息与 Declarations 的范围限制，本阶段未改动上述字段，已记录待后续专门阶段写入。
