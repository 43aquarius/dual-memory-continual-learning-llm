# Phase 8.1 Independent Audit Remediation & Compliance Report (`kais-submission`)

## A. 工作区与修改清单
- **分支**: `kais-submission`
- **基准 commit (Phase 8)**: `f2a34a1944c6cd66c163cb1c3e929c77aa53794d`
- **v6.6 冻结文件检查**: `git diff master -- paper/ data/ config/ README_AUDIT.md kaggle_run/` 输出 `0` 行
- **本阶段修改/新增文件**:
  - `paper_kais/sec1_title_abstract_intro.tex`（压缩 Abstract 至 220/228 词；消除 `confirmatory`）
  - `paper_kais/sec3_problem_formulation.tex`（消除 `confirmatory`）
  - `paper_kais/references.bib`（更新 `ren2024ilora`、`behrouz2024titans`、`pattichis2026memini` 正式出版/Workshop 信息及 `joshi2017triviaqa`/`kwiatkowski2019nq` DOI）
  - `paper_kais/springer_submission/main.tex`（同步摘要与 `confirmatory` 修正；13 处 `\paragraph{}` 改为 `\noindent\textbf{}`；补充 `Use of AI-assisted tools` 披露；修订伦理与 Declarations 占位符）
  - `paper_kais/springer_submission/references.bib`（与 `paper_kais/references.bib` 同步）
  - `paper_kais/PHASE8_1_REMEDIATION_AUDIT.md`（本审计报告）
  - `paper_kais/CHANGELOG_KAIS.md`（追加 Phase 8.1 记录）

---

## B. 全部 20 条参考文献核验表（核验日期：2026-11-29）

| BibTeX Key | 第一作者等 | 发表年份 | 期刊 / 会议 / 预印本 | 卷/期/页码 | DOI / 核验来源 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `parisi2019continual` | Parisi G. I. et al. | 2019 | *Neural Networks* | Vol. 113, pp. 54–71 | `10.1016/j.neunet.2019.01.012` (Crossref) | 正式发表 |
| `delange2022survey` | De Lange M. et al. | 2022 | *IEEE TPAMI* (2021 early access) | Vol. 44, No. 7, pp. 3366–3385 | `10.1109/TPAMI.2021.3057446` (Crossref/OpenAlex) | 正式发表 |
| `wang2024clsurvey` | Wang L. et al. | 2024 | *IEEE TPAMI* | Vol. 46, No. 8, pp. 5362–5383 | `10.1109/TPAMI.2024.3367329` (Crossref) | 正式发表 |
| `mcclelland1995cls` | McClelland J. L. et al. | 1995 | *Psychological Review* | Vol. 102, No. 3, pp. 419–457 | `10.1037/0033-295X.102.3.419` (Crossref) | 正式发表 |
| `benna2016synaptic` | Benna M. K., Fusi S. | 2016 | *Nature Neuroscience* | Vol. 19, No. 12, pp. 1697–1706 | `10.1038/nn.4401` (Crossref) | 正式发表 |
| `kirkpatrick2017ewc` | Kirkpatrick J. et al. | 2017 | *PNAS* | Vol. 114, No. 13, pp. 3521–3526 | `10.1073/pnas.1611835114` (Crossref) | 正式发表 |
| `rolnick2019clear` | Rolnick D. et al. | 2019 | *NeurIPS* | Vol. 32, pp. 348–358 | NeurIPS Proceedings / OpenAlex | 正式发表 |
| `hu2022lora` | Hu E. J. et al. | 2022 | *ICLR* | --- | OpenReview `nZeVKeeFYf9` | 正式发表 |
| `wang2024memoryllm` | Wang Y. et al. | 2024 | *ICML* | --- | ICML 2024 `poster/33062` | 正式发表 |
| `wang2025mplus` | Wang Y. et al. | 2025 | *ICML* | --- | ICML 2025 `poster/45431` | 正式发表 |
| `ren2024ilora` | **Li X., Ren W. et al.** | **2025** | ***ICASSP 2025*** | pp. 1–5 | `10.1109/ICASSP49660.2025.10889361` (Crossref) | **已更新为正式发表** |
| `behrouz2024titans` | Behrouz A., Zhong P., Mirrokni V. | **2025** | ***NeurIPS 2025*** | --- | NeurIPS 2025 Proceedings (`a4ca07aa...`) | **已更新为正式发表** |
| `lin2025sparse` | Lin J. et al. | 2025 | `arXiv:2510.15103` (ICLR 2026 desk rejected) | --- | `10.48550/ARXIV.2510.15103` (OpenReview `LGo7U1m24L`) | 预印本 |
| `pattichis2026memini` | Pattichis A., Dovrolis C. | **2026** | **ICML 2026 Workshop** (also `arXiv:2605.05097`) | --- | `https://icml.cc/virtual/2026/74619` | **已更新为 Workshop 发表** |
| `memory2026survey` | Zhoubian S. et al. | 2026 | `arXiv:2607.25380` | --- | `10.48550/ARXIV.2607.25380` | 预印本 |
| `agentcl2026survey` | Li D. et al. | 2026 | `arXiv:2610.29357` | --- | `10.48550/ARXIV.2610.29357` | 预印本 |
| `qwen2025qwen25` | Yang A. et al. | 2024 | `arXiv:2412.15115` | --- | `10.48550/ARXIV.2412.15115` | 预印本 |
| `joshi2017triviaqa` | Joshi M. et al. | 2017 | *ACL 2017* | pp. 1601–1611 | `10.18653/v1/P17-1147` (Crossref) | 正式发表 |
| `kwiatkowski2019nq` | Kwiatkowski T. et al. | 2019 | *TACL* | Vol. 7, pp. 453–466 | `10.1162/tacl_a_00276` (Crossref) | 正式发表 |
| `clark2018arc` | Clark P. et al. | 2018 | `arXiv:1803.05457` | --- | `10.48550/ARXIV.1803.05457` | 预印本 |

---

## C. 伦理、AI 披露与编译核验
1. **人类标注伦理核查**：`kaggle_out_v6_6/v6_6_paraphrase_100_audit_dual.json` 仅记录 `annotator_1`（Primary Research Audit）与 `annotator_2`（Independent Blind Second-Pass Audit）及盲审协议，未记录标注者真实身份关系、个人信息、知情同意、报酬、学校伦理审批或免审文件；已在 `Ethics approval and consent to participate` 中改为明确的 `[TO BE CONFIRMED BY AUTHOR]` 占位符。
2. **GitHub 公开性核查**：通过 `curl -sI https://github.com/43aquarius/dual-memory-continual-learning-llm` 返回 `HTTP/2 200`，确认仓库可公开访问。
3. **single-blind 核查**：`https://link.springer.com/journal/10115/submission-guidelines` 在当前沙箱网络受限无法直接浏览，保留作者信息不生成多余匿名稿，并将最终投稿系统盲审类型确认列入待作者确认清单。
4. **编译与 PDF 检查**：在 `/tmp/kais_p8_1_build` 执行 `pdflatex → bibtex → pdflatex → pdflatex`（共 4 遍确保交叉引用稳定），退出码 `0`，35 页 A4，BibTeX 零警告/错误，所有 Type 1 字体已嵌入；已通过 `pdftoppm` 抽检第 1、29、32 页 PNG。
