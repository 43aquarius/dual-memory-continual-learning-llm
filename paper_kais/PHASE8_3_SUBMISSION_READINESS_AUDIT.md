# Phase 8.3 — Author Confirmation & Final Submission Readiness Audit (`kais-submission`)

**状态标签说明**：
- `VERIFIED`：已有仓库文件、编译输出或官方页面等可靠证据核实；
- `AUTHOR CONFIRMATION REQUIRED`：必须由作者本人确认或补充；
- `OFFICIAL SOURCE NOT FOUND`：当前环境中未获取到 KAIS 期刊官网对应条款的直接官方依据；
- `NOT APPLICABLE`：仅在有明确依据时使用。

---

## 1. 当前 Git 状态
- **分支**: `kais-submission` (`VERIFIED`)
- **当前 HEAD**: `0e4278af23d86113f9a999c69455eb7a75b76039` (`VERIFIED`)
- **工作区状态**: 干净，无未提交修改 (`VERIFIED`)
- **v6.6 冻结文件检查**: `git diff master -- paper/ data/ config/ README_AUDIT.md kaggle_run/` 输出 `0` 行 (`VERIFIED`)
- **正文保护**: 本阶段严格只读，未修改 `paper_kais/springer_submission/main.tex` 及 `sec1`–`sec9`、`appendix_proofs.tex`、`references.bib` (`VERIFIED`)

---

## 2. 作者确认事项完整清单（逐项提取自 `paper_kais/springer_submission/main.tex`）

| 类别 | `main.tex` 行号 / 占位符 | 当前状态 | 作者需确认的具体内容 |
| :--- | :--- | :--- | :--- |
| **作者完整姓名** | L23 `[Author Full Name]` | `AUTHOR CONFIRMATION REQUIRED` | 确认投稿使用的正式英文姓名拼写与名/姓顺序（`\fnm{...} \sur{...}`）（注：用户在对话中提供了 `Chang Tan`，待正式授权写入） |
| **通讯作者邮箱** | L24 `[Corresponding Email]` | `AUTHOR CONFIRMATION REQUIRED` | 确认用于期刊投稿与通讯的邮箱（注：用户在对话中提供了邮箱，建议使用机构或长期稳定邮箱并最终确认） |
| **所属单位正式英文名称** | L27 `\orgname{Dalian University of Technology}` | `AUTHOR CONFIRMATION REQUIRED` | 已有 `Dalian University of Technology`，待作者最终核对英文官方名称 |
| **学院或部门** | L27 `\orgdiv{School of Economics and Management}` | `AUTHOR CONFIRMATION REQUIRED` | 已有 `School of Economics and Management`，待作者最终核对英文官方名称 |
| **通讯地址** | L27 `\city{[City]}, \postcode{[Postcode]}, \country{[Country]}` | `AUTHOR CONFIRMATION REQUIRED` | 补全城市、邮编、国家（如 `Dalian`, `116024`, `China`，需作者本人确认） |
| **ORCID** | L25 `%% ORCID: [TO BE COMPLETED BY AUTHOR]` | `AUTHOR CONFIRMATION REQUIRED` | 确认是否提供 ORCID iD（若无则保持留空或删除注释） |
| **作者贡献声明** | L671 `[Author Full Name]` | `AUTHOR CONFIRMATION REQUIRED` | 替换 `[Author Full Name]` 并确认贡献表述准确 |
| **Funding** | L664 `[TO BE CONFIRMED BY AUTHOR: ...]` | `AUTHOR CONFIRMATION REQUIRED` | 确认是否有外部资助/项目编号，或正式确认写为 `No external funding was received for this study.` |
| **Competing Interests** | L665 `[TO BE CONFIRMED BY AUTHOR: ...]` | `AUTHOR CONFIRMATION REQUIRED` | 正式确认是否存在利益冲突，或确认写为 `The author declares no competing interests.` |
| **Acknowledgements** | L656 `[TO BE COMPLETED BY AUTHOR: ...]` | `AUTHOR CONFIRMATION REQUIRED` | 填写致谢对象，或确认删除/写为 `Not applicable.` |
| **Consent for publication** | L667 `[TO BE CONFIRMED BY AUTHOR: ...]` | `AUTHOR CONFIRMATION REQUIRED` | 确认发表同意声明是否适用（若仅涉及公开数据集及非个人化文本标注，确认写为 `Not applicable.`） |
| **Data & Code availability** | L668–670 `[TO BE CONFIRMED BY AUTHOR: ...]` | `AUTHOR CONFIRMATION REQUIRED` | 仓库与 `v6.6` Release 公开可访问（`VERIFIED`，`HTTP/2 200`）；但仓库根目录**尚无 `LICENSE` 文件**（`VERIFIED`），且 GitHub Release 不等同于永久学术归档（如 Zenodo DOI），需作者确认许可证及长期归档方式 |

---

## 3. 伦理声明待确认事项（严格区分三类概念）

- **概念区分**：
  1. *Human annotators participated*：2 名人工标注者（`annotator_1` 与 `annotator_2`）确实参与了 `100` 条改写样本的三分类等价性与答案泄漏盲审（`VERIFIED`，见 `kaggle_out_v6_6/v6_6_paraphrase_100_audit_dual.json`）。
  2. *Human-subject research*：实验对象为公开 QA 数据集与 LLM 生成文本，未以自然人作为被试开展干预或采集个人生理/心理/行为数据（仍需作者与机构政策确认界定）。
  3. *Institutional ethics approval or exemption*：仓库中**无**任何学校/机构伦理委员会审批文件或正式豁免认定书（`VERIFIED`）。
- **需作者逐项确认**：
  - 两名标注者（`annotator_1`、`annotator_2`）的实际身份或角色（例如作者本人、课题组成员或独立外部人员）；`AUTHOR CONFIRMATION REQUIRED`
  - 标注者是否知情并同意参与（用户在对话中口头说明“标注者知情无报酬，不需要伦理审”，但需作者在正式声明前确认形式与口径）；`AUTHOR CONFIRMATION REQUIRED`
  - 是否支付报酬（用户已口头说明无报酬，待正式写入前确认）；`AUTHOR CONFIRMATION REQUIRED`
  - 是否收集或保存了标注者的姓名、邮箱等个人信息（仓库 JSON 仅含匿名角色标识，未见个人身份字段 `VERIFIED`，需作者确认线下过程）；`AUTHOR CONFIRMATION REQUIRED`
  - 是否经过学校/机构伦理审查或获得正式豁免，以及所属机构对非人体干预文本质量标注的伦理政策要求；`AUTHOR CONFIRMATION REQUIRED`
  - 公开的 `v6_6_paraphrase_100_audit_dual.json` 是否涉及标注者隐私（目前文件仅记录 `Primary Research Audit (anonymized)` 与 `Independent Blind Second-Pass Audit (anonymized)` `VERIFIED`）。

---

## 4. AI 使用声明待确认事项
`main.tex` L338（§4.8）与 L659（`Use of AI-assisted tools`）均保留 `[TO BE CONFIRMED BY AUTHOR: specify exact AI tool names and versions]` 占位符，需作者逐项确认：
1. 实际使用的全部 AI 工具名称（如 ChatGPT / Claude / Gemini / Copilot 等）；`AUTHOR CONFIRMATION REQUIRED`
2. 实际使用的具体版本或模型名称；`AUTHOR CONFIRMATION REQUIRED`
3. 各环节的实际使用范围（代码实现调试、实验/统计脚本辅助、数学证明核查、英文写作与 LaTeX 排版）；`AUTHOR CONFIRMATION REQUIRED`
4. 确认作者本人已独立核验全部实验结果、原始数据与数学结论，并对全文承担完全责任。`AUTHOR CONFIRMATION REQUIRED`

---

## 5. KAIS 官方投稿要求核查表

| 核查项 | 官方依据与链接 | 要求摘要 | 当前论文符合情况 | 待处理事项 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 审稿模式（单盲/双盲）** | `https://link.springer.com/journal/10115/submission-guidelines`（本机受限无法直接抓取） | 无法从当前环境直接读取 KAIS 实时官网页面条款 | `OFFICIAL SOURCE NOT FOUND` | 需作者登录 KAIS 投稿系统（Editorial Manager / Snapp）核实单盲或双盲要求，并决定是否需制作匿名版 |
| **2. 独立匿名稿件要求** | 同上 | 取决于 KAIS 投稿系统当前审稿模式要求 | `OFFICIAL SOURCE NOT FOUND` | 同上；本阶段未擅自生成匿名 PDF |
| **3. 单独 Title Page 要求** | 同上 | 无法从 KAIS 实时官网页面确认是否强制分离 Title Page | `OFFICIAL SOURCE NOT FOUND` | 需作者在 KAIS 投稿系统文件上传清单确认 |
| **4. 摘要长度限制** | 当前摘要实测 220 原始词 / 228 纯英文词 | 一般 Springer 期刊建议 150–250 词（KAIS 专属页面待实时核实） | `VERIFIED`（当前 228 词）；KAIS 专属硬性限制 `OFFICIAL SOURCE NOT FOUND` | 作者上传前对照 KAIS 页面最终确认 |
| **5. 关键词数量要求** | `sn-article.tex` 示例为 4–6 个 | 当前论文提供 6 个关键词 | `OFFICIAL SOURCE NOT FOUND`（KAIS 专属数量上限） | 作者对照 KAIS 页面确认（通常 4–6 个） |
| **6. 正文结构与标题层级** | `media.springer.com/.../44402_OPO Submission Guidelines Aug 2026.pdf` | 建议不超过 3 级标题（Section / Subsection / Subsubsection） | `VERIFIED`（已清除全部 `\paragraph{}`，严格 3 级） | 无 |
| **7. 参考文献格式** | `springernature.com/gp/authors/campaigns/latex-author-support` & `sn-jnl.cls` | 支持 Springer Nature 官方 `sn-jnl` + `sn-basic.bst` | `VERIFIED`（使用 `[pdflatex,sn-basic,Numbered]`）；KAIS 专属偏好待系统确认 | 作者确认 KAIS 是否指定 `sn-basic` 数字编号或著者-年份制 |
| **8. AI 使用披露要求** | `group.springernature.com/gp/group/ai/ai-guidance-for-researchers-editors-reviewers` & `springernature.com/gp/policies/editorial-policies/ai-manuscript-preparation` | 若 AI 参与研究过程，须在 **Methods** 描述并在文末 **AI Use Declaration** 声明，人类作者负全责 | `VERIFIED`（框架已具备）；工具名/版本 `AUTHOR CONFIRMATION REQUIRED` | 作者补充具体 AI 工具名称与版本 |
| **9. Ethics/Funding/COI 声明** | `springernature.com/gp/authors/campaigns/latex-author-support` & `sn-article.tex` | 必须在 `Declarations` 中完整列出各分项 | `AUTHOR CONFIRMATION REQUIRED`（结构完整，实质内容尚为占位符） | 作者逐项确认并授权写入 |
| **10. Supplementary Materials** | `media.springer.com/.../44402_OPO Submission Guidelines Aug 2026.pdf` | 支持标准格式附件，需包含标题/期刊/作者信息 | `NOT APPLICABLE`（当前仅投稿主 PDF/LaTeX 与 GitHub 仓库） | 若需上传额外补充材料，需按系统要求补齐元信息 |
| **11. 数据与代码可用性** | Springer Research Data Policy（见上） | 需明确说明数据与代码获取方式 | `VERIFIED`（仓库与 `v6.6` Release 返回 `HTTP/2 200`）；许可证缺失 | 作者补充开源 `LICENSE` 并确认归档方式 |
| **12. 强制投稿文件/扁平格式** | `springernature.com/gp/authors/campaigns/latex-author-support` | Snapp / EM 要求单 `.tex` 文件、扁平目录、无 `\input{}` 与子目录路径、`pdflatex` 可编译 | `VERIFIED`（`paper_kais/springer_submission/` 已采用扁平单文件结构） | 无 |

---

## 6. 公开仓库隐私与合规检查报告（只读扫描）

| 检查目标 | 发现位置与内容摘要 | 风险等级 | 说明与建议 |
| :--- | :--- | :--- | :--- |
| `paper_kais/PHASE8_2_REMEDIATION_AUDIT.md` | **第 32 行**：记录了作者在对话中提供的真实姓名（`Chang Tan`）、个人邮箱（含 `foxmail` 域名）以及口头伦理/资助说明 | **中（隐私暴露）** | 该文件已推送至公开仓库，且个人邮箱属于隐私信息；建议作者决定是否将其替换为机构邮箱或在授权清理时脱敏 |
| 仓库根目录 `LICENSE` | **缺失**：仓库根目录未检测到 `LICENSE` 文件 | **低–中（合规缺失）** | 影响 `Code availability` 与 `Data availability` 的复用许可声明，建议投稿前由作者选定并添加开源许可证 |
| `paper_kais/PHASE8_1_REMEDIATION_AUDIT.md` | 无真实姓名、无个人邮箱、无密钥；提及的 `annotator_1`/`annotator_2` 为匿名标识 | **低（正常）** | 合规 |
| `paper_kais/PHASE8_IMPLEMENTATION_AUDIT.md`、`CHANGELOG_KAIS.md` | 无个人邮箱、无密钥、无本地 `/working_dir` 绝对路径 | **低（正常）** | 合规 |
| `paper_kais/springer_submission/main.tex` | 无真实姓名/邮箱（仍为占位符）、无密钥、无本地绝对路径 | **低（正常）** | 尚含 12 处 `[TO BE ...]` 占位符，不可直接上传投稿 |
| 密钥 / Token 扫描 | 全扫描未发现 `ghp_`、`github_pat_` 等硬编码密钥或 Token | **无（安全）** | 合规 |

---

## 7. 最终 PDF（`/tmp/kais_p8_2_build/main.pdf`）预检结果
严格区分四层状态：
1. **编译通过**：`VERIFIED`（4 遍 `pdflatex + bibtex` 退出码 `0`）。
2. **PDF 技术检查通过**：`VERIFIED`（文件存在，大小 `713 KB`，`35` 页 A4 `595.276 × 841.89 pts`，全部 Type 1 字体已完整嵌入 `emb=yes`，零 BibTeX 警告，零未定义交叉引用）。
3. **完整视觉检查通过**：`VERIFIED`（已渲染抽检第 1 页首页/摘要、第 13 页 §4.8 AI 说明、第 14 页、第 29 页 Declarations、第 31 页 `Behrouz`、第 33 页 `Pattichis` 与第 35 页 Fig. 2，无重叠、无裁切、无溢出）。
4. **作者声明已确认**：**未通过（`AUTHOR CONFIRMATION REQUIRED`）**——PDF 第 1 页与第 29 页仍包含 `[Author Full Name]`、`[Corresponding Email]`、`[City]`、`[Postcode]`、`[Country]` 及 `Funding`、`Competing Interests`、`Ethics`、`AI tools` 等 `[TO BE CONFIRMED BY AUTHOR]` 占位符，**当前版本不可直接投稿**。

---

## 8. 当前不符合投稿条件的事项（Blockers）
1. 作者个人信息占位符未填入（姓名、邮箱、完整通讯地址、可选 ORCID）；
2. `Funding`、`Conflict of interest / Competing interests`、`Acknowledgements`、`Consent for publication` 尚为未确认占位符；
3. 人工标注伦理声明尚为待确认占位符（需明确标注者角色、知情同意记录、无报酬事实与机构伦理适用口径）；
4. §4.8 与文末 AI 声明中的具体 AI 工具名称与版本尚为占位符；
5. 公开仓库根目录缺少 `LICENSE` 文件；
6. KAIS 官网实时投稿要求（单盲/双盲、是否分离 Title Page、关键词上限）需在投稿系统界面最终核实；
7. 公开仓库 `PHASE8_2_REMEDIATION_AUDIT.md` 第 32 行存在未脱敏个人邮箱（需作者决定是否保留或更换）。

## 9. 已经符合要求的事项
1. 全部 9 章正文、Appendix A 及 20 条核验后的参考文献已完成并整合；
2. 采用 Springer Nature 官方最新 `sn-jnl.cls`（Version 3.1, December 2024）与 `sn-basic.bst`；
3. 扁平单文件投稿工程结构（`paper_kais/springer_submission/`）符合 Editorial Manager / Snapp 规范；
4. 标题层级严格控制在 3 级以内，摘要词数（228 纯词）处于 150–250 词区间；
5. 全部实验统计数字、不显著边界、Theorem 1–2 证明与 8 项局限性完整且与原始数据一致；
6. `v6.6` 冻结基准完全未改动；
7. 编译零错误、字体完整嵌入、图表与横向表格无溢出。

## 10. 建议的最终投稿准备顺序
1. **作者逐项书面确认**：确认姓名、邮箱、通讯地址、ORCID、Funding、COI、Acknowledgements、伦理/标注者口径、以及实际使用的 AI 工具名称与版本；
2. **仓库合规整理**：在 GitHub 仓库根目录添加开源 `LICENSE`，并确认是否对 `PHASE8_2_REMEDIATION_AUDIT.md` 第 32 行个人邮箱作脱敏；
3. **核对 KAIS 投稿系统（Editorial Manager / Snapp）**：确认单盲/双盲设置及是否需要独立 Title Page；
4. **授权进入最终组装阶段（Phase 9）**：将已确认信息写入 `main.tex`（清除全部 `[TO BE ...]` 占位符），重新 4 遍编译并逐页检查最终 PDF；
5. **生成最终投稿压缩包并上传系统**：打包 `paper_kais/springer_submission/` 扁平源文件（或按系统要求上传）。
