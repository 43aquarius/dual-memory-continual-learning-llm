# Phase 8 Springer KAIS Submission Template Assembly Audit Report (`kais-submission`)

## A. 工作区与模板来源核验
- **分支**: `kais-submission`
- **基准 commit**: `47dcd0d4c6c2747c7bd65f51b0492613f4706f3c`
- **v6.6 冻结文件检查**: `git diff master -- paper/ data/ config/ README_AUDIT.md kaggle_run/` 输出 `0` 行
- **前序已审核文件**: `paper_kais/sec1..sec9`、`appendix_proofs.tex`、`references.bib`、图文件均保持原样未修改。
- **官方模板来源与版本**:
  - 来源：Springer Nature 官方 LaTeX Author Support (`https://www.springernature.com/gp/authors/campaigns/latex-author-support`, 压缩包 `18782940/data/v12`)
  - 版本：**Version 3.1 (December 2024)**，`sn-jnl.cls`（`[2019/11/18 v0.1]`, LPPL 1.3c，未修改类文件）
  - 文献样式：`sn-basic.bst`，采用 `\documentclass[pdflatex,sn-basic,Numbered]{sn-jnl}`（方括号数字编号引用）
  - 审稿机制：KAIS 采用 **single-blind** 审稿，不要求双盲匿名稿，故不生成冗余匿名版本。

---

## B. 模板适配与格式调整记录（零内容改动）
为满足 Springer Editorial Manager / Snapp 单文件扁平目录规范（无 `\input{}`、无子目录路径）及 `sn-jnl.cls`（`31pc × 194.25mm` 单栏版心）排版要求，在 `paper_kais/springer_submission/main.tex` 中仅做了如下**纯排版/格式适配**，未改动任何研究结论、实验数字、统计检验或定理证明：
1. **单文件整合**：将 Title、Abstract、Keywords、Sections 1–9、Acknowledgements、Declarations、Appendix A（`\begin{appendices}...\end{appendices}`）与 `\bibliography{references}` 整合入 `main.tex`，并将 `\includegraphics{figures/fig1_v4_1_theory_and_stress.pdf}` 改为扁平路径 `fig1_v4_1_theory_and_stress.pdf`。
2. **关键词分隔符**：将 `\keywords{...}` 中的 `\and` 替换为 `, ` 以适配 `sn-jnl.cls`。
3. **Section 7 宽表适配**：`sn-jnl.cls` 将 `table` 封装在 `threeparttable` 中，直接嵌套 `\resizebox{\linewidth}{!}{...}` 会导致 `threeparttable` 报错；且 `31pc` 单栏宽度较窄，故将 `tab:v63_main`、`tab:2x2_5seed`、`tab:v60_ablation`、`tab:exploratory_transfer` 转为 `sn-jnl.cls` 原生支持的 `\begin{sidewaystable}...\end{sidewaystable}`（配合 `\setlength{\tabcolsep}{2.5pt}\footnotesize`），全部 4 张表均零溢出。
4. **Algorithm 1 与公式 `eq:total_neural_cost` 版面适配**：将 `eq:total_neural_cost` 拆为两行 `multline` 以消除 `70.93pt` 横向溢出；将 Algorithm 1 单元格字号微调为 `\fontsize{6.5}{7.5}\selectfont` 并使用 `[p]` 浮动定位，消除 `Float too large` 警告。

---

## C. 作者信息、声明与待补充清单
- **已填入真实信息**：单一作者兼通讯作者；单位为 `School of Economics and Management, Dalian University of Technology`；在 `Author contribution` 中如实注明本科生身份，未虚构任何合作者、导师、邮箱、ORCID 或基金编号。
- **需用户补充/确认的标记项**：
  1. `[Author Full Name]`（作者姓名）
  2. `[Corresponding Email]`（通讯邮箱）
  3. `[City]`, `[Postcode]`, `[Country]`（通讯地址城市、邮编、国家）
  4. `ORCID iD`（可选，当前以注释占位）
  5. `Funding`、`Conflict of interest / Competing interests`、`Acknowledgements` 的最终确认
  6. `Data availability` 与 `Code availability` 中 GitHub 仓库公开可见性的最终确认

---

## D. 编译、PDF 页面检查与内容完整性审计
- **编译结果**：在 `/tmp/test_kais_p8` 执行 `pdflatex → bibtex → pdflatex → pdflatex`，退出码 `0`（A4 版式，35 页），`bibtex` 零警告/零错误，无未定义引用、无未定义文献、无 `Float too large` 警告，所有 Type 1 字体已完整嵌入（`pdffonts` 检查通过）。
- **PDF 页面视觉检查**：通过 `pdftoppm` 渲染关键页并逐页查看：第 1 页标题/作者/摘要、第 16 页正文与引用、第 20 页横向表格 `Table 3`、第 23 页结果正文、第 26 页讨论、第 33 页 `sn-basic` 编号参考文献、第 34 页 `Algorithm 1` 均无缺图、乱码、裁切或溢出。
- **内容完整性**：Phase 6–7 所有实验统计（`+48.78 pp` / `p_Holm=0.0125`、`+32.92 pp` / `0.0055`、`+17.07 pp` / `0.0221`、`+8.04 pp` / `0.0579` 不显著、`BP-Hard p=0.3110` 不显著、`8.06x` 范围限定、`SciQ`/`SmolLM2` 探索性定位）、Theorem 1–2 理论边界、以及全部 8 项局限性均完整保留。
