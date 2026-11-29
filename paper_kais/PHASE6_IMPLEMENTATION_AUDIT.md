# Phase 6 Experimental Setup, Results & Discussion Audit Report (`kais-submission`)

## A. 工作区与修改文件清单
- **分支**: `kais-submission`
- **基准 commit**: `f82b5f67a6f2a2c778bdfcf0694990f13fa05a42`
- **v6.6 冻结文件检查**: `git diff master -- paper/ data/ config/ README_AUDIT.md kaggle_run/` 输出 `0` 行
- **本阶段新增/修改文件**:
  - `paper_kais/sec6_experimental_setup.tex`（新增 Section 6）
  - `paper_kais/sec7_experimental_results.tex`（新增 Section 7）
  - `paper_kais/sec8_discussion.tex`（新增 Section 8）
  - `paper_kais/PHASE6_IMPLEMENTATION_AUDIT.md`（新增本审计报告）
  - `paper_kais/CHANGELOG_KAIS.md`（追加 Phase 6 记录）
- **前序章节**: Section 1–5、Appendix A、`references.bib`、图文件均未修改。

---

## B. 各章节内容与结构核验
1. **Section 6 (`sec6_experimental_setup.tex`)**:
   - §6.1 模型与数据集：`Qwen/Qwen2.5-1.5B`（rev `8faed761d45a263340a0528343f099c05c9a4323`）、`TriviaQA (rc.nocontext)`、`NQ-512`、`ARC-256`、`Qwen/Qwen2.5-1.5B-Instruct`（rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`）生成并过滤的 `765` 条 clean paraphrases（每种子 `162/153/151/146/153`）；明确将 `SciQ` 与 `HuggingFaceTB/SmolLM2-1.7B` 定位为 $3$-seed 探索性迁移实验。
   - §6.2 持续学习流构建：$T=2500$、检查点 $\{600,1100,1600,2100,2500\}$、Core/Burst/Stale/One-off 四类机制，并显式区分 LLM QA 流与合成门控压力测试（Section~\ref{subsec:theo_scope}）。
   - §6.3 基线与消融设置：严格区分 $5$-seed $2\times 2$ 预算匹配实验、$5$-seed `v6.3` 泛化与剪枝消融、以及 $3$-seed `v6.0` 同管线门控消融（`BP-Hard` 仅在此同管线内对比）。
   - §6.4 指标与统计协议：对齐 `squad_token_f1`、`max_over_aliases_f1`、`evaluate_arc_seq_loglik`、`BWT`、配对 $t$-检验（$\mathrm{df}=4$ / $\mathrm{df}=2$）、Holm–Bonferroni 校正与双标注者 Cohen's $\kappa$。
   - §6.5 实现与复现性：明确 `kaggle_run/h1_1_kaggle_run.py` 实际加载 `config/v6_3_config.json`（与 `config/v6_6_config.json` 超参数一致），`v6.6` 为冻结核验与双盲审计发布而非新 GPU 训练；记录 `v6_3_metadata.json` 中的 Tesla T4 / PyTorch `2.11.0+cu130` / Transformers `5.20.2` 环境，不对缺失的历史小版本软件日志作外推。
2. **Section 7 (`sec7_experimental_results.tex`)**:
   - §7.1 主实验性能（Table `tab:v63_main`）
   - §7.2 Sleep Replay 因果效应
   - §7.3 Gate $\times$ Replay $2\times 2$ 交互效应（Table `tab:2x2_5seed`）
   - §7.4 Sparse Memory 剪枝消融（明确标注 Clean SemPara $p_{\mathrm{Holm}}=0.0579$ 不显著）
   - §7.5 计算效率（$8.06\times \approx 8.1\times$，Table `tab:v60_ablation`，限定为本实验设置下门控消融运行时间对比）
   - §7.6 与 BP-Hard 同管线对比（`v6.0` 3-seed，mean diff $+0.0194$, $t=1.34$, $p=0.3110$ 不显著）
   - §7.7 探索性迁移实验（`SciQ` 与 `SmolLM2-1.7B`，Table `tab:exploratory_transfer`，明确 3-seed 限制）
   - §7.8 人工标注审计（$100$ 条双盲审计：3-class $87.0\%$ / $\kappa=0.6583$，binary $91.0\%$ / $\kappa=0.7506$，未发现答案泄漏；79 条主审计与 72 条共识子集仅作描述性报告）
3. **Section 8 (`sec8_discussion.tex`)**:
   - §8.1–§8.3 机制解释、Replay×Gate 协同、计算与剪枝权衡；
   - §8.4 完整讨论 8 项局限（模型规模、3-seed 统计功效、SemPara 差距、BP-Hard 无显著优势、冲突知识未解决、人工一致率非完美、单事实理论边界、合成压力模拟与真实 QA 流区别）；
   - §8.5 实践启示与未来方向。

---

## C. 实验数据与统计检验核验对照表

| 报告项 | 论文数值 | 原始数据 / 核验脚本来源 | 核验状态 |
| :--- | :--- | :--- | :--- |
| `v6.3` 5-seed 主结果 (`no_tfidf`) | Core `0.8740 ± 0.1159`, Wrap `0.8001 ± 0.0354`, SemPara `0.4064 ± 0.0589` | `kaggle_out_v6_3/v6_3_results.json`, `verify_v6_6_all.py` | **PASS** |
| `v6.3` 剪枝消融 (`no_tfidf` vs `0.65`) | Wrap `+17.07 pp` ($p_{\mathrm{Holm}}=0.0221$); SemPara `+8.04 pp` (raw $p=0.0287$, $p_{\mathrm{Holm}}=0.0579$ 非显著) | `data/v6_6_verified_stats.json` (`v63_5seed_tests_df4`) | **PASS** |
| 5-seed Replay 效应 | Early-32 `+48.78 pp` ($p_{\mathrm{Holm}}=0.0125$), BWT `+35.08 pp` ($0.0125$), Core `+28.53 pp` ($0.0177$) | `data/v6_6_verified_stats.json` (`qwen_5seed_primary_tests_df4`) | **PASS** |
| 5-seed $2\times 2$ 交互效应 | $t=1100$ `+32.92 pp` ($p_{\mathrm{Holm}}=0.0055$), Early `+35.79 pp` ($0.0133$), BWT `+29.33 pp` ($0.0111$), Core `+18.69 pp` ($0.0403$) | `data/v6_6_verified_stats.json` (`strict_5seed_2x2_interaction_df4`), `v5_2`+`v5_6` | **PASS** |
| `v6.0` 3-seed 效率消融 | `Smooth RSC` `12.45 ± 1.32m` vs `No-Gate` `100.34 ± 12.52m` ($8.06\times$); NQ `0.1720` vs `0.1293` | `kaggle_out_v6_0/v6_0_unified_gate_ablation_and_para.json` | **PASS** |
| `v6.0` 3-seed `BP-Hard` 对比 | `BP-Hard` `0.7658` vs `RSC` `0.7464`, mean diff `+0.0194`, $t=1.34$, $p=0.3110$ (不显著) | `kaggle_out_v6_0/v6_0_unified_gate_ablation_and_para.json` | **PASS** |
| 探索性 3-seed (`SciQ`, `SmolLM2`) | `SciQ` `+12.46 pp` ($p_{\mathrm{Holm}}=0.0201$); `SmolLM2` `+31.88 pp` ($p_{\mathrm{Holm}}=0.0206$) | `data/v6_6_verified_stats.json`, `v5_3`, `v5_4`, `v5_6` | **PASS** |
| 100-item 双标注者盲审 | 3-class $87.0\%$ ($\kappa=0.6583$), binary $91.0\%$ ($\kappa=0.7506$), 0 leak; 79-item `0.3633→0.4232→0.4818`, 72-item `0.3792→0.4366→0.5009` | `kaggle_out_v6_6/v6_6_paraphrase_100_audit_dual.json`, `data/v6_6_verified_stats.json` | **PASS** |

---

## D. 编译与冻结文件检查
- **完整编译**：在 `/tmp/test_kais_p6` 联合 Section 1–8、Appendix A 与 `references.bib` 执行 `pdflatex → bibtex → pdflatex → pdflatex`：
  - 退出码：`0`（26 页）；
  - BibTeX：无警告、无错误；
  - LaTeX/Package 警告：`0` 个（`sec:setup` 等所有交叉引用与 20 条文献全部解析成功）；
  - 标签/文献键重复检查：70 个标签、20 个 BibTeX key，重复数均为 `0`。
- **尚未解决的问题（留待 Phase 7–9）**：
  1. 尚未撰写独立 Conclusion 章节（Phase 7）；
  2. 尚未组装 Springer KAIS 主模板（`sn-jnl.cls` 或对应投稿主文件）及 Author/ORCID/Declarations（Phase 8）；
  3. Phase 5.3 独立审核时记录的“`train_sleep_exact_steps()` 在调用 `strict_sparse_adam_step()` 前额外执行一次梯度掩码和 `clip_grad_norm_()`（同为 $O(L_mMd)$）”小补充留待最终全文校对阶段顺手完善。
