# Phase 5.4 Theoretical Analysis Audit Report (`kais-submission`)

## A. 工作区与核验
- **分支**: `kais-submission`
- **基准 commit**: `e7084223e68d939a83dd26616c41267a9839ec8b`
- **v6.6 冻结文件**: `git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 `0` 行
- **数值与证明核验依据**: `scripts/verify_v6_6_all.py`、`scripts/verify_v4_1_theory_and_stress.py`、`scripts/test_v4_sparse_adamw_and_metrics.py`、`data/v6_6_verified_stats.json`

---

## B. 理论陈述与代码/脚本对应核验表

| 理论项 | 证明/验证性质 | 核验数值与条件 | 对应脚本 / 位置 |
| :--- | :--- | :--- | :--- |
| **Theorem 1** (连续自主衰减上界) | **Analytical proof** (激励模型，明确区分于离散 RSC 算法) | $\tau_{\mathrm{eff}} = 20.1967$, $\tau_{\mathrm{eff},\infty} = 21.5769$ ($\tau_f=4, \tau_s=300, c=0.06$) | `verify_v6_6_all.py` L64–72, `verify_v4_1_theory_and_stress.py` L26–51 |
| **Theorem 2** 闭式解与充要条件 | **Analytical proof** (对应 `UnifiedGateBuffer` 离散 `tick + observe`) | $u_s(k;\Delta) > \eta \iff \tau_s \ge \tau_f/(1-\eta)$; $\tau_{\mathrm{crit}} = 15.384615$ ($\tau_f=12, \eta=0.22$) | `verify_v4_1_theory_and_stress.py` L57–105, `h1_1_kaggle_run.py` L210–261 |
| **Theorem 2** ($k=2$ 唯一正最大值) | **Analytical proof** (基于 $g(\Delta)$ 在 $(0,\Delta_c)$ 增、$(\Delta_c,\infty)$ 减的单峰性) | $\Delta^*(2) = 44.9277$ ($\tau_f=12, \tau_s=450, \eta=0.22$); 边界例 $(1, 0.2, 1.3)$ 已核验 | `verify_v6_6_all.py` L74–85, `test_v4_sparse_adamw_and_metrics.py` |
| **$k \in \{3,\dots,10\}$ 单峰性** | **Numerical check only** (明确声明非一般性解析证明) | 在 192 组参数组合上数值验证 | `paper/main.tex` L56, `sec5_theoretical_analysis.tex` §5.2 |
| **Scenario C 失效边界** | **Synthetic gate-only simulation** (明确区分于 LLM QA 流) | 中速突发 $\Delta \in [8,18]$ 下平滑恢复导致精度退化 | `fig1_v4_1_theory_and_stress.pdf`, `verify_v4_1_theory_and_stress.py` |

---

## C. 编译与交叉引用检查
- 在 `/tmp/test_kais_p5_4` 联合 Section 1–5 + Appendix A 执行 `pdflatex + bibtex + pdflatex + pdflatex` 编译成功，仅剩 1 处预期向前引用 `sec:setup`（将在 Phase 6 补全），`sec:theory` 与 `app:proofs`、`thm:autonomous`、`thm:bandpass`、`fig:v61_theory` 全部解析无误。
