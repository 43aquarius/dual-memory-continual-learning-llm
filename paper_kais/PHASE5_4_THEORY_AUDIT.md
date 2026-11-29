# Phase 5.4 Theoretical Analysis Audit Report (`kais-submission`)

## A. 工作区与核验
- **分支**: `kais-submission`
- **基准 commit**: `58920d193d474f533b51f04fae4f103f79d47277`
- **v6.6 冻结文件**: `git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 `0` 行
- **数值与证明核验依据**: `scripts/verify_v6_6_all.py`、`scripts/verify_v4_1_theory_and_stress.py`、`scripts/test_v4_sparse_adamw_and_metrics.py`、`data/v6_6_verified_stats.json`

---

## B. 理论陈述与代码/脚本对应核验表

| 理论项 | 证明/验证性质 | 核验数值与条件 | 对应脚本 / 位置 |
| :--- | :--- | :--- | :--- |
| **Theorem 1** (连续自主衰减上界) | **Analytical proof** (激励模型，明确区分于离散 RSC 算法) | $\tau_{\mathrm{eff}} = 20.1967$, $\tau_{\mathrm{eff},\infty} = 21.5769$ ($\tau_f=4, \tau_s=300, c=0.06$) | `verify_v6_6_all.py` L64–72, `verify_v4_1_theory_and_stress.py` L26–51 |
| **Theorem 2** 闭式解与充要条件 | **Analytical proof** (对应 `UnifiedGateBuffer` 离散 `tick + observe`，解析延拓至 $\Delta \in (0,\infty)$) | 在连续正实数间隔域 $\Delta \in (0,\infty)$ 上：$u_s(k;\Delta) > \eta \iff \tau_s \ge \tau_f/(1-\eta)$（必要充分）；在实际整数步长域 $\Delta \in \mathbb{N}^+$ 上该条件仍然**充分**，但不声称其在 $\mathbb{N}^+$ 上**必要**；$\tau_{\mathrm{crit}} = 15.384615$ ($\tau_f=12, \eta=0.22$) | `verify_v4_1_theory_and_stress.py` L57–105, `h1_1_kaggle_run.py` L210–261 |
| **Theorem 2** ($k=2$ 唯一正最大值) | **Analytical proof** (基于 $g(\Delta)$ 在 $(0,\Delta_c)$ 增、$(\Delta_c,\infty)$ 减的单峰性) | $\Delta^*(2) = 44.9277$ ($\tau_f=12, \tau_s=450, \eta=0.22$); 边界例 $(1, 0.2, 1.3)$ 已核验 | `verify_v6_6_all.py` L74–85, `test_v4_sparse_adamw_and_metrics.py` |
| **$k \in \{3,\dots,10\}$ 单峰性** | **Numerical check only** (明确声明非一般性解析证明) | 在 192 组参数组合上数值验证 | `paper/main.tex` L56, `sec5_theoretical_analysis.tex` §5.2 |
| **Scenario C 失效边界** | **Synthetic gate-only simulation** (明确区分于 LLM QA 流) | 中速突发 $\Delta \in [8,18]$ 下平滑恢复导致精度退化 | `fig1_v4_1_theory_and_stress.pdf`, `verify_v4_1_theory_and_stress.py` |

---

## C. 编译与交叉引用检查
- 在 `/tmp/test_kais_p5_4_final` 联合 Section 1–5 + Appendix A 执行 `pdflatex + bibtex + pdflatex + pdflatex` 编译成功，仅剩 1 处预期向前引用 `sec:setup`（将在 Phase 6 补全），`sec:theory` 与 `app:proofs`、`thm:autonomous`、`thm:bandpass`、`fig:v61_theory` 全部解析无误。

## D. 理论修订核验（`5a01705` 及最终一致性修订）
1. **连续间隔 $\Delta \in (0,\infty)$ 与整数步长 $\Delta \in \mathbb{N}^+$ 区分**：已明确 Theorem 2 的闭式分析是在连续正实数间隔域 $\Delta \in (0,\infty)$ 上的解析延拓；$\tau_s \ge \tau_f/(1-\eta)$ 在 $\Delta \in (0,\infty)$ 上为必要充分条件，对实际整数步长域 $\Delta \in \mathbb{N}^+$ 仍然充分，但不声称其在 $\mathbb{N}^+$ 上必要。B、D 两部分与正文、Appendix A 完全一致。
2. **突发区间 $\Delta \in [1,4]$ 阈值复核（$k=7$ 快速突发边界）**：经 Python 闭式重算（$\tau_f=12, \tau_s=450, \eta=0.22, \theta_{\mathrm{cons}}=0.45$）：
   - $k=3$: $u_s(3;1)=0.2462$, $u_s(3;4)=0.3103 < 0.45$；
   - $k=5$: $u_s(5;1)=0.2714$, $u_s(5;4)=0.3883 < 0.45$；
   - $k=7$: 在连续解析延拓曲线（$\Delta \in (0,\infty)$）上，阈值交点约为 $\Delta \approx 3.8611$；实际程序只执行整数步长（$\Delta \in \mathbb{N}^+$），在整数步长下 $\Delta=3$ 尚未越界，而 $\Delta=4$ 已越界（$u_s(7;4)=0.4557 > 0.45$）。已在 §5.3 如实报告该高重复次数突发边界，未隐藏或弱化。
3. **峰值位置与 Core 区间 $[45,105]$ 关系复核**：
   - $\Delta^*(3) = 39.4115$（峰值 $0.4794$）、$\Delta^*(5) = 32.1716$（峰值 $0.6181$）、$\Delta^*(7) = 27.2638$（峰值 $0.6979$）均为连续解析延拓曲线（$\Delta \in (0,\infty)$）上的峰值位置；实际离散实现只在整数步长 $\Delta \in \mathbb{N}^+$ 上取值，不将这些非整数位置描述为程序可精确执行的步长间隔；
   - Core 区间 $[45,105]$ 位于峰值右侧的缓降平台区（$k=5$ 时 $u_s(5;45)=0.6090$, $u_s(5;105)=0.5236$），而非峰值所在区间。已同步修正正文与图注。
