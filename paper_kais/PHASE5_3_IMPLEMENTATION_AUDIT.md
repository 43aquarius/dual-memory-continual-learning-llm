# Phase 5.3 Implementation Cross-Audit Report (`kais-submission`)

## A. 工作区与版本信息
- **分支**: `kais-submission`
- **本轮基准 commit**: `2ff38bb5f762cadf3a4018d759ea471444be68c5`
- **v6.6 冻结文件**: `git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 `0` 行（未修改）
- **实际读取的代码与配置**:
  - `kaggle_run/h1_1_kaggle_run.py`: L70–89 (`strict_sparse_adam_step`), L187–277 (`EpisodicEntry`, `UnifiedGateBuffer`), L279–360 (`SparseKeyValueMemoryLayer`, `inject_sparse_memory_layers`), L431–493 (`make_answer_masked_batch`, `train_sleep_exact_steps`), L799–903 (`run_v63_arm`)
  - `config/v6_3_config.json` & `config/v6_6_config.json`

---

## B. Algorithm 1 逐行代码映射审计表

| Algorithm 1 行号 | 算法步骤 | 对应代码与行号 | 一致性分类 |
| :--- | :--- | :--- | :--- |
| L1–2 | 随机种子、`Qwen2.5-1.5B` 冻结加载与稀疏记忆层注入 | `run_v63_arm` L801–826, `inject_sparse_memory_layers` L344–360 | **Directly implemented** |
| L3 | 80 篇 WikiText-2 逐篇一次前向校准背景计数 $\mathbf{b}_\ell$ | `run_v63_arm` L827–834 | **Directly implemented** |
| L4 | AdamW 初始化（$\mathrm{lr}=0.014, \text{wd}=0$）与空缓冲初始化 | `run_v63_arm` L835–837 | **Directly implemented** |
| L6 | 每步先执行 `tick(t)` 衰减全部活跃条目 | `UnifiedGateBuffer.tick` L210–216, `run_v63_arm` L844 | **Directly implemented** |
| L7–11 | 跳过已巩固 ID；新条目创建后同次 `observe()` 立即执行 Eq.~\eqref{eq:rsc_hit} | `UnifiedGateBuffer.observe` L218–261, `run_v63_arm` L845–846 | **Directly implemented** |
| L12–14 | 每 $P=50$ 步 `sleep_cycle()` 晋升 $\mathrm{ready}=1$ 条目并垃圾回收 `<0.015` | `UnifiedGateBuffer.sleep_cycle` L263–276, L848–849 | **Directly implemented** |
| L15–18 | 可选 `use_periodic` 30%（$\min 4$）回放采样、洗牌、`ceil(\|C_t\|/16)*18` 步 | `run_v63_arm` L850–863 | **Directly implemented** |
| L19–22 | eval 模式捕获答案 token 隐状态、top-$k_{\mathrm{top}}$ 路由、条件 TF-IDF `round()` 剪枝 | `train_sleep_exact_steps` L460–472, `select_tfidf_slots` L304–314 | **Directly implemented** |
| L23–27 | 答案掩码交叉熵反传、梯度裁剪 `1.0`、`strict_sparse_adam_step` 零化矩并恢复非活跃行 | `train_sleep_exact_steps` L473–492, `strict_sparse_adam_step` L70–89 | **Directly implemented** |
| L28–29 | 检查点与最终评估（仅读 $f_{\theta_0} + \{\mathcal{M}_\ell\}$，不访问 $\mathcal{B}$ 或归档） | `run_v63_arm` L870–884 | **Directly implemented** |

---

## C. 复杂度分析与代码实现映射表

| 复杂度项 | 推导结论 | 代码对应依据 | 复杂度分类 / 假设 |
| :--- | :--- | :--- | :--- |
| 单条目 `tick`/`observe` | $O(1)$ | `tick` L215–216, `observe` L255–261 | Worst-case $O(1)$ |
| 整步 `tick` 与 `sleep_cycle` 扫描 | 每步 $O(B_t)$，全流 $O(T\bar{B}+E)$ | `for e in self.entries.values()` L214, L265 | 字典查找平均 $O(1)$，最坏 $O(B_t)$ |
| 归档采样与批次组织 | 每次 $O(A_t + n_{\mathrm{rep}} + |\mathcal{C}_t|)$ | `prior` 列表推导 L853, `random.sample` L856, `shuffle` L862 | Average-case（`random.sample`） |
| 稀疏前向相似度与路由 | $O(L_m S M d)$ 相似度 + $O(L_m S M \log k_{\mathrm{top}})$ 选择 + $O(L_m S k_{\mathrm{top}} d)$ 聚合 | `SparseKeyValueMemoryLayer.forward` L316–327 | $L_m=2, M=2048, k_{\mathrm{top}}=8$ |
| TF-IDF 评分与严格稀疏 AdamW | $O(L_m(Sk_{\mathrm{top}}+M) + L_m|\mathcal{S}_{\mathrm{act}}|\log n_{\mathrm{keep}})$ 掩码筛选 + 每步 $O(L_m M d)$ 稠密张量恢复 | `select_tfidf_slots` L304–314, `strict_sparse_adam_step` L70–89 | 诚实指出稠密张量掩码/恢复开销 $O(L_m M d)$ |
| 主干前向与反向传播 | 参数化 $C_{\mathrm{fwd}}(B_{\mathrm{sub}}, S_{\mathrm{seq}})$ 与 $C_{\mathrm{bwd}}(B_{\mathrm{sub}}, S_{\mathrm{seq}})$ | `model(**enc, labels=labels)` L476–479 | 不隐藏于 RSC 门控，不把 $8.1\times$ 实测加速写成渐近复杂度 |
| 空间复杂度 | 主干 $O(|\theta_0|)$；缓冲 $O(B_t+A_t)$；稀疏 KV $2L_m Md + L_m M$；AdamW 状态 $2L_m Md$；临时张量 $O(L_m S M + Sd)$ | `inject_sparse_memory_layers` L352–359, `AdamW` L835 | 明确区分基座自身显存与方法新增显存（$<1\%$ $|\theta_0|$） |

---

## D. 编译、Diff 与冻结检查
- **编译验证**：在 `/tmp/test_kais_p5_3` 联合 Section 1–4 执行 `pdflatex + bibtex + pdflatex + pdflatex` 编译成功，无 overfull/underfull 报错或新警告（仅剩预期向前引用 `sec:theory` 与 `sec:setup`）。
- **Git diff 检查**：仅修改 `paper_kais/sec4_methodology.tex`、`paper_kais/CHANGELOG_KAIS.md` 与新增 `paper_kais/PHASE5_3_IMPLEMENTATION_AUDIT.md`。
- **v6.6 冻结检查**：`git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 `0` 行。
