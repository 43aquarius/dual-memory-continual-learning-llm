# Phase 5.3 Implementation Cross-Audit Report (`kais-submission`, Revised)

## A. 工作区与版本信息
- **分支**: `kais-submission`
- **本轮基准 commit**: `3a6e61788eb81a7bb0df5ee24b3eaed8e88b209b`
- **v6.6 冻结文件**: `git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 `0` 行（未修改）
- **实际读取的代码与配置**: `kaggle_run/h1_1_kaggle_run.py` L70–89, L187–360, L431–493, L799–903；`config/v6_3_config.json` & `config/v6_6_config.json`

---

## B. §4.7 复杂度修订核验表

| 审核要求 | 修订后表述 | 代码对应依据 |
| :--- | :--- | :--- |
| **Space: 梯度与非活跃行副本** | 明确计入 $\nabla\mathbf{V}_\ell$ ($L_m M d$) 与 `mem_vals.data[inactive].clone()` 最坏空间开销 $O(L_m M d)$ | `h1_1_kaggle_run.py` L76, L483 |
| **Space: 区分持久存储与峰值空间** | 分列持久存储（$\theta_0$、$\mathbf{K}_\ell/\mathbf{V}_\ell/\mathbf{b}_\ell$、AdamW 矩、CPU 缓冲）与训练峰值瞬时空间（梯度、副本、路由张量、$A_{\mathrm{backbone}}(B_{\mathrm{sub}}, S_{\mathrm{seq}})$） | `h1_1_kaggle_run.py` L70–89, L476–485 |
| **Space: 主干激活内存** | 参数化为 $A_{\mathrm{backbone}}(B_{\mathrm{sub}}, S_{\mathrm{seq}})$，说明取决于主干结构、注意力实现与训练精度 | `model(**enc, labels=labels)` L476 |
| **Time: 稠密张量掩码 AdamW** | 明确 `optimizer.step()` 对完整 $\mathbf{V}_\ell$ 执行稠密更新，合并 5 项 $O(L_m M d)$ 操作并逐项说明来源，不宣称硬件稀疏加速 | `strict_sparse_adam_step` L70–89, L481–485 |
| **Space: Buffer/Archive 字符串长度假设** | 明确 $O(B_t + A_t)$ 假设字符串有界，否则写为 $O(\sum (1 + |e.q| + |e.a| + |e.\mathrm{id}|))$，保持 $N=400$ 不变 | `EpisodicEntry` L188–191 |
| **符号规范与 `torch.topk`** | 引入独立微批数量符号 $n_{\mathrm{mb}}(t) = \lceil|\mathcal{C}_t|/16\rceil$ 区分 $B_{\mathrm{sub}}$；`torch.topk` 记为实现依赖的 $T_{\mathrm{topk}}(\cdot)$ | `train_sleep_exact_steps` L453–466, `forward` L321, `select_tfidf_slots` L314 |

---

## C. 编译与冻结检查
- **编译验证**：在 `/tmp/test_kais_p5_3_fix` 联合 Section 1–4 执行 `pdflatex + bibtex + pdflatex + pdflatex` 编译成功，无新警告或错误（仅剩预期向前引用 `sec:theory` 与 `sec:setup`）。
- **v6.6 冻结检查**：`git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 `0` 行。

## D. 最后一轮最小修订（对应 `db9291b` 审核意见）
1. **临时隐状态空间**：`train_sleep_exact_steps` (L462–469) 在每个 `MemoryAugmentedMLPWrapper` 上同时保存 `w.last_token_states` ($S \times d$)，故 $L_m$ 层共占 $O(L_m S d)$，与临时路由相似度合并写为 $O(L_m S M + L_m S d)$。
2. **Buffer/Archive 无界 payload 表达**：计入 `EpisodicEntry` 的 `true_fact_ids` 与 `true_kinds` 两个集合（L198–199），不作单元素假设，写为 $O\big(\sum_{e \in \mathcal{B}_t \cup \mathcal{A}_{\mathrm{arch}}} (1 + |e.q| + |e.a| + |e.\mathrm{id}| + \sum_{s \in e.\mathrm{true\_fact\_ids}} |s| + \sum_{s \in e.\mathrm{true\_kinds}} |s|)\big)$（外加 $\mathcal{I}_{\mathrm{cons}}$ 标识符）。
