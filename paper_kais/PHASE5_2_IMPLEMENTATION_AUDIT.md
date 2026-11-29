# Phase 5.2 Implementation Cross-Audit Report (`kais-submission`, Targeted Revision)

## A. 工作区与代码核验
- **分支**: `kais-submission`
- **本轮基准 commit**: `58f0d1dea7a66042735dac5347520ad14ee5d3fa`
- **v6.6 冻结文件**: `git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 `0` 行（未修改）
- **实际读取的代码与配置**:
  - `kaggle_run/h1_1_kaggle_run.py`: L42–89 (`DEFAULT_CONFIG`, `strict_sparse_adam_step`), L187–277 (`EpisodicEntry`, `UnifiedGateBuffer`), L279–360 (`SparseKeyValueMemoryLayer`, `MemoryAugmentedMLPWrapper`, `inject_sparse_memory_layers`), L431–493 (`make_answer_masked_batch`, `train_sleep_exact_steps`), L799–903 (`run_v63_arm`)
  - `config/v6_3_config.json` vs. `config/v6_6_config.json`: 经 `diff -u` 核实，两文件除 `"version"` 字段（`"6.3"` vs `"6.6"`）外所有超参数完全相同；`h1_1_kaggle_run.py` L57 实际优先读取 `config/v6_3_config.json`（若不存在则回退至内置 `DEFAULT_CONFIG`，`"version": "6.3"`），而 `v6.6` 未重跑 GPU 训练，直接复用 `v6_3_results.json` 归档结果。

---

## B. 方法组件—公式—代码对应审计表

| Method Component | Mathematical Definition | Actual Implementation | Evidence Location | Status |
| :--- | :--- | :--- | :--- | :--- |
| Overall 4-layer split | Train-time $\mathcal{B}_t$ (embedded RSC) $\to$ Graduation $\to$ Replay $\to \mathbf{V}_\ell$; Inference-time $f_{\theta_0} + \{\mathcal{M}_\ell\}$ | `run_v63_arm` train loop & `evaluate_qa_f1` | `h1_1_kaggle_run.py` L843–884, L121–136 | **Directly implemented** |
| RSC per-step decay (Eq.~\ref{eq:rsc_tick}) | $u_f \leftarrow u_f e^{-1/\tau_f}$, $u_s \leftarrow u_s e^{-1/\tau_s}$ | `UnifiedGateBuffer.tick` ($\tau_f=12, \tau_s=450$) | `h1_1_kaggle_run.py` L210–216; `v6_3_config.json` / `v6_6_config.json` L62–63 | **Directly implemented** |
| RSC hit update (Eq.~\ref{eq:rsc_hit}) | First arrival creates zero entry & immediately runs hit update ($u_f=1, u_s=\eta, c=1$); subsequent hits follow `tick` $\to$ `observe` | `UnifiedGateBuffer.observe` ($\eta=0.22, \theta_{\mathrm{cons}}=0.45$) | `h1_1_kaggle_run.py` L221–261; `v6_3_config.json` / `v6_6_config.json` L64–65 | **Directly implemented** |
| Fast Episodic Memory & GC | `key_id` + 8 core fields + 2 tracking sets; GC if $u_f < 0.015 \land u_s < 0.015$ | `EpisodicEntry` & `UnifiedGateBuffer.sleep_cycle` | `h1_1_kaggle_run.py` L187–199, L263–276 | **Directly implemented** |
| MLP parallel residual (Eq.~\ref{eq:mlp_residual}) | $\mathrm{MLP}_\ell(\mathbf{x}) + 0.25\,\mathcal{M}_\ell(\mathbf{x})$ at $\lfloor 0.5L\rfloor, \lfloor 0.75L\rfloor$ | `MemoryAugmentedMLPWrapper` & `inject_sparse_memory_layers` | `h1_1_kaggle_run.py` L330–360; `v6_3_config.json` / `v6_6_config.json` L72–78 | **Directly implemented** |
| Sparse cosine routing | Top-$k_{\mathrm{top}}=8$ over $M=2048$ fixed keys, $\tau_{\mathrm{mem}}=12.0$ | `SparseKeyValueMemoryLayer.forward` | `h1_1_kaggle_run.py` L280–285, L316–327 | **Directly implemented** |
| WikiText-2 BG & TF-IDF mask (Eqs.~\ref{eq:tfidf_score}–\ref{eq:n_keep}) | $c_{\mathrm{batch}}[j] / \mathbf{b}_\ell[j]^{1.15}$, $n_{\mathrm{keep}}=\max(1, \operatorname{round}(\rho_{\mathrm{keep}}|\mathcal{S}_{\mathrm{act}}|))$ | `select_tfidf_slots` & `bg_slot_counts` calibration | `h1_1_kaggle_run.py` L304–314, L827–834; `v6_3_config.json` / `v6_6_config.json` L79–80 | **Directly implemented** |
| Strict sparse AdamW | Zero inactive grads & `exp_avg`/`exp_avg_sq`; restore inactive $\mathbf{V}_\ell$ | `strict_sparse_adam_step` ($\mathrm{lr}=0.014, \text{wd}=0$, clip $1.0$) | `h1_1_kaggle_run.py` L70–89, L480–485 | **Directly implemented** |
| Sleep-interleaved replay (Eq.~\ref{eq:sleep_steps}) | Every $P=50$, sample $\min(|\mathcal{P}_t|, \max(4, \mathrm{round}(0.30|\mathcal{P}_t|)))$, $\lceil |\mathcal{C}_t|/16\rceil \times 18$ steps | `run_v63_arm` & `train_sleep_exact_steps` | `h1_1_kaggle_run.py` L448–493, L848–868; `v6_3_config.json` / `v6_6_config.json` L85–89 | **Directly implemented** |
| Control arms (`use_periodic=False`) | Ablation control disables replay or matches budget | `run_v63_arm(use_periodic=False)` / `run_strict_4way_random_arm` | `h1_1_kaggle_run.py` L496–579, L860–861 | **Experimental definition** |

---

## C. 本轮定点修复前后差异表（5 项全部完成）

| 问题编号 | 原内容 (`58f0d1d`) | 修订后内容 | 修复原因与代码证据 |
| :--- | :--- | :--- | :--- |
| **Major 1** (首次到达 RSC 行为) | 仅写“首次到达初始化零状态记录，后续到达更新 $(u_f, u_s)$” | 明确首次到达创建零初始化 `EpisodicEntry` 后在**同一次 `observe()` 调用中立即执行 Eq.~\eqref{eq:rsc_hit}**（$u_f=1, u_s=\eta, c=1$）；后续到达前先在 `tick()` 衰减再于 `observe()` 更新 | `UnifiedGateBuffer.observe` L221–261 |
| **Major 2** (TF-IDF 保留数公式) | $\lceil \rho_{\mathrm{keep}} |\mathcal{S}_{\mathrm{act}}| \rceil$ | $n_{\mathrm{keep}} = \max(1, \operatorname{round}(\rho_{\mathrm{keep}} |\mathcal{S}_{\mathrm{act}}|))$，说明 Python `round()` 转整型语义 | `select_tfidf_slots` L313 (`max(1, int(round(active.numel() * top_t_ratio)))`) |
| **Major 3** (配置文件来源) | 仅标注 `config/v6_6_config.json` | 明确指出 `h1_1_kaggle_run.py` 实际优先读取 `config/v6_3_config.json` / `DEFAULT_CONFIG` (`6.3`)，与归档 `config/v6_6_config.json` (`6.6`) 超参数完全一致 | `h1_1_kaggle_run.py` L57 + `diff -u v6_3_config.json v6_6_config.json` |
| **Minor 4** (`EpisodicEntry` 字段) | 称 `EpisodicEntry` 存储 8 个字段 | 明确为 `key_id`、8 个核心内容与状态字段，外加 2 个辅助来源追踪集合（`true_fact_ids`, `true_kinds`） | `EpisodicEntry` L188–199 |
| **Minor 5** (架构图定位) | 将 RSC Gate 画为独立方框 | 明确为 `Fast Episodic Buffer (embedded RSC gate) -> Graduation -> Archive Replay -> Sparse KV Memory` | `UnifiedGateBuffer` 包含 `tick/observe` 与 RSC 逻辑 |

---

## D. 编译与冻结检查
- **编译验证**：在 `/tmp/test_kais_p5_2_fix` 联合 Section 1–4 执行 `pdflatex + bibtex + pdflatex + pdflatex` 编译成功，仅存在预期的向前引用（`sec:theory`, `sec:setup`），无新警告或错误。
- **v6.6 冻结检查**：`git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 `0` 行。
