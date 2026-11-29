# Phase 5.2 Implementation Cross-Audit Report (`kais-submission`)

## A. 工作区与代码核验
- **分支**: `kais-submission`
- **基准 commit**: `61b75dfa64f8ffb0cf745b80bff9079d1a5f62f0`
- **v6.6 冻结文件**: `git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 `0` 行（未修改）
- **实际读取的代码与配置**:
  - `kaggle_run/h1_1_kaggle_run.py`: L42–89 (`DEFAULT_CONFIG`, `strict_sparse_adam_step`), L187–277 (`EpisodicEntry`, `UnifiedGateBuffer`), L279–360 (`SparseKeyValueMemoryLayer`, `MemoryAugmentedMLPWrapper`, `inject_sparse_memory_layers`), L431–493 (`make_answer_masked_batch`, `train_sleep_exact_steps`), L799–903 (`run_v63_arm`)
  - `config/v6_6_config.json`: L60–90 (`gates.rsc`, `sparse_memory`, `sleep`)

---

## B. 方法组件—公式—代码对应审计表

| Method Component | Mathematical Definition | Actual Implementation | Evidence Location | Status |
| :--- | :--- | :--- | :--- | :--- |
| Overall 4-layer split | Train-time $\mathcal{B}_t \to$ RSC $\to$ Replay $\to \mathbf{V}_\ell$; Inference-time $f_{\theta_0} + \{\mathcal{M}_\ell\}$ | `run_v63_arm` train loop & `evaluate_qa_f1` | `h1_1_kaggle_run.py` L843–884, L121–136 | **Directly implemented** |
| RSC per-step decay (Eq.~\ref{eq:rsc_tick}) | $u_f \leftarrow u_f e^{-1/\tau_f}$, $u_s \leftarrow u_s e^{-1/\tau_s}$ | `UnifiedGateBuffer.tick` ($\tau_f=12, \tau_s=450$) | `h1_1_kaggle_run.py` L210–216; `v6_6_config.json` L62–63 | **Directly implemented** |
| RSC hit update (Eq.~\ref{eq:rsc_hit}) | $u_s \leftarrow u_s^- + \eta(1-u_f^-)(1-u_s^-)$, $u_f \leftarrow 1$, ready if $u_s \ge 0.45$ | `UnifiedGateBuffer.observe` ($\eta=0.22, \theta_{\mathrm{cons}}=0.45$) | `h1_1_kaggle_run.py` L254–261; `v6_6_config.json` L64–65 | **Directly implemented** |
| Fast Episodic Memory & GC | 8-field `EpisodicEntry`; GC if $u_f < 0.015 \land u_s < 0.015$ | `EpisodicEntry` & `UnifiedGateBuffer.sleep_cycle` | `h1_1_kaggle_run.py` L187–199, L263–276 | **Directly implemented** |
| MLP parallel residual (Eq.~\ref{eq:mlp_residual}) | $\mathrm{MLP}_\ell(\mathbf{x}) + 0.25\,\mathcal{M}_\ell(\mathbf{x})$ at $\lfloor 0.5L\rfloor, \lfloor 0.75L\rfloor$ | `MemoryAugmentedMLPWrapper` & `inject_sparse_memory_layers` | `h1_1_kaggle_run.py` L330–360; `v6_6_config.json` L72–78 | **Directly implemented** |
| Sparse cosine routing | Top-$k_{\mathrm{top}}=8$ over $M=2048$ fixed keys, $\tau_{\mathrm{mem}}=12.0$ | `SparseKeyValueMemoryLayer.forward` | `h1_1_kaggle_run.py` L280–285, L316–327 | **Directly implemented** |
| WikiText-2 BG & TF-IDF mask (Eq.~\ref{eq:tfidf_score}) | $c_{\mathrm{batch}}[j] / \mathbf{b}_\ell[j]^{1.15}$, retain top $\lceil \rho_{\mathrm{keep}}|\mathcal{S}_{\mathrm{act}}|\rceil$ | `select_tfidf_slots` & `bg_slot_counts` calibration | `h1_1_kaggle_run.py` L304–314, L827–834; `v6_6_config.json` L79–80 | **Directly implemented** |
| Strict sparse AdamW | Zero inactive grads & `exp_avg`/`exp_avg_sq`; restore inactive $\mathbf{V}_\ell$ | `strict_sparse_adam_step` ($\mathrm{lr}=0.014, \text{wd}=0$, clip $1.0$) | `h1_1_kaggle_run.py` L70–89, L480–485 | **Directly implemented** |
| Sleep-interleaved replay (Eq.~\ref{eq:sleep_steps}) | Every $P=50$, sample $\min(|\mathcal{P}_t|, \max(4, \mathrm{round}(0.30|\mathcal{P}_t|)))$, $\lceil |\mathcal{C}_t|/16\rceil \times 18$ steps | `run_v63_arm` & `train_sleep_exact_steps` | `h1_1_kaggle_run.py` L448–493, L848–868; `v6_6_config.json` L85–89 | **Directly implemented** |
| Control arms (`use_periodic=False`) | Ablation control disables replay or matches budget | `run_v63_arm(use_periodic=False)` / `run_strict_4way_random_arm` | `h1_1_kaggle_run.py` L496–579, L860–861 | **Experimental definition** |

---

## C. 审计发现与处理
- **未发现 `Unsupported` 项**：`sec4_methodology.tex` 中全部公式、超参数与调用顺序均直接对应 `h1_1_kaggle_run.py` 与 `v6_6_config.json`。
- **关键边界确认**：
  1. 严格区分 `tick`（每步衰减）与 `observe`（命中更新），避免将无输入自治模型（Eq. 1）混淆为实际离散更新算法；
  2. 明确声明 `UnifiedGateBuffer` 与 `consolidated_archive` 在推理期**不被查询**；
  3. 明确区分稀疏检索（$k_{\mathrm{top}}=8$）、TF-IDF 槽位掩码（$\rho_{\mathrm{keep}} \in \{0.65, 1.00\}$）、严格梯度/矩掩码（`strict_sparse_adam_step`）与主干冻结（$\theta_0$）；
  4. 明确标注 Section 5（Algorithm & Complexity）与 Section 6（Theoretical Analysis）的向前引用（`\ref{sec:theory}`, `\ref{sec:setup}`）。
- **编译验证**：在 `/tmp/test_kais_p5_2` 联合 `sec1 + sec2 + sec3 + sec4` 执行 `pdflatex + bibtex` 编译通过，仅存在预期的向前引用 `sec:theory` 与 `sec:setup`（将在 Phase 5.4 与 Phase 6 补全），无其他错误或警告。
