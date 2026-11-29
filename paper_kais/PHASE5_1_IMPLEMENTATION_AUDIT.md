# Phase 5.1 Implementation Cross-Audit Report (`kais-submission`)

## A. 工作区和版本信息
- **Git 仓库路径**: `/working_dir/c_88578b026e4bb3f4/autoresearch_dual_memory_cl`
- **当前分支**: `kais-submission`
- **审计基础 commit**: `aa03338f7fff41e1b79750f1666346e3c6063605` (`aa03338`)
- **工作区状态**: 干净；`kais-submission` 尚未推送至远程，所有核验以本地 Git 对象与文件为准
- **v6.6 冻结文件完整性**: `git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 0 行，原始 `v6.6` 完全未动

---

## B. 逐节审计（§3.1 – §3.6）

- **§3.1 Continual Fact Acquisition Problem**: 明确限定冻结主干 $\theta_0$ 与非冲突增量事实；修订后明确区分了每步的事实到达/准入阶段、周期巩固阶段与检查点评估阶段，未扩大成开放世界矛盾知识消解。
- **§3.2 Stream and Task Formulation**: 核对 `kaggle_run/h1_1_kaggle_run.py::build_independent_cohort_stream` (L387–430) 与 `config/v6_6_config.json` (L30–55)：Core ($80, k=5, \Delta \in [45,105]$, early `<32`, mid `32..55`, late `56..79`)、Burst ($80, k=5, \Delta \in [1,4]$)、Stale ($80, k=5, \Delta \in [480,560]$)、One-off ($160, k=1$) 与 $T=2500$ 全部精确一致。修订后明确区分了 (1) 主实验 5-seed 流、(2) 3-seed 探索性迁移流、(3) 仅门控的 6-Scenario 合成压力模拟（含 Scenario C $\Delta \in [8,18]$）。
- **§3.3 Fast Episodic Memory**: 核对 `EpisodicEntry` (L188–199) 与 `UnifiedGateBuffer` (L202–277)：数据结构、触发条件与淘汰规则均与代码一致；原稿遗漏了“$\mathcal{B}_t$ 仅用于训练期准入缓冲，不参与推理时检索”以及 `tick -> observe -> sleep_cycle` 调用顺序，已补充。
- **§3.4 Sparse Parametric Memory**: 核对 `SparseKeyValueMemoryLayer` (L279–328) 与 `inject_sparse_memory_layers` (L344–360)：$M=2048$、$\mathcal{L}=\{\lfloor 0.5L\rfloor, \lfloor 0.75L\rfloor\}$、top-8 路由与 `strict_sparse_adam_step` 均一致；修订后明确区分稀疏存储、稀疏检索、稀疏梯度/矩掩码更新与主干参数冻结。
- **§3.5 Training Objective vs. Retention and Evaluation Metrics**: 原稿仅列出了评估指标而未写明训练损失函数，容易被误解为直接优化 F1；修订后明确区分 (1) 答案掩码自回归交叉熵训练目标（`make_answer_masked_batch` L431–445）、(2) 测试期 F1/Acc 评估指标（`evaluate_qa_f1`, `evaluate_arc_seq_loglik`）、(3) 事后衍生指标（$\mathrm{BWT}_{\mathrm{early}}$、配对 $t$ 检验、Holm 校正）。
- **§3.6 Problem Assumptions and Notation**: **发现 1 处符号冲突**：原稿同时用 $k$ 表示事实重复次数（$k=5, k=1$）与稀疏路由 `top-k=8`。已将稀疏路由重命名为 $k_{\mathrm{top}}=8$，并在 `tab:notation` 补全 $\theta_0, \Phi, N, \mathcal{E}_t, k_{\mathrm{top}}$，标注 $\tau_f, \tau_s, \eta, \theta_{\mathrm{cons}}$ 将在第 4 节定义。

---

## C. 公式与数学定义实现映射表

| 公式 / 数学定义 | 数学含义 | 对应代码 | 代码位置 | 配置依据 | 一致性分类 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $f_{\theta_0}, \Phi = \{\mathbf{V}_\ell\}_{\ell\in\mathcal{L}}$ | 冻结主干与稀疏值参数 | `inject_sparse_memory_layers` | `h1_1_kaggle_run.py` L344–360 | `sparse_memory.layer_fractions=[0.5, 0.75]` | **Directly implemented** |
| $\mathcal{E}_t = [(r_i, \mathrm{id}_i, q_i, a_i)]$ | 第 $t$ 步到达事件列表 | `step_events[st].append(...)` | `h1_1_kaggle_run.py` L407–424 | `stream.horizon_T=2500` | **Directly implemented** |
| Core / Burst / Stale / One-off 参数 | 四类流数量与间隔分布 | `build_independent_cohort_stream` | `h1_1_kaggle_run.py` L387–428 | `config/v6_6_config.json` L39–54 | **Experimental definition** |
| $\mathcal{B}_t = \{e_{\mathrm{id}}\}$ 与 8 字段元组 | 快速情景缓冲数据结构 | `EpisodicEntry` / `UnifiedGateBuffer` | `h1_1_kaggle_run.py` L187–209 | — | **Directly implemented** |
| $\mathbf{K}_\ell, \mathbf{V}_\ell \in \mathbb{R}^{M\times d}, \mathcal{A}_\ell$ | 固定随机键、可训练值与活跃掩码 | `SparseKeyValueMemoryLayer` & `strict_sparse_adam_step` | `h1_1_kaggle_run.py` L70–89, L279–314 | `num_slots=2048`, `top_k=8` | **Directly implemented** |
| 答案掩码交叉熵损失 | 仅在答案 token 上计算自回归损失 | `make_answer_masked_batch` | `h1_1_kaggle_run.py` L431–445, L476 | — | **Formal abstraction**（正文中抽象描述） |
| $\mathrm{BWT}_{\mathrm{early}} = \mathrm{F1}_{\mathrm{early}}(2500) - \mathrm{F1}_{\mathrm{early}}(600)$ | 早期队列后向迁移 | `summary["bwt_early_600_to_2500"]` | `h1_1_kaggle_run.py` L596 | `eval_checkpoints=[600..2500]` | **Directly implemented** |
| 三条假设 (i)–(iii) | 冻结主干、非冲突增量事实、离散步长 | 训练配置与数据集设计 | `h1_1_kaggle_run.py` L345–346, L370 | `v6_6_config.json` | **Assumption** |

---

## D–F. 发现的问题汇总（数学定义、实验分布、评估目标）
- **Critical**: 无（0 项）。
- **Major（共 3 项，已全部最小必要修复）**:
  1. **符号冲突**：重复次数 $k$ 与 `top-k=8` 共用符号 $k$ $\rightarrow$ 稀疏路由改为 $k_{\mathrm{top}}=8$。
  2. **训练目标与评估指标未显式分离**：§3.5 原只列评估指标未说明交叉熵训练目标 $\rightarrow$ 已拆分为训练目标、测试期指标、事后指标三层。
  3. **$\mathcal{B}_t$ 推理期角色未明确**：未明言不参与推理检索 $\rightarrow$ 已明确声明 $\mathcal{B}_t$ 仅用于训练期准入，不参与推理检索。
- **Minor（共 2 项，已修复）**:
  1. §3.2 显式拆分主实验 5-seed 流、探索性 3-seed 流与仅门控合成压力模拟；
  2. §3.4 显式区分稀疏存储、稀疏检索、稀疏梯度/矩掩码与主干冻结，并补全 `tab:notation`。

---

## G–H. 最终审计结论
**结论：PASS（已完成上述最小必要修复并通过独立编译检查，可进入 Phase 5.2）**。
**依据**：所有数学定义与 `h1_1_kaggle_run.py` / `v6_6_config.json` 实现逐行核对一致；符号冲突、训练目标区分与流范围界定已修正；`v6.6` 冻结文件 0 修改。
