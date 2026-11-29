# Phase 4 Independent Audit Report (`kais-submission`)

## A. 工作区核验
- **Git 仓库路径**: `/working_dir/c_88578b026e4bb3f4/autoresearch_dual_memory_cl`
- **当前分支**: `kais-submission`
- **审计前 HEAD commit**: `20d6538dda852cfadee9f52f018ae07449e4fe45` (`20d6538`)
- **目录与文件**: `paper_kais/` 包含 `sec1_title_abstract_intro.tex`、`sec2_related_work.tex`、`references.bib`、`CHANGELOG_KAIS.md`
- **v6.6 冻结文件完整性**: `git diff master -- paper/ data/ config/ README_AUDIT.md` 输出 0 行，原始 `v6.6` 论文与审计包完全未修改。

---

## B. 文献逐项核验表（共 20 条 BibTeX 条目）

| BibTeX Key | 元数据准确性 | 正文描述准确性 | 证据充分性 | 发现的问题 | 建议 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `parisi2019continual` | 准确（*Neural Networks* 113:54–71, 2019, DOI `10.1016/j.neunet.2019.01.012`） | 准确 | 充分（已检索期刊摘要与元数据） | 无 | 保留 |
| `delange2022survey` | 准确（*IEEE TPAMI* 44(7):3366–3385, 2022, DOI `10.1109/TPAMI.2021.3057446`） | 准确 | 充分（已检索 TPAMI/arXiv 元数据） | 无 | 保留 |
| `wang2024clsurvey` | 准确（*IEEE TPAMI* 46(8):5362–5383, 2024, DOI `10.1109/TPAMI.2024.3367329`） | 准确 | 充分（已检索 IEEE/PubMed 元数据） | 无 | 保留 |
| `mcclelland1995cls` | 准确（*Psych. Review* 102(3):419–457, 1995, DOI `10.1037/0033-295X.102.3.419`） | 准确（未将生物类比当作有效性证明） | 充分 | 无 | 保留 |
| `benna2016synaptic` | 准确（*Nature Neuroscience* 19(12):1697–1706, 2016, DOI `10.1038/nn.4401`） | 准确 | 充分 | 无 | 保留 |
| `kirkpatrick2017ewc` | 准确（*PNAS* 114(13):3521–3526, 2017, DOI `10.1073/pnas.1611835114`） | 表 1 原写 `Every batch`/`None` 略过绝对 | 充分 | 表 1 口径偏绝对 | 已改为中性表述 `Not explicitly characterized` |
| `rolnick2019clear` | 准确（*NeurIPS* 32, 2019） | 准确 | 充分（已浏览 arXiv HTML 与 NeurIPS 页面） | 表 1 限制列已明确其为 RL 轨迹方法 | 已微调表 1 描述 |
| `hu2022lora` | 准确（*ICLR*, 2022） | 准确 | 充分（已检索 ICLR 2022 OpenReview 与 arXiv） | 表 1 原写 `Every batch`/`Optional` | 已改为 `Not explicitly characterized` |
| `wang2024memoryllm` | 准确（*ICML*, 2024） | 准确 | 充分（已检索 ICML 2024 与 arXiv:2402.04624） | 表 1 `Random token eviction` 改为 `Random token dropping` 更贴近原文 | 已微调 |
| `wang2025mplus` | 准确（*ICML*, 2025） | 原 §2.3 未说明其保留被驱逐向量至 LTM | 充分（已检索 ICML 2025 与论文精读摘要） | 对 M+ LTM 机制描述不够完整 | 已在 §2.3 补充“将短期池移除向量保存至每层 LTM（至多 150k 向量）” |
| `ren2024ilora` | 准确（arXiv:2402.18865, 2024 预印本） | 准确 | 充分（已检索 arXiv:2402.18865 HTML） | 无 | 保留 |
| `behrouz2024titans` | **原 `.bib` 误标 `year={2024}`**，实际 arXiv:2501.00663 为 2025 公告 | 原正文简化为“surprise + momentum”，遗漏自适应遗忘衰减门与三类变体 | 充分（已检索 arXiv:2501.00663） | 年份偏差 + 机制过度简化 | 已将 `.bib` 修正为 `year={2025}`，并在 §2.3 与表 1 补充 MAC/MAG/MAL 与自适应衰减 |
| `lin2025sparse` | 准确（arXiv:2510.15103, 2025 预印本） | 准确（已核实 89% / 71% / 11% NQ 数据） | 充分（已浏览 arXiv:2510.15103 页面） | 表 1 原写 `None`（未研究回放） | 已改为 `Not explicitly characterized` |
| `pattichis2026memini` | 准确（arXiv:2605.05097, 2026 Workshop 预印本） | 准确（明确标注无实验评估的早期概念设计） | 充分（已检索 arXiv:2605.05097 摘要） | 无 | 保留 |
| `memory2026survey` | 准确（arXiv:2607.25380, 2026 Jul 预印本） | 准确 | 充分（已检索 arXiv:2607.25380 全文片段） | 无 | 保留 |
| `agentcl2026survey` | 准确（arXiv:2610.29357, 2026 Oct 预印本） | 准确 | 充分（已检索 arXiv:2610.29357 全文片段） | 无 | 保留 |
| `qwen2025qwen25` | 准确（arXiv:2412.15115, 2024） | 本阶段未引用（预留第 6 节） | 充分 | sec1+sec2 未引用属预期 | 第 6 阶段引用 |
| `joshi2017triviaqa` | 准确（ACL 2017, pp. 1601–1611） | 本阶段未引用（预留第 6 节） | 充分 | sec1+sec2 未引用属预期 | 第 6 阶段引用 |
| `kwiatkowski2019nq` | 准确（TACL 7:453–466, 2019） | 本阶段未引用（预留第 6 节） | 充分 | sec1+sec2 未引用属预期 | 第 6 阶段引用 |
| `clark2018arc` | 准确（arXiv:1803.05457, 2018） | 本阶段未引用（预留第 6 节） | 充分 | sec1+sec2 未引用属预期 | 第 6 阶段引用 |

---

## C. Related Work 结构评价
- **章节逻辑**：2.1（LLM 持续学习问题定义）→ 2.2（CLS 与多时间尺度巩固）→ 2.3（稀疏与参数化记忆存储）→ 2.4（经验回放与归档保持）→ 2.5（时间门控与选择性准入），层层递进并自然收敛到本文 RSC 动机。
- **重复与跳跃检查**：各节分工清晰，无大段重复介绍；2.5 末尾“None of these mechanisms...”全称否定句存在过度断言风险，已修正为限定于已引用文献的审慎表述。

---

## D. 最近邻 7 项工作逐项深度对比

1. **Sparse Memory Finetuning (`lin2025sparse`)**：解决 LLM 更新新事实时共享参数导致的遗忘问题；在内存层按预训练背景频率筛选高激活槽位更新（将 NQ 遗忘从 89%/71% 降至 11%）；无显式时间间隔带通门控或睡眠归档回放。本文在此基础上加入 RSC 时间准入、严格稀疏 AdamW 矩掩码、归档回放，并检验禁用额外 TF-IDF 剪枝的泛化影响。足够作为最近邻参数记忆对比基线。
2. **Memini (`pattichis2026memini`)**：概念性提出将 Benna–Fusi 快慢耦合变量置于外部有向知识图谱边上实现知识更新与遗忘，但明确声明为无实验评估的 Workshop 概念设计；本文将其离散化为可解析求解的门控 RSC 并在冻结 LLM 稀疏记忆上端到端实证验证。
3. **I-LoRA (`ren2024ilora`)**：解决 PEFT 场景下的灾难性遗忘，利用模式连通性构建快/慢双 LoRA 参数插值与经验回放；面向离散任务序列，未研究基于到达间隔 $\Delta$ 的突发/陈旧噪声过滤。
4. **MemoryLLM (`wang2024memoryllm`)**：在 Transformer 各层潜空间维护固定大小隐藏状态记忆池（约 1B 参数），每块随机丢弃并更新部分记忆 token；超过 20k token 保持能力下降，且无基于时间间隔的准入过滤。
5. **M+ (`wang2025mplus`)**：在 MemoryLLM 基础上将从短期池移除的向量保存至每层长期记忆（LTM，最多 150k 向量）并由协同训练检索器检索，将保持延伸至 160k+ token（使用独立 LoRA 更新与生成）；但管理单位为文本块与向量年龄，未针对到达间隔 $\Delta$ 区分突发与持久事实。
6. **Titans (`behrouz2024titans`)**：将注意力短期记忆与深度神经长时记忆结合（MAC/MAG/MAL 三种变体），在测试时通过基于梯度的惊讶度（surprise）、动量（momentum）和自适应权重衰减遗忘门更新记忆；属于序列级在线神经记忆，并非针对跨时间间隔 $\Delta$ 的带通事实准入。
7. **CLEAR (`rolnick2019clear`)**：面向无任务边界多任务强化学习，结合同策略学习与离线经验回放及行为克隆；不区分输入事实的到达间隔分布，亦非 LLM 稀疏键值记忆。

---

## E. 创新性风险与收敛表述
- **核心风险**：KAIS 审稿人可能认为稀疏键值记忆、Benna–Fusi 双时间尺度与周期回放各自已有先例。
- **收敛定位**：已严格限定创新主张为：(1) 离散命中 RSC 带通门控的解析刻画（`k=2` 解析单峰性 + `k=3..10` 有限数值检查）；(2) 严格等预算下 Gate × Replay 因果交互解耦；(3) 稀疏键-值隔离与禁用 TF-IDF 剪枝的实证机制分析；(4) 3-seed 跨基准/跨模型探索性迁移与双标注审计证据。

---

## F. 发现的问题分级与处理
- **Critical**：无（未发现虚构文献、虚假实验数字或修改 `v6.6` 冻结文件）。
- **Major（共 3 项，已全部最小化修复）**：
  1. `behrouz2024titans` 年份误标 `2024`（`arXiv:2501.00663` 实为 2025）且正文中 Titans 描述过度简化；
  2. `M+` 描述遗漏了其将短期池移除向量保存至可检索 LTM 的核心机制；
  3. §2.5 全称否定句（“None of these mechanisms...”）及 `tab:related_comparison` 中对未研究机制的绝对否定（`None` / `Every batch`）。
- **Minor**：`references.bib` 中有 4 条数据集/模型条目（`qwen2025qwen25`, `joshi2017triviaqa`, `kwiatkowski2019nq`, `clark2018arc`）在 §1–§2 尚未引用，属预留第 6 节正常现象。

---

## G. 最终审计结论
**结论：PASS（已完成全部最小必要修正并通过独立编译回归测试，可批准进入第五阶段）**。
**依据**：所有 20 条参考文献元数据已逐条核实并修正 `behrouz2024titans` 年份；Titans、M+ 与对比表的中性/准确描述已更新；独立临时目录 `/tmp/test_kais_p4_audit` 中 `pdflatex + bibtex` 编译零错误零警告；`v6.6` 冻结文件完全未动。
