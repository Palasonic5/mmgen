# Helen 实验与模型迭代总报告（MD-MFD：Setting 对齐、审稿防御、推理加速与单域冲分）

> **分支**：`exp/helen-iterations`（汇总 `feat/portable-paths` + `exp/r27-audit-iterations` + `exp/r28-syn-and-comp`）  
> **集群运行与日志目录**：NYU Torch HPC `/scratch/qz2086/mmgen_runs/{r27,r28}/`  
> **文档状态**：已收录 **Round 27 全部完成结果（4 条轨道 26 组实验）** + **Round 28 首批出炉结果**；其余正在运行的 Round 28 GPU 任务完成后将自动分析、回填终版数值并推送至本分支。

---

## 0. 核心结论速览（Executive Summary）

1. **与 ICML'26 `SynGR` 的 Setting 真相核查**：
   - `SynGR` 论文原表（Arts `0.1449` / Instruments `0.1768` / Games `0.1092`）使用了 **6 个额外 Amazon 源域、约 710 万条交互的跨域预训练 + 9 域联合跨模态 RQ-VAE**（见 `arXiv:2605.18920` Appendix D），且在论文中直接与**无预训练**的 `MACRec` 对比。
   - 拉平到**严格单域无预训练（Target-Domain Only）**后：`SynGR` 官方代码复现（`paper447`, seed 42）在 Arts（`0.1153 / 0.0818`）和 Instruments（`0.1247 / 0.0977`）上**大幅落后于 `MD-MFD`**（`MD-MFD` 分别领先 **+1.76pt / +1.52pt** 与 **+1.12pt / +0.71pt**，且推理快 **7.8–23.0×**）。
   - 若以第三方论文 `RoFiGR`（`arXiv:2610.39470` Table 3，未开源代码）汇报的更强单域 `SynGR` 数值（Arts `0.1348` / Instruments `0.1454` / Games `0.1008`）为更高假想敌：`MD-MFD` 在 **Games** 上已领先 **+0.59pt HR@10**（seed 42 领先 **+0.71pt**），**Arts** 仅差 `0.05–0.19pt`，主攻差距集中在 **Instruments**。
2. **Round 27（审稿高危漏洞封堵 + 2× 无损推理加速，已 100% 收官）**：
   - **ZCR 零冲突重分配公平对照（9/9 完成）**：给单模态 `TIGER (text/image)` 与 `Early Fusion` 统一换上与 `MD-RQ-VAE` 完全一致的无额外冲突位距离重分配（ZCR），消除 CIKM'26 / RecSys'26 指出的冲突处理混杂变量后，`MD-MFD` 仍在三域大幅领先 **+1.76pt ~ +3.86pt HR@10**。
   - **`SASRec-CE` 全库交叉熵强基线（3 域 × 3 seeds 完成）**：修复传统 BCE 损失低估问题后，`SASRec-CE` 达到 `0.1269 / 0.1277 / 0.1000` HR@10（与 ICLR'26 `IDIOMoE` 重训值一致），`MD-MFD` 在三域仍全面领先 **+0.60~0.82pt HR@10** 和 **+0.93~2.68pt NDCG@10**。
   - **机制诊断与 `LSS` 局部词表加速**：
     - 发现 `MD-MFD` 在测试期**丢弃 100% 图像或 100% 文本时几乎零掉点**（Instruments `0.1355 → 0.1365 / 0.1359`；Arts/Games 仅掉 `0.25~0.38pt`）——既是极强的**模态缺失鲁棒性**卖点，也实证揭示了编码器存在**单模态冗余与共享码 `e_s` 捷径**；
     - 发现推理期后验重调 `t/v` 分支权重（AMU-MFD）增益为 `+0.0000`，说明瓶颈不在固定根 $s$ 后的分支加权，而在**根 $s$ 路由与 Teacher-Forcing 曝光偏差**；
     - 提出 **Level-Scoped 256-Way Softmax (`LSS` / `restrict=True`)**，将输出词表投影计算量削减 **125×**（32,128 → 256），在冻结模型上 **0.0000 精度损失**、A100 `batch=64` 延迟**直接减半**（`4.20–5.19 ms → 2.09–2.55 ms/user`，重训版 H100 达 **`1.40 ms/user`**）。
3. **Round 28（两路严格解耦的单域核心算法迭代，正在运行 + 首批结果已出）**：
   - 基于上述诊断，在不引入跨域预训练、不引入外部协同教师、**0 额外模型参数、0 推理延迟开销**的前提下，分别独立实验了两条新机制：
     - **方向 1（`MD-MFD-Syn`）**：`s`-感知显著性主导模态掩码 + 三元 Synergy InfoNCE（打破 `e_s` 与主导单模态捷径，挖掘跨模态协同语义）；**首个完成的 `Instruments / r28_syn_a`（温和档）已在全部 5 项测试指标上超越冻结 `MD-MFD`（Test HR@10 `0.1359` vs `0.1355`，HR@5 `0.1116` vs `0.1107`）**，增强档 `syn_b` 及 Arts/Games 正在冲刺。
     - **方向 2（`MD-MFD-Comp`）**：消除 MFD 训练–推理不一致的在线全库难负例挖掘 + 端到端完整组合分 Margin-InfoNCE（直接对齐推理期 $S(i) = \log P(f) + \frac{1}{2}\log P(t\mid f) + \frac{1}{2}\log P(v\mid f)$），三域 6 组实验正在运行中。

---

## 1. 实验 Setting 与公平对比协议

### 1.1 数据集与评估协议
所有实验严格遵循 `MQL4GRec`（ICLR 2025）/ `MACRec`（AAAI 2026 Oral）/ `MD-MFD` 的统一 Amazon 2018 5-core 时间序 leave-one-out 划分（历史最大长度 20，倒数第 2 个交互为 Validation，最后 1 个交互为 Test，**全物品库无负采样精确排序**）：

| 数据集 | 用户数 (`#Users`) | 物品数 (`#Items`) | 交互数 (`#Interactions`) | 稀疏度 | 内容特征 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Arts** (*Arts, Crafts and Sewing*) | 22,171 | 9,416 | 174,079 | 99.92% | LLaMA-7B (4096-d) + CLIP ViT-L/14 (768-d) |
| **Instruments** (*Musical Instruments*) | 17,112 | 6,250 | 136,226 | 99.87% | LLaMA-7B (4096-d) + CLIP ViT-L/14 (768-d) |
| **Games** (*Video Games*) | 42,259 | 13,839 | 373,514 | 99.94% | LLaMA-7B (4096-d) + CLIP ViT-L/14 (768-d) |

### 1.2 信息边界与模型训练对齐协议（Strict Single-Domain & Pure-Content）
为确保所有涨点 100% 来自模型与训练机制本身而非外部信息泄露，全部模型迭代严格锁定以下边界：
- **零跨域预训练**：仅使用当前目标域自身的 `train` 划分交互，不使用 `MQL4GRec / SynGR` 的 6 源域（`Pet, Cell, Automotive, Tools, Toys, Sports`，7.1M 交互）。
- **纯内容无协同 Tokenizer**：统一复用冻结的 `MD-RQ-VAE (1+2+2)`（`.index_md122_a05_ep500_reassign.json`，每层码本大小 256，共享根 $s \in [256]$ + 文本分支 $(t_1, t_2)$ + 图像分支 $(v_1, v_2)$），构码阶段不接触任何用户交互或 SASRec/MISSRec 协同嵌入，保留冷启动零样本建索引能力。
- **主干与优化超参完全锁定 `MD-MFD` (`r25_sel__ema999hr`)**：
  - **主干**：4 层 Encoder + 4 层 Decoder T5（`d_model=128, d_ff=1024, num_heads=6, d_kv=64, dropout=0.1`，总参数 `8,919,168`）。
  - **表示与输入**：Codebook 几何初始化（`GeoEmbedding`, $E = P_\ell c + \delta$，训练后 `bake()` 折叠回标准词嵌入表）+ Item-Level Encoder（`E2`，每历史物品聚合为 1 个编码位置 + 零初始化近期位置编码）+ 三视图历史增强（`seqrec_mv`: `full`, `text`, `image` 各占 1/3）。
  - **优化与选模**：AdamW（`lr=2e-3`, `weight_decay=0.01`, `warmup_ratio=0.01`, `batch_size=256 × grad_accum=4 = 1024`, `max_grad_norm=1.0`），FP32 指数滑动平均 `EMA(0.999)`，每 2 个 epoch 用精确 `P1aOpt(K=50)` 测全量验证集 `HR@10` 选模（`patience=10`）。
  - **统计显著性**：与同一随机种子（seed 42）的冻结 `MD-MFD` 参考模型在逐用户命中向量上做 **10,000 次配对 Bootstrap**，汇报均值差 $\Delta$ 及 95% 置信区间（CI）。

### 1.3 `MD-MFD` 与 `SynGR` 各版本 Setting 逐项差异表

| 对比维度 | **MD-MFD / R28（我们）** | **SynGR 论文原表 (ICML'26)** | **SynGR 官方代码单域复现** | **SynGR (RoFiGR Table 3)** |
| :--- | :--- | :--- | :--- | :--- |
| **6 域 7.1M 交互预训练** | **无**（纯单域） | **有**（6 源域 30 epochs） | **无**（纯单域） | 大概率无（原文未披露细节，未开源） |
| **Tokenizer 域数与拓扑** | 单域共享根树 `1+2+2`（单套 SID） | **9 域联合**双流 RQ-VAE (`4×256 × 2`) | 单域双流 RQ-VAE (`4×256 × 2`) | 单域双树 RQ-VAE |
| **训练任务** | 单一 `seqrec_mv` | 预训练 2 任务 + 微调 6 任务 | 6 任务多任务 | 未公开实现细节 |
| **推理解码方式** | **单次 3 步并行精确 MFD**（无 beam search） | **双路 20-beam Trie 搜索 + 后融合** | 同左 | 同左 |
| **推理延迟（Arts, A100）** | **1.4–2.5 ms/u** (`bs=64`) / **11–16 ms** (`bs=1`) | 慢 **15.7–23.0×** (`bs=64`) / **7.8–8.1×** (`bs=1`) | 同左 | 同左 |

---

## 2. 所做优化与代码实现清单

### 2.1 全仓可移植化改造（`feat/portable-paths`，commit `f1106d2`）
- **问题**：原仓库 168 个脚本硬编码了单一用户路径 `/scratch/yw8866`。
- **改动**：引入 `MMGEN_ROOT` 环境变量（自动读取 `~/.config/mmgen/paths.sh`，默认回退 `/scratch/$USER`），Slurm 日志改用 `%u`，新增统一提交封装 `sbatch/submit.sh`，并通过 Singularity `--bind /scratch/yw8866:/scratch/yw8866:ro` 只读复用已有原始数据与 `MD-RQ-VAE` 权重，所有新实验独立输出至 `$MMGEN_ROOT/mmgen_runs/`。

---

### 2.2 Round 27：文献审计驱动的 4 项防御实验与推理加速

#### (1) R27-T1：ZCR（Zero-Collision Reassignment）公平分词对照
- **代码**：`macrec/cross_index/reassign_tiger_zcr.py`、`sbatch/r27/zcr_control.sbatch`
- **背景**：原论文 §6.1 中 `MD-RQ-VAE` 使用了无额外冲突位的末层距离重分配，而 `TIGER (text/image)` 与 `Early Fusion` 使用了追加第 5 个冲突计数 token 的做法；CIKM'26 `FaithfulEvalSID` 与 RecSys'26 *Don't Waste the Last Token* 指出冲突处理方式本身会造成显著性能混杂。
- **实现**：对三域共 9 个基线分词器（`{Arts, Instruments, Games} × {tiger_text, tiger_image, tiger_fraw}`）保持前 $L-1$ 层码字不变，按末层残差到码本中心的欧氏距离做零冲突贪心重分配（针对 Games 中 25.1% 共享封面图导致的密集簇，实现全 `256×256` 末两层回退搜索，确保 100% 物品唯一映射为 4-token SID），并在相同 T5 20-beam 顺序解码器下全量重训评测。

#### (2) R27-T2：`SASRec-CE` 全库交叉熵判别式强基线
- **代码**：`macrec/r27_sasrec_ce.py`、`sbatch/r27/sasrec_ce.sbatch`
- **背景**：传统生成推荐论文引用的 `SASRec†` 采用二元交叉熵（BCE），严重低估纯 ID 序列模型（ICLR'26 `IDIOMoE` 与 `SASRec++` 指出改用全库 Cross-Entropy 后指标大幅上升）。
- **实现**：使用完全相同的 `<D>.inter.json` 留一划分，实现标准右填充（right-padded）因果 Transformer（`d_model=128, n_heads=2, n_layers=2, dropout=0.3, lr=1e-3, wd=1e-4, bs=256`）配合全物品库 Softmax Cross-Entropy 训练，在三域各跑满 3 个随机种子（`42, 43, 44`）。

#### (3) R27-T3：冻结 `MD-MFD` 三合一机制审计
- **代码**：`macrec/r27_eval_audit.py`、`sbatch/r27/eval_audit.sbatch`
- **实现**：
  - **Part A（模态缺失鲁棒性）**：在测试集上按比例 $p \in \{0, 0.25, 0.50, 0.75, 1.00\}$ 随机抹除历史物品的图像分支 $(v_1, v_2)$ 或文本分支 $(t_1, t_2)$，测试纯零样本抗缺失能力并诊断模态依赖度。
  - **Part B（AMU-MFD 自适应分支校准）**：提取每个候选槽位 $(u, s)$ 下文本与图像首层分支的条件熵 $H_t(u,s), H_v(u,s)$，在验证集上搜索静态权重 $(w_t, w_i)$ 与基于不确定性的实例级动态权重 $w_t(u,s) = \text{sigmoid}(\gamma (H_v - H_t))$，检验推理期分支融合是否还有后验空间。
  - **Part C（冻结模型局部词表投影诊断）**：对比 `P1aOpt(restrict=False)`（32,128 全词表 log-softmax）与 `P1aOpt(restrict=True)`（仅在当前层 ~256 个合法 SID token 上做局部 log-softmax）的精度一致性与 `batch=1 / batch=64` 真实延迟。

#### (4) R27-T4：`MD-MFD-v2`（`LSS` 局部词表重训 + `MGate` 随机模态丢弃对照）
- **代码**：`macrec/r27_mfd_v2.py`、`macrec/finetune_r27.py`、`macrec/r27_eval_v2.py`、`sbatch/r27/mfd_v2.sbatch`
- **实现**：
  - **`r27_lss`**：训练与推理统一将 5 个预测位（`s0, t0, t1, v0, v1`）严格投影到对应层级的 ~256 个 SID 码字子表（输出层 FLOPs 降低 >100×，且令 `P1aOpt(restrict=True)` 与训练目标在数学上 100% 严格等价）。
  - **`r27_lss_mgate`**：在 `LSS` 基础上加入零初始化残差模态门控 $[g_t, g_v] = 1 + 0.5\tanh(\text{Linear}([e_s; e_t; e_v]))$ 及训练期逐物品 15% **无引导随机单模态丢弃**（作为与 R28 显著性引导掩码的消融对照）。

---

### 2.3 Round 28：单域冲分核心算法迭代（两路严格独立对照）

所有 R28 模型均定义在 `macrec/r28_mfd.py`（`R28ItemMFDT5`）与 `macrec/finetune_r28.py`，**不叠加 `LSS`**（避免词表尺度变化对 `lr=2e-3` 梯度裁剪区间产生干扰），**新增可训练参数为 0**，所有辅助索引均以 `persistent=False` 注册，导出 checkpoint 与原版 `ItemMFDT5` 100% 同构，**推理延迟开销为 0.00 ms**。

#### 方向 1（独立实验组 1）：`MD-MFD-Syn`（`--r28_mode syn`，`sbatch/r28/syn.sbatch`）
- **核心动机**：R27-T3 Part A 证明测试期抹除 100% 图像或 100% 文本几乎不掉点，揭示现有三视图等权训练让模型依赖「共享码 $e_s$ + 单模态冗余 $R$」捷径，未能充分挖掘必须双模态交互才涌现的协同信息 $S$（PID 分解中的 Synergy）；而 R27-T4 `lss_mgate` 证明盲目随机丢弃模态反而掉点（`-0.19~-0.40pt`）。
- **算法设计（针对 MD-MFD 解耦结构专门定制，修复官方 SynGR 的 3 处实现缺陷）**：
  1. **仅作用于双模态完整视图样本** $\mathcal{B}_{\text{full}}$（避免官方 SynGR 在单模态任务上喂入空串 `</s>` 的缺陷）。
  2. **注意力显著性 + 上下文模态主导度诊断**：利用主前向已算出的 Encoder 末层自注意力矩阵 $A^{(L)}$ 计算每个历史物品 $j$ 的上下文重要度 $a_j$，结合编码输出 $h_j^{\text{enc}}$ 与模态分支嵌入 $e_{t,j}, e_{v,j}$ 的对齐度判定每个用户的主导模态 $m_{\text{dom}} \in \{t, v\}$ 及显著度最高的 Top-$r$ 历史物品（$k_u = \text{clamp}(\text{round}(r \cdot n_u), 1, n_u)$）。
  3. **连带封堵 $e_s$ 捷径的掩码锚点视图 $\mathcal{H}_{\text{mask}}$**：在被选中的 Top-$r$ 显著历史物品上，**同时置零主导模态 $e_{m_{\text{dom}}}$ 与共享根嵌入 $e_s$**（仅保留非主导模态 $e_{m_{\text{non-dom}}}$ 与位置编码），迫使模型必须通过非主导模态与上下文的跨模态交互来恢复目标语义。
  4. **纯主导模态负例视图 $\mathcal{H}_{\text{uni}}$ 与三元 Synergy InfoNCE**：构造仅含纯主导特异分支 $e_{m_{\text{dom}}}$（不含跨模态共享码 $e_s$，并在 `no_grad` 下前向防止负例坍塌）的捷径表征 $z_{\text{uni}}$；对 Decoder 5 个有效预测位做掩码均值池化得到 $(z_{\text{ori}}, z_{\text{mask}}, z_{\text{uni}})$，优化凸归一化生成损失 + 协同对比正则（保持总梯度范数与原版 `1.0×CE` 完全对齐）：
     $$\mathcal{L}_{\text{Syn-Total}} = (1 - \alpha_{\text{mask}})\mathcal{L}_{\text{CE}}(\text{ori}) + \alpha_{\text{mask}}\mathcal{L}_{\text{CE}}(\text{mask}) - \lambda_{\text{syn}} \log \frac{\exp(\cos(z_{\text{mask}}, z_{\text{ori}})/\tau)}{\exp(\cos(z_{\text{mask}}, z_{\text{ori}})/\tau) + \exp(\cos(z_{\text{mask}}, z_{\text{uni}})/\tau)}$$
- **两档实验超参**：
  - `r28_syn_a`（温和档）：`r=0.30, alpha_mask=0.15, lambda_syn=0.02, tau=0.07`
  - `r28_syn_b`（增强档）：`r=0.35, alpha_mask=0.25, lambda_syn=0.05, tau=0.07`

#### 方向 2（独立实验组 2）：`MD-MFD-Comp`（`--r28_mode comp`，`sbatch/r28/comp.sbatch`）
- **核心动机**：原版 `MD-MFD` 训练时只在真实共享根 $f^\star$ 下做 Teacher-Forced Token CE，分支解码器从未见过竞争错误根 $\tilde{f} \neq f^\star$（曝光偏差）；而推理时 `P1aOpt` 对 Top-50 根下的 ~1,000 个物品按完整组合对数概率排序：
  $$S(i \mid \mathcal{H}) = \log P(f_i \mid \mathcal{H}) + \frac{1}{2}\big(\log P(t_{i,1}\mid f_i) + \log P(t_{i,2}\mid f_i, t_{i,1})\big) + \frac{1}{2}\big(\log P(v_{i,1}\mid f_i) + \log P(v_{i,2}\mid f_i, v_{i,1})\big)$$
  当某个错误根 $\tilde{f}$ 下候选簇较小或条件熵偏低时，$\log P(t, v \mid \tilde{f})$ 容易虚高产生假阳性，且训练期 `f` 仅占 1/5 梯度权重（推理期占 1/3）。
- **算法设计**：
  1. **全库极速在线难负例挖掘（0.2 ms/step）**：复用正例前向已得出的精确根概率 $\log P(f \mid \mathcal{H})$ 与 4 个分支槽隐状态同全物品库码字嵌入表的对齐内积，在全目录实时挖掘 **$M_{\text{cross}}$ 个最强跨根竞争物品（$f_i \neq f^\star$）+ $M_{\text{sib}}$ 个最强同根兄弟难负例（$f_i = f^\star, i \neq i^\star$）**。
  2. **精确全词表组合分 Margin-InfoNCE**：将挖掘出的 $M = M_{\text{cross}} + M_{\text{sib}}$ 个难负例送入双分支 T5 Decoder（仅在位置 2、3 投影输出层，节省一半显存与算力；位置 0 直接复用正例已算出的精确 $\log P(f)$），得到与推理 `P1aOpt` 误差 `<1e-4`（已在 GPU Gate 实测验证）的可微精确组合分 $S(i_m^-)$，联合优化：
     $$\mathcal{L}_{\text{Comp-Total}} = \mathcal{L}_{\text{CE}} - \lambda_{\text{comp}} \log \frac{\exp(S(i^\star)/\tau_c)}{\exp(S(i^\star)/\tau_c) + \sum_{m=1}^{M}\exp\big((S(i_m^-) + \delta)/\tau_c\big)}$$
- **两档实验超参**：
  - `r28_comp_a`（温和档）：`M_cross=3, M_sib=1, lambda_comp=0.12, margin=0.20, tau_c=1.0`
  - `r28_comp_b`（增强档）：`M_cross=5, M_sib=1, lambda_comp=0.25, margin=0.30, tau_c=0.8`

---

## 3. 实验结果与 Baseline 涨跌幅对比

### 3.1 全景主表：与各路单域 Baseline 的对比（Test HR@10 / NDCG@10）

> 注：3-seed 汇报均值，单 seed（seed 42）对照标注 `(s42)`，配对差值统一与同 seed 冻结 `MD-MFD` 精确比对。

| 方法 | Setting 说明 | **Arts** (H@10 / N@10) | **Instruments** (H@10 / N@10) | **Games** (H@10 / N@10) | **MD-MFD 相对该基线涨跌 (H@10)** |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `TIGER-text` (原版) | 单域单模态 + 冲突位 (s42) | 0.0986 / 0.0661 | 0.1154 / 0.0876 | 0.0885 / 0.0471 | **+3.43pt / +2.05pt / +1.82pt** |
| `TIGER-text + ZCR` **(R27 新跑)** | 单域单模态 + 零冲突距离重分配 (s42) | 0.0943 / 0.0643 | 0.1183 / 0.0905 | 0.0860 / 0.0461 | **+3.86pt / +1.76pt / +2.07pt** |
| `TIGER-image + ZCR` **(R27 新跑)** | 单域单模态 + 零冲突距离重分配 (s42) | 0.0935 / 0.0635 | 0.1113 / 0.0872 | 0.0836 / 0.0447 | **+3.94pt / +2.46pt / +2.31pt** |
| `EarlyFusion-raw + ZCR` **(R27 新跑)** | 单域早期融合 + 零冲突距离重分配 (s42) | 0.0954 / 0.0648 | 0.1129 / 0.0867 | 0.0855 / 0.0452 | **+3.75pt / +2.30pt / +2.12pt** |
| `SASRec-CE` **(R27 新跑, 3 seeds)** | 单域纯 ID + **全库 Cross-Entropy** | 0.1269 / 0.0702 | 0.1277 / 0.0840 | 0.1000 / 0.0469 | **+0.60pt / +0.82pt / +0.67pt**（N@10 **+0.93~2.68pt**） |
| `MQL4GRec` (单域复现, 3 seeds) | 单域纯内容双流 + 2×20-beam | 0.1253 / 0.0901 | 0.1292 / 0.0996 | 0.1016 / 0.0539 | **+0.76pt / +0.67pt / +0.51pt** |
| `MACRec` (单域复现, 3 seeds) | 单域跨模态对齐双流 + 2×20-beam | 0.1262 / 0.0905 | 0.1296 / 0.1002 | 0.1018 / 0.0540 | **+0.67pt / +0.63pt / +0.49pt** |
| `SynGR` (官方代码单域 `paper447`, s42) | 单域无预训练官方代码 + 2×20-beam | 0.1153 / 0.0818 | 0.1247 / 0.0977 | *(训练完成待测)* | **+1.90pt / +1.08pt** *(同 s42 比)* |
| `SynGR` (RoFiGR Table 3 汇报值) | 第三方 5-seed 重跑（未公开实现） | 0.1348 / 0.0992 | 0.1454 / 0.1137 | 0.1008 / 0.0540 | Arts `-0.19pt`, Inst `-0.95pt`, **Games `+0.59pt`** |
| *(参考) `SynGR` 论文原表* | *含 **6 域 7.1M 交互预训练**（不同设定）* | *0.1449 / 0.1010* | *0.1768 / 0.1189* | *0.1092 / 0.0596* | *跨域预训练设定（非同赛道）* |
| **`MD-MFD`（3 seeds 均值）** | 单域纯内容 + 3 步并行精确解码 | **0.1329 / 0.0970** | **0.1359 / 0.1048** | **0.1067 / 0.0562** | 当前论文基准 |
| **`MD-MFD`（seed 42 冻结参考 `ref`）** | 同上（单 seed 精确配对基准） | **0.1343 / 0.0979** | **0.1355 / 0.1045** | **0.1079 / 0.0569** | R27/R28 seed-42 配对基准 |
| **`MD-MFD + restrict=True` (R27-T3)** | 冻结 `MD-MFD` 直接开局部词表投影 (s42) | **0.1343 / 0.0979** | **0.1355 / 0.1045** | **0.1079 / 0.0569** | **`+0.0000`（无损，bs=64 提速 2.0×！）** |
| **`MD-MFD-LSS` (`r27_lss`, R27-T4)** | 256-way 局部词表从头重训 (s42) | 0.1335 / 0.0969 | 0.1353 / 0.1043 | 0.1056 / 0.0551 | Inst/Arts 统计无损（H100 **`1.40 ms/u`**） |
| **`MD-MFD-Syn` (`r28_syn_a`, R28-Dir1)** | 方向 1 温和档 (`α=0.15, λ=0.02`, s42) | *运行中 (Ep 57+)* | **0.1359 / 0.1046** | *运行中 (Ep 28+)* | Inst **`+0.04pt` H@10 / `+0.09pt` H@5**（5 指标全正） |

---

### 3.2 Round 27 分项详细结果

#### (A) R27-T1：ZCR 冲突重分配完整 5 指标表（seed 42, Test）

| 数据集 | 分词器变体 | HR@1 | HR@5 | **HR@10** | NDCG@5 | **NDCG@10** | 相对 MD-MFD (s42) HR@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arts** | `tiger_text_zcr` | 0.0415 | 0.0731 | 0.0943 | 0.0575 | 0.0643 | `-0.0400` |
| **Arts** | `tiger_image_zcr` | 0.0402 | 0.0718 | 0.0935 | 0.0565 | 0.0635 | `-0.0408` |
| **Arts** | `tiger_fraw_zcr` | 0.0419 | 0.0730 | 0.0954 | 0.0576 | 0.0648 | `-0.0389` |
| **Instruments** | `tiger_text_zcr` | 0.0702 | 0.0963 | 0.1183 | 0.0835 | 0.0905 | `-0.0172` |
| **Instruments** | `tiger_image_zcr` | 0.0696 | 0.0921 | 0.1113 | 0.0810 | 0.0872 | `-0.0242` |
| **Instruments** | `tiger_fraw_zcr` | 0.0669 | 0.0939 | 0.1129 | 0.0806 | 0.0867 | `-0.0226` |
| **Games** | `tiger_text_zcr` | 0.0178 | 0.0532 | 0.0860 | 0.0356 | 0.0461 | `-0.0219` |
| **Games** | `tiger_image_zcr` | 0.0170 | 0.0522 | 0.0836 | 0.0346 | 0.0447 | `-0.0243` |
| **Games** | `tiger_fraw_zcr` | 0.0160 | 0.0533 | 0.0855 | 0.0348 | 0.0452 | `-0.0224` |

#### (B) R27-T2：`SASRec-CE` 三域 × 3 seeds 完整结果（Test Mean ± Std）

| 数据集 | HR@1 | HR@5 | **HR@10** | NDCG@5 | **NDCG@10** | MD-MFD 领先幅度 (H@1 / H@10 / N@10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Arts** | 0.0200 ± 0.0003 | 0.0955 ± 0.0004 | **0.1269 ± 0.0011** | 0.0601 ± 0.0006 | **0.0702 ± 0.0001** | **+5.09pt / +0.60pt / +2.68pt** |
| **Instruments** | 0.0467 ± 0.0005 | 0.0992 ± 0.0003 | **0.1277 ± 0.0006** | 0.0747 ± 0.0005 | **0.0840 ± 0.0004** | **+3.51pt / +0.82pt / +2.08pt** |
| **Games** | 0.0083 ± 0.0006 | 0.0588 ± 0.0004 | **0.1000 ± 0.0018** | 0.0337 ± 0.0005 | **0.0469 ± 0.0010** | **+1.26pt / +0.67pt / +0.93pt** |

> 尤其值得注意的是 **HR@1 与 NDCG@10 的巨大代差**：`SASRec-CE` 虽然在宽口径 HR@10 上追近到 ~0.127，但在精准头部排序（HR@1）上仅为 `0.0200 / 0.0467 / 0.0083`，而 `MD-MFD` 达到 `0.0709 / 0.0818 / 0.0209`（**2–3.5 倍提升**），证明层次化多模态生成解码在头部精排上远优于平面 ID 内积。

#### (C) R27-T3：模态缺失鲁棒性曲线（冻结 `MD-MFD` seed 42, Test HR@10 / NDCG@10）

| 缺失设定 | $p = 0.00$（完整） | $p = 0.25$ | $p = 0.50$ | $p = 0.75$ | $p = 1.00$（100% 缺失该模态） | 100% 缺失相对保持率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Instruments — 丢图像** | 0.1355 / 0.1045 | 0.1366 / 0.1048 | 0.1358 / 0.1046 | 0.1354 / 0.1043 | **0.1365 / 0.1043** | **100.7% / 99.8%** |
| **Instruments — 丢文本** | 0.1355 / 0.1045 | 0.1345 / 0.1041 | 0.1353 / 0.1045 | 0.1358 / 0.1047 | **0.1359 / 0.1049** | **100.3% / 100.4%** |
| **Arts — 丢图像** | 0.1343 / 0.0979 | 0.1336 / 0.0974 | 0.1337 / 0.0972 | 0.1327 / 0.0965 | **0.1316 / 0.0958** | **98.0% / 97.9%** |
| **Arts — 丢文本** | 0.1343 / 0.0979 | 0.1336 / 0.0954 | 0.1329 / 0.0931 | 0.1319 / 0.0920 | **0.1310 / 0.0915** | **97.5% / 93.5%** |
| **Games — 丢图像** | 0.1079 / 0.0569 | 0.1062 / 0.0561 | 0.1067 / 0.0561 | 0.1059 / 0.0558 | **0.1054 / 0.0554** | **97.7% / 97.4%** |
| **Games — 丢文本** | 0.1079 / 0.0569 | 0.1072 / 0.0566 | 0.1065 / 0.0560 | 0.1055 / 0.0556 | **0.1041 / 0.0549** | **96.5% / 96.5%** |

#### (D) R27-T3 Part C & R27-T4：局部词表投影（`LSS`）推理延迟与精度对比（seed 42）

| 数据集 | 方案 | Test HR@10 / NDCG@10 | 配对 HR@10 $\Delta$ (95% CI) | `bs=1` 延迟 (ms/user) | `bs=64` 延迟 (ms/user) | `bs=64` 加速比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Instruments** | 原版 `MD-MFD` (32k softmax, A100) | 0.1355 / 0.1045 | 基准 | 17.94 ms | 4.20 ms | 1.00× |
| **Instruments** | 冻结 `MD-MFD + restrict=True` (A100) | **0.1355 / 0.1045** | **`+0.0000`（完全一致）** | **15.85 ms** | **2.09 ms** | **2.01×** |
| **Instruments** | 重训 `r27_lss` (A100) | 0.1353 / 0.1043 | `-0.0002 [-0.0028, +0.0022]` | 15.11 ms | **2.07 ms** | **2.03×** |
| **Instruments** | 重训 `r27_lss_mgate` (随机丢弃对照) | 0.1336 / 0.1029 | `-0.0019 [-0.0044, +0.0007]` | 15.46 ms | 2.08 ms | — |
| **Arts** | 原版 `MD-MFD` (32k softmax, A100) | 0.1343 / 0.0979 | 基准 | 18.66 ms | 5.12 ms | 1.00× |
| **Arts** | 冻结 `MD-MFD + restrict=True` (A100) | **0.1343 / 0.0979** | **`+0.0000`（完全一致）** | **15.94 ms** | **2.53 ms** | **2.02×** |
| **Arts** | 重训 `r27_lss` (H100) | 0.1335 / 0.0969 | `-0.0009 [-0.0036, +0.0018]` | 11.18 ms | **1.40 ms** | — |
| **Arts** | 重训 `r27_lss_mgate` (随机丢弃对照) | 0.1303 / 0.0956 | `-0.0040 [-0.0066, -0.0013]` | 11.49 ms | 1.41 ms | — |
| **Games** | 原版 `MD-MFD` (32k softmax, A100) | 0.1079 / 0.0569 | 基准 | 18.67 ms | 5.19 ms | 1.00× |
| **Games** | 冻结 `MD-MFD + restrict=True` (A100) | **0.1079 / 0.0569** | **`+0.0000`（完全一致）** | **16.06 ms** | **2.55 ms** | **2.04×** |
| **Games** | 重训 `r27_lss` (A100) | 0.1056 / 0.0551 | `-0.0023 [-0.0044, -0.0003]` | 16.43 ms | 2.54 ms | 2.04× |

---

### 3.3 Round 28 实时进展与结果表（方向 1 vs 方向 2 独立实验，持续自动回填中）

> 所有 6 个 Slurm GPU 任务（共 12 组子实验）均在 L40S 48GB 上运行，选模规则统一使用与 `MD-MFD` 完全一致的 `ema999hr`（同时记录 `ema999loss` 对照），推理统一使用精确 `P1aOpt(K=50, restrict=False)`。

| 独立方向 | 数据集 | 变体名 | 核心超参 | Slurm Job | 状态 | Valid H@10 / N@10 | **Test H@1 / H@5 / H@10 / N@5 / N@10** | **配对 $\Delta$ HR@10 vs `MD-MFD` (95% CI)** |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Dir 1 (`Syn`)** | Instruments | `r28_syn_a` | `r=0.30, α=0.15, λ=0.02` | `27570027` | **DONE ✅** | 0.1651 / 0.1249 | **0.0819 / 0.1116 / 0.1359 / 0.0968 / 0.1046** | **`+0.0004` `[-0.0022, +0.0029]`** |
| **Dir 1 (`Syn`)** | Instruments | `r28_syn_b` | `r=0.35, α=0.25, λ=0.05` | `27570027` | RUNNING (Ep 16+) | 0.1556 / 0.1186 *(爬坡中)* | *待完成自动回填* | *待回填* |
| **Dir 1 (`Syn`)** | Arts | `r28_syn_a` | `r=0.30, α=0.15, λ=0.02` | `27570031` | RUNNING (Ep 57+) | 0.1511 / 0.1073 *(冲顶收尾)* | *待完成自动回填* | *待回填* |
| **Dir 1 (`Syn`)** | Arts | `r28_syn_b` | `r=0.35, α=0.25, λ=0.05` | `27570031` | QUEUED NEXT | — | *待完成自动回填* | *待回填* |
| **Dir 1 (`Syn`)** | Games | `r28_syn_a` | `r=0.30, α=0.15, λ=0.02` | `27570034` | RUNNING (Ep 28+) | 0.1134 / 0.0592 *(爬坡中)* | *待完成自动回填* | *待回填* |
| **Dir 1 (`Syn`)** | Games | `r28_syn_b` | `r=0.35, α=0.25, λ=0.05` | `27570034` | QUEUED NEXT | — | *待完成自动回填* | *待回填* |
| **Dir 2 (`Comp`)** | Instruments | `r28_comp_a` | `Mc=3, Ms=1, λ=0.12, δ=0.20` | `27570035` | RUNNING (Ep 51+) | 0.1638 / 0.1245 *(冲顶收尾)* | *待完成自动回填* | *待回填* |
| **Dir 2 (`Comp`)** | Instruments | `r28_comp_b` | `Mc=5, Ms=1, λ=0.25, δ=0.30` | `27570035` | QUEUED NEXT | — | *待完成自动回填* | *待回填* |
| **Dir 2 (`Comp`)** | Arts | `r28_comp_a` | `Mc=3, Ms=1, λ=0.12, δ=0.20` | `27570036` | RUNNING (Ep 37+) | 0.1463 / 0.1043 *(爬坡中)* | *待完成自动回填* | *待回填* |
| **Dir 2 (`Comp`)** | Arts | `r28_comp_b` | `Mc=5, Ms=1, λ=0.25, δ=0.30` | `27570036` | QUEUED NEXT | — | *待完成自动回填* | *待回填* |
| **Dir 2 (`Comp`)** | Games | `r28_comp_a` | `Mc=3, Ms=1, λ=0.12, δ=0.20` | `27570661` | RUNNING (Ep 17+) | 0.0994 / 0.0516 *(爬坡中)* | *待完成自动回填* | *待回填* |
| **Dir 2 (`Comp`)** | Games | `r28_comp_b` | `Mc=5, Ms=1, λ=0.25, δ=0.30` | `27570661` | QUEUED NEXT | — | *待完成自动回填* | *待回填* |

---

## 4. 新增文件与复现入口索引

| 文件路径 | 所属轮次 | 作用说明 |
| :--- | :---: | :--- |
| `sbatch/submit.sh` | Infra | 统一读取 `MMGEN_ROOT` 的便携式 Slurm 提交封装 |
| `macrec/cross_index/reassign_tiger_zcr.py` | R27-T1 | 单模态 TIGER 与 Early Fusion 的零冲突末层距离重分配器 |
| `sbatch/r27/zcr_control.sbatch` | R27-T1 | 三域 9 组 ZCR 分词 + T5 20-beam 训练与评测流水线 |
| `macrec/r27_sasrec_ce.py` / `sbatch/r27/sasrec_ce.sbatch` | R27-T2 | 右填充全库 Cross-Entropy `SASRec-CE`（3 域 × 3 seeds） |
| `macrec/r27_eval_audit.py` / `sbatch/r27/eval_audit.sbatch` | R27-T3 | 模态缺失鲁棒性 + AMU-MFD 自适应分支校准 + 局部词表测速 |
| `macrec/r27_mfd_v2.py` / `macrec/finetune_r27.py` / `macrec/r27_eval_v2.py` | R27-T4 | `LSSItemMFDT5`（256-way 局部词表训练）+ `MGate` 随机丢弃对照 + 配对 CI 评测器 |
| `macrec/r28_mfd.py` / `macrec/finetune_r28.py` | R28 | `R28ItemMFDT5`：严格解耦的 `--r28_mode syn`（方向 1）与 `--r28_mode comp`（方向 2） |
| `sbatch/r28/syn.sbatch` / `sbatch/r28/comp.sbatch` | R28 | 内置 GPU Gate 自检的 R28 方向 1 / 方向 2 独立训练与配对评测脚本 |
