# LoopDiT-Lab 研究脉络、关键备忘与渐进实验清单

> 本文档汇总我们在整理 **Loop + DiT** 系统研究框架过程中沉淀的核心思考、讨论备忘、前期实证结论与五波渐进解锁路线，配套全景配置 [configs/experiment_atlas.yaml](../configs/experiment_atlas.yaml) 与交互式研究图谱 [docs/site/index.html](site/index.html)。

---

## 一、自顶向下的研究主线（Q0 → Q5）

标准 DiT 将参数量与计算深度刚性绑定，每个去噪时间步只做一次固定深度的顺序前向；一旦把中间骨干折叠为可反复重访的共享核心，六个研究问题会沿一条自然的逻辑链依次生长：

1. **Q0 · 先立公平标尺（Dual-Community Anchors）**：循环同时改变了参数、算力和有效深度。任何正向宣称都必须同时对照**同宽等算力（12L×384d）**、**同宽等参数（8L×384d）**、**等深窄宽（12L×320d，排除深宽比混淆）**以及**现代稳定主干（RoPE + RMSNorm + SwiGLU + QK-Norm）**。
2. **Q1 · 再定结构与共享粒度（Topology & Sharing）**：网络里哪里该循环、哪些参数该共享？确定前后置非共享缓冲（`Prelude / Coda`）比例，以及是否需要极轻量的逐轮独立归一化（`Per-Visit Norm`）或调制（`adaLN` / 连续轮次条件）。
3. **Q2 · 稳住迭代动力学（State Dynamics）**：同一算子反复作用在隐状态上，如何既不发散过冲、又不遗忘局部空间细节？系统对比残差步长作用域（`sublayer` vs `whole_core`）、零初始化**自适应残差阻尼门控（Adaptive Residual Gate）**与**前置锚点特征重注（Input Reinjection）**。
4. **Q3 · 找对训练与监督信号（Learning Signals）**：如何训练才能让每一轮都在做正向增量细化，而不是只在固定轮数交卷？正面对比训练深度分布、截断反传（`Truncated BPTT`），以及社区分歧最大的三类中间监督：**终点直连（Deep Supervision）**、**深度轨迹插值（LiFT）**与**轮内自蒸馏（ELT ILSD）**。
5. **Q4 · 耦合扩散独有的外层去噪环（Diffusion Coupling）**：扩散模型区别于自回归 LLM 的本质在于外层还套着跨时间步去噪环（$t: 1 \to 0$）。固定单图推理预算下，算力应投给步内循环 $K$ 还是外层步数 $\text{NFE}$？如何按噪声阶段动态分配 $K(t)$、结合 **Loop Guidance**，并实现**自适应动态早停（Adaptive Dynamic Stopping）**？
6. **Q5 · 补齐稀疏容量并迁移至多模态（Capacity & Modality）**：循环省下的参数投给**稀疏专家（Dropless MoE）**能否产生超越改形状的真协同？这套单塔规律放进**多模态双塔（MoT / MoLo 范式）**，按模态解耦循环深度与更新速率时，是否同样成立？

---

## 二、核心讨论备忘（Research Memos）

### 备忘 1：参数共享的隐式正则化与多 Epoch / Scale-up 反转效应（极重要）
- **核心观察**：共享核心权重本身就能起到很强的跨层正则化作用，有效缓解过拟合。在小模型实验中已经观察到：**随着数据重复次数（epochs）的增加，Loop 架构的表现会逐渐追上、甚至反超直接扩大参数量的 Dense 模型**。
- **对 Scaling 与实验设计的直接指导**：
  1. **不能只看早期单 epoch / 低步数 loss 就过早判 Loop 输给 Dense**：当模型 scale 起来、或者在 ImageNet-1K 这类高重复次数（80–400 epochs）及数据受限（data-constrained）场景下训练时，大参数 Dense 更容易先遇到过拟合/泛化平台，而 Loop 的隐式正则优势会随 epoch 数和模型规模逐步显现。
  2. **评测协议必须记录多 Epoch 轨迹**：在 `Q0` 对比 `BASE-D12`、`BASE-TALL-D12` 与循环模型时，必须沿训练步数 / 数据重复次数（如 `20 ep / 40 ep / 80 ep / 160 ep`）持续追踪验证集去噪误差与 FID 曲线，专门观察是否存在 **“Loop 反超扩大参数量 Dense”的交叉点（crossover epoch）**，并在高重复次数下做受控子集/多 epoch 敏感性消融。

### 备忘 2：如何看待 “Fixed-Depth Loop = Reverse MoE”？
- **戳中之处**：如果只看静态账本，MoE 是用参数/显存换 FLOPs，Fixed-Depth Loop 是用 FLOPs 换参数；如果把循环死锁在固定深度且在云端大卡上纯卷静态等算力指标，确实容易吃力不讨好。
- **本质差异与研究护城河**：
  1. **归纳偏置正交**：MoE 扩的是横向查表记忆，Loop 扩的是纵向迭代深度；两者不是互相抵消，而是互补（构成 `Q5` 的 `Loop × MoE` 核心假说）。
  2. **硬件瓶颈反转**：在显存/带宽受限（Memory-Bandwidth Bound）或端侧场景下，重复利用驻留缓存的小权重反而大幅提高算术强度。
  3. **Fixed-Depth 只是起点，动态性才是终点**：必须靠测试时弹性外推（`Q2/Q3`）、按噪声动态分配与早停（`Q4`）以及多模态非对称深度（`Q5`）彻底甩开“静态反向 MoE”的局限。

### 备忘 3：Adaptive Dynamic Stopping（自适应动态早停）
- **为何在 DiT 中极具前景**：没有自回归 LLM 的 KV-Cache 跨步对齐灾难；同时扩散天然存在**跨时间步、跨样本难度、跨空间高频区域**三层巨大异质性。
- **落地路径（落于 `Q4`，依赖 `Q2/Q3` 的 Anytime 底座）**：
  - **前提**：模型不能把步长绑定在总轮数上（如 $\alpha = 1/R$），必须先具备真正的 Anytime 读出能力。
  - **第一步（免训练、低门槛）**：利用我们在 Stage 1 已观察到的不动点收缩现象，以隐状态相对更新量 $\|h_k - h_{k-1}\|/\|h_{k-1}\| < \tau$ 或连续两轮速度场收敛 $\|v_k - v_{k-1}\| < \tau$ 作为停机信号，在 **Sample-level（batch 内已收敛样本提前退出活跃队列）** 上实测**同等平均推理 FLOPs 与墙钟耗时下的真实 FID-50K**。
  - **第二步（可学习）**：若免训练判据已明显推低帕累托前沿，再引入轻量可学习 Halting Head 对比。

### 备忘 4：MoLo（`arXiv:2611.41582`）与多模态非对称双塔（落于 `Q5`）
- ***Mixture of Looped Modalities (MoLo)***（Curvo et al., UvA）在 MoT 按模态解耦参数的基础上，进一步**按模态解耦循环深度网格**，通过 Joint Attention 同步最新状态，在 ~188M 双向流匹配模型上发现：**被生成的目标模态显著受益于多轮循环，而条件模态往往 1 轮（single pass）就足够**。
- **与我们的互补与增量**：
  - MoLo 聚焦“按模态手动配深度”，并未做单塔底层动力学消融（`Q1–Q3`）、也未做按样本/时间步的**自适应动态早停（`Q4`）**，且尚缺双社区严格参数/FLOPs 对照（`Q0`）。
  - 在 `Q5` 的 `Looped MoT` 中，我们以 MoLo 为直接标杆，进一步研究**“跨模态独立深度网格 × 跨噪声动态早停 $K_{\text{vis}}(t)$ × 分塔学习率/残差阻尼控制”**。

### 备忘 5：前期机理预研（DyLoMo-DiT Stage 0–1）已验证的先验
- **明确放弃的方向**：跨 B/XL 三款模型一致证伪**强迫专家分化（`diverse_routing` 劣于全随机打乱）**；显式注入离散轮次编号路由在超深 $R=12,16$ 反而引入轻微位置外推偏移（隐状态演化本身已足以驱动动态重路由）。
- **已验证的正向机制**：零初始化 `Adaptive Residual Gate` 仅在 $R \le 4$ 续训即自发涌现深层阻尼收缩（MLP 门控 `0.964 → 0.601`）；干净图像 $x_0$-MSE 的循环净收益峰值位于中段噪声（`t=250, 450`）而非极低噪区；等 FLOPs 下加深循环比增加采样步数墙钟快约 14%。

---

## 三、五波渐进解锁实验清单（Wave 1 → Wave 5）

每波仅跑 3–5 个关键配置，通过明确验收标准剪枝后再进入下一波：

### Wave 1：立标尺 + 验净增益（SiT-S，100K 步快筛）
- **实验**：`BASE-D12`、`BASE-D8`、`BASE-TALL-D12`、`LOOP-S2`、`Q2-ADAPT-GATE`
- **核验重点**：
  1. 等非嵌入参数下是否明确胜过 `BASE-D8` 与 `BASE-TALL-D12`；
  2. 沿多 epoch 轨迹观察 Loop 与 `BASE-D12` 的差距变化及是否出现交叉趋近；
  3. 从头训练的 `Q2-ADAPT-GATE` 在推理 `K=1..8` 是否实现真正的外推改善。

### Wave 2：单变量收口，炼出唯一 Golden Loop Core（SiT-S，100K 步）
- **2A 结构与现代主干**：`Q1-PURE-080`、`Q1-VISIT-NORM`、`MODERN-D12` vs `Q2-MODERN-LOOP`
- **2B 动力学防遗忘**：`Q2-REINJ-ADD`、`Q2-WHOLE-CORE`
- **2C 监督与反传**：`Q3-DEEP-SUP` vs `Q3-TRAJ-SUP` vs `Q3-SELF-DISTILL`、`Q3-TBPTT-G2`
- **产出**：锁定唯一的 **Golden Loop Core**（兼具最优 `K=1` 早退与 `K=4..8` 外推斜率），其余全部剪枝。

### Wave 3：零重训解锁扩散动态红利（纯推理评测）
- 基于 Wave 2 的 Golden Loop Core 同一 checkpoint：
  1. `(K, NFE)` 等算力二维帕累托扫描 + `Loop Guidance`（`Q4-K-VS-NFE`）；
  2. 分噪声阶段动态分配 $K(t)$（`Q4-NOISE-STAGE`）；
  3. **Sample-level 免训练动态早停**（残差收敛阈值），对比同等平均 FLOPs 与墙钟速度下的真实 FID-50K。

### Wave 4：放大尺度对标社区 + 验证数据重复反转与 `Loop × MoE`（SiT-B，400K 步 / 80 ep+）
- **标准对标**：将 Golden Loop Core 与 `MODERN-D12 / BASE-TALL-D12` 放大至 B 尺度 400K 步（并在更高数据重复次数下检验备忘 1 的正则化反超曲线），跑满 `CFG=1.0` 与 `SDE-250 (CFG=1.5)` 完整 **FID-50K**。
- **稀疏容量协同（`Q5-LOOP-MOE`）**：将循环省下的参数预算补给 Dropless MoE，在对齐非嵌入参数和激活 FLOPs 下正面对比标准 MoE 与 Dense。

### Wave 5：多模态双塔迁移（`Q5-LOOP-MOT` / MoLo 范式）
- 将收敛后的 **Golden Loop Core + 动态 $K(t)$ / 早停** 移植至图文联合双塔，以对称 MoT 与 **MoLo（`2611.41582`）** 为基线，验证跨模态独立深度网格、跨噪声早停与分塔更新速率控制的联合收益。

---

## 四、已就绪基建索引
- **全景配置大表**：[configs/experiment_atlas.yaml](../configs/experiment_atlas.yaml)（`Q0–Q5` 共 25 组已通过 CPU 编译校验）
- **模型与训练/评测入口**：[loopdit/models/looped_sit.py](../loopdit/models/looped_sit.py)、[train.py](../train.py)、[generate.py](../generate.py)、[samplers.py](../samplers.py)
- **双社区预算预检工具**：[scripts/compare_configs.py](../scripts/compare_configs.py)
- **交互式研究图谱**：[docs/site/index.html](site/index.html)（通过 `python scripts/serve_site.py --port 8876` 启动）
- **社区反共识审计与 P0–P2 实验清单**：[docs/COUNTER_CONSENSUS_AGENDA.md](COUNTER_CONSENSUS_AGENDA.md)（2026-12-05 由 `codex/gpt-6-astra` 深度文献审计产出，含 19 篇核实文献、5 项自查混淆点、8 项机理探针 `M1–M8` 与 16 项分级实验 `P0–P2`）

---

## 五、2026-12-05 实测现象归档与后续 Scale-up 系统实验清单

> 记录源自 `overnight_20261204`（`waveA_16x1gpu_sit_s`）的阶段性实证现象，为后续大规模 Scale-up（`SiT-B / SiT-L / SiT-XL` 与高重复率长训）及论文 *Towards Looped DiT Done Right* 提供直接锚点。

### 5.1 实证 1：参数共享的隐式正则化与「多 Epoch 反转效应」（Multi-Epoch Crossover）
在 ImageNet-50K 均分验证子集（50 张/类 × 1,000 类，训练 40K steps ≈ 204.8 epochs，`BS=256`，配对 `val-1024` 探针）上，观察到完整的**早停陷阱 → 后程追平/反超**轨迹：

| Step（~Epoch） | `BASE-D12` (28.4M, 1.5×) `val_x0` | `TALL-D12` (18.9M, 同参) `val_x0` | `LOOP-S2` (18.9M, K=2) `val_x0` | `Δ(LOOP - BASE)` | `Δ(LOOP - TALL)` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2K` (~10.2 ep) | `0.51323` | `0.51458` | `0.51443` | `+0.00120` | `-0.00015` |
| `5K` (~25.6 ep) | `0.46978` | `0.47388` | `0.47710` | `+0.00732` | `+0.00321` |
| `10K` (~51.2 ep) | `0.47320` | `0.47692` | `0.49222` | `+0.01902` | `+0.01530` |
| `20K` (~102.4 ep) | `0.28644` | `0.33366` | `0.33063` | **`+0.04419`（早停陷阱峰值）** | **`-0.00303`（反超同参）** |
| `30K` (~153.6 ep) | `0.22928` | `0.22993` | `0.22961` | `+0.00033`（`val_v` 反超 `-0.00248`） | `-0.00032` |
| `40K` (~204.8 ep) | `0.22102` | `0.22130` | **`0.22103`** | **`+0.00001`（追平 1.5× Dense）** | **`-0.00027`（稳压同参）** |

- **Train vs Val 反差（隐式正则化直接证据）**：在 40K steps 时，`BASE-D12` 的训练 loss 始终低于 `LOOP-S2`（`0.8121` vs `0.8150`），说明 Dense 在训练集上拟合更深，但泛化边际收益递减；少 1/3 参数的 `LOOP-S2` 凭更小的 Train–Val 泛化差距在验证集追平 1.5× Dense。
- **低 Epoch 对照（全量 ImageNet-1.28M，100K steps ≈ 20 epochs）**：低重复率下 `BASE-D12` (`0.21533`) 仍小幅领先 `LOOP-S2` (`0.21550`，`+0.00017`)；随重复率升至 205 epochs，该差距被压至 `+0.00001`。同时在全量 1.28M 上 `LOOP-S2` (`0.21550`) 与 `VISIT-NORM` (`0.21550`) 均明确击败同参 `BASE-D8` (`0.21614`) 与等深窄宽 `BASE-TALL-D12` (`0.21600`)。

### 5.2 实证 2：结构与动力学的关键边界现象
1. **Prelude / Coda 非共享缓冲不可或缺**：全共享无缓冲（`OV2-PURE-080`）在全量 1.28M 上全面退化（`K=2: 0.21607`，且 `K=1: 0.24879`、`K=6: 0.25927` 外推崩溃）。
2. **Adaptive Residual Gate 的稳定性-容量权衡**：零初始化残差门控几乎彻底消除了深层外推过冲（`OV2-ADAPT-GATE` 在 `K=1..8` 上稳定在 `0.21608 → 0.21602 → 0.21604`，而 `OV2-LOOP-S2` 在 `K=6` 过冲至 `0.24433`），但在缺乏中间监督（`Q3`）时倾向收敛到偏保守的浅不动点（`0.21602` vs `0.21550`）。

### 5.3 后续系统性 Scale-up 实验清单（待执行）
1. **多尺度 × 多重复率相图（Scale × Epoch Crossover Grid）**：在 `SiT-S / SiT-B / SiT-L` 三个尺度 × `{50K, 200K, 1.28M}` 数据规模（对应不同 Epoch 重复率）上，系统绘制 `Crossover Epoch` 随模型规模与数据重复率的移动规律，并用官方 **ADM FID-50K** 验证反转不仅存在于 `x0-MSE`，同样存在于真实生成质量。
2. **现代主干与中间监督叠加**：检验 `Modern-SiT`（RoPE + RMSNorm + SwiGLU + QK-Norm）与 `Adaptive Gate + LiFT / Self-Distill` 组合后，能否在**保持无过冲外推**的同时彻底消除门控保守性，并将 `Crossover Epoch` 提前。
3. **高重复率微调与下游场景迁移**：在精品美学微调 / 小数据领域适配等天然高 Epoch 场景下，验证 Looped DiT 是否相比同算力 Dense 具有更强的抗过拟合与保多样性能力。
