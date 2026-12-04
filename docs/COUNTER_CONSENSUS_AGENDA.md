# Looped DiT 社区反共识审计、未收敛分歧与 Scale/机理实验清单

> 调研日期：2026-12-05（由 `codex/gpt-6-astra` 深度文献审计生成，面向论文 *Towards Looped DiT Done Right*）

**核心判断：论文最有价值的主线，是界定“参数共享什么时候有净收益、额外循环什么时候确实修正预测、这些条件如何随规模和数据重复率变化”。目前证据不支持把“长训必反超”“三明治不可或缺”“收缩即有效推理”“Loop × MoE 天然协同”写成既定结论。**

已只读阅读 [RESEARCH_ROADMAP.md](/home/jovyan/projects/loopdit/new/LoopDiT-Lab/docs/RESEARCH_ROADMAP.md) 与 [experiment_atlas.yaml](/home/jovyan/projects/loopdit/new/LoopDiT-Lab/configs/experiment_atlas.yaml)，未修改仓库、未启动训练。以下区分论文原文证据、本地阶段性观察与建议检验的假说。文献检索截至 2026-12-05。

**一、核实后的文献地图：哪些结论可以迁移，哪些不能**

| 文献、作者、年份 | 核实的核心内容 | 对本项目的约束 |
|---|---|---|
| [Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305)，Yong Xien Chng 等，2026 | 共享中间块；中间深监督与 self-modulating attention 联合改善循环生成 | 支持“监督与状态更新共同重要”；不能仅凭整套方法结果归因于共享 |
| [LiFT: Loop Flow Transformers](https://arxiv.org/abs/2610.05538)，Mohammad Mahdi Derakhshani、Pedro M. P. Curvo 等，2026 | 以连续深度坐标监督从初始预测到目标的插值路径 | 必须区分“改变深度网格”与“延长同一前缀”；其 B 与 L/XL 结果已有尺度差异 |
| [ELT: Elastic Looped Transformers for Visual Generation](https://arxiv.org/abs/2604.09168)，Sahil Goyal、Swayam Agrawal 等，ECCV 2026 | ILSD 使浅层路径学习最深路径，支持弹性推理 | 原方法包含浅层真值监督、随机学生深度和监督权重课程；不等于单一固定权重蒸馏项 |
| [LoopREG: Representation Supervision Enables Test-Time Recurrent Depth in Diffusion Transformers](https://arxiv.org/abs/2610.17877)，Zipeng Wang 等，2026 | 在受预训练视觉编码器监督的位置循环，训练时只在最后访问施加对齐 | “每轮输出监督是外推必要条件”已有反例路线；监督位置本身是变量 |
| [Distill to Loop: Turning Pretrained Diffusion Transformers into Looped Models with Adjustable Depth](https://arxiv.org/abs/2611.31977)，Chenru Wang、Shengwei An，2026 | Dooop 从预训练模型蒸馏循环学生，并使用深度维求解器及深浅输出 guidance | 属于教师辅助转换；从头训练比较须单列教师来源及成本 |
| [DyLoMo-DiT: Dynamic Looped Mixture-of-Experts Diffusion Transformers](https://arxiv.org/abs/2611.30844)，Lernie Li、Yuanliu Liu、Pengfei Xiong、Wei Zhang，2026 | 共享循环与稀疏专家结合，按噪声分配循环 | 提供 Q4/Q5 直接基线，但其低噪分配收益不是普适定律 |
| [Mixture of Looped Modalities](https://arxiv.org/abs/2611.41582)，Pedro M. P. Curvo 等，2026 | 188M 双向连续流模型中，各模态独立深度网格；生成模态更受益于循环 | “条件模态至多一轮”应限制在论文任务、编码器与规模内 |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)，Jonas Geiping 等，2025 | Huginn 展示大规模隐空间循环；使用随机深度、截断反传、输入重注 | 可迁移训练和动力学诊断；语言推理收益不是图像质量收益的证据 |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://arxiv.org/abs/2507.10524)，Sangmin Bae 等，2025 | 路由决定 token 循环深度，并改变注意力及 KV 缓存执行 | **MoR 是动态深度机制，不等同于 MoE 专家容量扩展** |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741)，Rui-Jie Zhu 等，2025，2026 修订 | Ouro 采用循环预训练与熵正则深度分配；强调知识操作收益 | 支持区分“已有知识的处理”与“新增参数的记忆容量” |
| [Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA](https://arxiv.org/abs/2410.20672)，Sangmin Bae 等，2024／ICLR 2025 | 从预训练模型构建共享模型，逐层 LoRA 放松共享约束 | 已训练深度内的表达力提升，不自动意味着未训练深度外推 |
| [How Model Growth, Recursion, and Boundary Operators Influence Scaling Exponents](https://arxiv.org/abs/2609.19107)，Zixi Chen、Akshay Vegesna、Samip Dahal、Andrew Gordon Wilson，2026 | 分离模型增长、循环和边界算子；报告数据受限多 epoch 下循环正则化收益 | 是本地 crossover 假说的直接外部动机，但实验对象主要是语言模型 |
| [Scaling Laws for Looped Mixture of Experts](https://arxiv.org/abs/2609.40316)，Yanbei Chen、Anirudh Goyal、Raghuraman Krishnamoorthi，2026 | 联合建模循环、稀疏度、规模和数据；报告互补收益 | 提供联合扩展假说，不构成控制网络形状后的因果证明 |
| [LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?](https://arxiv.org/abs/2611.34821)，Zichen Tian 等，2026 | 加入非重访控制后，主要收益可由网络形状、残差缩放和优化器解释 | 与“共享本身带来 MoE 协同”形成直接张力；目前是 Phase 1 技术报告 |
| [Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps](https://arxiv.org/abs/2501.09732)，Nanye Ma 等，2025 | 研究 verifier 与噪声搜索，而非仅增加去噪步数 | Q4 的竞争预算不只有 K 与 NFE；搜索和评分成本也应进入账本 |
| [Deep Equilibrium Diffusion Restoration with Parallel Sampling](https://arxiv.org/abs/2311.11600)，Jiezhang Cao 等，CVPR 2024 | 将整条恢复采样链表述为联合不动点系统，实现并行采样 | 这是**外层采样链**的 DEQ 化，不能当作内层共享 DiT 必须收缩的证据 |

另有三篇机制文献值得作为诊断依据：

- [On the Role of Attention Masks and LayerNorm in Transformers](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1ac3030fc57850b0fb11dfe9d4880ad7-Abstract.html)，Xinyi Wu、Amir Ajorlou、Yifei Wang、Stefanie Jegelka、Ali Jadbabaie，NeurIPS 2024：研究 mask、LayerNorm 对 rank collapse 的影响。
- [Mind the Gap: a Spectral Analysis of Rank Collapse and Signal Propagation in Attention Layers](https://proceedings.mlr.press/v267/nait-saada25a.html)，Thiziri Nait Saada、Alireza Naderi、Jared Tanner，ICML 2025：分析注意力谱间隙与信号传播病态；文中的 width collapse 涉及上下文长度，不能直接翻译为“增大 hidden width 必然坍塌”。
- [Transformers Get Stable: An End-to-End Signal Propagation Theory for Language Models](https://proceedings.mlr.press/v235/kedia24a.html)，Akhil Kedia 等，ICML 2024：初始化及缩放会改变深网络的前向、反向稳定性。

检索中没有确认“Recurrent-Depth Diffusion”对应唯一同名论文。已核实的 [Efficient Parallel Samplers for Recurrent-Depth Models and Their Connection to Diffusion Language Models](https://proceedings.mlr.press/v306/geiping26a.html)，Jonas Geiping、Xinyu Yang、Guinan Su，ICML 2026，讨论的是语言模型并行解码，不能归入图像 Looped DiT 的直接实验依据。同样，“Loop Guidance”在图生成等领域有同名用法；本项目应明确指 Dooop 式深浅预测差引导。

**二、先审计自己的证据：当前最容易写过头的五点**

**1．205 epoch 的结果支持“早期排名不能代表最终排名”，尚未证明“共享导致隐式正则化”。**

本地 40K-step 结果中，Loop 与 1.5× Dense 的 `val_x0` 差仅为 \(10^{-5}\)。在没有训练种子方差、配对置信区间和 FID 验证前，应称为“该探针下数值接近”。

训练 loss `0.8121/0.8150` 与验证 `x0-MSE` 不是直接可减的同口径指标。必须用相同 checkpoint、EMA 状态、噪声分布、目标参数化和 eval 模式重新计算 train/val 风险，才能讨论泛化间隙。

50K 与 1.28M 的比较还同时改变独立样本数、数据组成、训练更新数和重复率。不能只把差距变化解释为 epoch 效应。

**2．PURE-080 退化不能直接推出 Prelude/Coda 都不可或缺。**

atlas 中 `Q1-PURE-080` 实际为 `0/6/0 × 2`：6 个物理块、12 次执行；标准 `2/4/2 × 2` 有8个物理块、12次执行。其名称和描述还保留不同拓扑痕迹。

这首先是参数容量与位置角色共同变化。既要补等参数比较，也要将 Prelude 与 Coda 分开消融。LiFT 的成功配置没有 Transformer Coda 块，本身已提示“两个边界都必须存在”过强。

**3．Adaptive Gate 的稳定性结论受到训练深度分布混淆。**

atlas 中 `LOOP-S2` 固定 \(K=2\)，`Q2-ADAPT-GATE` 使用 \(K\sim U\{1,2,3\}\)。因此“有门控 vs 无门控”的现有配置对比同时改变了训练支持集。必须补“随机 K、无门控”控制臂。

此外，仅有输出 MSE 平台不能证明隐状态已到不动点：可能是隐藏状态仍在变化，但读出不敏感。

**4．本地的“LiFT 风格”和“ELT 风格”需要与原方法复现分开命名。**

LiFT 原方法包含随机连续深度坐标、detached anchor、初始预测辅助损失、边界归一化与重注。ELT 原方法包含随机学生深度，以及浅层监督从真值向教师目标过渡的课程。只替换 prefix loss 无法代表完整原法优劣。[LiFT 方法](https://arxiv.org/html/2610.05538v1)、[ELT 方法](https://arxiv.org/html/2604.09168v3)

**5．Huginn 风格 TBPTT 的关键不是单独设置 `grad_visits=2`。**

Huginn 通过逐轮输入重注让 Prelude 即使在截断后仍有梯度路径。当前 atlas 的 TBPTT 条目没有显式开启重注；实际是否继承、是否断开 Prelude，需要检查最终解析配置及梯度。否则比较的是“截断反传＋切断输入编码器学习”，而非干净的截断效应。[Huginn §3.3](https://arxiv.org/html/2502.05171v2)

**三、应挑战的常见假设**

这里的“共识”指多篇工作反复采用的叙事或默认评测方式，不代表已有社区调查证明其普遍成立。

| 常见假设 | 漏洞或混淆 | 应替换成的可检验命题 |
|---|---|---|
| 等参数胜出即说明共享更有效 | 可能只是投入了更多执行深度和算力 | 在等训练算力、等推理预算及深宽比控制后，共享仍有剩余收益 |
| 长训后追平意味着正则化更强 | 慢优化、LR 调度、EMA、数据规模均可造成交叉 | 相同风险口径下，优势伴随可复现的泛化间隙变化，并不能被 Dense 正则化控制消除 |
| 深度外推不崩就算 test-time scaling | 恒等映射也可以无限稳定 | 增加 K 后质量显著改善，且优于相同预算其他用法 |
| 每轮都监督最终目标是必要条件 | 轨迹监督与表示监督提供不同路线 | 监督目标、位置和深度分布之间存在可测交互 |
| 收缩越强越好 | 可以稳定地收敛到错误答案；门控关闭产生“假收敛” | 需要同时满足状态稳定、任务误差下降、输入信息保留 |
| 循环收益来自“latent reasoning” | 可由校准、数值平滑、额外容量使用解释 | 必须观察到针对性纠错，并通过状态干预改变对应错误 |
| Loop 总比增加 NFE 更划算 | 取决于基础模型误差、求解器阶数和现有 NFE | 最优 K/NFE 配比是 checkpoint 与预算相关的 |
| Loop × MoE 天然协同 | 深宽比、专家数量和优化器可解释收益 | 在非重访 MoE 强控制下仍存在正交互 |
| 权重共享自然带来墙钟加速 | 权重未必驻留缓存；激活、注意力和 kernel 启动可能主导 | 在明确硬件、batch、分辨率和精度下测得收益 |

其中，网络形状与优化器问题有 [LoopTitan](https://arxiv.org/abs/2611.34821) 的直接反证动机；多 epoch 问题有 [Chen 等](https://arxiv.org/abs/2609.19107) 的外部支持；测试时预算竞争应同时参考 [Ma 等](https://arxiv.org/abs/2501.09732)。

**四、尚未收敛的设计分歧及其真正分界**

**中间监督：争议可能来自不同的优化目标，而非谁的方法错误。**

终点监督鼓励浅层立即有用；轨迹监督允许中间输出尚未完成任务；自蒸馏降低浅层学习目标的波动，但可能继承深层错误；表示监督约束内部计算而不直接要求每轮交卷。

因此至少分开评估：

- 最小 K 的退出质量；
- 训练最大 K 的最佳质量；
- 超出训练深度的边际改善；
- 达到某个质量所需总成本。

四者不必由同一监督方案同时最优。将它们压成一个最终 FID 会掩盖真实分歧。[Looped-DiT](https://arxiv.org/abs/2609.40305)、[ELT](https://arxiv.org/abs/2604.09168)、[LoopREG](https://arxiv.org/abs/2610.17877)

**训练深度：固定 K、随机 K、随机坐标是三个变量。**

固定 K 可以在终点任务上优化充分；随机 K 提供多深度覆盖，但分散每个终点的训练量；课程学习可能改善优化，却额外改变累计计算和训练阶段。

LiFT 的随机坐标是在固定训练 rollout 长度中随机取深度坐标，不应与随机 K 混为一谈。更重要的是，它推理时使用 \(s_k=k/K\)：改变计划总 K 后，第一轮的条件已经改变。因此“支持任意指定预算”与“运行中可随时退出或追加计算”是不同能力。[LiFT](https://arxiv.org/html/2610.05538v1)

**反传：TBPTT 既改变成本，也改变信用分配。**

截断可能帮助长循环训练，但早期步骤不再收到完整终点梯度；是否重注决定 Prelude 是否仍可学习。比较时应分别给出“同一训练样本数”与“同一总训练 FLOPs”，而不能只用相同步数。[Huginn](https://arxiv.org/html/2502.05171v2)

**轮次专属参数：训练域适配与外推通用性存在张力。**

Per-Visit Norm/LoRA 可以修正轮次分布漂移，但未训练轮次如何取参数必须定义。atlas 的 `visit_capacity=8` 只说明分配了槽位；固定 \(K=2\) 并不意味着第3–8轮获得训练。连续正弦编码也不保证训练区间外行为平滑。[Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672)

**重注、阻尼与边界算子：需要区分三个作用。**

重注可能保留输入信息，也可能仅提供梯度捷径；归一化可能改善尺度稳定，也可能改变有效优化步长；阻尼可能消除过冲，也可能压低任务有效更新。不能把三者打包后统称“避免坍塌”。

**Q4：局部误差最优与整条生成轨迹最优不同。**

在真实图像加噪状态上测得“中噪循环最有用”，不代表模型采样产生的状态上仍成立。额外计算还会改变后续输入分布，应同时做固定状态诊断和完整采样反事实。

**五、必须放大尺度才能判定的问题**

| 问题 | 为什么小模型可能误导 | 最低有说服力的放大策略 |
|---|---|---|
| Crossover 随规模移动 | 更大 Dense 可能更早过拟合，也可能因表达力和优化优势长期领先 | S/B 做完整重复率矩阵，L 验证交叉两侧，XL 做关键端点 |
| 监督方案排名反转 | 小核心无法同时表达多阶段任务；较宽核心可能承载阶段分工 | S 不用于永久淘汰全部路线，至少保留两种机制不同的方案到 B/L |
| Gate 的保守平台 | 小模型可能容量不足；大模型也可能形成更尖锐、不稳定更新 | 同时测任务误差、门控、梯度和局部放大率 |
| Loop × MoE 阈值 | 小模型专家获得样本少、路由噪声大；大模型则可能受通信限制 | B/L 比较参数、激活 FLOPs 和专家负载，XL 只确认胜出配置 |
| 高频细节与空间遗忘 | 分辨率增加意味着 token 数和注意力统计变化 | 参数规模与分辨率分开扩展 |
| 墙钟收益 | batch 增大可能从带宽受限转为计算受限 | batch=1、小 batch、吞吐饱和点分别报告 |

这里已经有真实的尺度依赖先例：LiFT 原文报告 B 尺度 Dense 更强，而 L/XL 更有利于循环。因此“SiT-S 选出唯一 Golden Core 后永久剪掉其他路线”风险很高；应在 B 至少保留两个不同监督/动力学家族。[LiFT §1、§4](https://arxiv.org/html/2610.05538v1)

同时，**epoch 不是充分的 scaling 自变量**。建议统一保存：

\[
(N_{\rm unique},\ D_{\rm seen},\ E=D_{\rm seen}/N_{\rm unique},
P_{\rm total},\ C_{\rm train},\ C_{\rm infer})
\]

并记录增强、噪声与 timestep 是否每次重采样。扩散中的“重复一张图”通常不是重复同一个监督实例。

**六、可直接用于现有 checkpoint 的机制探针**

建议先使用类别均衡、训练集与独立验证集各 512–1024 张，固定样本、噪声与条件；覆盖10个噪声区间、\(K=1,2,3,4,6,8,12,16\)。这是低成本诊断，不替代最终 FID-50K。

**M1．状态移动、输出移动、任务改善三者联合记录。**

\[
r_k=\frac{\|h_k-h_{k-1}\|_F}{\|h_{k-1}\|_F+\epsilon},
\quad
d_k=\frac{\|v_k-v_{k-1}\|_2}{\|v_{k-1}\|_2+\epsilon}
\]

\[
g_k=\ell(v_{k-1},v^\star)-\ell(v_k,v^\star)
\]

分别判断“状态停住”“读出停住”“任务仍有改善”。Gate 模型若 \(r_k,d_k\) 很小但误差明显高于强基线，应归为停滞候选，而非成功收敛。

增加更新方向诊断：

\[
a_k=\cos(v_k-v_{k-1},\,v^\star-v_{k-1})
\]

只对配对加噪样本作统计解释；单个流匹配目标含不可约随机性，不能把每个样本的负 \(a_k\) 都视为模型错误。

**M2．扰动放大与局部 Jacobian。**

固定同一 \(x_t,t,y\)，在第 k 轮状态加小扰动：

\[
q_k(\delta)=
\frac{\|F_k(h_k+\delta)-F_k(h_k)\|}{\|\delta\|}
\]

用多随机方向、多幅度和少量 JVP/VJP 幂迭代测局部增益。注意：

- 状态更新比值不是 Jacobian 谱半径；
- 随机方向不等于最坏方向；
- 局部收缩不等于全局收缩；
- 深度条件变化时，应比较同一个 \(F_k\)，不能跨不同坐标直接推断收缩。

同时比较不同初始化在相同输入重注条件下是否趋同，以及趋同后任务误差是否更低。

**M3．频域误差，而非仅频域能量。**

对各轮预测的 \(\hat x_0^{(k)}\) 与真实 \(x_0\) 的差做二维 FFT，按径向低、中、高频分桶；报告每频带 MSE 和跨轮变化。

分别在 latent 空间与小批量 VAE 解码像素空间检查。高频能量增加可能是噪声或振铃；不能直接称为纹理改善。低频也不等价于语义，应辅以类别/对象特征探针。

**M4．有效秩、空间差异、CKA。**

对每张图 token 特征进行空间中心化，再计算：

\[
r_{\rm eff}=\exp\left(-\sum_i p_i\log p_i\right),
\qquad
p_i=\sigma_i/\sum_j\sigma_j
\]

同时记录归一化有效秩、最大奇异值占比、token 间余弦相似度、相邻轮 CKA。区分图内空间坍塌和跨样本特征坍塌。

高 CKA 可能只是任务收敛；秩下降可能是有益去噪。只有结合任务恶化及信息恢复干预，才足以支持“有害 oversmoothing”。相关理论适用范围见 [Wu 等](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1ac3030fc57850b0fb11dfe9d4880ad7-Abstract.html)、[Nait Saada 等](https://proceedings.mlr.press/v267/nait-saada25a.html)。

**M5．把梯度相消与梯度消失分开。**

在少量 batch 上分解共享权重各轮贡献 \(g^{(k)}\)，记录其范数和两两余弦：

\[
\chi=\frac{\|\sum_k g^{(k)}\|}
{\sum_k\|g^{(k)}\|+\epsilon}
\]

较低 \(\chi\) 表示跨轮梯度抵消；不能仅看总梯度小便断言梯度消失。额外记录 Prelude 梯度、门控梯度、裁剪频率与实际参数更新比。

**M6．同口径泛化与记忆诊断。**

使用相同 eval 协议计算训练/验证去噪风险；同时比较生成样本到训练集和验证集的最近邻距离，采用感知特征并复核疑似复制。泛化间隙缩小可能来自欠拟合；最近邻距离也不能单独证明记忆。

**M7．\(t\times K\times CFG\) 边际价值。**

固定加噪状态和真实采样轨迹各做一套诊断，分别测条件、无条件及 guided 输出。定义：

\[
v_{\rm cfg}=v_u+w(v_c-v_u)
\]

深度变化可能主要改变 \(v_c-v_u\) 的幅度或方向。若固定 CFG 下的优势在各自合理调优后消失，应解释为 guidance 校准差异。

再用单噪声区间增加 K 的完整采样实验，判断局部改善是否传导到最终生成质量。

**M8．从相关性升级到干预。**

对已有 checkpoint 做小幅干预：恢复早轮状态的高频成分、混合输入锚点、轻微调节门控、跳过某一轮。对照使用等范数随机扰动、频带打乱和错误样本锚点。只有针对性恢复改善对应错误，才支持信息遗忘的机制解释。

**七、P0／P1／P2 实验 To-Do List**

以下“最小决定性”以先用配对探针筛选、再对关键差异做完整生成评测为原则。S 尺度主结果建议至少3个训练种子；B/L 的核心对比应尽可能复核独立种子，未完成时明确限制。

**P0-01｜建立可归因的预算与配置账本**

- **靶向／来源：** 共享收益与网络形状、残差缩放混淆；[LoopTitan](https://arxiv.org/abs/2611.34821)。
- **假说：** 当前部分“机制收益”在修正预算和训练分布后会缩小或消失。
- **最小实验：** 先核对实际运行解析配置；S 尺度比较 D12、D8、Tall-Thin、Loop-S2；新增随机 K 无门控。分别报告等数据暴露与等训练 FLOPs，计入额外 Coda、初始读出及反传。
- **指标：** 参数、实测 FLOPs、样本暴露、训练时间、配对验证风险、最终 FID。
- **论文贡献：** 给所有正负结论建立统一因果底座，避免“公平基线”只停留在名称上。

**P0-02｜验证 crossover，而非预设正则化**

- **靶向／来源：** 低 epoch 排名及多 epoch 正则化叙事；[Chen 等](https://arxiv.org/abs/2609.19107)。
- **假说：** Loop 的后程相对收益由数据受限条件调节，不能完全由 Dense 正则化或学习率解释。
- **最小实验：** S×{50K, 200K}，Dense/Loop/Tall-Thin，加一个经同等搜索预算调优的 Dense 正则化臂；20/80/160/320 ep 留点；B 复核最关键数据规模。
- **指标：** 同口径 train/val 风险、置信区间、交叉前后 FID-50K、最近邻复制率。LR 先按 seen samples 对齐，再用小分支检查调度敏感性。
- **论文贡献：** 得到“共享何时值得”的数据条件；若不交叉，同样形成边界结论。

**P0-03｜Gate 消除过冲，还是关闭计算？**

- **靶向／来源：** 稳定等于有效推理；[Huginn](https://arxiv.org/abs/2502.05171)、[Looped-DiT](https://arxiv.org/abs/2609.40305)。
- **假说：** 当前平台主要由任务有效更新不足造成，而不只是良性误差收敛。
- **最小实验：** 先诊断现有 checkpoint；再做 Gate 开/关×固定/随机 K 的2×2，其他项一致。S 跑原预算，B 跑关键两臂。
- **指标：** M1/M2/M5；读出与隐状态分别检查；小幅门控干预后评估是否恢复增益或重新过冲。
- **论文贡献：** 明确稳定性的必要性与不充分性。

**P0-04｜监督机制统一比较＋原法一致性检查**

- **靶向／来源：** [Looped-DiT](https://arxiv.org/abs/2609.40305)、[LiFT](https://arxiv.org/abs/2610.05538)、[ELT](https://arxiv.org/abs/2604.09168) 的监督分歧。
- **假说：** 监督方案存在“浅层退出—终点质量—外推增益”权衡，排名受规模影响。
- **最小实验：** 同一骨干比较 terminal-only、deep supervision、trajectory、ILSD；分成“公共骨干目标消融”与“完整方法配方复现”两组。S 100K steps 快筛，保留至少两个机制不同方案到 B 400K。
- **指标：** \(K=1\)、训练最大 K、OOD K 的质量；每单位额外 FLOPs 收益；M1/M5。监督强度使用同等小网格搜索。
- **论文贡献：** 给出可复现的选择规则，而非宣布某个损失普遍最佳。

**P0-05｜区分预算弹性与真正 Anytime**

- **靶向／来源：** 将任意指定 K 误写成可随时早停；[LiFT](https://arxiv.org/html/2610.05538v1)、[ELT](https://arxiv.org/abs/2604.09168)。
- **假说：** 依赖计划预算的模型，提前截断输出不等价于同 K 独立运行输出。
- **最小实验：** 现有固定步长、\(1/K\) 缩放模型及完整 LiFT 臂；比较“计划 K=8 跑到第2轮”与“计划 K=2 的完整输出”。所有公共前缀固定输入和随机性。
- **指标：** 状态及预测差、提前退出质量、追加循环质量；有预算依赖时明确重跑成本。
- **论文贡献：** 给 Q4 动态早停建立严格能力定义。

**P0-06｜K–NFE–CFG 联合预算前沿**

- **靶向／来源：** 循环优于采样步数、guidance 隐性增益；[Looped-DiT](https://arxiv.org/abs/2609.40305)、[Dooop](https://arxiv.org/abs/2611.31977)。
- **假说：** 最佳预算分配随噪声阶段和 CFG 改变；固定 CFG 可能夸大循环收益。
- **最小实验：** 同一 checkpoint，K={1,2,4,8}，外层预算覆盖低/中/高区间；CFG={1,1.5,2,3} 初筛。对预算前沿少数候选做 FID-50K；分别报告固定 CFG 与各自调优结果。
- **指标：** 实际网络调用、FLOPs、延迟、FID/sFID、precision/recall。Loop Guidance 先关后开，单独算增量。
- **论文贡献：** 将“更多循环有效”提升为“总预算最优分配”。

**P1-07｜边界拓扑的容量控制**

- **靶向／来源：** Prelude/Coda 不可或缺；[Huginn](https://arxiv.org/abs/2502.05171)、[LiFT](https://arxiv.org/abs/2610.05538)。
- **假说：** PURE 退化部分由较小物理容量解释；Prelude 与 Coda 的作用不对称。
- **最小实验：** `P+C`、仅 P、仅 C、均无四臂；分别构造等参数和等执行预算面板，不能假称一次比较同时锁定所有变量。S 先跑，B 复核最有区分度的两臂。
- **指标：** M1/M3/M4、FID、额外读出开销。
- **论文贡献：** 给出结构必要条件及资源代价。

**P1-08｜随机深度、重尾与课程的独立作用**

- **靶向／来源：** 随机 K 自然保证外推；[Huginn](https://arxiv.org/html/2502.05171v2)。
- **假说：** 外推收益取决于尾部训练覆盖和信用分配，而非随机性本身。
- **最小实验：** 固定 K、同均值均匀分布、受限重尾、浅到深课程；对齐累计执行量，单独记录 K 尾部暴露次数。S 快筛，B 80/160 ep 复核。
- **指标：** 训练内/外 K 的误差、梯度裁剪、每轮梯度相似度及 FID。
- **论文贡献：** 给出训练深度分布的成本有效配方。

**P1-09｜TBPTT 与重注的梯度通路**

- **靶向／来源：** 截断反传只是节省显存；[Huginn §3.3](https://arxiv.org/html/2502.05171v2)。
- **假说：** 无重注时，部分 TBPTT 退化来自 Prelude 梯度路径丢失。
- **最小实验：** 同一深度分布下 Full/TBPTT×重注有/无；增加 activation-checkpointed Full BPTT 作为省显存控制。先用 S 单 batch 检查梯度，再 B 同预算训练。
- **指标：** Prelude/Core 梯度、M5、峰值显存、吞吐、验证风险与 FID。
- **论文贡献：** 区分工程节省和学习机制变化。

**P1-10｜轮次专属参数的外推边界**

- **靶向／来源：** LoRA/Norm 的表达力收益能否泛化；[Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672)。
- **假说：** 未训练槽位而非循环动力学本身，可能是部分 OOD 退化来源。
- **最小实验：** 全共享、Per-Visit Norm、Round Embedding、低秩适配；训练 K≤3，测试到12。事先规定超出槽位时使用末槽、周期复用或连续生成，并将它们作为不同模型。
- **指标：** 已训练槽位/未训练槽位质量、边界处预测突变、参数增量。
- **论文贡献：** 建立“有限深度压缩”与“开放深度计算”的设计分界。

**P1-11｜区分空间遗忘、读出失配和有益压缩**

- **靶向／来源：** 深循环退化统一归因于 rank collapse；[Looped-DiT](https://arxiv.org/abs/2609.40305)、[Mind the Gap](https://proceedings.mlr.press/v267/nait-saada25a.html)。
- **假说：** 至少部分退化来自可恢复空间信息丢失；另一些来自读出失配或过冲。
- **最小实验：** 现有无门控/门控/PURE checkpoints 跑 M3/M4/M8；只在诊断指向明确后训练重注或局部注意力臂。
- **指标：** 高频误差、中心化有效秩、干预恢复量、随机控制效果；B 复核。
- **论文贡献：** 给出失效模式分类及对应修复，而非只展示相关曲线。

**P1-12｜早停准则是否能识别“无用计算”**

- **靶向／来源：** 小残差等于可安全退出；[Huginn](https://arxiv.org/abs/2502.05171)、[MoR](https://arxiv.org/abs/2507.10524)。
- **假说：** 隐状态残差阈值会误停保守门控模型；输出变化或按 t 校准的联合判据更可靠。
- **最小实验：** 固定 K、随机退出、仅按 t 分配、状态阈值、输出阈值五臂；阈值只在校准集选择。真实实现 active-sample compaction，并计入开销。
- **指标：** 相同平均 FLOPs 和相同墙钟下的 FID、p95 延迟、误停率。逐样本最优 K 只作诊断上界。
- **论文贡献：** 证明动态性是否带来实际效率，而非仅减少理论执行次数。

**P1-13｜规模×重复率的交叉边界**

- **靶向／来源：** S 上排名可迁移；[LiFT](https://arxiv.org/abs/2610.05538)、[Chen 等](https://arxiv.org/abs/2609.19107)。
- **假说：** crossover 和监督优劣存在尺度交互，方向不能提前假定。
- **最小实验：** S/B×{50K,200K,全量}；保留两个循环家族及强 Dense；L 仅取最能区分假说的数据/epoch 点，XL 复核核心结论。全量80 ep 标准点与小数据高重复点分开解释。
- **指标：** 交叉区间、置信带、最终 FID、梯度稳定性；明确“未观察到交叉”的右删失情况。
- **论文贡献：** 形成论文最有价值的条件化经验规律。

**P2-14｜Loop × MoE 是否有超出形状的协同**

- **靶向／来源：** [Scaling Laws for Looped MoE](https://arxiv.org/abs/2609.40316) 与 [LoopTitan](https://arxiv.org/abs/2611.34821) 的张力，及 [DyLoMo-DiT](https://arxiv.org/abs/2611.30844)。
- **假说：** 在排除深宽比、专家数和优化器后，循环仍可能在特定规模产生正交互；也可能没有。
- **最小实验：** Dense、Loop、MoE、Loop-MoE，加“更多层、每层更少专家”的非重访 MoE；B/L，关键臂增加 AdamW/Muon 或实际更新幅度匹配控制。
- **指标：** 总/激活参数、训练 FLOPs、FID、专家负载、跨轮路由变化、通信耗时。以预注册主指标上的交互项检验协同，不能只比较四臂排名。
- **论文贡献：** 回答共享本身的剩余价值；无协同也是重要结论。

**P2-15｜从 FLOPs 到部署收益的硬件边界**

- **靶向／来源：** 共享即更快；[MoR](https://arxiv.org/abs/2507.10524)、[Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672)。
- **假说：** 循环收益集中在部分权重带宽受限设置，吞吐饱和或大分辨率时可能反转。
- **最小实验：** 同质量候选在现有服务器 GPU 与另一种可用硬件上测 batch=1/小 batch/饱和 batch；固定精度和编译配置。无法获得第二硬件时明确不作跨硬件外推。
- **指标：** 延迟、吞吐、峰值显存、HBM 流量、实际计算利用率；分别计入采样器、动态调度和 VAE。
- **论文贡献：** 给出可复核的部署适用范围。

**P2-16｜多模态“条件塔一轮足够”的边界**

- **靶向／来源：** [MoLo](https://arxiv.org/abs/2611.41582)。
- **假说：** 条件模态所需循环依赖条件编码质量与任务组合难度。
- **最小实验：** 视觉塔循环、双塔循环、模态独立深度、按 t 深度四臂；先冻结同一条件编码器，比较简单提示与关系/计数/长提示，再做编码器改变控制。
- **指标：** 同预算生成质量、关系/计数正确率、条件塔增量收益和双向任务质量。
- **论文贡献：** 将单塔规律迁移到异构模态；应放在单塔主结论成立之后。

**建议执行顺序：** 先完成 P0-01 的配置审计；立即用现有 checkpoint 跑 P0-03、P0-05 和 M1–M8；新训练优先 P0-02、P0-04；再做 P0-06。B 尺度验证前保留两个机制不同的循环家族。MoE、多模态和跨硬件实验最后推进，避免主线被未证实的复杂组合稀释。
