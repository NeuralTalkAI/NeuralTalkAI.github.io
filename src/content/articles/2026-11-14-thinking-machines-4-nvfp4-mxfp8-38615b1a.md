**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**NVFP4**、MXFP8、**随机舍入**、混合专家、**低精度训练**

> 在 GB300 上，NVFP4 的矩阵计算峰值达到 15 PFLOPS，是 BF16 的 6 倍，存储位数只有后者的约 1/3.6。训练却不能简单切换到 4 位：前向传播会逐层损失信息，反向传播还会把固定方向的舍入偏差跨层、跨步骤累积。**要让 4 位训练成立，必须同时处理量化层选择、前反向一致性和数据供给。**

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/01.jpg)

::: image-caption
Claude Monet 的《维特伊的塞纳河》，被“量化”为16种颜色
:::

- **End‑to‑End 4‑Bit Training | Thinking Machines Lab**
- https://thinkingmachines.ai/blog/end-to-end-4-bit-training/

::: related-title
**相关推荐**
:::

::: related-links
- **[重新思考 FP4 预训练！收缩偏置才是 E2M1 FP4 训练不稳定的根源，UFP4 均匀格式将 124B MoE 损失降解降低 20%](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447902714&idx=1&sn=f461543fe701a86413ad7da6ccd7156a&scene=21#wechat_redirect)**
- **[端到端 FP4 训练崩溃真凶，是权重梯度！确定性哈达玛实现端到端 9%-10%提速](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447902570&idx=1&sn=444c3147983b3d45ff4d815f34d27c62&scene=21#wechat_redirect)**
- **[FP4 Explore, BF16 Train：扩散强化学习的效率革命——4.64 倍加速背后的算法-硬件协同设计。假量化之名，行解耦之实](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447899811&idx=1&sn=5f3323ca5e7c6f6cc65f814377d4b767&scene=21#wechat_redirect)**

:::

> 作者选择计算密集、量化敏感度较低的 MoE 专家层。前向使用 NVFP4；反向把保存的权重和激活反量化、转置，再随机舍入为 MXFP8，使前反向张量在期望上相等。末层高精度和 4/6 自适应块缩放进一步收紧精度损失。

计算提速后，专家并行通信随即成为瓶颈。作者在分发阶段传输 NVFP4 token，在组合阶段用随机 Hadamard 变换压平离群值，再量化为 S2F6，将传输量从每值 16 位降至 8.25 位；**BBBK （Big Beautiful Blackwell Kernel）内核把变换、量化融入 GEMM 尾段，避免 Tensor Core 等待 NVLink 数据。**

::: block-1
:mdnice-highlight[这套配置贯穿预训练、SFT 和 RL，量化检查点无需再校准。] 最大规模任务中，预训练耗时缩短 8%，RL 提速 20%；预训练计算效率约损失 2%，RL 奖励没有可辨差异。Inkling 2 Small 用 68 小时完成预训练。4 位训练落地依赖数值格式、梯度估计、通信与内核协同，单换数据类型远远不够。
:::

## 本文目录

- 一、NVFP4 将存储位数降至 BF16 的 1/3.6，训练误差需分阶段控制
  - 1.1 位数越少舍入越激进，反复量化会累积训练误差
  - 1.2 预训练与 RL 采样重速度，反向传播更怕量化偏差
  - 1.3 前向 NVFP4、反向 MXFP8 与量化通信带来 8% 和 20% 提速
- 二、优先量化计算密集且精度较不敏感的 MoE 专家层
- 三、NVFP4 以 16 值块和 E4M3 缩放降低量化误差
  - 3.1 FP4 仅有 16 个取值，16 值块缩放用于扩展动态范围
  - 3.2 E4M3 比 E8M0 更精确，NVFP4 量化误差低于 MXFP4
  - 3.3 FP32 外层缩放可整体平移 NVFP4 的表示范围
- 四、反向转置改变分块邻居，粗放一致缩放会引发下溢
  - 4.1 反向转置重排 16 值分组，多数小数值可能归零
  - 4.2 16×16 公共缩放保持转置一致，却放大离群值下溢
- 五、随机舍入重量化以前向 NVFP4、反向 MXFP8 对齐梯度期望
  - 5.1 前反向张量只需期望相等，无须逐比特一致
  - 5.2 按邻近距离概率舍入，使重量化值在期望上不变
  - 5.3 前向 NVFP4、反向 MXFP8 兼顾梯度精度和计算速度
- 六、RHT 与 S2F6 将组合通信压至 8.25 位并缩短尾段
  - 6.1 15 PFLOPS 相对 900 GB/s 暴露专家并行通信瓶颈
  - 6.2 分发使用 NVFP4，组合经 RHT 后量化为 S2F6
  - 6.3 RHT 平滑离群值，S2F6 以 1/64 分辨率定点量化
  - 6.4 PTX 转换融入 w2 GEMM 尾段，传输位宽降至 8.25 位
- 七、BBBK 融合量化与调度以同时喂饱 Tensor Core、ALU 和 NVLink
  - 7.1 2SM UMMA 与 6/7 级流水线维持 Tensor Core 吞吐
  - 7.2 尾段融合与推测式调度避免 ALU 停顿
- 八、末层高精度、4/6 与细粒度外层缩放构成完整训练配方
  - 8.1 最后六分之一层保留 MXFP8，激活采用 4/6 缩放
  - 8.2 权重逐专家、激活逐 token 缩放，避免批次依赖与因果泄漏
  - 8.3 预训练损失约 2% CE，RL 提速且奖励无可辨差异
- 九、68 小时预训练来自全栈优化，FP4 反向计算仍在探索

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/01.jpg)

**浇个朋友加群请在 NeuralTalk 公众号后台回复：** ****浇个朋友****

## 一、NVFP4 将存储位数降至 BF16 的 1/3.6，训练误差需分阶段控制

### 1.1 位数越少舍入越激进，反复量化会累积训练误差

> 训练大语言模型需要计算和存储大量数值。减少每个数值占用的位数，可以降低内存用量，并让 GPU 更快地完成计算。**但这里存在取舍：位数越少，可表示的数值也越少，舍入就会越激进。** 低精度表示会给计算引入误差，最终损害精度。

例如，我们要存储 3.2，而所用数值格式能表示的最近取值只有 3 和 4。把它舍入为 3，会引入 $-0.2$ 的量化误差，即真实值与量化格式可表示值之间的差。**单次误差看似很小，但训练会在不同层和优化步骤中反复舍入，误差随之累积，学习过程可能因此受损。**

> 低精度训练的核心挑战由此而来：怎样利用更快的算术运算，同时避免误差干扰学习？

我们在训练中使用了三种关键数值格式来处理这一取舍：BF16、MXFP8 和 NVFP4。每种格式的精度是固定的，实际速度则取决于硬件。我们使用 NVIDIA Grace Blackwell Ultra 平台 GB300 进行训练，该平台针对 NVFP4 矩阵乘法做了优化。值得注意的是，**NVFP4 的存储位数约为 BF16 的 1/3.6，在 GB300 上的运行速度最高可达 BF16 的 6 倍。**

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/02.jpg)

::: image-caption
表 1：三种数值格式的有效位宽与 GB300 峰值矩阵计算吞吐。NVFP4 和 MXFP8 的位数都包含块缩放因子的开销。
:::

### 1.2 预训练与 RL 采样重速度，反向传播更怕量化偏差

> GB300 对 NVFP4 的加速非常适合大批量推理，因为推理更偏向速度一侧。**不过，与 BF16 和 MXFP8 相比，NVFP4 会显著增大量化误差。** 训练的不同阶段对误差的敏感程度不同，因此需要分别权衡：预训练和监督微调（SFT）的前向与反向传播，以及强化学习（RL）的采样与训练。

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/03.jpg)

::: image-caption
表 2：不同训练阶段的优先级。对勾越多，表示该目标越重要。
:::

速度在高吞吐量步骤中最重要：预训练要处理数万亿 token，RL 采样则会在每次 rollout 中生成数万 token。每采样一个 token，都需要从全局内存加载模型权重，其成本会随权重存储位数增加。

更新权重的反向传播会对一个批次中的许多 token 求平均，因此随机分布的舍入误差会被稀释。不过，反向传播对量化偏差非常敏感。量化时若数值总是向上或向下舍入，就会引入这种偏差；它无法通过求平均消除，反而会跨层、跨样本和跨训练步骤累积。

### 1.3 前向 NVFP4、反向 MXFP8 与量化通信带来 8% 和 20% 提速

> 在训练 Inkling 2 Small 时，我们做了以下选择：

- 专家层前向传播使用 NVFP4，并配合专用内核。
- 反向传播使用 MXFP8，配合重量化和随机舍入来减少梯度偏差。
- 使用量化技术加速 GPU 通信，缓解计算提速后暴露的瓶颈。

据我们所知，**Inkling 2 Small 是端到端使用原生 4 比特前向传播训练的最大模型。** 从预训练开始到最后一次 RL rollout，我们始终采用相同的数值配置。这既简化了训练，也让我们交付训练结束后的量化检查点时无需再做校准。**在最大规模任务中，与完整 MXFP8 训练相比，这套方案使预训练的实际耗时缩短 8%，RL 提速 20%。**

下面介绍实现这些结果的具体细节。

## 二、优先量化计算密集且精度较不敏感的 MoE 专家层

> 理想情况下，我们希望在对模型精度影响最小的位置降低精度，同时获得明显的整体提速。最符合这一条件的是混合专家（MoE）层：它的计算开销很大，而且经验表明，相比其他层，量化 MoE 层对精度的损害更小。

今年早些时候，**我们实现了 MoE 层的完整 MXFP8 训练，发现它几乎不影响模型的计算效率** （compute efficiency，CE）。CE 用来衡量引入新技术后，训练损失和评估损失发生怎样的变化，详见 Recipes for Pre-training LLMs with MXFP8[1]；Scaling Laws for Neural Language Models[2]。但最初尝试完整 NVFP4 训练时，模型 CE 出现了很大损失，精度下降超出了可接受范围。

::: block-1
需要补充说明的是：上面 MXFP8 论文在最高 80 亿参数、最长 15 万亿 token 的训练中验证，E4M3 配合特定转换算法可让训练结果贴近 BF16。缩放定律这篇论文则用幂律描述损失与模型、数据和算力的关系，为本文用损失变化衡量 CE 提供了背景。
:::

分别隔离 NVFP4 量化对前向和反向传播的影响后，我们发现，**聚焦前向传播通常能在速度和精度之间取得更好的平衡。不过，只量化前向传播会牵涉它与反向传播、GPU 通信等环节的配合。**

要理解这些问题，先详细看看 NVFP4 的工作方式。

## 三、NVFP4 以 16 值块和 E4M3 缩放降低量化误差

### 3.1 FP4 仅有 16 个取值，16 值块缩放用于扩展动态范围

> 4 个比特最多能表示 16 个不同数值。对于 FP4，这些值是 $\pm\{0,0.5,1,1.5,2,3,4,6\}$。它最明显的限制是无法表示大于 6 的数，解决办法是块缩放：存储一个缩放因子，让它乘以连续块内的所有数值。

NVFP4 根据每 16 个连续数值中绝对值最大的一项确定缩放。例如，若最大值为 $-54$，就把它表示为 $-6$，并配上缩放因子 9，块内其他数值也按这个比例舍入。

### 3.2 E4M3 比 E8M0 更精确，NVFP4 量化误差低于 MXFP4

> Blackwell GPU 还支持 MXFP4、MXFP8 等微缩放（MX）格式，它们以 32 个数值为一块进行缩放，详见 OCP Microscaling Formats (MX) Specification[3]，OCP MX v1.0 将 32 个低精度元素与一个共享 E8M0 缩放因子组成数据块，元素可为 FP8、FP6、FP4 或 INT8。E8M0 只能表示 2 的幂，应用缩放可简化为指数调整。

这些格式所用的缩放因子也不同：

- NVFP4 的缩放因子采用 E4M3，精度更高，但取值范围有限；
- MXFP4/MXFP8 的缩放因子采用 E8M0，精度低得多，却能表示很宽的数值范围。

E4M3 是一种 8 位浮点格式，含 1 个隐式符号位、4 个指数位和 3 个尾数位；E8M0 有 8 个指数位，没有符号位和尾数位，MXFP8 因此每元素实际占用 8.25 位，而非名义上的 8 位。

**NVFP4 缩放因子提供的额外精度，通常能更准确地表示大语言模型工作负载中的输入数据，因此量化误差低于 MXFP4。**

> 下面的工具演示 NVFP4 的块缩放如何工作，以及量化误差怎样产生。本文所有图都使用 Inkling 2 Small 制作。

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/04.webp)

::: image-caption
图 1：NVFP4 数值由 FP4 数值与 FP8 缩放因子重构。示例中高精度输入 593.7 被表示为 96×6=576，量化误差为 −17.7；可修改输入或各个比特观察表示变化。图中输入 593.7 被拆成 E4M3 块缩放因子 96 和 E2M1 数值 6，两者相乘得到 576，与输入相差 −17.7。下方位域展示符号、指数和尾数如何共同决定两个因子，直观说明 NVFP4 的误差来自低位宽舍入，而非矩阵计算本身。原图灵感来自 float.exposed[4]。float.exposed 是一个逐位查看浮点表示的交互工具，覆盖 half、bfloat、float 和 double。它把符号、指数、尾数与十进制值放在同一视图中，并显示与相邻可表示数的间距，适合核对舍入、精度和动态范围。
:::

### 3.3 FP32 外层缩放可整体平移 NVFP4 的表示范围

> FP4 与 FP8 的组合让 NVFP4 能表示低至 $2^{-10}$、高至 2688 的幅值。实践中经常需要表示该范围之外的数值，因此 NVFP4 通常还会使用第二层外部缩放因子。该因子以 FP32 保存，作用于很大一组数值，例如整个张量。这样，每个量化值都可重构为：

$$
x_i^{\mathrm{FP4}}\times x_{i//16}^{\mathrm{FP8}}\times x^{\mathrm{FP32}}
$$

这相当于把可表示范围整体上移或下移。例如，把 $x^{\mathrm{FP32}}$ 设为 2，可表示幅值范围就从 $[2^{-10},2688]$ 移到 $[2^{-9},5376]$；设为 0.5，则向相反方向移动。

## 四、反向转置改变分块邻居，粗放一致缩放会引发下溢

### 4.1 反向转置重排 16 值分组，多数小数值可能归零

> 网络前向传播会把量化激活与量化权重相乘：$y=x_qw_q^T$。用 NVFP4 计算点积时，从 $x_q$ 的一行和 $w_q^T$ 的一列各取 16 个数值组成块，先逐对相乘并求和，再乘以各块的缩放因子。

计算反向传播时，需要转置前向传播所用的张量：$dx=gw_q$，$dw=g^Tx_q$。此时，分块会从 $x_q$ 的列和 $w_q^T$ 的行各取 16 个数值。每个值会与另外 15 个不同的邻居同组，因此缩放因子和量化后表示的数值都会改变。下图展示块缩放从行切换到列的影响：在这个例子里，大多数数值会被舍入为零。

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/05.webp)

::: image-caption
图 2a：按每行 1×16 数据块设置缩放因子时，16×16 数据块中的 256 个数值全部保留，因为每个行组都能适配自己的缩放。
:::

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/06.webp)

::: image-caption
图 2b：改用每列 16×1 数据块设置缩放因子后，整行大数值主导各列缩放，大数值行保留，另有 19 个小数值保留，其余 221 个被舍入为零。
:::

上面图 2 对包含整行大数值的相似数据块进行量化。**可以看出，每行使用独立的 1×16 缩放可保留所有数值；改用每列 16×1 缩放后，大数值行决定各列缩放，多数小数值被冲刷为零。** 图中高度采用对数刻度，并放大了小数值之间的差异。

两种状态使用同一份高精度数据。按行 1×16 缩放时，每行独立适配幅值，256 个值全部保留；按列 16×1 缩放后，大数值行拉高各列尺度，只剩 20 个值非零。**可见转置改变邻居关系，足以改变反向传播实际看到的张量。**

### 4.2 16×16 公共缩放保持转置一致，却放大离群值下溢

> 这会让前向与反向传播使用的张量不匹配，导致梯度计算不准确。对于权重张量，NVIDIA 给出了一种直接方案：不再为每个 1×16 数据块计算缩放因子，而是根据每个 16×16 方形块中的最大值计算单一缩放因子，使张量转置前后的缩放因子保持一致，详见 Pretraining Large Language Models with NVFP4[5]；另见DeepSeek-V3 Technical Report[6]。

特别说明：NVIDIA 的 NVFP4 方案结合随机 Hadamard 变换、二维块缩放、随机舍入和选择性高精度层，用 120 亿参数模型在 10 万亿 token 上验证了与 FP8 基线相近的损失和下游精度。DeepSeek-V3 的 FP8 训练则采用更粗粒度的分块缩放来稳定训练。

这种方法的主要缺点是容易造成大量下溢。块大小从 16 个数值增至 256 个后，会对离群值高度敏感：256 个数值中只要有一个大值，就可能把缩放因子推高，让其余数值都被舍入为零。

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/07.webp)

::: image-caption
图 3a：存在单个大离群值时，按 1×16 分组缩放可保留 241 个数值，只有离群值所在组周围的小数值被舍入为零。
:::

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/08.webp)

::: image-caption
图 3b：整个 16×16 数据块共用一个缩放因子时，仅离群值保留，其余 255 个数值全部被舍入为零。
:::

上图 3 对含单个大离群值的数据块进行量化。与整个 16×16 数据块共用一个缩放因子相比，为每个 1×16 分组单独设置缩放，能限制小数值的损失。图中高度采用对数刻度，并放大了小数值之间的差异。

单个离群值决定 16×16 大块的公共尺度，导致其余 255 个值全部归零；1×16 分组把影响限制在离群值附近，仍保留 241 个值。**扩大缩放块虽能维持转置一致性，却会把局部异常扩散成整块信息损失，这正是作者放弃二维大块的实验原因。**

::: block-1
我们尝试过这种方法，但最终发现，在 16×16 数据块上计算缩放因子过于粗糙，对 CE 的损害超出了可接受范围。:mdnice-highlight[要让 NVFP4 训练可行，需要在保留 1×16 权重缩放的同时，避免块缩放转置引入的不匹配。]
:::

## 五、随机舍入重量化以前向 NVFP4、反向 MXFP8 对齐梯度期望

### 5.1 前反向张量只需期望相等，无须逐比特一致

> $16 \times 16$ 数据块让前向与反向传播的表示逐比特一致，即 $w_q=(w_q^T)^T$，从而消除不匹配，但完全逐比特相同并非必要条件。关键要求是前向与反向传播使用的张量在期望上相等：

$$
\mathbb{E}[w_q]=\mathbb{E}[(w_q^T)^T]
$$

保持期望一致可以解决反向传播中的偏差问题；放宽逐比特相等的约束，也为处理前述转置问题留出了多种方案。

**我们选择了直接的做法：把前向传播使用的张量反量化，在更高精度下转置，再用随机舍入（stochastic rounding，SR）重新量化。** 标准量化也叫最近舍入量化；SR 与它不同，会按概率向上或向下舍入，概率与数值到两个邻居的距离成反比。

### 5.2 按邻近距离概率舍入，使重量化值在期望上不变

> 例如，假设前向传播张量中有一个值 5.4，所在数据块的缩放因子为 $9$。$5.4\div9=0.6$，最近的 FP4 数值为 0.5，因此前向传播实际使用的量化值是 4.5。我们希望在反向传播中于期望意义上恢复这个值。

可以把它反量化为高精度表示，但在反向传播中，这个值已经进入另一个数据块。假设新的缩放因子为 2，若重新量化为 NVFP4，就需要把 $4.5\div2=2.25$ 转成 FP4。确定性舍入会把它表示为 2，得到量化值 $2\times2=4$。随机舍入则有四分之三的概率取 2，四分之一的概率取上方最近的 3。重新量化后，前向传播的 4.5 在期望上得到保持：

$$
2_{\mathrm{scale}}\times(0.75\times2+0.25\times3)=4.5
$$

关键在于，Blackwell GPU 还对随机舍入提供了硬件加速。

### 5.3 前向 NVFP4、反向 MXFP8 兼顾梯度精度和计算速度

> 设计这种方法时，我们参考了 TetraJet-v2 和 Quartet II，它们同样会重新量化前向传播的张量。详细可以参考下面两篇文章：

- TetraJet-v2: Accurate NVFP4 Training for Large Language Models with Oscillation Suppression and Outlier Control[7]，TetraJet-v2 用无偏双重量化、OsciReset 和 OutControl 处理权重振荡与离群值，报告相对 FP8 端到端提速 1.67 倍。；
- Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation[8]，Quartet II 提出 MS-EDEN，其量化误差比 SR 低两倍以上，并在最高 19 亿参数、380 亿 token 的训练中验证。

::: block-1
:mdnice-bold-italic[直接对反量化值应用 SR 的一个好处，是可以自由选择重量化精度。我们发现，把权重和激活随机重量化为 MXFP8，再用 MXFP8 矩阵乘法计算梯度，能在精度和速度之间取得最佳平衡。]
:::

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/09.webp)

::: image-caption
图 4：量化线性层的数据流。前向 FPROP 使用 NVFP4 GEMM；反向 DGRAD 与 WGRAD 使用 MXFP8 GEMM。保存的激活和权重经反量化、转置后，以随机舍入重量化为 MXFP8。 图中绿色 BF16 负责跨层输入输出，蓝色 NVFP4 只进入前向 GEMM，红色 MXFP8 承担 DGRAD 和 WGRAD。权重与激活在反向前先反量化、转置，再用随机舍入重量化。该路径保留前向 4 位加速，同时让反向梯度在期望上对齐前向量化结果。
:::

## 六、RHT 与 S2F6 将组合通信压至 8.25 位并缩短尾段

### 6.1 15 PFLOPS 相对 900 GB/s 暴露专家并行通信瓶颈

> 引入新的 NVFP4 矩阵乘法（GEMM）后，理论上，MoE 层前向传播应比 MXFP8 实现快约 3 倍。但降低精度后，我们发现自己撞上了另一个瓶颈：专家并行期间的通信。

MoE 层通常很大，因此常见做法是把专家拆分到不同 GPU 上。计算 MoE 层时，一个小型路由器决定每个 token 的去向，随后 token 被分发到包含目标专家的 GPU。完成 GEMM 后，这些路由专家的计算结果会返回源 GPU，并组合成 MoE 层的最终输出。

在 NVIDIA GB300 NVL72 系统上，token 通常通过 NVLink 传输，每个方向带宽为 900 GB/s；与此同时，NVFP4 GEMM 的速度最高可达 15 PFLOPS。两者相除，GPU 每接收 1 字节的时间，最多可完成 16,000 次浮点运算。除非每个到达的字节都至少带来这么多计算，否则 Tensor Core 只能闲置，等待 NVLink 上的数据。

### 6.2 分发使用 NVFP4，组合经 RHT 后量化为 S2F6

> 我们发现，这种不平衡会造成两类瓶颈：MoE GEMM 因等待分发的 token 而无法执行，或者后续操作——在 Inkling 2 Small 中是短卷积——因等待组合后的 token 而无法开始。

在分发阶段，我们通过直接分发 NVFP4 token 避免这一问题。与 Quartet II 一样，反向传播使用前向传播中的量化激活，而非高精度激活；注意图 4 中权重梯度（WGRAD）计算的输入。这样，经 NVLink 传输的数据量足以减少，从而缓解分发瓶颈。但在组合阶段，输出激活仍需保持较高精度，默认为 BF16，以免损害模型性能。

**我们也对组合阶段传输的数据进行量化，以缓解通信瓶颈。** 起初尝试把结果激活量化为 MXFP8，但 MXFP8 对离群值的表示较差，导致性能损失过大。随后发现，先进行 32 维随机 Hadamard 变换（RHT），再量化为另一种 8 位格式——块缩放 S2F6——训练期间没有出现可测的精度下降。

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/10.webp)

::: image-caption
图 5a：16 位组合通信。专家按三个波次执行，w13 GEMM、量化、w2 GEMM 与组合 all-to-all 细粒度重叠，右侧组合通信形成较长尾段。
:::

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/11.webp)

::: image-caption
图 5b：8 位组合通信。传输位宽减半后，各专家波次的组合阶段缩短，右侧尾段随之收窄。
:::

图 5 是组合通信过程，类似 DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence[9] 的细粒度重叠与专家波次。组合期间量化数据可缩短图右侧的 combine 尾段，从而加快 MoE。图例依次为 dispatch all-to-all、w13 GEMM、量化、w2 GEMM、combine all-to-all。原始报告中的高效 MoE 执行与专家波次重叠为图 5 提供了直接参照；本文关注的是把组合通信从 16 位压到 8.25 位后，尾段延迟如何缩短。

三个专家波次依次执行，计算与通信通过重叠隐藏部分延迟。16 位 combine 在每轮 w2 后留下较长尾段；切换 8 位后，尾段明显缩短，后续波次能更早结束。图关注组合通信减量对 MoE 总耗时的影响，w13 和 w2 的计算长度保持不变。

### 6.3 RHT 平滑离群值，S2F6 以 1/64 分辨率定点量化

> RHT 会施加一种旋转，使输入数据趋于平滑；输入含有离群值时，这能减少量化误差。已有研究表明，在低精度下，整数格式表示 RHT 变换后的数据，往往比浮点格式更准确。其中：

- 这篇 INT v.s. FP: A Comprehensive Study of Fine-Grained Low-bit Quantization Formats[10] 文章研究发现，块大小 32 的 8 位格式中，MXINT8 的精度和硬件效率可优于浮点格式；4 位下 NVFP4 通常占优，但 Hadamard 旋转可让 NVINT4 反超；
- 这篇 Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization[11] 提到 **MR-GPTQ 把分块 Hadamard 变换与格式专用优化结合，改善实际 FP4 推理。。**

> S2F6 是一种定点格式，含 2 个有符号整数位和 6 个小数位，可表示从 $-128/64$ 到 $127/64$ 的线性插值，形式上接近整数格式。下图展示 Hadamard 变换如何平滑输入，使我们可以用更小的缩放因子进行量化，进而降低量化误差。

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/12.webp)

::: image-caption
图 6：随机 Hadamard 变换前后的数据分布。变换在保持总能量不变的同时让数值分布更均匀；作为正交变换，之后还能精确求逆以恢复原数据。红点标记变换前的离群值。上方原始数据含多个远离主体的红色离群点，下方 RHT 后数值更集中，总能量保持不变。分布收窄后，同一 S2F6 码宽可使用更小缩放因子，降低舍入误差。由于变换正交，接收端聚合后还能精确逆转，不会因旋转改变原始数学结果。
:::

Fixed-point arithmetic[12]用固定的小数位数表示实数，本质上保存整数，再隐含乘以固定缩放因子。它的相邻可表示值间距恒定，运算可复用整数逻辑；代价是程序员需要明确管理缩放与溢出。S2F6 即把存储码值按 $1/64$ 解释，范围与分辨率都由这 6 个小数位决定。

### 6.4 PTX 转换融入 w2 GEMM 尾段，传输位宽降至 8.25 位

> 方便的是，Blackwell GPU 提供专用 PTX 指令，可高效地在块缩放 S2F6 与 FP8 缩放因子之间转换数据。`cvt.rn.dst.src` 表示把数据类型从 src 转为 dst，详见 PTX ISA[13]。

此处在展示代码前，先补充一点背景信息：PTX ISA 是 NVIDIA GPU 的底层虚拟指令集规范。`cvt` 负责数据类型转换，`rn` 表示最近舍入，`satfinite` 把溢出饱和到有限值，`.scaled::n2::ue8m0` 指定双元素及 E8M0 缩放语义，`.s2f6x2` 则表示一次处理两个打包的 S2F6 数值。

![文章插图](/articles/2026-11-14-thinking-machines-4-nvfp4-mxfp8-38615b1a/images/13.webp)

::: image-caption
代码清单 1：Blackwell 上用于 S2F6 与 F32、BF16 之间转换的 PTX 指令形式，包含舍入、饱和、可选 ReLU 和块缩放修饰符。清单给出三条转换形式：前两条把两个 F32 或 BF16 输入打包为 S2F6，第三条将 S2F6 还原为 BF16。修饰符分别控制最近舍入、有限值饱和、可选 ReLU 与 E8M0 块缩放，说明量化、反量化可由单条硬件指令完成，适合直接融合进 GEMM 尾段。
:::

这让我们能够为该数据类型实现高效内核。各 GPU 算出 MoE 输出后，在 w2 分组 GEMM 的尾段中高效执行 RHT，并量化为块缩放 S2F6，每 32 个数值使用一个缩放因子。接收数据时，再即时反量化和聚合，随后对 RHT 求逆。这样，组合阶段每个数值的传输量从 16 位降至 8.25 位，组合尾段缩短，MoE 层随之提速，如前文图 5 所示。

## 七、BBBK 融合量化与调度以同时喂饱 Tensor Core、ALU 和 NVLink

### 7.1 2SM UMMA 与 6/7 级流水线维持 Tensor Core 吞吐

要充分发挥 NVFP4 的能力，需要专用内核。我们针对低精度方案在内部开发了相应实现，**MoE 融合内核栈代号为 BBBK，即 Big Beautiful Blackwell Kernel。** 它在保持完全确定性计算的同时，以峰值硬件利用率支持训练和推理。

MoE 层的计算通常由矩阵乘法主导。我们使用 GB300 独有的最大 2SM UMMA 指令（$K=96$）让 Tensor Core 达到饱和，并由 6 级被乘数流水线和 7 级缩放因子流水线供数。不过，我们的数值方案也会给 GPU 算术逻辑单元（ALU）带来很大压力。即使 Tensor Core 已饱和，内核仍可能停在 ALU 密集型步骤上，例如计算缩放因子、重量化权重、应用随机舍入，以及合并数据传输。

### 7.2 尾段融合与推测式调度避免 ALU 停顿

**为消除这些停顿，BBBK 尽可能让多条硬件流水线同时保持饱和。** 例如，我们把 RHT 和 S2F6 量化直接融合进 w2 GEMM 尾段。:mdnice-bold-italic[更广泛地说，我们把激进的尾段融合与 ALU 向量化、指令调度、寄存器规划和打包，以及推测式 megakernel 调度结合起来。] 训练时，BBBK 同时让 NVLink、ALU 和 Tensor Core 饱和；RL 采样时，则达到由 NVLink 和 HBM 决定的延迟下限。

## 八、末层高精度、4/6 与细粒度外层缩放构成完整训练配方

### 8.1 最后六分之一层保留 MXFP8，激活采用 4/6 缩放

> 我们参考了其他几项 NVFP4 训练工作，以补全自己的配方。最后 16.6% 的层保持较高精度，并使用 MXFP8 而非 BF16 计算。

NVIDIA 的配方把这一比例设为 15%；在我们的预训练阶梯中，层数按 6 倍缩放，因此把比例设为六分之一更适合当前设置。量化激活时，我们使用 Four Over Six（4/6）：NVFP4 量化期间在两个缩放因子之间选择，以降低量化误差。Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling[14]；另见 The 4-bitter Lesson: Balancing Stability and Performance in NVFP4 RL[15]，其中对该技术作了清晰说明。量化权重时不使用 4/6。

::: block-1
需要特别说明的是，4/6 会分别尝试把块内最大值映射到 FP4 的 6 或 4，再保留误差较小的一组缩放。FP4 在大数值区间步长更粗，把部分块压到以 4 为上限，能让网格更均匀；最坏误差由块范围的 $1/6$ 降至 $1/8$，额外计算开销很小。
:::

Ziang Li 的实验进一步把 4/6 用于 RL 的权重和激活，并要求训练器与采样器输出逐比特一致。文章还配合反量化反向传播、末层高精度等稳定化手段，**指出 RL 除了无偏性，还需要控制每次策略更新中的量化噪声。**

### 8.2 权重逐专家、激活逐 token 缩放，避免批次依赖与因果泄漏

> 参考 Composer 2，我们在量化权重时使用逐专家外部缩放，在量化激活时使用逐 token 外部缩放，从而获得更高效率、批次不变性，并无需担心因果信息泄漏。Composer 2 Technical Report[16]。

其中，Composer 2 是面向智能体式软件工程的模型，训练分为继续预训练和大规模 RL 两阶段。本文借用的是其数值缩放粒度：权重按专家、激活按 token 设置外部缩放，避免同批其他 token 改变当前 token 的量化，也阻断后续位置影响先前位置的路径。

### 8.3 预训练损失约 2% CE，RL 提速且奖励无可辨差异

在最大规模训练任务中，这套配方在 SFT 和 RL 期间均无需改动。

预训练 Inkling 2 Small 时，它带来约 2% 的计算效率成本：若以 MXFP8 训练，模型用约少 2% 的 FLOPs 就能达到相同损失；**付出这部分成本，换来 NVFP4 的提速。RL 中的收益大得多：端到端显著提速，奖励没有可辨别的差异。**

## 九、68 小时预训练来自全栈优化，FP4 反向计算仍在探索

> 十年前，神经网络能否用每参数少于 32 位进行训练仍不明确；直到 2020 年，默认格式依然是 FP32，而 BF16 也是这一年才随 Ampere 首次进入 NVIDIA GPU。NVIDIA Ampere Architecture In-Depth[17]。

**如今，我们经常把 BF16 称作“高精度”，并已找到稳定使用 8 位甚至 4 位格式训练的场景。** NVIDIA 前瞻性的硬件设计推动了这些进展，也让我们很受启发。**我们会继续向前：目前正在探索让反向传播也执行 FP4 计算的配方，以及这些方案在 NVIDIA 最新 Vera Rubin 系统上将如何演进。**

::: block-1
特别说明的是，Ampere A100 的第三代 Tensor Core 引入 BF16/FP32 混合精度支持，其速率与 FP16/FP32 路径相当，同时加入 TF32、结构化稀疏和多实例 GPU。它构成了本文回顾的起点：训练数值格式从 FP32 走向 BF16，再进一步演进到 8 位和 4 位。
:::

预训练和后训练的加速来自一系列科学与工程改进，覆盖技术栈的各个部分，并相互叠加。数月前，训练一个与 Inkling 2 Small 规模相近的模型需要数周；Inkling 2 Small 在 GB300 NVL72 机架上只用 68 小时就完成了预训练。**我们的数值配方只是众多改进中的一项，也仍在持续迭代。**

每次实验和训练运行都会带来新的经验✨，我们期待在今后的文章中继续分享😉。

::: related-title
**参考资料**
:::
[1] Recipes for Pre-training LLMs with MXFP8: *https://arxiv.org/abs/2506.08027*

[2] Scaling Laws for Neural Language Models: *https://arxiv.org/abs/2001.08361*

[3] OCP Microscaling Formats (MX) Specification: *https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/*

[4] float.exposed: *https://float.exposed*

[5] Pretraining Large Language Models with NVFP4: *https://arxiv.org/abs/2509.25149*

[6] DeepSeek-V3 Technical Report: *https://arxiv.org/abs/2412.19437*

[7] TetraJet-v2: Accurate NVFP4 Training for Large Language Models with Oscillation Suppression and Outlier Control: *https://arxiv.org/abs/2510.27527*

[8] Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation: *https://arxiv.org/abs/2601.22813*

[9] DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence: *https://arxiv.org/abs/2606.19348*

[10] INT v.s. FP: A Comprehensive Study of Fine-Grained Low-bit Quantization Formats: *https://arxiv.org/abs/2510.25602*

[11] Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization: *https://arxiv.org/abs/2509.23202*

[12] Fixed-point arithmetic: *https://en.wikipedia.org/wiki/Fixed-point_arithmetic*

[13] PTX ISA: *https://docs.nvidia.com/cuda/parallel-thread-execution/index.html*

[14] Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling: *https://arxiv.org/abs/2512.02010*

[15] The 4-bitter Lesson: Balancing Stability and Performance in NVFP4 RL: *https://humansand.ai/blog/nvfp4-rl?v=3#four-over-six-for-rl-weights-and-activations*

[16] Composer 2 Technical Report: *https://arxiv.org/abs/2603.24477*

[17] NVIDIA Ampere Architecture In-Depth: *https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/*

::: related-title
**相关推荐**
:::

::: related-links
- **[4.2 倍训练狂飙：Quartet II 实现 FP4 全量化，20%损失降低引爆 LLM 效率革命](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447897125&idx=1&sn=aeb172bccae4968f51fa3937bb7f3529&scene=21#wechat_redirect)**
- **[突破NVFP4量化性能瓶颈！MIT与NVIDIA提出Four Over Six开源方案：近BF16困惑度与&lt;2%推理开销兼得！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447895052&idx=1&sn=7bd638a89f18e3a5c66c5bf67cc22aeb&scene=21#wechat_redirect)**
- **[面向 LLM 的 MXFP4 专属 PTQ 方案：BRQ 策略实现跨模型量化精度提升与 40% 推理提速](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447893841&idx=1&sn=84e6bf385dc318254943c9d16cc4a861&scene=21#wechat_redirect)**
- **[迈向 Blackwell 原生的 8-bit 与 4-bit RL：在 Miles 中实现端到端 MXFP8 与 NVFP4 RL](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447904338&idx=1&sn=35ed3704ded2850c9a7295a7db5f1618&scene=21#wechat_redirect)**
- **[BF16 vs NVFP4精度鸿沟收窄术：4-bit LLM 训练方案 CHON 用二阶误差补偿实现0.58% Loss Gap](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447898732&idx=1&sn=de240d2ff2823166c1d281fd94b01717&scene=21#wechat_redirect)**
- **[Attn-QAT：首个 4-bit 注意力量化感知训练，让 FP4 注意力不再掉精度，RTX 5090上1.1 倍至 1.5 倍加速](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447898070&idx=1&sn=a08f71d9d80fc9db6f9416fab2b43b77&scene=21#wechat_redirect)**
- **[LLM 量化新篇章，4-bit 权重激活量化几乎无损！FlatQuant 的平坦之道](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447887505&idx=1&sn=ea42dec96bf6e76d5f37f57e4ffab0bf&scene=21#wechat_redirect)**

:::
