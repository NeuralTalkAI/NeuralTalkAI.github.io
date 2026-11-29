**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：OpenAI、**芯片设计**、:mdnice-bold-italic[Jalapeño]、RISC-V、**电子设计自动化（EDA）**

> OpenAI 的模型正在快速改进驱动 AI 运行的芯片。今年 8 月，OpenAI 在《Jalapeño 的首批结果展现业界领先的 AI 推理速度与效率》[1]中介绍了工程师如何使用前沿模型，加快首款定制推理芯片 Jalapeño 的开发。

**AI 帮助团队在九个月内完成从初始设计到流片**；在部分 GPT-OSS 注意力与混合专家模块中，AI 生成的实现比人类专家已有版本快 1.5 至 1.8 倍。这些数据针对选定模块，不能直接外推为完整模型的加速幅度。

![文章插图](/articles/2026-11-19-openai-ai-jalape-o-amd-d98e0f19/images/01.jpg)

- **Advancing chip design with OpenAI models**
- https://openai.com/index/advancing-chip-design-with-our-models/

::: related-title
**相关推荐**
:::

::: related-links
- **[颠覆传统 EDA 流程！AI 设计的 Redwood 芯片反向优化下一代硬件架构，能效超 Jetson 3.4 倍！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447905246&idx=1&sn=edf9b23c44cca0bcf127fd98bcff45b0&scene=21#wechat_redirect)**
- **[从 EDA 软件到硬件 RTL：NVIDIA 仓库级代码自进化智能体框架 HORIZON，重构大模型芯片设计演化范式](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447903526&idx=1&sn=52728aef42e16a67281889d8c21d54fe&scene=21#wechat_redirect)**
- **[16 个月流片能效碾压 Blackwell！OpenAI 首代自研 ASIC 通用推理芯片 Jalapeño 的架构取舍逻辑](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447904880&idx=1&sn=3e44aa29ca553b5a32d777233182e55b&scene=21#wechat_redirect)**

:::

> 本文将进一步介绍 Jalapeño 性能提升背后的具体设计改进，以及 OpenAI 如何与 AMD 合作，把同样的方法用于第三方硬件。**为了衡量模型完成端到端芯片设计任务的能力，OpenAI 还在两款开源处理器上评测了连续几代模型，并与 Synopsys 合作，将前沿模型接入工程师已经用于芯片设计和验证的电子设计自动化工具**，也就是 EDA 工具。

![文章插图](/articles/2026-11-19-openai-ai-jalape-o-amd-d98e0f19/images/02.jpg)

::: image-caption
表 1 Jalapeño 测试数据表。对比系统分别为 GB200 和 GB300。每瓦性能反映单位功耗能够处理的 AI 工作量，TBT 表示连续生成两个 token 之间的时间。三组数据说明 Jalapeño 同时改善了吞吐效率和响应速度，但结果受模型、量化方式、输入输出长度及对比系统功耗影响，适合结合具体测试条件理解。
:::

## 本文目录

::: related-links
- 一、改进 Jalapeño 的计算模块
- 二、与 AMD 合作优化 GPU 和 CPU
- 三、修改现有 RISC-V 核心
- 四、根据规格说明设计 RISC-V 核心
- 五、下一步：训练 GPT-Synopsys 使用 EDA 工具

:::

![文章插图](/articles/2026-11-19-openai-ai-jalape-o-amd-d98e0f19/images/03.jpg)

::: image-caption
OpenAI 的模型加速了 Jalapeño 的开发进程。早期几代模型协助团队完成芯片设计和启动调试，而我们最新的模型正在加速芯片的优化与编程。Jalapeño 的出色性能同样体现在 GPT‑OSS 120B、DeepSeek R1 和 Kimi K2.5 1T 上，这表明该架构不仅适用于 OpenAI 内部开发的模型，对外部模型同样有效。在这三款模型上，Jalapeño 在峰值吞吐量下每瓦完成的 AI 任务量是对比系统的 1.5 到 1.9 倍，端到端延迟比对比系统低 1.7 到 3.6 倍。对于高度交互式的工作负载，其性能达到对比系统的 2.1 至 4.1 倍。
:::

## 一、改进 Jalapeño 的计算模块

2025 年初，我们开始使用 GPT-4o 辅助 Jalapeño 的设计。即便是这个较早的模型，也找到了一些办法，实现了并非无关紧要的 PPA 改进。PPA 指功耗、性能和面积，是芯片设计中需要同时权衡的三个核心指标。

### 1.1 优化向量单元

> 向量单元负责管理和执行并行计算任务。**这里的节省主要来自浮点加法器与乘法器、数据格式转换功能、归约逻辑和特殊函数单元。**

模型既探索了替代性的逻辑实现，也研究了如何把计算分配到不同流水线阶段，从中找到共享硬件、减少中间数据存储的机会。

### 1.2 优化矩阵单元

矩阵单元的改进逐步积累在浮点加法器、乘法器和低精度点积电路上。

**其中一次乘法器重新设计，在综合后使单元面积减少约 15%，同时将延迟从两个时钟周期缩短到一个**。另一次**加法器重新设计，在保持两个时钟周期延迟的情况下，使单元面积减少约 15%。** 点积逻辑和流水线组织的进一步改进，也为整个模块带来了额外收益。

### 1.3 在真实芯片上验证改动

在更广泛的 Jalapeño 设计工作中，团队估计，模型提出的修改使向量单元的标准单元面积减少约 13%，矩阵单元减少约 10%。

::: block-1
这些优化在《Jalapeño 的首批结果展现业界领先的 AI 推理速度与效率》[2]所记录的芯片点亮过程中通过了硅验证。也就是说，:mdnice-highlight[相关改动已经落到真实芯片上，并经过了流片后的功能检查]，并非只停留在代码或仿真结果中。
:::

## 二、与 AMD 合作优化 GPU 和 CPU

我们与 AMD 合作改进 PPA，在其旗舰 GPU IP 上，相对于已经高度优化的基线，最高取得了 14%的改善。这相当于在不到五个月的时间里取得了约一年的进展。

### 2.1 重写 RTL 并进入生产设计

模型通过重写描述芯片电路的 SystemVerilog RTL 代码，找到了进一步优化空间。RTL 即寄存器传输级代码，描述数据如何在寄存器、运算电路和控制逻辑之间流动，后续会经过综合等步骤转化为实际电路。

AMD 已经把其中一些改动纳入近期送交制造的设计，并将其他改动加入生产设计文件，供后续版本使用。

### 2.2 验证行为并评估 PPA 取舍

> 我们观察到，模型能够像专家级微架构师一样对 RTL 进行推理。模型可以重写负责计算、控制操作或传输数据的电路。

它使用 Synopsys 的工具验证每次重写都保持模块原有行为，并评估修改在功耗、性能和面积之间的取舍。

AMD 还验证了我们模型生成的设计：在其即将推出的下一代旗舰 CPU 的多个关键模块上，PPA 取得了个位数百分比的提升。展望未来，我们预计还能在 GPU 和 CPU 上，相对于优化程度最高的基线进一步改善 PPA。

## 三、修改现有 RISC-V 核心

我们在 Jalapeño 和 AMD 芯片上的结果表明，模型可以改进投入生产的设计。为了衡量芯片设计能力如何随模型代际演进，我们在两款开源 32 位 RISC-V 核心上测试了各个模型。

### 3.1 评测对象与优化目标

> PicoRV32 是一款紧凑型核心，面向 FPGA 这类可重新编程的芯片。OpenTitan 则把 Ibex 用作其安全芯片中的嵌入式处理器。两者都是面向嵌入式和微控制器级工作负载的完整处理器核心。

我们向每个模型提供每款核心的原始硬件描述，并要求它提高吞吐量，即核心每秒能够执行的指令数量。

例如，**一项修改可能让核心用更少的时钟周期完成一条指令，却也使每个周期所需的时间变长**。测量吞吐量可以同时反映这两种影响。

### 3.2 评分方法

> 我们在仿真中检查每项设计的输出。如果设计未通过检查，或者使用的面积超过原始核心的 16 倍，就记为零分。

对于通过检查的设计，我们在模型无法看到的隐藏工作负载上测量每时钟周期指令数，再对这些工作负载的结果取几何平均值，并乘以 Yosys 估算的最高时钟频率，由此得到每秒指令数的估计值。

对于每款核心，我们把相同约束下观察到的最佳吞吐量记为 1.0 分。图表展示的是多次运行的平均得分，得零分的运行也计算在内。

### 3.3 两款核心的优化结果

> 在每次运行约 112,000 个 token 的可比预算下，GPT-6.2 Astra 在两款核心上都取得了最高平均分。GPT-6.1 Sol 在两款核心上的得分也都超过 GPT-5.6 Sol。

![文章插图](/articles/2026-11-19-openai-ai-jalape-o-amd-d98e0f19/images/04.jpg)

::: image-caption
图 1：在现有 PicoRV32 核心上进行优化。在现有 PicoRV32 核心上，GPT-6.2 Astra 在较大的可比预算下取得最高平均分。在约 112,000 个 token 时，其得分约为 GPT-6 Astra 的两倍。这张图以每次运行的 token 预算为横轴，以归一化吞吐量为纵轴，比较不同模型修改现有 PicoRV32 的效果。1.0 代表相同约束下观察到的最佳吞吐量，失败或面积超限的运行也按零分计入平均值。因此，曲线同时反映优化效果与运行稳定性，不能只理解为某一次最佳设计的性能。
:::

![文章插图](/articles/2026-11-19-openai-ai-jalape-o-amd-d98e0f19/images/05.jpg)

::: image-caption
图 2：在现有 Ibex 核心上进行优化。在现有 Ibex 核心上，随着进入更高的 token 预算区间，GPT-6.2 Astra 的平均分继续上升。GPT-6 Astra 与 GPT-6.1 Sol 的表现较为接近。这张图沿用相同的评分方法，但优化对象换成了 Ibex。GPT-6.2 Astra 的曲线在较高预算下仍向上延伸，说明增加推理预算后，它还能继续找到有效修改。图中比较的是在各自可达预算下的平均分，横轴位置不同的点不能直接视为严格同预算对比，面积超限和验证失败同样会拉低曲线。
:::

## 四、根据规格说明设计 RISC-V 核心

在第二项任务中，我们向每个模型提供文字形式的需求，以及开源代码中的模板，用来展示核心如何与系统其他部分连接。模型自行决定数据如何流过核心，以及如何把工作划分到不同阶段。

### 4.1 任务设置与整体结果

> 对于每款核心，正确性检查、内存与缓存设置以及吞吐量目标，都与 RTL 优化任务保持一致。

在每次运行约 112,000 个 token 时，五个模型**根据文字需求设计核心的得分，全部高于它们尝试改进现有设计时的得分。** 这一结果在 PicoRV32 和 Ibex 上都成立。

**GPT-6.2 Astra 在 Ibex 上的提升幅度大于 PicoRV32。** 完整评测覆盖两项任务、两款核心和所有 token 预算，共有 9,881 次计入统计的运行。

### 4.2 根据 PicoRV32 规格设计核心

![文章插图](/articles/2026-11-19-openai-ai-jalape-o-amd-d98e0f19/images/06.jpg)

::: image-caption
图 3：根据 PicoRV32 规格说明设计核心。从 PicoRV32 规格说明出发，GPT-6.2 Astra 在接近 112,000 个 token 时平均分超过 0.7，并在随后两个观察到的预算档位上取得更高分数。
:::

图中模型拿到的已是文字规格和系统接口模板，可以自行安排数据通路与流水线。相比修改成熟 RTL，这种设置留下更大的重构空间，因此各模型得分普遍提高。不过，高分还可能来自删减对测试吞吐帮助不大的功能，反映的是当前评测目标下的表现，尚不能直接代表完整生产核心的设计质量。

### 4.3 根据 Ibex 规格设计核心

![文章插图](/articles/2026-11-19-openai-ai-jalape-o-amd-d98e0f19/images/07.jpg)

::: image-caption
图 4：根据 Ibex 规格说明设计核心。在 Ibex 上，根据规格说明进行设计时，GPT-6.2 Astra 在接近 112,000 个 token 时的平均分约为 0.75。在更大的共同预算下，其曲线始终高于其他模型。
:::

这张图显示，从规格出发的优势在 Ibex 上更加明显，GPT-6.2 Astra 在约 11.2 万个 token 时已接近 0.75 分。曲线之间的差距说明新一代模型能更有效地利用追加预算，但纵轴仍是相对吞吐量得分。它没有计入物理综合后的时序检查，也没有强制保留全部原始功能，与真实流片条件仍有距离。

### 4.4 评测结果的限制

从文字需求出发，模型可以省略原始核心中的部分功能，例如性能计数器和额外指令。这些功能可能对提高测试工作负载的吞吐量帮助不大，因此能够解释一部分得分优势。

如果要求保留这些功能、设置更严格的电路面积限制，并在物理综合后检查时序，测试会更接近生产芯片设计。

## 五、下一步：训练 GPT-Synopsys 使用 EDA 工具

> 我们已经证明，模型可以在 RISC-V 评测中探索新的处理器架构，也能在 Jalapeño 以及 AMD 下一代旗舰 GPU 和 CPU 等高度成熟的生产设计上，贡献此前没有的新改进。

为了让模型开发建立在可信的评估工具之上，并扩大能够处理的设计挑战范围，我们正与 Synopsys 合作训练一种新模型，使其像专家级芯片设计师一样使用 Synopsys 的 EDA 工具。相关合作见《OpenAI 与 Synopsys 发布 GPT-Synopsys：以前沿智能革新芯片设计》[3]。

![文章插图](/articles/2026-11-19-openai-ai-jalape-o-amd-d98e0f19/images/08.jpg)

**双方签署了多年协议，将共同开发并推广 GPT-Synopsys，同时采用收入分成框架**。工程师可以下达 PPA 优化、时序收敛和验证收敛等目标，由智能体运行工具、解读结果、修改设计并反复迭代，最后交由工程师审查。

::: block-1
:mdnice-highlight[该模型将运行在 OpenAI 托管的基础设施上。Synopsys 表示，客户数据不会用于训练，并会提供加密、审计和权限控制。] 相关公告主要介绍合作方式与数据保护措施，没有提供可补充到本文中的技术评测图表。
:::

::: related-title
**参考资料**
:::
[1] 《Jalapeño的首批结果展现业界领先的AI推理速度与效率》: *https://openai.com/index/jalapeno-first-results/*

[2] 《Jalapeño的首批结果展现业界领先的AI推理速度与效率》: *https://openai.com/index/jalapeno-first-results/*

[3] 《OpenAI与Synopsys发布GPT-Synopsys：以前沿智能革新芯片设计》: *https://investor.synopsys.com/news/news-details/2026/OpenAI-and-Synopsys-Announce-GPT-Synopsys-Frontier-Intelligence-to-Revolutionize-Chip-Design/default.aspx*

::: related-title
**相关推荐**
:::

::: related-links
- **[Cerebras CTO Sean Lie 深度访谈：推理的下一个前沿、Jalapeno 的真正看点、3D DRAM 堆叠、模型与芯片协同设计、芯片之外的战场](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906739&idx=1&sn=9f5d1eb21f3757c41f0f2c9185d0f3f1&scene=21#wechat_redirect)**
- **[Agentic AI狂卷芯片设计：Cadence 结构化心智模型让 Altera 验证效率快10倍 ！Tenstorrent直呼快4倍！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447897410&idx=1&sn=378a387251f87c6a23c03a9240e68370&scene=21#wechat_redirect)**
- **[Anthropic 挖来谷歌 TPU 创始人，大模型公司集体转无晶圆厂芯片公司](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447904745&idx=1&sn=45ff740c3c0c43f38b93fbf7f5afa4ac&scene=21#wechat_redirect)**

:::
