**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：Megakernel、**Together Compiler**、CUDA Graphs、**PDL**、:mdnice-bold-italic[Agent 优化]

总有朋友们调侃我们是 MegaTalk XD，在前前前前前前前前前一篇文章[拆解 GPU Megakernel 性能神话：为什么重叠收益经常被高估与低估](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907958&idx=1&sn=e4c1c1ef5d698448037efd3983fdb124&scene=21#wechat_redirect)中我们提到Megakernel 是当前硬件能力下的一种过渡式解决方案——因为硬件没有提供细粒度的跨内核资源复用能力，开发者才不得不把多个算子塞进一个内核里，自己做任务调度与资源管理。难道唱衰 Megakernel 的时代要到来了嘛？

本文还对应一篇论文是前几天发的《Together Compiler: Continual Compilation for AI Inference》。视频号前两天发了视频（文末），还没发文字解读。

> AI 推理面对的负载越来越多样。新模型架构几乎每周都在发布，推理流量会在不同 batch size 和序列长度之间变化，硬件平台也持续增加。要在这些场景中都取得最佳性能，优化框架必须跟得上这种变化。

去年，**Together AI 参与发布了一些最早的 AI Megakernel，把整个模型的前向传播放进一个高度融合的常驻 GPU Kernel 中执行**，希望省掉算子之间的启动与等待。:mdnice-bold-italic[它们刷新了速度纪录，却很难投入生产]：几个月的努力过后，团队总共只支持了一个模型、一个 batch size、一种精度和一位客户（好奇客户是谁）。

::: block-1
这项工作的源头是斯坦福 Hazy Research 在 2025 年 5 月发布的《Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B》[1]。当时针对的是 H100 上 Llama 3.2 1B、batch size 1 的单序列解码。这个负载主要受显存带宽限制，而 vLLM 和 SGLang 最多只能利用约一半的可用带宽。

研究团队用 GPU 上的解释器调度各条算子指令，把共享内存切成 13 个 16 KiB 页面，再用计数器管理指令间依赖，让整个前向传播持续加载权重。:mdnice-bold-italic[当时这套 Megakernel 在 H100 上使用了 78% 的显存带宽，速度超过 vLLM 的 2.5 倍和 SGLang 的 1.5 倍。它解决的正是小 Kernel 之间的“流水线气泡”：启动、收尾、等待尾部线程块，以及开始加载下一批权重前的空档。]
:::

视频：Together Compiler 演进过程演示。Together AI 用一段 1 分 21 秒的视频回顾这条技术路线，视频从 2025 年整个前向传播共用一个常驻 Kernel，推进到 CUDA Graph、PDL 与 Agent 共同参与的优化流程。可以把它看作全文提纲：先确认传统编译器遗漏了什么，再拆解放手 Megakernel 的收益，最后将这些收益装进可持续运行的编译系统。

- Last year we built megakernels. This year we deleted them: The road to Together Compiler
- https://www.together.ai/blog/road-to-together-compiler

::: related-title
**相关推荐**
:::

::: related-links
- **[PDL vs Megakernel：两类Kernel延迟优化方案的本质差异](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447903286&idx=1&sn=a9cff3297f146d77532935b6056a9290&scene=21#wechat_redirect)**

:::

::: related-links
- **[SGLang 开源 NVIDIA Megakernel 插件：小批量 Decode 提速 1.38 倍，重点依旧是重叠计算与通信](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908145&idx=1&sn=5b3ff50bdb878fe7b1a130da3ac44e37&scene=21#wechat_redirect)**
- **[拆解 GPU Megakernel 性能神话：为什么重叠收益经常被高估与低估](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907958&idx=1&sn=e4c1c1ef5d698448037efd3983fdb124&scene=21#wechat_redirect)**
- **[2122 Tokens/s 巅峰性能！从 MegaKernel 到 PDL：NaiveRT 将 RL Rollout 性能推向极限！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906316&idx=1&sn=a4035048c843aaace742978bd79b5704&scene=21#wechat_redirect)**

:::

> 今年，团队回头拆解这套系统的收益来源，**发现默认 Torch Inductor Kernel 加上 CUDA Graphs 和 PDL，不写任何新 Kernel，就能恢复手写 Megakernel 98% 的性能**。:mdnice-bold-italic[继续引入多 Kernel 和 Agent 搜索后，性能最高达到旧方案的 1.7 倍]，在 H100 上让 Llama 1B 超过 1100 TPS。在 B200 的 Llama 3.2 1B 上，*Together Compiler 达到 2118 tokens/s，手写 Megakernel 为 1649 tokens/s，提升 28%。*

过去两年，Together AI 一直在研究下一代推理优化系统，最终做出了持续优化 AI 推理的 Together Compiler。

下面的内容按三个问题展开：

1. Torch Compile 的配置搜索、基准测量和融合决策在**哪里遗漏性能**；
2. Megakernel 的收益能否拆成**更简单的机制**，它又会在哪些**硬件和模型上变成限制**；
3. 围绕 Agent 构建编译器时，**复杂中间表示、知识库和专家流程究竟在帮忙，还是在压缩搜索空间。**

## 本文目录

- 一、Torch Compile 的性能损失：配置难搜、测量失真、融合漏判
  - 1.1 Torch Compile 将计算图转换为 GPU Kernel 的三个步骤
  - 1.2 607 个配置项组成庞大搜索空间，最佳开关随负载变化
  - 1.3 独立基准与随机输入会选错 Kernel，测量必须回到真实前向传播
  - 1.4 贪心融合只看显存流量，会漏掉 SM 利用率收益
  - 1.5 从编译器缺陷入手，检验全手工 Megakernel 的收益来源
- 二、Megakernel 的拆解：简单机制恢复 98%，统一配置反成限制
  - 2.1 CUDA Graphs 与 PDL 把 Llama 1B 推到 Megakernel 的 96%
  - 2.2 全量屏障让大多数计算无法提前重叠
  - 2.3 细粒度 PDL 恢复 98% 预加载收益，默认 Kernel 达到 975 TPS
  - 2.4 不同硬件与现代模型需要不同启动配置，统一融合可能更慢
  - 2.5 静态规则与 Kernel 仓库都不够，Agent 需要真实数据和完整上下文
- 三、Agent 编译器的转向：删掉 BlockIR 和专家脚手架，保留测量与实验吞吐
  - 3.1 驱动层捕获补齐所有 Kernel，BlockIR 提供参数级视图
  - 3.2 指针跟踪成本超过收益，Agent 改为直接优化源码
  - 3.3 知识库、固定策略与低频通信都会限制搜索
  - 3.4 极简系统只保留高保真测量和高实验吞吐
- 四、从 Megakernel 到持续编译，真正沉淀下来的是一套优化方法

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/01.webp)

**浇个朋友加群请在 NeuralTalk 公众号后台回复：** ****浇个朋友****

## 一、Torch Compile 的性能损失：配置难搜、测量失真、融合漏判

> 十多年来，PyTorch 一直是 AI 开发的基础。它提供模块化、易用的抽象，例如 `nn.Module`，让研究者可以快速试验。**但模块化也会付出性能代价：把模型作为一连串独立操作执行，会带来可观的启动开销，限制计算与显存传输重叠的机会，并导致 GPU 资源利用不足。** 为解决这些问题，PyTorch 推出了由 Inductor 驱动的 Torch Compile，也就是“PyTorch 2.0”，用于优化和融合操作；NVIDIA 则开发了 CUDA Graphs，降低 Kernel 启动开销。:mdnice-bold-italic[这些系统已经取得很大进展，但性能差距依然存在，经常促使 Together 的研究人员开发 FlashAttention、ThunderKittens 和 Megakernel 等专用实现。]

下面先简要介绍 Torch Compile 的工作方式，再给出我们研究 Llama 1B 上 Inductor 内部机制时得到的结果。

### 1.1 Torch Compile 将计算图转换为 GPU Kernel 的三个步骤

> 从整体上看，Torch Compile 使用一套即时编译流程，把 PyTorch 操作捕获为计算图，优化计算图，再生成可执行的 GPU Kernel。关键组件包括：

- **计算图捕获。TorchDynamo 跟踪 Python 执行过程，把张量操作捕获为称为 FX Graph 的中间表示**。跟踪期间使用“虚拟张量”（fake tensors）：它们带有形状、数据类型和步长等元数据，却不分配或计算底层张量数据。:mdnice-bold-italic[编译器因此无需真的在 GPU 上执行计算，就能分析这些操作。生成的 FX Graph 可以在代码生成前继续变换和优化。]
- **算子与 Kernel。Inductor 把捕获的计算图 lowering 到自己的中间表示中**，并将操作划分为逐元素操作（如激活函数）、归约（如求和和 Softmax）、扫描（如累加和）以及模板（如 GEMM 和其他专用计算 Kernel）等类别。有些操作会调用 cuBLAS 等库中的现有实现，或调用 PyTorch 自定义算子。:mdnice-bold-italic[Inductor 将它们表示为外部 Kernel（`ExternKernel`），其内部实现通常对融合机制不可见。]
- **融合与优化。** Inductor 使用贪心的两两融合算法，决定哪些操作应合并进同一个 Kernel。`can_fuse()` 检查候选融合是否合法，`score_fusion()` 则用估算显存流量节省量等启发式规则为机会排序。算法会反复执行有收益的融合，可能把许多操作合成一个 Kernel。不过，这些决策基于局部启发式规则，并未在所有可能的 Kernel 划分和执行策略中做全局搜索。例如，即使把两个没有共同内存访问的操作放在一起能提高 GPU 利用率，Inductor 也可能拒绝融合。

::: block-1
在我们的 Llama 1B 目标负载上，Inductor 达到 669 TPS。第二章会展示，:mdnice-bold-italic[这些生成的 Kernel 有时已经足够，只需少量修改就能接近 Megakernel。但换到其他架构和更新的硬件后，Inductor 的启发式规则就跟不上了。我们研究了它最吃力的环节，得到三项发现。]
:::

### 1.2 607 个配置项组成庞大搜索空间，最佳开关随负载变化

> Inductor 提供了不少能提升性能的编译调优开关。我们发现，即便这些看似简单的配置，也构成了一个巨大而复杂的搜索空间。

**最佳优化取决于负载。** Inductor 的 freezing 开关告诉编译器，模型权重在推理期间不会改变。:mdnice-bold-italic[掌握这一点后，编译器可以提前变换权重，加快后续计算]。其中一种变换会先把权重转成 FP32，完成特定优化后再转回原来的低精度格式。:mdnice-bold-italic[我们发现，在 GPU 执行矩阵乘矩阵的大 batch 场景中，启用 freezing 能让吞吐提高 10%～ 26%。]

但在 batch size 为 1、主要执行矩阵乘向量时，同一个开关会造成 **49% 的减速**。检查后我们发现，矩阵乘向量路径没有把 FP32 转回低精度，GPU 因此仍在处理体积更大的 32 位权重。**同一个编译优化，在一种 batch size 下提速，在另一种下却明显拖慢性能。**

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/02.jpg)

::: image-caption
图 2：2022—2026 年各季度 Inductor 配置项：从 2022 年第四季度的 67 个增长到 2026 年第三季度的 607 个，仅过去一年就增加 198 个。图中持续加速增长的选项数量说明，靠经验记住几组“好用配置”越来越难。配置项还会共同改变融合、调度和内存访问，因此真正需要管理的是组合空间，而不是一串彼此独立的开关。
:::

**优化之间的相互作用难以预测。** 截至 2026 年第三季度，Inductor 提供 607 个调优开关，其中 198 个是过去一年新增的。这些开关控制 Kernel 融合、内存访问模式、调度等各个方面，其效果并不独立：单独启用 `aggressive_fusion` 会让 Llama 1B 吞吐降低 6 TPS；把它与 `combo_kernels`、`benchmark_fusion` 和 `triton.coalesce_tiling_analysis` 一起启用，吞吐反而提高 3 TPS。即使很小的配置变化，也可能带来可测量的微秒级执行时间差异。

::: block-1
**结论：** 可选优化与配置的空间很大，应该系统地搜索，而不是猜测该设置哪些开关。
:::

### 1.3 独立基准与随机输入会选错 Kernel，测量必须回到真实前向传播

> Inductor 根据基准测试框架的结果做优化决策。我们找到了两类会误导决策的测量方式，它们都会损害整体性能。

**第一，它忽略了 Kernel 性能对缓存行为的依赖。** Torch Inductor 在单独测量 Kernel 前会清空 GPU 的 L2 缓存；真实推理时，Kernel 却经常复用前序操作留在缓存中的数据。我们观察到，:mdnice-bold-italic[Inductor 的独立基准测量结果比真实前向传播慢 39%～ 58%，因为缓存复用可以减少显存访问。]

基准测试的输入也可能让缓存行为朝相反方向失真。例如，测量 `torch.embedding` 时，Inductor 会把 token ID 张量全部初始化为零，使每个 token 都访问同一条 embedding 向量。对 64K token 序列而言，这种异常高的缓存复用让 Kernel 比使用随机 token ID 时快 **2.1 倍**。

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/03.jpg)

::: image-caption
表 1：Inductor 独立基准与真实推理的 Kernel 耗时对比，Inductor 的独立基准高估了 Kernel 相对真实推理的执行时间。表中四个操作的真实耗时为 1.15 ～ 1.40 微秒，独立基准则增加到 1.66 ～ 2.05 微秒。差异最大的 Block-mask slice 达到 57.9%。这类偏差会改变候选实现的排名，尤其当几个 Kernel 的真实差距只有零点几微秒时，测量环境就足以左右选择。
:::

**第二，基准测试开销会导致错误的 Kernel 选择。** 许多解码 Kernel 只运行几微秒，精确计时非常重要。我们发现，一个完全没有执行 GPU 工作的操作，Inductor 基准框架仍报告了 2.5 微秒；其他测量结果也比 Nsight Systems 报告的 GPU 执行时间多约 3.6 微秒。**原因是该框架在清空 L2 缓存后还把 CPU 启动开销计入测量，Inductor 因此记录到了空闲时间。**

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/04.jpg)

::: image-caption
图 3：GLM 5.3 上随机输入与真实输入的 MoE grouped-GEMM 延迟。在 GLM 5.3 的 MoE grouped-GEMM 上，随机输入让测得的延迟比真实输入高 4%～ 21%。横轴的每批 token 数从 64 增至 2048 时，高估幅度在 512 token 处达到 20.9%。这说明合成数据改变的不只是绝对耗时，还可能改变最优实现；MoE 的专家路由本身由数据决定，随机分布很难复现真实负载中的专家倾斜。
:::

这些差异会导致错误的编译决策。在 Llama 1B 的输出投影 GEMM 上，Inductor 选择了 Triton Kernel，它在真实前向传播中的耗时为 **7.4 微秒，而 cuBLAS 只需 6.4 微秒**，相当于慢了 15%。在 GLM 5.3 这类由数据驱动的混合专家架构上也能观察到类似现象：如果把 MoE grouped-GEMM 的基准输入换成真实数据，PyTorch 默认基准测得的结果会慢 4%～ 21%，如上图所示。

::: block-1
**结论：** 准确的基准测试需要在真实输入数据上，从真实前向传播内部进行测量。
:::

### 1.4 贪心融合只看显存流量，会漏掉 SM 利用率收益

> Inductor 的贪心两两融合算法先判断两个 Kernel 能否合法融合，再评估融合是否能改善性能。反复执行两两融合虽然可以合并多个操作，却可能错过需要同时考虑更大 Kernel 组合或不同执行配置的机会。

我们检查了 Inductor 在 Llama 1B 上的融合决策，发现一些本该合并的 Kernel 仍被分开。例如，两个连续的 Kernel 分别执行逐元素激活和 KV 索引，本身很容易融合，但 Inductor 的启发式规则以二者没有共同内存访问为由拒绝了融合。

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/05.jpg)

::: image-caption
表 2：Llama 1B 解码中两个连续但未融合的 Kernel 启动配置，两个 Kernel 的启动配置差异明显。第一个只有 6 个 CTA，第二个有 256 个；每线程寄存器数则分别为 35 和 96。它们没有共享内存访问，所以 Inductor 估算不到融合带来的显存流量收益。但第一个 Kernel 只能占用 H100 的少数 SM，合并后可以让第二个 Kernel 的工作填补这些空闲资源。
:::

Inductor 根据估算的显存流量节省量评估候选项，因此看不到合并这两个 Kernel 的理由。但我们亲自检查后发现，第一个 Kernel 只启动 6 个 CTA，GPU 的 132 个 SM 大多处于空闲状态。把两项操作合并为一次启动，有助于减少这种浪费。

::: block-1
**结论：** Kernel 融合算法应该考虑资源利用率，不能只考虑内存。
:::

### 1.5 从编译器缺陷入手，检验全手工 Megakernel 的收益来源

这些发现都**暴露了 Inductor 的局限，它们会让 GPU 资源闲置**。

::: block-1
围绕下一代推理优化系统这个更大的目标，我们转向光谱的另一端：Megakernel。:mdnice-highlight[如果完全移除编译器，手工控制技术栈的每一层，性能收益究竟来自哪里？我们希望借这个问题找到一种折中方案]，用尽量低的复杂度自动获得 Megakernel 级别的性能。
:::

## 二、Megakernel 的拆解：简单机制恢复 98%，统一配置反成限制

> 自从我们提出 Megakernel 以来，它启发了越来越多关于下一代 AI 编译器和 GPU 执行系统的研究。这一部分会回顾当初为什么要构建它、它怎样工作，以及我们尝试把它投入生产后发生了什么。

**是什么促使我们开发 Megakernel？** 传统推理引擎通常借助 Torch Compile 和 CUDA Graphs 等框架，把模型作为一串 Kernel 执行。我们观察到其中三类低效率来源：

| 低效源头 | 描述 |
| --- | --- |
| Kernel 启动开销 | 每次启动 Kernel 都会产生调度与分发成本。CUDA Graphs 能大幅降低 CPU 启动开销，却无法消除执行一串独立 GPU Kernel 的全部成本。 |
| 重叠机会有限 | 传统的 Kernel 边界会阻碍有用的操作重叠。例如，当前层还在计算时，本可以从 GPU 显存预取下一层权重，让内存传输与算术运算同时进行。 |
| 负载不均衡 | 一块 GPU 包含许多流式多处理器（SM），工作很难完美地分配到所有 SM 上。有些 SM 会先于其他 SM 完成分配的线程块，导致执行资源闲置。更灵活的调度器可以在 SM 空闲时重新分配工作。 |

为解决这些低效率问题，我们围绕**一个执行整个模型前向传播的常驻 GPU Kernel** 设计了 Megakernel。系统不再为每个操作启动新 Kernel，而是让线程块常驻 GPU，在其中调度后续操作。我们用专用 warp 协调执行，管理共享内存等资源，并向不同 SM 分配工作单元。共享内存还被划分为固定大小的“页”，让操作可以在执行过程中动态申请和释放容量。

::: block-1
最终得到的是一套高度优化的执行系统：它能消除中间 Kernel 启动，让不同操作重叠执行，并动态管理 GPU 资源。在 Llama 1B 上，我们的 :mdnice-highlight[Megakernel 达到 990 TPS，比 Inductor 的 669 TPS 提高 48%。但我们也因此必须自行构建大量调度、同步和内存管理基础设施。]
:::

> 随后，我们尝试把 Megakernel 投入生产。

2025 年下半年，Together AI 一位非常优秀的研究团队成员花了数月与生产推理引擎搏斗😅：集成分页 KV Cache、移植到 Blackwell GPU、调试竞态条件，还要处理受控基准测试之外出现的许多实现细节。

付出这些努力之后，我们最终得到的是……**一个 Llama 1B Megakernel，只支持一个 batch size（1）、一种精度（BF16）和一位客户。**

性能令人印象深刻，灵活性却不行。

> 这段经历留下了一个问题：:mdnice-bold-italic[Megakernel 很快，是因为所有计算都在一个巨大 Kernel 中运行，还是因为它实现了少数几项有价值的优化——消除启动开销、重叠操作，并在 SM 之间均衡工作？]

为研究这个问题，我们从 669 TPS 的 Torch Compile 出发，逐项消融 Megakernel 提供的优化。**结果发现，只用两种 NVIDIA 机制和 Inductor 默认生成的 Kernel，就能达到优化后基线的同等性能。** 考虑到许多研究团队构建了复杂得多的编译器和 Megakernel 系统，却仍达不到这个目标，这个结果颇令人意外。最终，我们发现，**把 Megakernel 当成系统目标并不合适**，主要有两个原因。

- 第一，消除 Kernel 启动和重叠操作其实不需要 Megakernel。
- 第二，不同硬件和现代模型架构会暴露 Megakernel 的僵化与次优之处。

### 2.1 CUDA Graphs 与 PDL 把 Llama 1B 推到 Megakernel 的 96%

> Megakernel 提供了一种清晰的抽象，让计算与内存操作可以细粒度重叠。实现这种重叠主要涉及三件事：尽量降低 Kernel 启动开销，减少 SM 空闲造成的尾部效应，以及让内存预取与计算重叠**。下面逐项分析，也说明为什么不必用单个常驻 Kernel，就能充分实现这三个目标。**

**启动开销。** Kernel 启动的成本很高。在 PyTorch 中，GPU 操作会经过 ATen 分发机制，根据输入形状、数据类型和布局选择高性能实现。对 H100 上 Llama 1B 的下投影操作而言，这部分需要 37 微秒，是 Kernel 本身 15 微秒 GPU 执行时间的两倍多。即使完全移除 PyTorch、改用纯 C++ 启动，每次仍需约 2 微秒；典型前向传播包含数百个 Kernel，这些成本会不断累积。

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/06.jpg)

::: image-caption
图 4：H100 上 Llama 1B 下投影操作的性能分析轨迹。性能分析轨迹中，`aten::linear` 的 CPU 操作跨度达到 37.958 微秒，底层 GPU Kernel 的实际工作只有约 15 微秒。上方一长条主要反映框架分发和启动流程。这个对比也说明，优化小模型解码时，仅改进 GEMM 内部计算并不够，GPU 外的准备时间同样会直接进入每个 token 的延迟。
:::

**PyTorch 推荐的解决方案是 CUDA Graphs。** 这项驱动层功能可以捕获一串 GPU 操作，再以低得多的 CPU 启动开销重放。:mdnice-bold-italic[代价是捕获的计算图会占用 GPU 显存，收益则是启动开销降到约 1 微秒。] 把 CUDA Graphs 加到 Torch Compile 上后，Llama 1B 的性能提高到 864 TPS，相当于 Megakernel 的 87%。

**为了进一步缩小差距，我们研究了程序化依赖启动（Programmatic Dependent Launch，PDL）。** 这项 CUDA 机制允许后一个 Kernel 在前一个尚未结束时开始执行。:mdnice-bold-italic[从概念上说，PDL 让硬件可以在 SM 空出来时，把下一个 Kernel 的线程块分发进去。] 当时 Torch Inductor 的 Triton 后端没有开放我们需要的 PDL 控制，因此我们把生成的 Kernel 编译到 PTX——NVIDIA 的底层 GPU 指令语言——并插入两条指令：在每个生产者 Kernel 末尾加入 `griddepcontrol.launch_dependents`，在消费者 Kernel 开头加入 `griddepcontrol.wait`，保证同步。**只做这些小修改，性能就达到 953 TPS，相当于 Megakernel 的 96%。**

CUDA Graphs 和 PDL 的启动开销仍不为零。不过，Megakernel 也没有真正消除这些成本，只是把启动开销换成了 Kernel 内部相近的同步成本。

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/07.jpg)

::: image-caption
表 3：H100 和 B200 上不同启动机制的同步成本。普通 `cudaLaunchKernelEx` 在 H100 和 B200 上分别花费 2077 和 2496 纳秒；CUDA Graph 加 PDL 则降到 645 和 642 纳秒。Megakernel 的网格同步分别为 646 和 795 纳秒，与 CUDA Graph 加 PDL 很接近。也就是说，常驻 Kernel 只是把跨 Kernel 的等待搬进 Kernel 内部，并没有让同步免费。
:::

上表中的成本，是从第一个 Kernel 结束，到第二个 Kernel 中同步原语（如适用）结束的时间。对 PDL 来说，如果只计算两个 Kernel 之间的间隔，实际间隙分别为 577 和 516 纳秒。**有趣的是，Kernel 内同步在 B200 上略慢于 H100，因为 B200 分成了两个独立裸片。** 在单个裸片上测量时，其同步成本与 H100 上相同数量 SM 的成本一致。

### 2.2 全量屏障让大多数计算无法提前重叠

> **计算重叠。** 当一个 Kernel 的工作无法均匀分配给所有 SM 时，就会发生**波量化（wave quantization）：部分 SM 只能闲置，直到最慢的工作完成。** Megakernel 可以让已经完成操作的 CTA 立即开始下一条指令，无需等待整个网格完成，从而减少浪费。:mdnice-bold-italic[不过，实际收益有限，因为模型层中存在固有的串行点]，任何 Kernel 结构都无法移除。

在我们的 Llama 1B H100 Megakernel 中，每层五条生产者—消费者屏障边里，有三条需要全量屏障；第四条实际上也接近全量，因为后一个 Kernel 的单个 CTA 依赖前一个 Kernel 的 128 个 CTA：

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/08.jpg)

::: image-caption
表 4：Llama 1B Megakernel 中各算子边界的屏障类型。五条边界中，只有 QKV/RoPE 到部分注意力、上投影到 Down-proj 使用细粒度等待，其余三条都要求全量同步。最后一条虽然标为细粒度，却需要等待前一个 Kernel 的 128 个 CTA，效果接近全量屏障。因此，大部分计算 warp 无法提前进入下一步，常驻 Kernel 的调度自由受到模型依赖关系本身的限制。
:::

大多数 Kernel 边界都要求前一个 Kernel 完成整个网格的同步。

这一点很重要：一层中的多数计算 warp 往往无法提前执行，必须先等上一条指令的 CTA 完成。这些全量屏障抵消了常驻 Kernel 的收益，因为 Kernel 内一次全网格同步的成本，与启动一个全新 Kernel 相当。我们修改了旧的 Megaprofiler，让它记录计算 warp 的实际开始和结束时间，而不只是 SM 首次进入的时间，由此可以看出提前完成了多少有效计算。**下面两张图对比了 Megakernel 宣称的理想重叠与更贴近实际的情况。值得注意的是，只有注意力指令真正利用了计算重叠。**

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/09.webp)

::: image-caption
图 5：Megakernel 宣称的理想计算重叠。理想情况下，QKV+RoPE、注意力、O-proj、Up/Gate+SiLU 和 Down-proj 在各 SM 上形成紧密接续的彩色区带，前后操作之间几乎没有空档。这张图只展示各操作的位置，没有画出等待时间，因此容易让人高估常驻 Kernel 可以跨边界重叠计算的程度。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/10.jpg)

::: image-caption
图 6：Megakernel 的真实计算重叠与屏障自旋。加入屏障自旋后，灰色斜线填满了大部分操作边界，大量 warp 虽已进入 SM，却在等待前序 CTA 完成。只有粉色注意力区域表现出较明显的提前计算。两张图使用相同时间轴，直接说明 Megakernel 的结构并不会消除数据依赖，等待只是从 Kernel 之间转移到了 Kernel 内部。
:::

### 2.3 细粒度 PDL 恢复 98% 预加载收益，默认 Kernel 达到 975 TPS

**内存重叠。** 早期 Megakernel 把每个 SM 的共享内存划分成页，一条指令用完就立即释放，让下一条指令可以在当前指令收尾时，把数据预取到释放出来的空间。然而，这项优化只占整个前向传播执行时间的 3.3%。完全不做内存预加载，TPS 也只从 990 微降到 961。

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/11.jpg)

::: image-caption
图 7：开启与关闭内存预加载的执行时间构成。开启预加载时，前向传播总耗时为 1036 微秒；关闭后为 1058 微秒，差距只有 22 微秒。等待其他 SM 的时间反而从 352 微秒降至 302 微秒，说明预加载减少的计算后等待，有一部分被其他调度成本抵消。共享内存分页能带来收益，但幅度不足以证明整套复杂机制不可或缺。
:::

> 收益虽然很小，我们还是想知道：**要取得相同的内存预取收益，是否真的需要复杂的内存分页机制？为此，我们进一步细化了 PDL 指令的位置。** 只要把 `griddepcontrol.wait` 放到首次读取前序输出之前，消费者 Kernel 就能在前一个 Kernel 仍在计算时预加载权重。:mdnice-bold-italic[这个简单做法让 PDL 恢复了分页内存预加载收益的 98%。]

**Megakernel 式预加载还会带来 PDL 没有的额外成本**。等待前一个操作完成的加载 warp 会常驻 SM 并自旋。这些轮询与计算 warp 的 warp shuffle 共用同一条 SM 队列；队列填满后，计算 warp 也会停顿。:mdnice-bold-italic[在 Llama 1B 的 attention→oproj 边界，oproj 的加载 warp 等待注意力操作完成时会自旋，相比朴素 PDL 多出 1.3 微秒开销。]

提前预加载权重有时也毫无作用。只有生产者 Kernel 留下空闲显存带宽时，重叠内存加载才有帮助。在 Llama 1B 的 downproj→QKV 边界，带宽已经完全饱和，提前加载 QKV 权重会让 downproj 慢 2.2 微秒，同时让 QKV 操作加快相近的时间。因此，即使把两者作为两个独立 Kernel 启动、不做内存重叠，总耗时也相同。

我们之前的 Hazy Megakernel 支持越过紧邻的下一条操作进行前瞻预取。这样，Llama 1B 的上投影就能在 oproj 和注意力仍在完成时开始加载权重。PDL 假设执行只有一条流，单靠它做不到这一点。不过，启动专用的 L2 预取 Kernel 可以达到类似效果。

::: block-1
把这些结果放在一起，:mdnice-highlight[默认 PyTorch Inductor Kernel 加上 CUDA Graphs 和细粒度 PDL，就能达到 975 TPS，相当于手写且充分优化的 Megakernel 基线的 98%，全程没有编写任何一个新 Kernel，也没有使用复杂内建函数。] 只靠 CUDA Graphs 和 PDL，Megakernel 从降低启动开销和最大化重叠中得到的各项收益，都能分别实现。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/12.jpg)

::: image-caption
图 8：从 PyTorch eager 到 Together Compiler 的性能变化。Llama 1B 在 H100 上，从 PyTorch eager 的 26 TPS 起步，经 CUDA Graph、Triton PDL、自定义 PDL lowering 和细粒度 PDL，依次达到 864、895、953 和 975 TPS，逐步逼近 Megakernel 的 990 TPS。Together Compiler 最终达到 1137 TPS。后半段收益来自 Agent 继续改写和融合 Kernel，前面的简单机制则已经拿走了大部分易得的收益。
:::

只增加几项简单机制，PyTorch 在 H100 的 Llama 1B 上就能达到与高度优化 Megakernel 大致相当的性能。

### 2.4 不同硬件与现代模型需要不同启动配置，统一融合可能更慢

> 简单机制已经能恢复几乎全部 Megakernel 性能，但还有一个更宽泛的问题：**Megakernel 有没有可能不只是多余，还会主动拖累性能？** 我们发现，:mdnice-bold-italic[Megakernel 的一体化结构会带来负面影响，因为硬件资源限制和现代模型架构] 需要灵活、可变化的设计。

**常驻 Kernel 迫使硬件做出取舍。** Megakernel 让所有指令共用固定的启动配置，限制了 Kernel 设计。从 warp 数量、寄存器预算到 cluster 形状，所有操作都必须一致。调度时，每个 CTA 会从每个 SM 的 65536 个寄存器堆中分配寄存器。我们的 H100 Llama 1B Megakernel 使用 20 个 warp，其中 16 个负责计算、4 个负责控制，因为 batch size 1 的短解码指令把各行分给更多 warp 后，可以更快完成。但较重的 Tensor Core GEMM 使用 12 个 warp 时表现最好。Hopper 的 wgmma 会把累加结果放进寄存器，warp 超过 12 个后，最佳 tile 已装不进寄存器内存。如果强迫该操作也使用 20 warp 的同一指令，GEMM 会慢 1.2 ～ 1.5 倍。Blackwell 的 tcgen05 会把结果累加到 Tensor Memory，因此没有这个问题；但 AMD 等其他硬件仍会遇到类似限制，所以这一点依然重要。

**Megakernel 还会增加 SM 指令缓存的压力。** 指令缓存是一小块缓冲区，保存 SM 正在执行的机器码。把整个模型打包进一个二进制的代价很高，生成的机器码经常超过指令缓存容量。:mdnice-bold-italic[新操作开始时，SM 为腾出空间会驱逐前一个操作的指令。同一操作稍后重复时，Kernel 又必须从内存取回这些指令，产生额外开销。]

**现代架构无法塞进单一配置。** Llama 1B 是传统的稠密 MLP、基于 GQA 的 Transformer；现代模型则混合了不同注意力变体、稀疏专家和并行方案，每一部分都有各自偏好的启动配置。

::: block-1
Blackwell 上的 Kimi K3 就是一个例子。模型交替使用 KDA 和 MLA 层，它们的 Tensor Core 指令各自适合不同的 `cta_group` 模式：KDA 适合单 CTA，MLA 适合 CTA 对。:mdnice-highlight[PTX 禁止在一个 Kernel 中混用这两种模式，因此 Megakernel 无法同时让两类 Kernel 都以性能最佳的结构运行。]
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/13.jpg)

::: image-caption
图 9：共享启动 cluster size 对 Kimi K3 不同算子的性能影响。热图中的数字表示被迫共享某个 cluster size 后的性能损失百分比。KDA 输入和输出投影在 size 2 下无损失，DSA 输出投影与 MoE 路由/潜在投影却在 size 8 下最好。没有任何一个固定尺寸能同时满足四类操作，强行统一最高会多付出 19.3%。不同算子的最佳配置确实可能互相冲突。
:::

> Kernel 的形状和大小各不相同，别把它们强塞进同一个模子里！

**推理时，不同 Kernel 可能需要不同并行方案，这会影响理想配置。** 对 K3 来说，我们有时希望 MoE GEMM 使用张量并行，而注意力投影使用数据并行。在这种配置下，TP GEMM 处理的 token 数多 8 倍，最佳 cluster size 也与 ADP 投影不同。:mdnice-bold-italic[强迫二者进入同一个 Kernel、使用同一个 cluster size，会造成 5%～ 19% 的减速。]

检查开源 Kernel 后，我们还发现，**把操作从融合 Kernel 中拆出来，有时反而更快。** 在专家路由不均衡时，:mdnice-bold-italic[把 Kimi K3 的专家分发转移到 GPU 拷贝引擎，比 Mixture of Kittens 的 MoE Megakernel 快 6.9%。] 此外，FlashInfer 的 MegaMoE 把分发拆成独立的小 Kernel，不再与 GEMM 融合后，速度提高了 17%。**为了融合而融合，并不总是理想选择。**

### 2.5 静态规则与 Kernel 仓库都不够，Agent 需要真实数据和完整上下文

> 经过这些研究，我们认识到，Megakernel 虽然有趣，却未必总是理想目标。与把所有操作融合成一个常驻 Kernel 相比，更重要的任务是找到应该耦合在一起的操作组合，再分别调优。

最初，我们构建了一个传统的规则驱动编译器来解决这个问题。它包含大量手工工作，涉及 PTX lowering、对融合决策做动态规划、跟踪 CTA 依赖，以及细粒度插入 PDL。**虽然它在 Llama 1B 上有效，但我们认为这套设计仍然太僵硬，难以推广到任意真实推理负载并扩大规模。**

**我们需要一个能持续适应、快速探索优化空间的系统。** 3 月进行这些实验时，我们注意到编程 Agent 编写 GPU Kernel 的能力已经显著提高。:mdnice-bold-italic[于是产生了一个直接的初步想法：提前建立由 Agent 生成的 Kernel 仓库，编译时把 Torch 计算图中的操作映射到仓库里的优化实现，再替换进去]。**结果发现这条路效果不好。Kernel 的最佳优化取决于模型、负载和周围操作，静态仓库很难把这些因素都考虑进去。**

::: block-1
**合成输入还会误导 Agent。** 例如，一个 Agent 编写的 top-k 索引 Kernel 把注意力分数分进 2048 个直方图桶，然后在包含第 2048 大分数的桶里，用两两比较为候选排序。随机输入下，它只需 20 微秒；但真实输入含有许多 ReLU 产生的精确零值，候选集中进一个桶，触发二次方级工作，运行时间飙升到 62 毫秒。:mdnice-highlight[要让 Agent 生成的优化经得起生产环境考验，就必须给它真实数据和完整执行上下文。]
:::

这些发现改变了我们的目标：**怎样构建一个以 Agent 为中心的编译器，用合适的基础设施让 Agent 高效、准确地优化前向传播？**

## 三、Agent 编译器的转向：删掉 BlockIR 和专家脚手架，保留测量与实验吞吐

> 决定让 Agent 驱动优化后，我们开始思考：**要让 Agent 理解模型前向传播并保证正确性，需要怎样的基础设施？** 作为底层系统爱好者，我们起初认定严谨的结构必不可少。但随着 Agent 能力增强，我们发现这些假设并不成立，也敢于把更复杂的任务交给它们。

最终系统经历了两个阶段。第一阶段，我们构建精细的基础设施，帮助 Agent 理解模型前向传播；第二阶段，我们专注于 Agent 策略和上下文管理工具，包括知识库、提示词和研究图。**两个阶段得到的结论都是：最好把这些基础设施全部移除，让 Agent 自由探索。** 😅

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/14.jpg)

::: image-caption
图 10：一个快乐而自由的 Agent。原文用“一个快乐而自由的 Agent”概括这一阶段的变化。图片本身只是轻松的插曲，对应的技术决定却很具体：团队先后移除了强制使用的 BlockIR、专家知识库、预设优化顺序和研究记录图，让 Agent 直接修改前向传播源码，把基础设施集中在真实测量与快速实验上。
:::

### 3.1 驱动层捕获补齐所有 Kernel，BlockIR 提供参数级视图

> 生产推理引擎会从 Python、C++ 和外部厂商库中分发 Kernel，代码总计可达数百万行。为了让 Agent 清楚看到实际执行内容，我们原以为必须把每次 Kernel 启动捕获成整洁的中间表示，供 Agent 优化时使用。我们猜测，没有这种结构，Agent 很难在现代引擎的复杂代码中找到方向。

我们从 PyTorch 的 FX Graph IR 开始，但很快发现它不足以描述现代推理引擎，因为许多 Kernel 调用对 PyTorch 不可见。例如，在 TensorRT-LLM 上运行 Kimi K2.6 时，解码层的 24 个 Kernel 中有 23 个通过 C++ 分发，被视为“自定义 Torch 算子”，Torch Inductor 因而看不到内部细节。Inductor 只把每个操作视为带输入、输出张量的函数调用，完全不知道 Kernel 的内部实现和细节。为此，我们把 PyTorch FX Graph 扩展成自定义中间表示 **BlockIR**，再交给 Agent。

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/15.jpg)

::: image-caption
图 11：在驱动层捕获 Inductor 看不到的 Kernel。厂商库中的 Kernel 经 Driver API 启动时，Tracer 借助 NVIDIA CUPTI 或 AMD rocProfiler 进入回调，记录 Kernel 身份、启动属性和参数缓冲区，再让 GPU 继续执行。捕获位置位于驱动调用层，因此无论上层来自 Python、C++ 还是 cuDNN、cuBLAS，都能进入同一份执行记录。
:::

**BlockIR：** 由于 FX Graph 无法展示所有 Kernel，**我们在更低一层的驱动位置构建了自己的捕获系统。所有 Kernel 无论来自哪里，都会经过驱动启动调用。** 借助 NVIDIA 的 CUPTI、AMD 的 rocProf 等底层跟踪工具，我们捕获每次 Kernel 启动及其参数缓冲区，再把原始 GPU 指针替换成符号引用，使其能在运行时追溯到 Python 或 C++ 源码中的对应参数。:mdnice-bold-italic[由于捕获发生在正在运行的推理引擎中，每次启动还附带了实际使用的真实输入。]

> 下面是一次 Kernel 启动的捕获数据示例。它同时保存了启动配置、参数布局和指针地址，后续再把地址映射回可读的变量名：

```
{  "seq": 945, "event": "launch", "mark": 2,"time_us": 1787159477656781,"symbol": "_ZN12tensorrt_llm...fused_a_gemm_kernel...","module_sha": "f63caa0fd3398cc69a914fc8ac66787d5b00d99e","route": "cuLaunchKernelEx", "argsrc": "kp","grid": [132,1,1], "block": [256,1,1], "shmem": 197632,"nattr": 1, "attr_stride": 72,"attrs": "0600000000000000...","params": [    {"o":0,"off":0,"sz":8}, {"o":1,"off":8,"sz":8},    {"o":2,"off":16,"sz":8}, {"o":3,"off":24,"sz":4}  ],"pbuf_size": 28,"pbuf":"004060dfce750000 000000d2d3750000 009022add1750000 04000000","ptrs": [    {"o":0, "off":0, "v":"0x75cedf604000",     "base":"0x75cedf600000", "size":2097152},    {"o":1, "off":8, "v":"0x75d3d2000000",     "base":"0x75d3d2000000", "size":31457280},    {"o":2, "off":16, "v":"0x75d1ad229000",     "base":"0x75d1ad200000", "size":2097152}  ]}
```

这些捕获信息很有用，却难以让 Agent 和人直接理解。于是，我们进一步继承 PyTorch 的 `TorchDispatchMode`，跟踪每次参数声明和内存分配，把捕获的原始指针映射回源码中可读的变量。重映射完成后，就得到了下面的 **BlockIR**：它跟踪前向传播中的每个 Kernel 和参数，为 Agent 提供一种结构化机制，用于分析 Kernel 启动的参数。

```
rank: 1allocations:-id:alloc_00002extent:114688members:-operand:layer_in_hidden_states    offset:0    extent:114688    role:inputlaunches:-id:launch_00000grid:[132,1,1]block:[256,1,1]shmem:197632packed_size:28pointer_fields:-offset:16    width:8    operand:layer_in_hidden_states    target:      kind:allocation_group      group:alloc_00000      member_offset:0-id:launch_00001....-id:launch_00002....
```

这段 BlockIR 把 `launch_00000` 参数缓冲区中偏移 16 的 8 字节字段，关联到名为 `layer_in_hidden_states` 的输入张量。相比只有十六进制地址的原始记录，Agent 可以据此判断一次启动读取了哪个逻辑对象。

### 3.2 指针跟踪成本超过收益，Agent 改为直接优化源码

> 这套方案运行得不错，但让 Agent 从 BlockIR 视角优化，并把 Agent 输出用于生产流量时，我们遇到了几类挑战：

- **优化空间受限。** BlockIR 只包含 Agent 可以修改的一串 Kernel 启动，使 Agent 无法优化主机侧逻辑。例如，在 Kimi K3 中，改写 MLA 元数据规划步骤，让注意力计算把长序列拆到多个线程块上，可以让 MLA Kernel 提速 1.7 ～ 2.5 倍。FX Graph 和 BlockIR 都无法表达这项优化，因为是否拆分由主机在 Kernel 启动前决定。
- **指针级正确性的成本。** BlockIR 依赖引擎启动时，把每一层的符号指针绑定到实际数据。严格的输入、输出指针匹配和预先确定的缓冲区偏移确实提供了正确性保证，却也让系统变得脆弱。

BlockIR 跟踪每次启动中的每个指针，因此所有优化都必须维持这种跟踪。Kernel 融合等优化会改变两个 Kernel 合并后保留下来的参数集合，处理时需要格外小心。融合必须把新 Kernel 参数缓冲区中的每个字节，映射回被它替代的启动。如果参数类型清楚，例如单个 int、指针或 bool，这项工作很直接；但厂商 Kernel 可能传入捕获系统无法理解的任意参数结构。遇到 struct 时，我们得到的只是一段不透明的字节缓冲区，必须自行拆解，再关联到已知内存分配。

识别指针本身也很脆弱。PyTorch 的缓存分配器会在同一层内为许多张量复用同一地址，所以为了命名每个指针，我们需要把钩子记录的启动时间戳与 PyTorch 分配器历史对齐。但两者使用不同的时钟，微小偏差就可能引发错误。在 AMD 上运行 GLM 5.3 时，两种时钟最多漂移 325 微秒，导致指针被归到错误的分配记录，Kernel 实际读写的缓冲区也被标错。

这些问题都可以解决，但我们发现，Agent 花在调试指针跟踪上的时间，已经超过寻找优化的时间。于是我们决定简化。看到最新前沿模型的进步和上下文压缩质量的提高后，我们直接让 Agent 生成前向传播。没有捕获系统，没有 BlockIR，只有**源代码**。详细的 IR 在某些情况下可能仍然重要，例如帮助 Agent 进行形式化验证推理；但我们发现，直接优化前向传播源码非常有效。

### 3.3 知识库、固定策略与低频通信都会限制搜索

> Agent 现在可以修改源码，也能获得真实数据测量结果。但和多数 Agent 优化系统一样，我们以为它们仍需要结构化指导。我们建立了专家整理的知识库，规定 Agent 记录发现和实验时使用的数据结构，还设计了人工筛选的优化策略，例如用 Roofline 成本模型或实际耗时对优化目标排序，要求 Agent 先处理排名靠前的目标。

这些选择在开发的某些阶段都曾有帮助。然而，随着编程 Agent 快速进步，我们重新检查了这些假设。逐项消融后，我们意外发现，原本用于指导 Agent 的脚手架已经开始限制它们。不能由此断言这些想法一定有错；**真正的问题是 Agent 对给定结构和上下文非常敏感，帮助与伤害之间只有很窄的界线。**

下面是具体例子。

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/16.jpg)

::: image-caption
图 12：知识库消融实验。在 MiniMax-M3 第 3 层、B200、TP4、batch size 1 的 10 轮 Agent 试验中，多策略集成不使用知识库时达到 5.85 倍加速，加入知识库后降至 4.75 倍；单一策略的两条曲线几乎重合。知识库主要限制了不同策略组合继续向上搜索，对单独一条策略的早期探索影响较小。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/17.jpg)

::: image-caption
图 13：Agent 通信频率对优化结果的影响。高频通信的 Agent 在 10 轮后达到 7.72 倍加速，低频通信为 6.20 倍，完全不通信只有 4.82 倍。完全独立看似能保留搜索多样性，实际却让多个 Agent 重复尝试相同方向。持续交换结果可以更早排除无效路线，同时把有效的改动传给其他并行搜索者。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/18.jpg)

::: image-caption
图 14：朴素集成与六种专家策略的对比。不给专家策略的朴素集成达到 6.20 倍，比按六种人工策略组建的集成高 26%；后者为 4.92 倍。六条专家策略单独运行时只达到 3.1 ～ 4.3 倍。人工策略覆盖了融合、通信计算重叠和 Megakernel 等已知方向，却也缩小了 Agent 可以自由尝试的优化顺序。
:::

- **知识库。** 我们的系统使用一个知识库，积累底层技巧、开源与内部库中的 Kernel，以及热门公开 Kernel 优化仓库里的材料。消融实验发现，加入知识库后，性能可能比不使用知识库的 Agent 差 25%～ 31%。知识库没有加快搜索，反而把 Agent 锚定在已知优化模式上，妨碍它们更有效地发现新方法。
- **专家策略。** 起初，我们给每个并行 Agent 分配一种不同的书面策略，例如侧重融合、通信—计算重叠或 Megakernel。最后发现，只告诉每个 Agent“让这个前向传播尽可能快”，效果就超过了手写指南。查看日志后，我们发现，预先规定优化顺序，例如根据 Roofline 或实际耗时给 Kernel 排名，会让系统陷入局部最小值，因为优化的应用顺序本身会限制后续工作的性能上限，这就是华盛顿大学 PLSE 文章《What is the phase ordering problem and can equality saturation help?》[2]讨论的编译器阶段排序问题。

阶段排序问题在传统编译器中同样存在。编译器通常把常量折叠、死代码消除、函数内联等优化组织成固定的 pass 流水线，但前一项变换可能创造或破坏后一项优化的机会。例如，表达式 `(a * 2) / 2` 如果先重结合为 `a * (2 / 2)`，就能继续简化成 `a`；若先把 `a * 2` 改成左移 `a << 1`，后续简化机会反而消失。

真实编译器有数十乃至数百个 pass，不可能为每个程序穷举所有顺序。:mdnice-bold-italic[华盛顿大学 PLSE 的原文进一步介绍了用 e-graph 同时保存多个等价版本、缓解固定顺序影响的方法。Together 的 Agent 实验体现了同一现象：专家指定“先做 A、再做 B”，可能会封死另一条更快的优化路径。]

- **研究与日志数据结构。** 为避免 Agent 重复失败实验，并帮助它们利用早期发现，我们最初强制 Agent 用类似 DAG 的结构记录工作。每次优化都要在图中创建节点，表示假设、实验和候选 Kernel；我们还提供 CLI，方便 Agent 查询和解析这套结构。消融后发现，额外的记录工作挤占了优化时间。每轮试验中，Agent 最多把 43% 的 CLI／工具调用用于研究跟踪和数据结构检查，这些时间几乎没有产生优化价值。
- **Agent 集成。** 并行运行 Agent 的主要目的之一，是探索优化空间中的不同路径，避免阶段排序问题。为防止 Agent 收敛到相同路线，我们曾推测低频通信最好：先让 Agent 独立探索，再定期集成各自发现。但实际结果是，并行 Agent 之间出现大量重复，把算力浪费在相同工作上。最终方案使用轻量留言板，让 Agent 快速、持续地交流。

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/19.jpg)

::: image-caption
图 15：Together Compiler 早期版本的研究日志演示。这段早期演示展示了 Agent 修改候选实现、运行测量并记录结果的循环，此处截取其中一帧，点击查看原视频[3]。它对应的是仍带较多研究记录结构的旧版本。后来团队删掉了繁重的图结构，让 Agent 通过留言板共享进展，把更多工具调用用于真正生成和测试优化。
:::

### 3.4 极简系统只保留高保真测量和高实验吞吐

> 移除这些结构后，留下的是一个极简系统，只专注两件事：为 Agent 提供高保真测量，并保证很高的 Agent 实验吞吐。我们在前一篇《Together Compiler: Continual Compilation for AI inference》[4]中，更详细地介绍了怎样通过**分级常驻引擎（Tiered Persistent Engine）** 实现这一点。

传统做法会让 Agent 每测试一个候选实现，就重启 vLLM、SGLang 或 TensorRT-LLM，初始化进程、加载权重、配置 KV Cache、预热 JIT 和自动调优，合计约 467 秒。

常驻引擎只启动一次，随后热加载不同的候选前向传播，无需反复重启，把进入服务状态的时间缩短到约 9 秒。测量又分成两层：快速引擎只加载少数层，用于低波动、高频率的迭代；较慢引擎加载更多层，用真实数据分布验证优化是否仍然成立。前一篇报告的整体实验吞吐，比基线 Agent 性能优化系统高 252 倍。高保真与高效率因此可以同时保留，Agent 不必在“真实但很慢”和“快速但失真”之间二选一。

> 今天，正是这套极简系统驱动着 Together Compiler。TKCC 在不超过两个节点上运行不到 24 小时，就能做到：

- **超过手工调优的 Megakernel**，生成的实现相对 Megakernel 基线最高取得 1.7 倍 TPS。
- **登顶引擎排行榜**，相对高度优化的基线最高提速 2.6 倍，并在 MiniMax M3.1-Flash 和 DeepSeek v4.1-Flash 上分别以 1111 TPS、1205 TPS 创下低延迟性能的最佳结果。
- **跨代码库和领域泛化**，在天气建模、偏微分方程、时间序列和生物学等开源代码库上最高提速 6.4 倍。

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/20.jpg)

::: image-caption
图 16：H100 上 Together Compiler 与 Megakernel 等基线的对比。在 H100 的 Llama 1B、batch size 1 解码中，输出长度从 256 增至 65536 时，Together Compiler 分别达到 1137、1127、1079、971 和 731 TPS，均高于 Hazy Megakernel、Mirage、VDCores 及两组 Torch CUDA Graph 基线。长输出下各方案总体下降，Together Compiler 仍保持领先，说明收益没有局限于某个短序列点。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/21.jpg)

::: image-caption
图 17：B200 上 Together Compiler 与 Megakernel 等基线的对比。同一负载换到 B200，Together Compiler 在五种输出长度下达到 2118、2011、1945、1871 和 1482 TPS。最短输出长度相对 Hazy Megakernel 的 1649 TPS 高约 28%。这组结果与开头的 1.7 倍对应不同比较对象：28% 是 B200 上相对手写 Megakernel 的提升，1.7 倍则对应 H100 上的特定基线与负载。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/22.jpg)

::: image-caption
图 18：SGLang、B200 上吞吐与单用户速度的权衡。横轴表示 P90 单用户 token/s，纵轴表示每块 GPU 的总 token/s，曲线越靠右上越好。DeepSeek V4.1-Flash 与 GLM-5.3 两组实验中，Together Compiler 在多数单用户速度点上提供更高的 GPU 总吞吐。相同用户体验下可以服务更多并发，是这些曲线相较单个峰值 TPS 更有生产意义的地方。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/23.jpg)

::: image-caption
图 19：vLLM 在 B300 与 B200 上的吞吐和交互速度。Kimi K3 使用 vLLM、B300，MiniMax-M3.1-Flash 使用 vLLM、B200。Together Compiler 的曲线整体位于 InferenceX 最佳配置右上方，其中 K3 的差距在较高单用户速度区间更明显。图中也表明硬件升级不会自动消除软件配置差异，同一模型仍需要围绕实际 SLA 搜索并行和 Kernel 策略。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/24.jpg)

::: image-caption
图 20：AMD MI355X 与 AWS Trainium2 上的结果。左图是 GLM-5.3 在 AMD MI355X 上的 vLLM 结果，右图是 MiniMax-M3 在 AWS Trainium2 上的 vLLM Neuron 结果，Together Compiler 都改善了吞吐与单用户速度的组合。Trainium2 因 HBM 容量限制，暂不支持更高并发，所以右图改用合成多轮数据集，未采用标准 AgentX。其测试条件与其他平台不同，绝对数值不宜直接横向比较。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/25.jpg)

::: image-caption
图 21：P90 单用户吞吐对比。在 P90 单用户 token/s 指标下，Together Compiler 在六组模型与芯片组合上都超过 InferenceX 最佳配置。MiniMax-M3.1-Flash 在 B200 上从 633 提高到 1111，DeepSeek V4.1-Flash 在 GB300 上从 943 提高到 1205。P90 表示较慢一侧的体验，适合观察尾延迟附近的低交互速度表现。
:::

![文章插图](/articles/2026-11-17-megakernel-together-compiler-243d9ca9/images/26.jpg)

::: image-caption
图 22：P50 单用户吞吐对比。P50 指标下，Together Compiler 同样在六组配置上领先。MiniMax-M3.1-Flash 在 B200 上为 1299 TPS，DeepSeek V4.1-Flash 在 GB300 上为 1266 TPS。与上一张 P90 图合看，优势同时出现在中位数和较慢请求上；各组数字来自不同模型和芯片，不能直接横向比较绝对值。
:::

## 四、从 Megakernel 到持续编译，真正沉淀下来的是一套优化方法

> 回看这条路线，Megakernel 首先证明了小模型解码中的大量时间消耗在 Kernel 之外：框架分发、启动、尾部等待和权重加载都可能让显存带宽闲置。但逐项拆解后，常驻大 Kernel 本身只贡献了有限收益。**CUDA Graphs 把 CPU 启动成本压低，细粒度 PDL 让后继 Kernel 提前准备并预取权重，默认 Inductor Kernel 因此从 669 TPS 提升到 975 TPS，达到手写 Megakernel 的 98%。** 继续由 Agent 改写和融合关键操作后，H100 上达到 1137 TPS，B200 上达到 2118 TPS。:mdnice-bold-italic[性能来自一组可以独立组合的机制，无需把整个模型固定进同一种执行结构。]

测量方法决定了这些优化能否被找到。独立基准清空 L2 缓存，会把 Kernel 耗时高估 39%～ 58%；随机输入又可能因缓存复用或 MoE 路由分布不同，把结果推向另一个方向。生产负载中的 top-k 索引 Kernel 曾因真实输入集中落入一个桶，从 20 微秒恶化到 62 毫秒。可靠的优化循环必须把真实输入、完整前向传播和足够精确的计时放在一起。

系统结构也需要随着模型和 Agent 能力变化。常驻 Kernel 强制所有操作共享 warp、寄存器和 cluster 配置，在 KDA、MLA、MoE 混合的模型上反而会造成 5%～ 19% 的减速。**Agent 基础设施同样如此：BlockIR 的指针维护挤占优化时间，知识库让最终结果下降 25%～ 31%，预设专家策略则受阶段排序问题限制。** 保留下来的部分更集中——真实测量、热加载常驻引擎、并行 Agent 和持续通信。它们让实验启动从约 467 秒缩短到约 9 秒，并把整体实验吞吐提高 252 倍。

::: block-1
Together Compiler 因而不依赖某个固定的“最佳 Kernel”，它持续针对模型、硬件和流量重新搜索。对推理优化团队来说，这套方法更值得复用：:mdnice-highlight[先确认测量可信，再拆解收益来源，最后让自动化系统在完整上下文中试验；已有的规则和脚手架可以定期检查，该删时及时删掉。] 🥱
:::

最后，如果你的组织想试用 Together Compiler，可以联系我们申请早期访问[5]！研究团队也正在招聘，欢迎查看我们的招聘页面[6]！

::: related-title
**参考资料**
:::
[1] 《Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B》: *https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles*

[2] 《What is the phase ordering problem and can equality saturation help?》: *https://uwplse.org/2025/04/14/Phase-ordering.html*

[3] 点击查看原视频: *https://together-website.b-cdn.net/video/tkcc-demo-research-log.mp4*

[4] 前一篇《Together Compiler: Continual Compilation for AI inference》: *https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference*

[5] 联系我们申请早期访问: *https://www.together.ai/contact-sales*

[6] 招聘页面: *https://www.together.ai/careers*

::: related-title
**相关推荐**
:::

::: related-links
- **[权重常驻片上：SGLang 推测解码串行头 11.6 倍提速的 MegaKernel 设计](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908020&idx=1&sn=9fc274527b20c5f5ab6246f581db325f&scene=21#wechat_redirect)**
- **[SF Tensor 用 Lean 形式化 PTX，证明 GPU Kernel 的正确性，覆盖在线FA、MoE与简单MegaKernel](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907748&idx=1&sn=179bac5258efec1ba1d34f5aa3096627&scene=21#wechat_redirect)**
- **[PD 多路复用：SGLang 借助 NVIDIA GreenContext 释放高有效吞吐量的大语言模型服务能力](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447892879&idx=1&sn=fdd05fbc29cd1001cd1479034c4b0930&scene=21#wechat_redirect)**
- **[从模型权重中提取 GPU 指纹：中国前沿 AI 模型带有受出口管制的 NVIDIA Blackwell GPU 指纹](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908092&idx=1&sn=fc878a063456dbbe32f5f475052fb600&scene=21#wechat_redirect)**

:::
