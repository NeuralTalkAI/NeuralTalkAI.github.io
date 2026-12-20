**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**Qwen3.8-Next**、Gated Residual、**QSA Query Blocking**、:mdnice-bold-italic[MQA Kernel 优化]、EDA

> 这场分享讲的是 NVIDIA 中国开发者日 开源模型与运行时专场：Qwen3.8-Flash-Next 如何把结构改动和推理优化配合起来，分享嘉宾是来自阿里巴巴的 Qwen 推理团队负责人 孙敏敏。

分享先给出实测结果：TokenSpeed 在真实 Agentic Workload 下的单用户峰值约 692 tokens/s，Batch Size 64 时总吞吐 11,553.31 tokens/s，MTP 接受长度为 3.2。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/01.jpg)

- **NVIDIA 中国开发者日 开源模型与运行时专场：Qwen3.8-Next 模型架构与优化**
- https://www.nvidia.cn/on-demand/session/cdd2026-s16/?playlistId=playList-5a6a9689-2b6b-421c-ab77-792d58a4209c
- **EDA 论文：Erase-then-Delta Attention: Decoupling Erase and Write Addresses in Delta-Rule Linear Attention**
- https://arxiv.org/abs/2606.26560

::: related-title
**相关推荐**
:::

::: related-links
- **[AscendInfraBench：首个面向 RSI-Infra 的昇腾 NPU 全栈基准，覆盖预训练、RL、推理、性能优化、模型适配全链路](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447909002&idx=1&sn=ee53e14f55251a8503a82d5b3749d45a&scene=21#wechat_redirect)**
- **[从 19 项推理优化探索到 30.60% 延迟下降：开源项目 InferRSI 的 B300 优化实践](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908785&idx=1&sn=e77dce1c78dcb0b5cc43be2374d2445a&scene=21#wechat_redirect)**
- **[哈佛大学现代 AI 系统课程 CS2680，让学生从写 Agent Loop 一路做到推理引擎 SGLang 优化](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908757&idx=1&sn=ec5c8fb863949bb994b158d7fc0f6964&scene=21#wechat_redirect)**

:::

> 再看结构：残差由单路扩为 4 路 Gated Residual，注意力换成 GDN 与 QSA 的 Hybrid Attention，MoE 为 10 of 512 routed experts 加 1 个 shared expert。

结构放宽之后，成本首先落在数据搬运上：团队用 Mix 与 Combine 的 Kernel Fusion 把 11 次 [T, HC, H] 量级大访存降到 5 次，再用 FP8 Residual 把每次读写从 2B 压到 1B；只更新 Top-2 分支的 Sparse Residual 因后训练效果尚未采用。

残差之外的另一条线是注意力：QSA 让一组 query 共享 TopK，把算术强度从 G 拉回 Q×G FLOPs/byte 量级，Tensor Core 有效行由 16/64 提到 64/64；Indexer 侧则通过 compression ratio=4 的 Compressed KV、Q heads 从 32 降到 4、15 层 QSA 只算 7 层的 Index Share，以及 Permutation 加 ldmatrix 的归约重排，使 MQA kernel 提升约 3 倍。

最后是仍在探索的 EDA（Erase-then-Delta Attention）：它解耦擦除与写入方向，用原生 chunk_size=32 把 forward+backward 从约 2×KDA 降到约 1.3×KDA。

## 本文目录

- 一、性能表现与模型结构
  - 1.1 测试负载与 MTP 条件
  - 1.2 不同 Batch Size 下的完整曲线数据
  - 1.3 模型结构变化
- 二、Gated Residual 与 Sparse Residual
  - 2.1 Gated Residual：Mix 与 Combine 的计算过程
  - 2.2 Sparse Residual：只更新 Top-2 分支
- 三、QSA Core Attention 与 Query Blocking
  - 3.1 Prefill：max pooling 后共享 TopK
  - 3.2 Decode：处理未验证的 draft tokens
  - 3.3 Query Blocking 的收益：L2 roofline 与硬件对齐
- 四、QSA Indexer 与 MQA Kernel 优化
  - 4.1 Indexer MQA：瓶颈在 Epilogue 的跨线程归约
  - 4.2 Permutation：把归约收进单线程
- 五、EDA 结构、实现与优化
  - 5.1 EDA 实现：把每个 Token 拆成两个逻辑 Token
  - 5.2 EDA 优化：从 2×KDA 降到 1.3×KDA
- 六、落地状态
- 结尾

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/02.jpg)

## 一、性能表现与模型结构

> 分享从 Qwen3.8-Flash-Next 在 TokenSpeed 上的实测表现讲起，先回答这个模型现在跑得多快。TokenSpeed 是一个快速发展的开源推理框架，下图中结果来自开源模型与开源框架。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/03.jpg)

::: image-caption
图 2｜TokenSpeed 吞吐曲线图。横轴 tok/s/user，纵轴总输出吞吐 0—12,000；七个紫色圆点按 BS 64→1 连成折线并标注坐标，曲线向右下弯曲，BS 64 在左上、BS 1 在右下。吞吐与单用户速度此消彼长，线上更该关注高吞吐区间。
:::

### 1.1 测试负载与 MTP 条件

> 要读懂这条曲线，先要看测试负载。分享采用的测试负载是 SWE-Smith 多轮对话，每个会话包含 10—15 轮，接近真实 Agentic Workload 的形态：第一轮输入 50,000 tokens，之后每轮新增约 800 input tokens，每轮输出约 500 tokens。

在这套负载下，推理时开启 MTP，实测接受长度为 3.2，即平均 2.2 个 draft tokens 再加 1 个 bonus token。分享指出 3.2 并不算高，一些投机解码方案已经能做到 5—6；如果把接受长度提高到 5 以上，单用户峰值超过 1,000 tokens/s 并不困难。

### 1.2 不同 Batch Size 下的完整曲线数据

把各档 Batch Size 的数据放在一起看，单用户速度最高达到约 692 tokens/s。分享同时强调，**线上大规模服务更值得关注约 180—200 tokens/s/user 区间的总吞吐**，而不是只看单用户峰值：在约 180 tokens/s/user 时，总输出吞吐约 11,500 tokens/s，BS = 64 时，总输出为 11,553.31 tokens/s。

| Batch Size | 单用户输出速度（tok/s/user） | 总输出吞吐（tok/s） |
| --- | --- | --- |
| 64 | 180.52 | 11,553.31 |
| 32 | 279.62 | 8,947.74 |
| 16 | 345.02 | 5,520.39 |
| 8 | 493.42 | 3,947.38 |
| 4 | 566.66 | 2,266.65 |
| 2 | 657.97 | 1,315.95 |
| 1 | 692.27 | 692.27 |

### 1.3 模型结构变化

> 性能数字讲完，分享转而交代这些数字背后的结构改动。与上一代 Qwen3.5 相比，整体框架的变化并不激进，**关键改动集中在残差连接和注意力结构上**。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/04.jpg)

::: image-caption
图3｜模型结构流程图。顶部 R1—R4 四个方块表示四路残差，向下依次经过 Mix、Hybrid Attention、Combine、Mix、MoE、Combine，右侧回路线从残差回到 Combine。它说明 Gated Residual 在 Attention 与 MoE 前后各读写一次。
:::

- 残差连接由单路变为 4 路，并通过门控方式读写，因此称为 Gated Residual。
- 注意力仍然采用 Hybrid Attention，线性注意力部分保留 GDN，全注意力部分换成 Qwen Sparse Attention（QSA）。

按上图，在每个 decoder layer 内，Attention 和 MoE 前后各配置一次 Gated Residual 的 Mix 与 Combine，MoE 为 10 of 512 routed experts 再加 1 个 shared expert。整个模型还包含一层 Per-Layer Embeddings（PLE），不过这张单层结构图没有画出。

## 二、Gated Residual 与 Sparse Residual

结构图里的 Mix 与 Combine 是这一章的起点：先看这两个算子怎么算，再看残差拓宽之后成本落在哪里。

### 2.1 Gated Residual：Mix 与 Combine 的计算过程

> 先约定符号：记 T 为 token 数，HC 为 residual branch 数，H 为 hidden size，K 为 bottleneck size。Qwen3.8-Flash-Next 中 HC=4。

Mix 与 Combine 成对出现：在每个 Attention 或 MLP 之前，Mix 把多路残差读成一路输入，即 [T, HC, H] → [T, H]；在 Attention 或 MLP 之后，Combine 再把一路输出写回多路残差，即 [T, H] → [T, HC, H]。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/05.jpg)

::: image-caption
图4｜Mix 与 Combine 的 Kernel Fusion 示意图。左侧虚线框是融合后的 Mix kernel，含 Down GEMM、SiLU、Up GEMM、sigmoid 等步骤；右侧虚线框把 Combine 与 RMSNorm 合一。它标出两次融合的边界，对应大访存由 11 次降到 5 次。
:::

幻灯片进一步展开了 Mix 与 Combine 的计算过程。Mix 先用 Down GEMM 把 X [T, HC·H] 投影为 D [T, K]，经过 SiLU(D/HC) 后由 Up GEMM 得到 A [T, K]；随后计算 sigmoid 门控并按 branch 相乘，得到 P [T, H, HC]，再对 HC 求均值得到 Y [T, H]，送入 Attention 或 MLP。与此同时，Inject GEMM 从 X 生成 J [T, HC]，门控写为 $g=2\operatorname{sigmoid}(J/HC)$。Attention 或 MLP 输出 Z [T, H] 之后，Combine 按 $R'=R+g\odot Z$ 更新残差，再执行 Gemma RMSNorm，输出保留的 residual R′ 和供下一次 Mix 使用的 X′。

残差拓宽之后，主要代价并不来自新增的 GEMM，而是所有带 HC 系数的残差读写都被放大：按未优化实现逐项计数，共有 11 次 [T, HC, H] 量级的大访存。团队由此入手，先用 Kernel Fusion 把 11 次降到 5 次。

团队把整个 Mix 融合为一个 kernel，把整个 Combine 与 RMSNorm 融合为另一个 kernel，消除中间结果的反复读写，节省 6 次大访存，将 11 × [T, HC, H] 降为 5 × [T, HC, H]。

在融合的基础上，团队再用 FP8 Residual 把每次读写减半。门控对残差写入幅度形成较强约束，实测 residual 数值分布较均匀、值域较窄，因此可以直接用 FP8 保存，而不需要复杂的 scale 量化流程。分享称实测对模型精度无损。

两项优化叠加，剩余的 5 次大访存从 5 × [T, HC, H] × 2B 降为 5 × [T, HC, H] × 1B。尽管已经显著优化，这部分访存在模型总成本中的占比仍然很大，因此团队继续探索结构层面的 Sparse Residual。

### 2.2 Sparse Residual：只更新 Top-2 分支

> 融合与 FP8 用完之后，团队继续从结构上找空间：观察 Combine 的门控权重后发现，虽然残差有 4 路，但每次主要只更新其中 2 路，另外 2 路的权重很小，因此可以只更新 Top-2 branches。

- 只更新 Top-2 之后，Combine 的残差写入随之减少，访存从 5 × [T, HC, H] 降为 2 × [T, HC, H] + 3 × [T, 2, H]：这里仍保留一次完整 HC 读取，其余操作只触及 2 个分支。
- Mix 则改为按分支投影并复用旧结果。原始 Mix 仍需读取全部分支做 projection；团队将其改为每个 branch 独立做 projection，再把结果相加，数学上与原来的整体投影等价。这样只需计算本轮被更新的 2 个分支，未更新分支直接复用上一层 projection 结果，对应访存变为 1 × [T, HC, H] + 4 × [T, 2, H]，带完整 HC 系数的大访存最终只剩 1 次。

不过这项优化并没有进入当前模型。预训练 loss 和 benchmark 几乎不受影响，但后训练结果受到影响，因此 Qwen3.8-Flash-Next 暂未采用 Sparse Residual。分享认为，**在原本就更新多个分支的结构里减少实际更新的分支，后训练效果受到一些影响并不意外**。

::: block-1
这项探索更重要的价值在于扩展性：一旦访存不再随 HC 同步增长，就可以像 MoE 在不显著增加计算量的情况下扩大专家数那样，把 residual branches 从 4 扩展到 8、16 甚至更多。剩下的限制主要在训练显存：推理时一层的临时激活用完即可释放，训练却需要保存残差激活供反向传播使用，显存压力仍然明显。
:::

## 三、QSA Core Attention 与 Query Blocking

> 残差之外，注意力侧的改动是 QSA。QSA 与其他 Sparse Attention 一样，整体由 Indexer 和 Core Attention 组成。它与 DSA 的核心差异在于 QSA 基于 GQA，而 DSA 基于 MLA/MQA。这里的 G 表示 Q heads 与 KV heads 的比例，QSA 中通常为 12 或 16，DSA 中则为 64 或 128。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/06.jpg)

::: image-caption
图 5 ｜ Dense GQA 与 Sparse GQA 对照图。左栏多行 q 共享同一块 KV tile，标 Q × G FLOPs/byte；右栏每行 query 指向不同 kv，标 G FLOPs/byte。它说明 QSA 的 KV 无法在 query 间复用，Query Blocking 正是为恢复复用。
:::

先看 Dense GQA：算术强度可写为 $Q\times G$ FLOPs/byte，其中 Q 在 Prefill 中是 prompt token 数，在 Decode 中是 verify token 数，即 $\Gamma+1$。由于一份 KV tile 能被多个 Q positions 复用，Dense Attention 通常有较高的算术强度。

Sparse GQA 的情况正好相反：每个 query 选择不同的 TopK KV，载入的 KV 无法自然地在 query 之间复用，即使不同 query 的 TopK 有重叠，也不能直接把各自的 core tile 合并，因此算术强度只剩 $G$ FLOPs/byte。对 G=12/16 的 QSA 来说，这会成为明显问题。

团队给出的解决思路是 Query Blocking，即强制一组 query 复用同一组 TopK KV，让一次 KV 载入支撑更多计算。这一思路在 Prefill 和 Decode 中的实现并不相同。

### 3.1 Prefill：max pooling 后共享 TopK

> 在 Prefill 阶段，团队的做法是让每个 query 先正常计算 indexer 的 MQA logits，再对一个 Q block 内的 logits 做 pooling，根据 pooling 后的结果统一选择 TopK indices。block 内所有 query 复用相同的 TopK KV，但每个 query 仍保留自己的 G heads 和独立的 causal mask。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/07.jpg)

::: image-caption
图 6 ｜ Prefill 共享 TopK 示意图。上层为 q0—q3 的 indexer logits；中间 pooled 行给出各列最大值；下层把 t2、t5、t12、t18 复制到四行 query。它说明 max pooling 后统一选 TopK 既提高算术强度又减少 indexer 计算。
:::

在 pooling 方式上，团队实测 max pooling 的效果明显好于 mean pooling，benchmark 结果无损。共享 TopK 不仅通过提高算术强度加速了 Core Attention，也减少了 indexer 中 MQA 和 TopK 的计算。

### 3.2 Decode：处理未验证的 draft tokens

> Decode 的情况与 Prefill 不同。分享指出，没有 Speculative Decoding 时，Decode 每次只有一个 token，不存在 Q Blocking 的机会。有 MTP 时，q0 与 draft tokens 可以组成 Q Block，但 draft tokens 尚未经过 target model verify，质量不能保证，若直接参与 pooling，可能污染 q0 的 logits 和 TopK 选择。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/08.jpg)

::: image-caption
图 7 ｜ Decode 处理 draft tokens 的示意图。上半只高亮 q0 的 logits，其余 draft 行标为短横线；下半左侧把 q0 选出的 t2、t12、t18、t21 复制到四行，右侧橙色三角为 local KV。它说明未验证的 draft tokens 如何复用 TopK 且算术等价。
:::

- **分享先给出激进版方案，即复用第一个 token 的 TopK**：只计算 q0 的 indexer logits，后续 draft tokens 直接复用 q0 的 TopK indices，不再各自计算。:mdnice-bold-italic[实测部分 benchmark 略有下降，分享称总体仍可接受；更主要的影响是 MTP 接受长度下降约 0.2，因为 draft tokens 使用的并非自己独立选择的 TopK。]
- **保守版方案则让每个 token 仍计算自己的 TopK，再在 block 内取并集**。这一方案的收益取决于相邻 query 的 TopK 重合度：如果完全没有重合，并集只会增加计算，不可能带来收益。:mdnice-bold-italic[实测相邻 4 个 query 的并集约为 2 × TopK，8 个 query 的并集约为 3 × TopK，仍远小于简单相加的 4 倍或 8 倍，因此有显著性能收益。]

::: block-1
分享强调，这一方案不影响精度，也可以通过补充 mask 保证算术上的完全等价。幻灯片所示实现还保留了 block tokens 的 local KV，并以不同 mask 区分强制保留项和未来屏蔽项。
:::

### 3.3 Query Blocking 的收益：L2 roofline 与硬件对齐

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/09.jpg)

::: image-caption
图 8 ｜ Query Blocking 收益分析图。左栏是 DRAM、L2、Compute 三级路径与 L2 roofline 折线，qblock = 1、4、8 依次向右上移动；右栏是 G = 16 与 G = 12 的填充布局，灰色为 padding。它说明收益来自 L2 传输减少与填充率提高。
:::

**为什么看 L2，而不是 DRAM**。Query Blocking 的收益要先从访存层级看起：这些 KV 大部分具有较高的 L2 命中率，DRAM 流量并不是主要约束，真正重复发生的是 L2 到计算单元的 KV 传输，因此图中的 roofline 应依据 L2 带宽而不是 DRAM 带宽来理解。Query Blocking 提高了算术强度，qblock=4、qblock=8 逐渐把性能推向 compute-bound 一侧。

**提高 Tensor Core 有效填充率**。少搬数据之外，Query Blocking 还让 Tensor Core 装得更满。当 G=16、qblock=1 时，若按 tcgen05 的 M=64 atom 对齐，需要把 16 行填充到 64 行，只有 16/64 有效；qblock=4 之后则可以形成 64/64 的有效行。当 G=12 时，单个 query 在 16 行 atom 中只有 12 行真实数据，其余 4 行是 padding；把 4 个 query 打包后，原来的 4 × (12+4 padding) 可以变成 3 × 16 行真实数据，query 边界可以跨越 atom，从而适配 mma.sync 等指令。

## 四、QSA Indexer 与 MQA Kernel 优化

> 上一章的 Query Blocking 解决的是 Core Attention 一侧的问题，Indexer 一侧则要单独优化。Indexer 由 MQA 和 TopK 组成。采用 QSA 之后，它是模型中唯一仍与 sequence length 平方成正比的模块，因此需要模型结构和系统实现共同优化。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/10.jpg)

::: image-caption
图 9 ｜ QSA Indexer 数据流图，自下而上。hidden states 分两路进入 Linear，q 侧经 RMSNorm 与 Partial RoPE，k 侧多一层 AvgPool，在 MQA 汇合后进入 TopK。它说明 Indexer 是唯一随序列长度平方增长的模块，也是各项优化的落点。
:::

分享先给出结构层面的三项优化。

- 第一项是 Compressed KV，compression ratio=4，把 top 2048 tokens 变为 top 512 blocks，MQA 和 TopK 的成本都降到原来的约 1/4。
- 第二项是压缩 MQA 的 Q Heads，从早期的 32 个持续降到 4 个；分享提到其他工作进一步探索到 2 个，但这不是本场给出的 Qwen 配置。第三项是 Index Share：Hybrid 模型的两层 QSA 之间隔着 3 层线性注意力，跨层复用比相邻 full-attention 层更有挑战，当前模型共有 15 层 QSA，实际只计算其中 7 层，另外 8 层通过启发式方法复用其他层的 TopK，training-free 且可完全复现原结果，Multi-Step MTP 则复用第一步生成的 TopK。
- 结构之外还有 Kernel 层的优化，即继续优化 MQA kernel 和 TopK kernel，后续内容重点展开 MQA。

### 4.1 Indexer MQA：瓶颈在 Epilogue 的跨线程归约

> 优化 MQA kernel 之前，分享先分析了它的瓶颈。**从计算形态看，MQA 可以视为 M/N 很大、K 很小的 GEMM。** 分享认为不能简单把它归为 compute-bound 或 memory-bound：如果 Epilogue 的 store 占主导，它表现为 memory-bound；如果 Epilogue 内还有其他高成本计算，这些计算就会成为瓶颈，因此更准确的描述是 Epilogue-bound。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/11.jpg)

::: image-caption
图 10 ｜ MQA Epilogue 线程寄存器映射图。左栏是 m=0…15、n=0…7 的寄存器表，彩色格标出 T0.d0 等位置；右栏把 q0h0—q1h3 按自然 [q][h] 排成一行，双向箭头表示 head reduction 所需的 shuffle。它说明自然布局下跨 head 归约必须跨线程完成。
:::

具体到当前实现，Epilogue 中包含两类 Inter-Thread Reduction：一类是多个 Q heads 的结果需要累加，即使 Q heads 已经降到 4 个，这 4 个结果仍要在 Epilogue 中归约；另一类来自 Query Blocking，它还需要在 Q block 内做 pooling，同样可能形成跨线程归约。

::: block-1
分享补充，这一问题主要出现在没有 Tensor Memory 的 GPU 上；有 Tensor Memory 的 GPU 不存在同样的寄存器映射问题。以自然 [q][h] 填入 N 轴为例，q0 的 h0、h1 位于 T0，h2、h3 位于 T1，最终 head reduction 必须在 T0 与 T1 之间做 thread shuffle；q1 则分布在 T2、T3，情况相同。
:::

幻灯片给出的线程 t、寄存器 $d_i$（i=0…3）的位置关系为：

$$
m=\lfloor t/4\rfloor+8\cdot[i\geq2],\qquad n=2(t\bmod4)+(i\bmod2)
$$

按这个关系，T0 的 d0、d1 位于 m=0，d2、d3 位于 m=8。团队由此确定优化目标：把 Inter-Thread Reduction 变成 Intra-Thread Reduction，同时不引入额外数据搬运。

### 4.2 Permutation：把归约收进单线程

> 团队的做法是先找到一条可利用的硬件规律。不同硬件架构中，一个 MMA atom 内 D 与线程、寄存器的映射可能不同，但存在一条规律：不同 atom 中相同相对位置一定映射到同一个 thread。团队据此重新排列数据，把需要做 head reduction 的元素放到这些相同位置。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/12.jpg)

::: image-caption
图 11 ｜ Permutation 前后的 atom 布局对比图。左列 Original 按 query 分组，方块按 h0—h3 交替着色；右列 After Permutation 每个 atom 固定一个 head，同色方块纵向对齐。它说明重排后同一 head 的数据落在同一线程内，归约不再跨线程。
:::

以图中的原始布局为例，atom 0 放 q0、q1 的 h0—h3，atom 1 放 q2、q3，依次类推。Permutation 之后，atom 0 固定 h0，N0—N7 依次放 q0h0 到 q7h0；atom 1 固定 h1，放 q0h1 到 q7h1，Q 选行 r=1,5,9,13,17,21,25,29；atom 2 固定 h2，放 q0h2 到 q7h2，Q 选行 r=2,6,10,14,18,22,26,30；atom 3 固定 h3，放 q0h3 到 q7h3，Q 选行 r=3,7,11,15,19,23,27,31。

重排之后，跨 head 归约所需的数据落在同一线程内部，不再通过 thread shuffle 交换。但这里有一个关键前提：permutation 必须免费完成，若在归约前额外搬一次数据，开销会抵消收益。

解决额外搬运的办法是 ldmatrix，它把置换放进 SMEM→Reg 的加载过程里。ldmatrix 看似一次加载完整矩阵，实际传入的是每一行的地址，因此可以跨行、跳行提供地址，在 shared memory 到 register 的加载过程中直接完成重排，而不需要单独的 permutation kernel 或中间缓冲区。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/13.jpg)

::: image-caption
图 12 ｜ ldmatrix 置换示意图，自左向右三部分。左侧是原始 Q smem，按 T0—T7 列出行首地址；中间是 m8n8.b16 矩阵，十六个 2 FP8 小格分两行排列；右侧是 B fragment 分配表，列出 T0—T31 与 b0 的关系。它说明置换可在 SMEM 到寄存器的加载中免费完成。
:::

幻灯片用一个 m8n8.b16 矩阵说明这个加载过程：8 个不同源行，每行连续且对齐 16B，总计 128B。每行 16B 分给 4 个线程，每个线程得到 4B，T0—T31 各获得一个 32-bit fragment。比如 T1 提供 q1h0 的行首地址，ldmatrix 将这 16B 分给 T4—T7 的 b0；这里得到的是输入 B fragment，不是前面讨论的 MMA D 结果。

在实际实现中，完整的 4 个矩阵按 TL/TR/BL/BR 分工。矩阵 0 取 q0—q7，r=0,4,…,28，FP8 bytes 0…15，由 T0—T7 提供行首，形成 b0；矩阵 1 同样取 h0 的 q0—q7，FP8 bytes 16…31，由 T8—T15 提供行首，形成 b1，b0 与 b1 共同用于 q0—q7 atom。矩阵 2 取 q8—q15，r=32,36,…,60，FP8 bytes 0…15，由 T16—T23 提供行首，形成 b2；矩阵 3 取 q8—q15，FP8 bytes 16…31，由 T24—T31 提供行首，形成 b3，b2 与 b3 用于 q8—q15 atom。

这样，kernel 先把同一 head 的 Q 行载入同一 atom，再依次处理其他 heads，后续 cross-head reduction 就都在同一线程内完成。分享称，仅这一项改动就使 MQA kernel 性能提升约 3 倍，提升幅度也超出团队最初预期。

## 五、EDA 结构、实现与优化

> GR 与 QSA 都属于已经落地的优化，EDA 则是仍在探索的结构方向。EDA 全称为 **Erase-then-Delta Attention，是 Qwen3.8-Next 结构探索中对 GDN/KDA 的一次改进尝试**。对应论文题为《Erase-then-Delta Attention: Decoupling Erase and Write Addresses in Delta-Rule Linear Attention》。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/14.jpg)

::: image-caption
图 13 ｜ EDA 论文标题页
:::

先看 EDA 要改进的对象，GDN/KDA 的状态更新写为：

$$
S_t=\alpha_t(I-\beta_t k_tk_t^T)S_{t-1}+\beta_t k_tv_t^T
$$

在这个式子里，擦除/校正项 $k_tk_t^T$ 和写入项 $k_tv_t^T$ 都由 $k_t$ 决定。可以理解为先在 k 指定的方向擦除一部分旧信息，再沿同一方向写入新信息。$\alpha_t$ 只能整体衰减，无法在写入 k 之前独立选择另一个地址并主动清除旧信息，Erase 与 Update 因而不是完全解耦的。

EDA 的改法是引入独立的擦除方向 e：先擦除，再沿 k 做 Delta 校正写入。独立擦除一步写为 $\tilde{S}_t=(I-\gamma_te_te_t^T)D_tS_{t-1}$，随后的 Delta 校正写入写为 $S_t=(I-\beta_tk_tk_t^T)\tilde{S}_t+\beta_tk_tv_t^T$。

这两个式子中，S 为记忆状态，v 为写入内容，$D_t=\operatorname{Diag}(\alpha_t)$ 表示通道级衰减；e/γ 是擦除方向和强度，k/β 是写入方向和校正强度。分享补充说明，EDA 将 GDN 的 per-head gating 改为类似 KDA 的 channel-wise gating。

### 5.1 EDA 实现：把每个 Token 拆成两个逻辑 Token

> 公式之外，分享给出的实现办法是把长度为 T 的序列构造成 2T 序列：每个原始 token 裂变为一个 erase token 和一个 update token。

![文章插图](/articles/2026-12-16-qwen3-8-flash-next-4ae0a880/images/15.jpg)

::: image-caption
图 14 ｜ erase token 与 update token 的构造对照表。行标题为 Q、V、log gate g、key k、强度 β；erase 列的 Q、V 为 0，update 列填入 q0、v0、k0、β0 等实际值。它说明 2T 序列的构造方式，也解释了零值特征为何能用于稀疏化。
:::

按这个构造，erase token 的 Q 和 V 都为 0，使用 e 和 log gate g，强度为 γ，它只负责沿 e 方向擦除并执行衰减，不产生有效输出，O 也为 0。update token 则使用正常的 q/k/v，log gate 为 0，因此 exp(0)=1 不再衰减，强度为 β，只负责更新状态。

举例来说，原始 token 0 被展开为 erase token（Q=0、V=0、gate=g0、key=e0、强度=γ0）和 update token（Q=q0、V=v0、gate=0、key=k0、强度=β0），token 1 同理。

这一实现逻辑清晰，代价是参与计算的 token 量变为 GDN/KDA 的 2 倍，计算时间也接近 KDA 的 2 倍，因此必须继续优化。

### 5.2 EDA 优化：从 2×KDA 降到 1.3×KDA

> 第一项优化落在 chunk size 上。

update token 的 log gate 为 0，说明衰减已在 erase token 中完成，再结合 safe gate 的数值边界，团队把 chunk size 从 KDA 的 16 安全提高到 32，实现原生 chunk_size=32。

与现有实现相比，FLA KDA 虽支持 chunk_size=32/64，内部矩阵乘仍按 16 分块，FlashKDA 则支持 chunk_size=16。EDA 直接以原生 chunk_size=32 实现，并预计算 K*G、K/G、Q*G 等衰减相关项，减少冗余计算。

> 第二项优化利用 erase token 的零值做前向与反向稀疏化。

前向采用 q-sparse/v-sparse：Aqk 与 O 只计算 native T 行，WY 的 U 只读取非零的 native v，跳过 erase token 中 Q=V=O=0 带来的无效行。反向采用 dO-sparse：dO 也只有一半行有效，可以把 q 侧矩阵乘的计算量减半，并直接产出 native 的 dq/dg/dv，避免额外的存储重排。Linear Attention 的 Context Parallel 比 Softmax Attention 更复杂，其 pre_process 需要计算状态转移矩阵 M 和本地状态 H_local，这里同样利用上述零值和门控特性降低计算量。

**两项优化叠加之后，EDA forward+backward 的总耗时从约 2×KDA 降至约 1.3×KDA。** 训练与推理性能仍在持续优化，Qwen3.8-Flash-Next 尚未采用 EDA。

## 六、落地状态

> 各章的优化讲完，分享最后回到落地状态，再次概括了四条主线：TokenSpeed 上的真实 Agentic Workload 性能，GR 的 Fusion、FP8 Residual 与 Sparse Residual 探索，QSA 的 Query Blocking 和 MQA Epilogue 优化，以及 EDA 的方向解耦及其实现加速。

| 方向 | 分享中给出的当前状态 | 核心结果或限制 |
| --- | --- | --- |
| GR Kernel Fusion + FP8 Residual | 已用于当前模型优化 | 大访存由 11 次降至 5 次，再由每次 2B 降为 1B |
| Sparse Residual | 探索中，Flash-Next 未采用 | 预训练与 benchmark 影响很小，但后训练受影响；训练显存仍是扩展限制 |
| QSA Query Blocking 与 MQA 优化 | 本场重点介绍的已落地优化 | 提高算术强度和硬件填充率；MQA kernel 通过归约重排获得约 3 倍提升 |
| EDA | 探索中，Flash-Next 未采用 | 解耦擦除与写入方向；forward+backward 由约 2×KDA 降至约 1.3×KDA |

## 结尾

> 这场分享的线索只有一条：**先把真实负载和性能目标摆出来，再逐层找出数据移动、计算组织与硬件映射里的具体瓶颈，最后用结构改动和 kernel 实现一起去掉这部分成本**。Gated Residual 说明，新增分支最先放大的不是算力需求而是残差读写，所以 Kernel Fusion 与 FP8 比单纯堆算力更有效；Sparse Residual 提醒，进一步压缩访存必须同时验证后训练效果与训练显存。

其中，QSA 把算法选择和硬件执行绑在了一起，Query Blocking 不只改变 TopK 的组织方式，也改变 L2 传输量、Tensor Core 填充率和 MTP 接受长度；MQA 的例子说明，Epilogue 里一个归约布局就足以决定 kernel 的快慢。EDA 给出的是另一种取舍：更灵活的状态更新必然带来额外计算，只能靠稀疏化和更大的 chunk 一点点补回来。

::: block-1
把几部分放在一起看，模型架构与推理优化并不是两件事。:mdnice-highlight[结构上的每一次放宽——残差从一路变四路、注意力从稠密变稀疏、状态更新从耦合变解耦——都会在硬件上变成一笔新的账，而能否把这笔账还清，取决于是否愿意沿着访存次数、roofline 和填充率这些具体指标一层层往下追]。已经落地的部分给了 Qwen3.8-Flash-Next 现在的速度，仍在探索的部分则决定了下一版模型还能往哪里走。
:::

::: related-title
**相关推荐**
:::

::: related-links
- **[ByteExpress：字节 RDMA 规模化落地推理训练的三大核心经验与 74%尾延迟优化](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907383&idx=1&sn=aece52e0b6312a98ddf8e60db4f2437a&scene=21#wechat_redirect)**
- **[别再只优化单个内核：智能体自演化整套推理系统 SEIS，单卡 H100 击败三大 SOTA 引擎，问题也同样明显！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907310&idx=1&sn=c51cc6a11ae1aaa3ffe01a269613f0f4&scene=21#wechat_redirect)**
- **[Kernel优化卷到头了，那就卷推理架构！RoofLang让AI重新设计LLM推理系统架构，挖出39.5倍解码差距](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906141&idx=1&sn=71291d7c5c8fb97ebad4b1a2ff81704e&scene=21#wechat_redirect)**
- **[不止算子优化！ncnn Vulkan int8 量化推理后端：全链路架构设计与系统性优化](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447902586&idx=1&sn=14f256d165dccfb6c4ef866fd144ab6b&scene=21#wechat_redirect)**

:::
