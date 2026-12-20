**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：Gemini 4、**上下文缓存**、:mdnice-bold-italic[MiniMax M4]、MFlashKV、**KV Cache**

::: related-title
**相关推荐**
:::

::: related-links
- **[最高砍掉90%计算成本！揭开DeepSeek-V4超长上下文的高效密码与未解难题](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447900326&idx=1&sn=e82f732df8909fb737de3a25027bc5e4&scene=21#wechat_redirect)**
- **[长上下文推理提速 5 倍！HiSparse：层级内存驱动的稀疏注意力 GPU 推理加速方案！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447899756&idx=1&sn=9c06f39087806ea1eef36797d35ba74b&scene=21#wechat_redirect)**
- **[SGLang 中的流水线并行：扩展至百万 Token 上下文及更长远景规划](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447896233&idx=1&sn=27be78c67c4a9c7d3fa2cca23d8348bc&scene=21#wechat_redirect)**

:::

> 12 月 7 日，Patrick Loeber 公布了 Gemini API 的一项缓存更新：**Gemini 4 的隐式缓存可以从内存延伸到加密 SSD。几乎同一时间，MiniMax 将面向 M4 推理的 MFlashKV 独立开源。** 两项更新发生在同一天，处理的是:mdnice-bold-italic[长上下文推理中相邻的两个环节：Gemini 提高跨请求前缀的复用机会，MFlashKV 扩展活跃会话可以保存和读取的 KV 容量。]

Gemini 关注**请求之间的重复计算**。多轮 Agent 会反复提交系统提示、工具定义和历史消息，服务端通过最长前缀匹配找到已有 KV，再跳过这部分 prefill。新增 SSD 持久层后，前缀即使离开 RAM，后续请求仍有继续命中的机会。Patrick Loeber 公布的结果是，:mdnice-bold-italic[许多场景的缓存命中率提高 10% 以上，自 11 月 29 日以来全球缓存未命中约减半。]

MFlashKV 关注**活跃会话内部的历史读取**。它把完整 KV 历史放在 SSD 池，提前两层选出注意力需要的历史块，并用压缩索引、共享 HBM 缓存和异步 I/O 完成预取。MiniMax 的官方回放测试中，:mdnice-bold-italic[768 并发时的吞吐达到全 HBM 方案的 99.3%；在每个输出 token 的中位延迟不超过 25 ms 时，最高吞吐达到 53.8K token/s，约为全 HBM 方案的 1.39 倍。]

::: block-1
:mdnice-highlight[两项技术分别位于请求入口处和模型层计算之间，共同采用 HBM／RAM 与 SSD 的分层组织。] 下面从执行路径、核心公式和性能数据展开，看看 SSD 怎样进入大模型推理链路。
:::

## 本文目录

- 一、Gemini 4 给隐式缓存加了一层 SSD
  - 1.1 从最长前缀匹配开始复用计算
  - 1.2 内存逐出后转入加密 SSD
  - 1.3 命中前缀按缓存价，尾部仍需重算
- 二、MFlashKV 把 KV 读取拆成选择、预取和调度
  - 2.1 提前两层选择，给 SSD 读取留出时间窗
  - 2.2 索引分支直接产生最终 Top-k 块
  - 2.3 Softmax Pool 同时压缩键数量和精度
  - 2.4 一个 KV 块对应一次 4 KiB 读取
  - 2.5 共享 HBM 池减少读取，异步 I/O 隐藏传输
- 三、高并发下，SSD 容量转化为吞吐
- 四、两项技术分别位于请求之间和层计算之间

## 一、Gemini 4 给隐式缓存加了一层 SSD

### 1.1 从最长前缀匹配开始复用计算

> Transformer 对输入做 prefill 时，会逐层生成每个 token 的 Key 和 Value，也就是后续注意力计算要读取的 KV。多轮 Agent 会反复发送系统提示、工具定义和历史消息，这些内容只要仍处在输入开头，其 KV 就可以跨请求复用。

设一次请求的 token 序列为 $P=(p_1,p_2,\ldots,p_n)$，缓存中已有前缀 $C=(c_1,c_2,\ldots,c_m)$。匹配长度可以写成：

$$
L(P,C)=\max\{j\mid p_1=c_1,\ldots,p_j=c_j\}
$$

这里，$P$ 是本次请求，$C$ 是缓存里的旧前缀；$p_j$ 和 $c_j$ 分别表示两者在第 $j$ 个位置的 token。$j$ 是从开头开始连续相同的长度，$L(P,C)$ 则取所有可能长度中的最大值。举例来说，两份输入前 10000 个 token 完全相同，第 10001 个开始不同，$L$ 就是 10000。

系统从 $L$ 对应的位置接续计算，前面的 KV 直接读取，后面的新 token 才进入 prefill。因此，时间戳、请求 ID 等变化内容适合放在输入末尾；如果它们出现在开头，后续内容即使相同，也无法进入同一条前缀匹配路径。Gemini 4 的隐式缓存最低输入长度为 4096 token，命中数量会出现在响应的缓存 token 统计中。

![文章插图](/articles/2026-12-08-google-minimax-ssd-agent-kv-2feffc84/images/01.jpg)

::: image-caption
图 1：Patrick Loeber 发布的 Gemini 持久化隐式缓存更新，更新包含三个部分：许多场景的缓存命中率提高 10% 以上，自 11 月 29 日以来全球缓存未命中约减半，Gemini 4 模型加入 SSD 持久化隐式缓存。前两项反映缓存容量和请求路由等整体改进，第三项对应这次新增的存储层级。
:::

### 1.2 内存逐出后转入加密 SSD

> 此前，隐式缓存前缀保存在 RAM 中，容量压力会直接缩短它的可复用时间。根据 Gemini API 上下文缓存文档[1]，Gemini 4 新增了一条逐出路径：前缀离开 RAM 后写入加密 SSD，后续请求先查内存，再查持久层。

![文章插图](/articles/2026-12-08-google-minimax-ssd-agent-kv-2feffc84/images/02.jpg)

::: image-caption
图 2：Gemini 4 持久化隐式缓存的请求路径。稳定输入前缀经过匹配后，可以命中 RAM 或 SSD 中的 KV。RAM 负责低延迟读取，SSD 接收入口内存已经放不下的前缀。两条路径最后都回到同一个 prefill 接续点，只有尚未缓存的后缀需要重新经过模型计算。
:::

SSD 保留时间最长为 12 小时，从缓存创建时开始计算，内存逐出不会重置计时。RAM 自身采用最高 24 小时的 best-effort TTL，实际保留时间还受容量和请求路由影响。缓存按项目隔离，SSD 数据使用 Google 默认加密；获批零数据保留例外的项目继续使用 RAM-only 路径。

这次更新没有增加显式缓存管理接口。Gemini 4 使用自动隐式缓存，开发者主要调整输入组织方式，持久层的位置选择和逐出由服务端完成。

### 1.3 命中前缀按缓存价，尾部仍需重算

> 设普通输入单价为 $p$，本次请求有 $n$ 个输入 token，其中 $m$ 个命中缓存。只计算输入费用时，可以写成：

$$
C_{\text{input}}=0.05pm+p(n-m)
$$

$C_{\text{input}}$ 是输入费用，$p$ 是普通输入的每 token 单价，$n$ 是全部输入长度，$m$ 是缓存命中长度。$0.05pm$ 表示命中部分只收原价的 5%，$p(n-m)$ 表示剩余部分按普通价格收费。把两部分相加，就得到缓存参与后的输入账单。

SSD 与 RAM 命中都享受 95% 的缓存输入折扣，SSD 持久化不另收存储费。多轮请求还有一个尾部重算窗口：即使新增内容不足 2050 token，Gemini 4 也会重新计算上一轮末尾至少 2050 token，并按普通输入收费。新增 token 数为 $\Delta n$ 时，尾部计算量可以近似理解为：

$$
n_{\text{recompute}}=\max(\Delta n,2050)
$$

$n_{\text{recompute}}$ 表示实际重算的尾部 token 数，$\Delta n$ 表示本轮新增的 token 数，$\max$ 表示取两者中较大的一个。新增 500 个 token 时仍重算 2050 个；新增 6000 个时则重算 6000 个。这个窗口让新一轮注意力能够接续上一轮末尾的上下文，持久化缓存主要减少长前缀的重复开销。

## 二、MFlashKV 把 KV 读取拆成选择、预取和调度

![文章插图](/articles/2026-12-08-google-minimax-ssd-agent-kv-2feffc84/images/03.jpg)

- **MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving**
- https://github.com/MiniMax-AI/MFlashKV/blob/main/docs/MFlashKV-MiniMax.pdf
- :mdnice-bold-italic[https://github.com/MiniMax-AI/MFlashKV]

> MiniMax M4[2] 总参数 2.74T、激活参数 66B，支持 1M token 上下文。大量会话同时 decode 时，完整 KV 历史会依次超过 HBM 和主机 DRAM。

MFlashKV[3] 将完整历史放在本地或分离式 SSD 池中，HBM 保存压缩索引、固定驻留的 sink/local blocks、热 KV 和读取缓冲区。

### 2.1 提前两层选择，给 SSD 读取留出时间窗

> 如果第 $\ell$ 层注意力开始后才确定需要哪些 KV 块，SSD 延迟就会直接进入 token 生成路径。MFlashKV 在第 $\ell-2$ 层的 MoE 计算前，取出残差状态 $x_{\ell-2}^{\text{pre}}$，提前运行第 $\ell$ 层的索引器。

从选择开始到目标层注意力执行之间，剩余计算时间为：

$$
A_\ell=T_{\ell-2}^{\text{MoE}}+T_{\ell-1}^{\text{layer}}
$$

$\ell$ 是最终要使用这些 KV 的目标层编号，$A_\ell$ 是这一层开始注意力计算前的可用时间。$T_{\ell-2}^{\text{MoE}}$ 是第 $\ell-2$ 层 MoE 模块的运行时间，$T_{\ell-1}^{\text{layer}}$ 是紧接着的完整一层所需的运行时间。两项相加，就是索引选择和 SSD 预取可以利用的全部时间窗。

选择与缓存规划耗时记为 $T_\ell^{\text{sel}}$，SSD 读取耗时记为 $T_\ell^{\text{fetch}}$。读取不阻塞注意力的条件是：

$$
T_\ell^{\text{sel}}+T_\ell^{\text{fetch}}\leq A_\ell
$$

$T_\ell^{\text{sel}}$ 用来寻找目标块并检查 HBM 是否已有副本，$T_\ell^{\text{fetch}}$ 用来把缺失块从 SSD 搬到 HBM。两者之和小于或等于 $A_\ell$，数据就能在目标层开始前准备好；超过这个时间窗，目标层就需要等待。

工程调度进一步把两段时间分开：索引扫描藏进第 $\ell-2$ 层的 MoE 计算，KV 传输与第 $\ell-1$ 层重叠。目标层直接采用提前选出的块，不再重新索引，也没有漏块后的补读。

![文章插图](/articles/2026-12-08-google-minimax-ssd-agent-kv-2feffc84/images/04.jpg)

::: image-caption
图 3：MFlashKV 架构与逐层 KV 读取路径。索引器提前产生 Top-k 块编号，缓存规划器先查共享 HBM 池，再将未命中块提交给 I/O 引擎。SSD 页经 NVMe 队列和 RDMA 写入暂存区，最后进入 GPU 预留槽位。主路径继续执行中间层计算，目标注意力层开始时直接读取就绪 KV。
:::

### 2.2 索引分支直接产生最终 Top-k 块

> 提前两层会带来表示偏差：$x_{\ell-2}^{\text{pre}}$ 与目标层输入并不完全相同。MFlashKV 用目标层的 RMSNorm 参数重新归一化这个早期状态，再经过目标层自己的索引投影，生成索引查询 $q_\ell^{\text{idx}}$ 和索引键 $k_\ell^{\text{idx}}$。早期状态经过 stop-gradient，训练时的索引分支更新不会反向扰动主分支。

索引分支包含 16 个查询头，使用一个共享的 128 维索引键头。对候选块 $b$，系统在查询头与块内压缩键之间计算点积，以最大相似度形成块分数：

$$
S_\ell(b)=\max_{h,j}\left(q_{\ell,h}^{\text{idx}}\cdot\bar k_{\ell,b,j}^{\text{idx}}\right)
$$

$S_\ell(b)$ 是第 $\ell$ 层对候选块 $b$ 的评分。$h$ 遍历 16 个索引查询头，$j$ 遍历块内保留下来的压缩键；$q_{\ell,h}^{\text{idx}}$ 是当前 token 在第 $h$ 个头上的查询向量，$\bar k_{\ell,b,j}^{\text{idx}}$ 是候选块中的一个压缩键。点积衡量查询与键的匹配程度，$\max$ 取所有头和键中的最高分，用它代表整个候选块。

随后取得 $k=128$ 个块：

$$
I_\ell=\operatorname{TopK}_{b,\ |I_\ell|=128}S_\ell(b)
$$

$I_\ell$ 是第 $\ell$ 层最终要读取的块编号集合。$\operatorname{TopK}$ 按上一条公式的分数 $S_\ell(b)$ 从全部候选块中排序，$|I_\ell|=128$ 表示只保留分数最高的 128 个块。这样，模型无需读取全部历史 KV，只需取回本次注意力计算选中的部分。

这里的 Top-k 集合就是目标层最终使用的读取集合。模型通过继续训练适配提前选择，并以主分支注意力分布为教师，用 KL 散度对齐索引分支的评分分布。训练分两步进行，先适配两层 lookahead，再加入索引压缩。

### 2.3 Softmax Pool 同时压缩键数量和精度

> 历史越长，索引扫描越慢。MFlashKV 每四个连续索引键组成一个窗口，用每层可学习的探针 $\hat q_\ell$ 计算权重：

$$
w_{ij}=\operatorname{softmax}_j\left(\frac{\hat q_\ell k_{4i+j}^{\top}}{\sqrt{d_{\text{idx}}}}\right),\qquad
\bar k_i=\sum_{j=0}^{3}w_{ij}k_{4i+j}
$$

$i$ 是四键窗口的编号，$j$ 取 0 到 3，对应窗口里的四个原始键 $k_{4i+j}$。$\hat q_\ell$ 是第 $\ell$ 层通过训练得到的探针向量，用来判断每个键的重要程度；$d_{\text{idx}}=128$ 是键向量维度，除以 $\sqrt{d_{\text{idx}}}$ 可以控制点积的数值范围。Softmax 把四个分数变成总和为 1 的权重 $w_{ij}$，第二个求和式再用这些权重合并四个键，得到代表整个窗口的 $\bar k_i$。

与四个键直接取平均相比，Softmax Pool 会让与探针更相关的键占据更高权重。一个 16-token 块由 16 个原始键压缩为 4 个池化键，再量化为 FP4。每个池化键连量化尺度共 72 字节，摊到每个 token 和层为 18 字节；一个块的索引从 FP16 的 4096 字节降到 288 字节，总体缩小 14.2 倍。

压缩索引常驻 HBM，选择阶段只扫描索引，不访问 SSD。训练压缩探针时，教师分支先把四个 token 的注意力概率合并成窗口级分布，学生分支再对池化键评分，两者通过窗口级 KL 蒸馏对齐。

### 2.4 一个 KV 块对应一次 4 KiB 读取

> MFlashKV 的主分支采用共享 KV 的 MQA 结构，128 个查询头共享每 token 一个 256 维向量。前 64 维施加 RoPE 后作为 Key，后 192 维不做旋转，同时复用为 Value。配合 FP8 存储，一个 16-token 块的大小正好为：

$$
16\ \text{token}\times256\ \text{byte}=4096\ \text{byte}=4\ \text{KiB}
$$

这里的 16 是每个块包含的 token 数，256 byte 是 FP8 格式下每个 token 的共享 KV 占用。两者相乘得到 4096 byte，换算后就是 4 KiB。模型选择块、HBM 缓存槽和 SSD 页因此使用同一个单位。一次缓存未命中对应一次对齐的 4 KiB 读取，稀疏注意力内核再把读入的块复用于全部查询头。

![文章插图](/articles/2026-12-08-google-minimax-ssd-agent-kv-2feffc84/images/05.jpg)

::: image-caption
图 4：MFlashKV 的索引压缩与 KV 块布局。上半部分展示 16 个 FP16 索引键经过 Softmax Pool 和 FP4 量化后变成 4 个池化键，再参与块评分。下半部分展示主分支共享 KV 的字节布局，16 个 token 恰好组成 4 KiB 页，缓存未命中时读入一个 HBM 槽位。
:::

### 2.5 共享 HBM 池减少读取，异步 I/O 隐藏传输

> 每块 GPU 设置一个跨层、跨请求共享的 exact-LRU 缓存池。规划器对 Top-k 编号去重，命中块直接映射到现有槽位，未命中块才分配槽位并提交读取。Prefill 结束时记录的尾部 Top-k 选择会提前热 decode 缓存，进一步减少首轮未命中。

I/O 引擎通过 RDMA 写入 NVMe 提交队列并触发 doorbell，随后立即返回。SSD 将数据读入暂存区后，完成阶段检查完成队列，再把 4 KiB 页搬到预留 HBM 槽位。传输期间没有逐次 CPU 提交，也不需要轮询 kernel 持续占用 GPU。

## 三、高并发下，SSD 容量转化为吞吐

> MiniMax 使用 429 个 DeepSWE 会话、51,225 个请求进行十倍复制回放。平均 prompt 为 114.4K token，其中历史约 113.8K，新输入约 0.65K，输出约 0.77K；存储侧使用分布在四个节点上的 32 块 SSD。

![文章插图](/articles/2026-12-08-google-minimax-ssd-agent-kv-2feffc84/images/06.jpg)

::: image-caption
图 5：MFlashKV 在不同并发会话数下的端到端性能。图中依次比较平均活跃批量、输出吞吐、TPOT 延迟分位数、读取停顿和完成速率。768 个会话时 KV 尚可放入 HBM；1152 个会话时开始超过 HBM 并占满主机 DRAM；继续增加后，SSD 保存完整历史，系统通过稀疏选择和预取维持 decode。
:::

- 在 768 并发下，MFlashKV 吞吐为 38.5K token/s，全 HBM 为 38.8K token/s，达到其 99.3%，读取停顿占 decode 时间的 1.7%。
- 提高到 1152 并发后，MFlashKV 达到 47.6K token/s，中位 TPOT 为 17.1 ms；全 HBM 降至 2.1K，HiCache 为 38.6K。

按 25 ms 中位 TPOT 的目标比较，MFlashKV 最高可维持 53.8K token/s，全 HBM 为 38.8K，约为其 1.39 倍。论文还报告其相对 Janus 获得 1.5–1.8 倍吞吐和约一半的中位 TPOT。这组数据对应 MiniMax 的模型、集群和回放负载，展示了长历史、高并发场景中的系统表现。

## 四、两项技术分别位于请求之间和层计算之间

> Gemini 和 MFlashKV **都把 SSD 纳入 KV Cache 的存储层级，访问时机不同**。Gemini 在请求之间复用相同前缀，命中后省去一段输入的重复 prefill；MFlashKV 在活跃会话的每层注意力前选择历史块，再通过 HBM 池和 SSD 预取提供 KV。

从算法结构看，Gemini 的核心是最长前缀匹配、RAM–SSD 逐出与后缀接续计算；MFlashKV 的核心是两层提前选择、学习式索引压缩、块页对齐和异步 I/O。前者的缓存条目跨请求共享，后者的读取集合随层、随 token 动态变化。

MiniMax-AI/MFlashKV[4] 于 12 月 7 日以 MIT 许可证发布，当前仓库主要提供底层 4 KiB NVMe I/O 引擎，**支持 NVIDIA CUDA SM90+ 和 Ascend 950 AIV**。模型侧的索引器、缓存规划和完整推理栈不在这次开源范围内，MiniMax-M4 仓库[5]仍写着权重将后续发布。

::: block-1
这两项更新共同展示了一种:mdnice-highlight[长上下文推理的组织方式：热数据留在 HBM 或 RAM，较大容量的历史状态进入 SSD，再用匹配、选择和调度控制实际读取量]。Agent 的上下文成本也随之拆成三个部分：**需要计算的 token、需要驻留的 KV，以及需要在正确时间取回的数据。**
:::

::: related-title
**参考资料**
:::
[1] Gemini API 上下文缓存文档: *https://ai.google.dev/gemini-api/docs/caching#implicit-caching*

[2] MiniMax M4: *https://www.minimax.io/blog/m4*

[3] MFlashKV: *https://github.com/MiniMax-AI/MFlashKV/blob/main/docs/MFlashKV-MiniMax.pdf*

[4] MiniMax-AI/MFlashKV: *https://github.com/MiniMax-AI/MFlashKV*

[5] MiniMax-M4 仓库: *https://github.com/MiniMax-AI/MiniMax-M4*

::: related-title
**相关推荐**
:::

::: related-links
- **[NVIDIA提出长上下文加速方案BLASST：动态 Softmax 阈值稀疏注意力，74%稀疏度下预填充1.6倍速解码1.4倍速](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447895015&idx=1&sn=00cd71529724bbe0c497f4908cb45490&scene=21#wechat_redirect)**
- **[整套软硬件协同系统设计！攻克内存墙(带宽和容量)：极长上下文推理的优化路径！实现 A100 2.24 倍吞吐量的推理加速器！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447892472&idx=1&sn=a65b145aced249a6066b19964f402ccb&scene=21#wechat_redirect)**
- **[超大规模训练 1.23 倍加速！WLB-LLM 工作负载均衡 4D 并行解决长上下文训练瓶颈](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447890434&idx=1&sn=46c7ec1fd6bccb03606a125b19a89611&scene=21#wechat_redirect)**

:::
