**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：SGLang、**Megakernel**、NVIDIA、**DeepSeek**、大模型推理

> 大模型 serving 里的小批量 Decode 一直很难优化。计算量摊薄以后，GPU 有大量时间耗在 kernel 启动、前后依赖和跨卡通信上。即使使用 CUDA Graph 去掉 CPU 逐个提交 kernel 的开销，GPU 仍要执行一张张 kernel 网格，前一个网格收尾、后一个网格启动的过程不会消失。

![文章插图](/articles/2026-11-16-sglang-nvidia-megakernel-decode-1-14ce2944/images/01.jpg)

- **SGLang-NVIDIA-Mega**
- https://github.com/sgl-project/sgl-nvidia-mega
- :mdnice-bold-italic[Experimental: the kernels, the models and setups they cover, and the switch may change.]

::: related-title
**相关推荐**
:::

::: related-links
- **[权重常驻片上：SGLang 推测解码串行头 11.6 倍提速的 MegaKernel 设计](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908020&idx=1&sn=9fc274527b20c5f5ab6246f581db325f&scene=21#wechat_redirect)**
- **[大模型推理引擎指纹攻击与沙箱逃逸：vLLM、SGLang、llama.cpp 等五大引擎指纹全部可采，一条 CVE 链直达裸机](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906273&idx=1&sn=4b339ef44cdfb5d914a6ce9a2e2dc87f&scene=21#wechat_redirect)**
- **[拆解 GPU Megakernel 性能神话：为什么重叠收益经常被高估与低估](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907958&idx=1&sn=e4c1c1ef5d698448037efd3983fdb124&scene=21#wechat_redirect)**

:::

> 开源项目 sgl-project/sgl-nvidia-mega[1] 就是针对这段路径做出的**专用实现**。它作为 SGLang 插件加载，用 `--enable-nvidia-megakernel` 开启。官方在 AgentX 真实 Agent 请求轨迹回放中测得：**四张 GB300、单并发会话下，DeepSeek-V4.1-Flash 的 P90 单用户生成速度从 671.2 tokens/s 提高到 928.4 tokens/s**，达到原来的 1.38 倍。这里的 P90，指 90% 的观测结果不超过该数值，用来观察较差情况下的生成速度。

这个仓库前不久刚开源，到现在约一个月。GitHub 记录显示，仓库于 2026 年 10 月 16 日创建，最早提交[2]出现在 10 月 17 日，首个 DeepSeek-V4.1 实现[3]于 10 月 19 日合入。半个月前小群里就有朋友发了这个仓库的链接，最初只有单一模型的专用 kernel，随后逐步补齐支持清单、启动检查、benchmark 方法和贡献测试流程，目前项目结构和验证方法开始成形，代码仍在快速变化，也仍标注为实验状态。

::: block-1
更有意思的是另一组数据：开启插件后，target 模型完成一次候选 token 验证时，CUDA Graph 中记录的 kernel 启动总数只从 1205 次降到 1189 次；其中一个 decoder layer（解码层）的中位耗时却从 96.8 微秒降到 68.4 微秒。前两个数字统计整次验证 step 的启动次数，后两个数字统计单层执行时间。:mdnice-highlight[NVIDIA 这套实现的重点，是让相邻 kernel 更早开始准备、让计算和通信尽量重叠，同时针对小批量重写 Attention、MoE 和投机解码中的关键环节。]
:::

![文章插图](/articles/2026-11-16-sglang-nvidia-megakernel-decode-1-14ce2944/images/02.jpg)

::: image-caption
图 1：AgentX 轨迹回放同时给出了 NVIDIA 与 AMD 插件的结果。左侧 NVIDIA 数据来自四张 GB300，单并发、四并发和八并发分别提升至基线的 1.38、1.28 和 1.20 倍；右侧 AMD 数据来自四张 MI355X。两组数据使用各自同硬件的 SGLang 基线，不能直接用于比较两种 GPU 的绝对性能。图片来源：SGLang Low-Latency Mode: Kernels and Runtime[4]
:::

![文章插图](/articles/2026-11-16-sglang-nvidia-megakernel-decode-1-14ce2944/images/03.jpg)

::: image-caption
图 2：另一项固定负载测试使用 8192 token 输入、1024 token 输出，在四张 GB300 上以 TP4 运行 DeepSeek-V4.1-Flash。横轴是每位用户的 Decode 速度，纵轴包含 Prefill 的单卡输出吞吐量，越靠右表示单用户生成更快，越靠上表示整卡输出更多。1、2、4、8 并发下，单用户速度分别提升 38%、29%、22% 和 12%。图片来源：SGLang Low-Latency Mode: Kernels and Runtime[5]
:::

## 本文目录

- 一、插件只接管小批量 Decode，其他步骤仍走 SGLang
- 二、一次验证减少 16 次 Kernel 启动，单层耗时降低 28.4 微秒
  - 2.1 PDL 让下一个 Kernel 提前加载权重
  - 2.2 GEMM 完成后直接从寄存器向其他 GPU 发送结果
  - 2.3 路由和专家矩阵乘法重叠执行
  - 2.4 五次候选 Token 生成合并为一次 Kernel 启动
- 三、AgentX 回放真实请求，固定负载测试专看 Decode
- 四、插件在启动时检查配置，运行时按 Step 选择路径
- 五、目前只覆盖部分模型、GPU 和并发范围
- 六、优化重点在执行时间线，插件接口方便后续扩展

## 一、插件只接管小批量 Decode，其他步骤仍走 SGLang

> SGLang 是开源大模型 serving 框架，负责请求调度、显存管理、模型执行和采样等完整流程。这个仓库只接管特定模型、特定硬件和特定 batch 大小时的一部分前向计算，其余工作仍由 SGLang 完成。

低延迟优化主要集中在 Decode，也就是模型已有上下文之后逐个生成 token 的阶段。DeepSeek-V4.1-Flash 还使用 DSpark 投机解码：draft 路径先提出候选 token，target 模型再验证这些候选。一个请求在 DSpark block 5 配置下，每次验证包含六个 token 位置，对应六行计算。单请求只有六行，矩阵乘法和专家计算都很难喂饱多张 GB300，等待开销因此格外显眼。

::: block-1
插件开启后，SGLang 在模型加载阶段准备好缓冲区、kernel 和执行策略，再为 KV Cache 规划显存。运行时，覆盖范围内的 step 走插件 forward；更大的验证步、Prefill 和 Extend 等未覆盖路径继续使用 SGLang 原有实现。插件关闭时，服务路径保持原样。
:::

截至 2026 年 11 月 16 日，README 已列出 DeepSeek-V4.1-Flash、Qwen3.5-397B-A17B、Kimi K3、GLM-5.3 和 GLM-5.2 的支持或实验性适配。**它们的适配硬件、并行方式、行数和验证程度各不相同**，不能把某个模型上的性能结果套到整张支持列表上。

![文章插图](/articles/2026-11-16-sglang-nvidia-megakernel-decode-1-14ce2944/images/04.jpg)

::: image-caption
表 1：支持模型表按模型、GPU、张量并行度和覆盖范围列出适配情况。Tensor parallel 表示一层计算切到几张 GPU；Coverage 中的 rows 指一次 Decode 或验证 step 中参与计算的 token 行数。DeepSeek 有两种并行布局，GLM 同时覆盖 TP4 和 TP8。每行的验证范围不同，支持列表不能直接视为统一的性能或生产可用承诺。
:::

## 二、一次验证减少 16 次 Kernel 启动，单层耗时降低 28.4 微秒

> 开头也提到了，实验结果是 kernel launch 从 1205 次到 1189 次，统计对象是一轮完整的 target 验证 step：DSpark 提出候选 token 后，target 模型用一次前向计算检查这些候选，整个 step 对应的 CUDA Graph 中原本记录 1205 次 kernel 启动，开启插件后变成 1189 次。

官方对四张 GB300 上同一个 decoder layer 做了分区域 profiling，也就是对 kernel 执行过程做性能采样。每种方案取约 780 至 800 个样本的中位数。

- Attention 主体从 33.4 微秒降至 18.3 微秒；
- Attention 输出投影及张量并行归约从 10.9 微秒降至 9.4 微秒；
- MoE 从 44.4 微秒降至 36.5 微秒；
- 整层从 96.8 微秒降至 68.4 微秒。

各区域中位数受 profiling 影响，而且采样位置不同，不能直接相加得到整层耗时。这组数据适合用来定位优化发生在哪一段，整层 29% 左右的耗时下降也比 kernel 数量只减少约 1.3% 更能说明问题。

![文章插图](/articles/2026-11-16-sglang-nvidia-megakernel-decode-1-14ce2944/images/05.jpg)

::: image-caption
表 2：这里截取 DeepSeek slot 表中与正文最相关的五项。Slot 是可独立启用的优化位置，Rows 是适用的 token 行数，Kernel 说明数据交换或计算方式。五项优化覆盖 Attention 输出归约、MoE 归约、专家路由与计算、共享专家等关键环节，构成小批量 Decode 的连续优化路径。Attention 输出段覆盖 1～16 行，其余四项覆盖 1～48 行，超出范围的 step 仍走 SGLang 通用路径。表格说明的是实现方式和覆盖范围，具体提速幅度还需结合性能数据。
:::

### 2.1 PDL 让下一个 Kernel 提前加载权重

> PDL 全称 Programmatic Dependent Launch，即“可编程依赖启动”。它允许后继 kernel 在前驱仍运行时启动，先建立同步屏障、准备 tensor memory、加载权重，等到真正需要输入数据时再等待。

**SGLang 原本已经使用 PDL，插件进一步提前释放依赖。** 例如，MoE 归约开始轮询其他 GPU 的结果时，就允许下一层第一个投影 kernel 启动。Attention 路径还采用面向小批量的投影 GEMM，在读取 query 时完成 RoPE 旋转位置编码，省去一次独立 kernel；依赖允许时，KV 数据读取也会提前开始。对应代码可从 `sgl_nvidia_mega/deepseek_v41/attention/` 和 `sgl_nvidia_mega/deepseek_v41/sm103/attention/` 入手，PDL 启动封装位于 `sgl_nvidia_mega/common/jit.py`。

这类优化缩短了 kernel 之间完全空等的时间。kernel 数量没有大幅变化，执行时间线却排得更紧。

### 2.2 GEMM 完成后直接从寄存器向其他 GPU 发送结果

> 张量并行把一层计算切到多张 GPU。Attention 输出投影结束后，每张卡只拿着部分结果，还要通过 all-reduce 求和，再完成 mHC 状态更新和 RMSNorm 归一化。

SGLang 标准路径使用两个 kernel：GEMM 先把部分结果写进显存，后续 kernel 再读出来，发送给其他 GPU 并归约。

![文章插图](/articles/2026-11-16-sglang-nvidia-megakernel-decode-1-14ce2944/images/06.jpg)

::: image-caption
图 3：跨 GPU 数据传递，图片上方标准路径要等 GEMM 写完部分结果，第二个 kernel 再读取并推送；下方插件在每个 CTA 完成 tile 后就向四张 GPU 的 mailbox 发布数据。两种路径都保留两个 kernel，consumer 的归约计算也未改变。变化集中在数据发布时机，以及省掉一次仅为发送而进行的显存读取；图中方块长度不代表实际耗时。图片来源：SGLang Low-Latency Mode: Kernels and Runtime[6]
:::

插件仍为两个 kernel，但把发送动作移进 GEMM epilogue，也就是矩阵计算后的收尾阶段。每个 CTA 完成自己的 tile 后，直接从寄存器通过 NVLink multicast 把数据发布到各卡的 mailbox。后续 consumer kernel 通过 PDL 提前启动，等 mailbox 中的数据到齐再归约。相关实现主要看 `sgl_nvidia_mega/deepseek_v41/sm103/wo_b_publish.py` 和 `sgl_nvidia_mega/deepseek_v41/boundary/hop_a.py`。

### 2.3 路由和专家矩阵乘法重叠执行

> MoE 会先由 router 给 token 选择专家，再执行对应专家的矩阵乘法。小批量下，路由本身也会占据可观时间。插件在每个专家最多八行输入时，用位图和人口计数安排八行 tile，省掉扫描或排序，同时保持 SGLang 原有的 top-k 专家选择。

第一个专家 GEMM 会在路由期间启动，把准备工作与路由重叠。官方展示的一组匹配时间线中，MoE 窗口从 44.35 微秒缩短到 36.48 微秒；多次采样的中位数则从 44.42 微秒降至 36.54 微秒。提前启动的 GEMM 可能把等待时间计入自身时长，所以单根 bar 变长并不意味着整体变慢。这部分代码位于 `sgl_nvidia_mega/deepseek_v41/moe/` 和 `sgl_nvidia_mega/deepseek_v41/sm103/moe/`。

### 2.4 五次候选 Token 生成合并为一次 Kernel 启动

DSpark 的 Markov head 要顺序提出候选 token，后一个提案依赖前一个结果。插件把五次提案合并为每张 GPU 上一次 kernel 启动，让 head 权重留在寄存器中，并在 kernel 内协调跨 GPU 的 token 选择。

官方 profiling 中，这段提案过程从 85.1 微秒缩短到 34.2 微秒。SGLang 的投机解码 worker 和候选接受逻辑没有改变，优化只落在提案执行路径上。合并启动的 kernel 在 `sgl_nvidia_mega/deepseek_v41/sm103/markov.py` 和 `markov.cu`，接入逻辑可继续查看 `sgl_nvidia_mega/deepseek_v41/draft.py`。

## 三、AgentX 回放真实请求，固定负载测试专看 Decode

> AgentX 回放更接近真实 Agent 服务：单并发下 P90 单用户速度提升 38%，四并发和八并发的倍数分别为 1.28 与 1.20。它反映请求结构变化下的综合 serving 表现。

8K 输入、1K 输出的测试则把平均接受长度固定为 3.51，让开关两侧执行相同数量的验证步，更适合隔离 Decode 路径的变化。仓库的 `benchmark/static_table.py` 会输出每个 batch 下单用户 tokens/s、step 延迟、首 token 延迟和总输出吞吐量。测试要求每种方案重新启动服务，正反向各跑一遍，并按 on、off、off、on 的回文顺序重复，降低机器状态随时间漂移造成的影响。

仓库还给出了波动参考：batch 1 和 4 约为 1.5%，其他 batch 约为 1%。落在波动范围内的差异不应被写成性能提升。模拟接受长度也只用于性能对照，不能用于准确率测试。

::: block-1
这些数字共同指向一个适用范围：**当前收益最明确的是低至中等并发的小批量 Decode。并发升高后，GPU 更容易被有效计算填满，等待所占比例下降，插件收益也会随之收窄。**
:::

## 四、插件在启动时检查配置，运行时按 Step 选择路径

> 专用 kernel 往往绑定模型结构、精度、GPU 架构和并行布局。全部塞进 SGLang 主仓库，会增加代码审查和长期维护压力。插件系统把集成过程拆成注册、检查、构建和运行时分发四步。

![文章插图](/articles/2026-11-16-sglang-nvidia-megakernel-decode-1-14ce2944/images/07.jpg)

::: image-caption
图 4：SGLang 插件架构，外部库先为模型注册 spec，声明硬件、精度和并行配置要求；SGLang 在加载权重前检查配置，初始化期间完成权重准备和资源分配，再在 ModelRunner 中选择插件 forward 或通用 forward。覆盖判断会被记录进 CUDA Graph，后续按图重放，无须每次重新经过 Python 分发。图片来源：SGLang Low-Latency Mode: Kernels and Runtime[7]
:::

安装过程很短：

```
git clone https://github.com/sgl-project/sgl-nvidia-mega.gitcd sgl-nvidia-megapip install -e .
```

之后，在满足模型与硬件要求的启动命令中加入：

```
--enable-nvidia-megakernel
```

开启开关后，不兼容的服务配置会在权重加载前直接停止，并列出原因；运行中遇到未覆盖的 step，仍可使用 SGLang 通用路径。两者需要分开理解：启动配置不合法会报错，合法配置中的个别形状未覆盖才会走通用实现。

## 五、目前只覆盖部分模型、GPU 和并发范围

> DeepSeek-V4.1-Flash 的主要测试环境是四张 GB300、TP4，也提供八张 GB300 的 TP8 加 EP2 配置。Qwen3.5 使用八张 GB300；Kimi K3 的适配仍标为实验性，README 明确说**现有检查不构成性能或生产就绪声明**；GLM-5.3 和 GLM-5.2 覆盖 B300、GB300 与 Rubin 的部分配置。

GLM 的 TP8 路径主要覆盖最多 16 行的验证步。更大的 step 会回到 SGLang，但插件准备的派生权重副本仍占显存，约为每张 GPU 20 GiB。因此 README 直接提醒，**它对高并发服务器帮助有限**。这样的限制比单看支持模型名单更影响实际部署。

测试体系也还在补齐。当前初始 GPU CI 主要覆盖四张 GB300 上的 DeepSeek-V4.1-Flash，贡献指南要求每种模型、硬件与执行配置分别提供匹配基线的准确率和性能测试，但其他组合的完整工作流仍在增加。CPU 单元测试通过，也不等于 GPU serving 已经验证。

开发节奏可以从 Pull Request 记录[8]看出来。截至 2026 年 11 月 16 日，仓库累计有 61 个 PR，其中 38 个已经合并，13 个仍开放，另外 10 个关闭时未合并；仅 11 月 1 日以来就新增了 28 个。**近期合入内容包括新模型与新并行布局、FlashInfer 版本兼容修复，以及跨 SGLang 仓库的 CI 流程，开发仍然很密集。**

Issue 列表[9]目前只有两条，均为开放状态，**分别询问 Hopper GPU 和 SM100 支持 XD**。这个数量适合说明社区反馈还很少，不能据此判断项目没人使用。现阶段的开发讨论主要发生在 PR，新模型适配和框架接口变化也大多先在那里出现。

## 六、优化重点在执行时间线，插件接口方便后续扩展

- 第一，它把小批量 Decode 的优化落到了具体执行时间线上。PDL 提前准备、GEMM epilogue 直接发布部分结果、路由和专家计算重叠、顺序提案合并启动，这四项优化都能对应到明确的微秒级区间。开头提到的 1205 次与 1189 次，仍然指一轮 target 验证 step 在 CUDA Graph 中的 kernel 启动总数，前后只少 16 次。单层中位耗时却减少 28.4 微秒，说明 Megakernel 这个名称下存在不同技术路线，不能一律理解成“整个模型只剩一个 kernel”。
- 第二，SGLang 用插件接口承接硬件厂商和 kernel 团队的专用实现。调度、KV Cache、采样和通用模型路径继续复用，高度定制的部分独立迭代。对推理框架来说，这种分工会影响后续新模型和新硬件的优化速度。

普通单卡用户暂时用不上它，**已有 GB300 或 B300 多卡环境的团队则可以按真实并发重新测试。评估时应同时看单用户生成速度、整卡吞吐、额外显存和未覆盖形状的回退频率。** 官方结果已经说明它最适合哪段负载，部署前还需要确认自己的流量是否也落在那一段。

::: related-title
**参考资料**
:::
[1] 开源项目 sgl-project/sgl-nvidia-mega: *https://github.com/sgl-project/sgl-nvidia-mega*

[2] 最早提交: *https://github.com/sgl-project/sgl-nvidia-mega/commit/df7622c7397579415ff842b3f1f8146c09a45596*

[3] 首个 DeepSeek-V4.1 实现: *https://github.com/sgl-project/sgl-nvidia-mega/pull/1*

[4] SGLang Low-Latency Mode: Kernels and Runtime: *https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/*

[5] SGLang Low-Latency Mode: Kernels and Runtime: *https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/*

[6] SGLang Low-Latency Mode: Kernels and Runtime: *https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/*

[7] SGLang Low-Latency Mode: Kernels and Runtime: *https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/*

[8] Pull Request 记录: *https://github.com/sgl-project/sgl-nvidia-mega/pulls*

[9] Issue 列表: *https://github.com/sgl-project/sgl-nvidia-mega/issues*

::: related-title
**相关推荐**
:::

::: related-links
- **[斯坦福、CMU 与 RadixArk 提出 PTXBench：直面 GPU 底层指令，测出 LLM 内核优化的真实能力边界](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447904819&idx=1&sn=2e34832a56222617097d850350d8b9d1&scene=21#wechat_redirect)**
- **[训练即部署！SpecForge：加速 SGLang 推测性解码训练，让16GB GPU支持70B模型训练，加速比达2.18倍](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447892155&idx=1&sn=5c2c834d047a75a4da3e1b52ff14a30d&scene=21#wechat_redirect)**
- **[1 亿美元种子轮！SGLang 核心团队创立 RadixArk，估值 4 亿美元打造开放 AI 基础设施](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447900811&idx=1&sn=c0aa61f4f8ebc3fb7fc5b1e23cab5ac9&scene=21#wechat_redirect)**

:::
