**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**Evolving Infra**、**DeepInfer**、DeepSeek-V4.1-Flash、KV Cache、**Strict SLO Goodput**

播客有点意思，可以听下。

虽然 3.1 倍 goodput 亮眼，不过得先说清楚测试条件：DeepInfer 用 SSD 存缓存，Evolving Infra 用主机内存，并通过 RDMA 跨节点读取，

DeepSeek 线上完整系统也没参与对比，所以谈不上全面超越 DeepSeek

。但在模型和 GPU 相同的情况下，缓存、调度和推测解码确实把更多请求送进了 SLO 达标线，

这套优化仍然有实际价值。

::: related-title
**相关推荐**
:::

::: related-links
- **[MIT Han Lab 开源 Evolving Infra，将 Agent 推理延迟降低 4.1 倍](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908238&idx=1&sn=815788f7da0840577a9d65eb214f2918&scene=21#wechat_redirect)**
- **[Agent 吞吐最高领先 DeepInfer 31.8%！RSI 原生推理引擎 RSInfer：通用热更新底座与专用性能分支](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447909084&idx=1&sn=968a46ed4082836e47c08123747d5d9d&scene=21#wechat_redirect)**
- **[DeepSeek 开源推理引擎 DeepInfer：96% 缓存命中率、每卡时入 38 美元的系统怎么搭的](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907228&idx=1&sn=8d59b957b274f3944f7746109a97d497&scene=21#wechat_redirect)**

:::

> 此前，我们介绍过 [Evolving Infra](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908238&idx=1&sn=815788f7da0840577a9d65eb214f2918&scene=21#wechat_redirect) 的工作：它面向 Agent 负载，通过对称 PD 引擎、共享主机内存 KV 池和在线规划器，适应多轮调用、工具执行与分支生成带来的资源变化。当时的实验主要对比 NVIDIA Dynamo。

**近期，Evolving Infra 把测试推进到 DeepSeek-V4.1-Flash 和 48 卡 GB300，并将对手换成 DeepSeek 专用推理框架 DeepInfer**，还给出了覆盖缓存、路由和推测解码的完整消融结果。

Evolving Infra 又更新了一组颇有分量的测试结果：同样运行 DeepSeek-V4.1-Flash，同样使用 48 张 GB300 NVL72，作者搭建的 disk-backed DeepInfer 实现了 2875 tok/s/GPU 的严格 SLO goodput，Evolving Infra **达到 8921 tok/s/GPU，相当于前者的 3.10 倍。**

视频 1：Evolving Infra 官方发布的 31.5 秒测试视频，依次展示 DeepInfer 基线、Shared L2、缓存精简、对称 PD、Router v2 和 SpecPilot 的叠加效果，最后汇总 48 卡 GB300 上的严格 SLO goodput、TTFT、端到端延迟和峰值输出吞吐。建议重点留意开头的 DeepInfer 对照结果，以及后半段从 22 到 8921 tok/s/GPU 的逐级变化。视频中的数字均来自项目方自测。

更值得注意的是另一组数字。**Evolving Infra 的峰值输出吞吐只提高 17.3%–18.4%，平均端到端延迟降低 31.0%，严格 SLO goodput 却增加了 210%。这意味着，两套系统的差距并不主要体现在单纯生成 token 的峰值速度上**。进入七千级并发后，请求能否及时拿到首 token、能否持续满足输出速度要求，开始左右最终成绩。

这次更新也把比较对象从 NVIDIA Dynamo 换成了 DeepSeek 针对 V4.1-Flash 深度优化的 DeepInfer。Evolving Infra 原先论文中的共享主机内存、对称 PD 和 Agent 感知调度，需要接受一轮更接近模型专用生产引擎的检验。

## 本文目录一、从 Dynamo 到 DeepInfer，比较对象换成了模型专用引擎二、3.1 倍 goodput 与约 18% 峰值吞吐提升之间的差值三、从 22 到 8921，性能提升由多轮系统优化叠加出来四、Shared L2 的主要工作，是少存数据并保住公共前缀4.1 不再把大块 SWA 缓存全部写入 L24.2 公共前缀软固定，减少共享缓存被误删五、PD 与宽 EP 协同，路由和推测解码继续压低延迟5.1 高并发增加 Prefill 资源，权重无需跨节点搬运5.2 Router v2 处理排队，SpecPilot 改善输出速度六、Agent 可以协助部署，硬件和配置门槛仍然存在七、这次更新验证了系统优化的实际分量

![文章插图](/articles/2026-12-11-deepinfer-ttft-lt-5-tps-a588a0bf/images/01.jpg)

## 一、从 Dynamo 到 DeepInfer，比较对象换成了模型专用引擎

> Evolving Infra 是由佐治亚理工学院、加州大学伯克利分校、NVIDIA、OpenAI、MIT 等机构研究者共同开发的 Agent 推理服务框架。它在原论文《Evolving Infra: Agent-Adaptive LLM Serving at Scale》[2]中主要解决两类问题：Prefill 与 Decode 资源比例难以跟随负载变化，KV Cache 的存放与淘汰又无法准确匹配 Agent 的上下文生命周期。

此前的论文实验使用 GLM-5.2 和 Kimi K2.6，对比 NVIDIA Dynamo，报告最高 4.1 倍平均端到端延迟改善、14 倍 P95 TTFT 改善和 2.7 倍吞吐。我们已经在[《MIT Han Lab 开源 Evolving Infra，将 Agent 推理延迟降低 4.1 倍》](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908238&idx=1&sn=815788f7da0840577a9d65eb214f2918&scene=21#wechat_redirect)中拆解过对称引擎、共享主机内存 KV 池、在线规划器和分支引用计数，这里不再重复展开。

DeepSeek 开源的 DeepInfer 则是 V4.1-Flash 的大规模云服务推理框架，包含高性能算子、分布式推理、推测解码、SWA bounded replay 等能力。它支持 Prefill 使用较小 EP/DP，Decode 使用 64–128 卡的宽 EP，并通过独立存储层保存 KV Cache。DeepSeek 的部署问答[3]同时说明，线上系统的 KV Cache 管理和负载均衡组件尚未完整开源。

因此，这次对比的是项目方在相同机架内搭建的 disk-backed DeepInfer，配备 48 块 Gen5 NVMe SSD，不能直接理解为 Evolving Infra 与 DeepSeek 内部完整生产系统的对比。

## 二、3.1 倍 goodput 与约 18% 峰值吞吐提升之间的差值

> 根据 EvolvingInfra 项目最新测试说明[4]，两套系统都运行 DeepSeek-V4.1-Flash，使用 48 张 GB300 NVL72，并回放 SemiAnalysis AgentX 的真实 Claude Code 轨迹。测试并发为 `c=7040`，项目方报告同机架验证、零请求错误。

严格 SLO goodput 增加了两项延迟要求：TTFT，也就是请求发出后到首个 token 返回的时间，不超过 5 秒；TPOT，也就是后续解码迭代的时间，不超过 40ms。只有满足这些服务等级目标的请求，才形成这里统计的有效吞吐。它更关注用户实际能用的生成能力，排除了高峰期排队过长、输出断断续续的部分。

![文章插图](/articles/2026-12-11-deepinfer-ttft-lt-5-tps-a588a0bf/images/02.webp)

::: image-caption
图 2:48 卡同机架下，Evolving Infra 与 DeepInfer 的严格 SLO goodput 对比。DeepInfer 采用 6P:6D 和 48 块 NVMe SSD，严格 SLO goodput 为 2875 tok/s/GPU，SLO 达标率为 46.4%；Evolving Infra 达到 8921 tok/s/GPU，达标率为 97.9%。两者 TTFT 分别为 5.48 秒和 0.97 秒，平均端到端延迟分别为 11.08 秒和 7.65 秒。
:::

图中还藏着一个更直观的信息：DeepInfer 的 SLO 达标率为 46.4%，Evolving Infra 为 97.9%。约 18% 的峰值输出吞吐差距，经过高并发下的排队、缓存读取与延迟筛选后，被放大成了 3.10 倍的有效吞吐差距。

作者还给出单用户输出速度中位数超过 160 token/s 的描述。由于 SpecPilot 会在一次解码迭代中接受多个草稿 token，TPOT 的毫秒数不能直接按单 token 生成速度换算，两个指标需要分开理解。

## 三、从 22 到 8921，性能提升由多轮系统优化叠加出来

> 这次发布的消融视频给出了这次更新最有价值的信息。Evolving Infra 自身的初始 6P:6D 配置只有 22 tok/s/GPU 的严格 SLO goodput。后续优化逐步叠加，才达到最终的 8921 tok/s/GPU：

1. 接入 GPUDirect RDMA Shared L2，提升至 1923；
2. 加入 16K Prefill CUDA Graph，提升至 2826；
3. Shared L2 v2.6 减少 SWA 数据并软固定公共前缀，提升至 7259；
4. 使用 5.5 TB L2 并在测试阶段消除缓存驱逐，提升至 7520；
5. 切换为对称 7P:5D，提升至 8128；
6. 加入 Prefill-Time Router v2 和 60 秒缓存租约，提升至 8730；
7. 叠加 zero-sync L2 offload 与 SpecPilot，最终达到 8921。

![文章插图](/articles/2026-12-11-deepinfer-ttft-lt-5-tps-a588a0bf/images/03.webp)

::: image-caption
图 3：Evolving Infra 严格 SLO goodput 的逐级消融结果。最大的一次跃升来自 Shared L2 v2.6，说明仅把 KV 放进主机内存还不够，缓存里保存什么、哪些公共前缀应当保留，同样影响有效容量和写入流量。PD 比例、路由和推测解码继续贡献后续增益，最终版本相对 disk-backed DeepInfer 增加 6046 tok/s/GPU。
:::

这张阶梯图也说明，3.10 倍并非某一项技术单独带来的结果。缓存介质、缓存内容、PD 比例、请求路由和推测解码依次消除不同瓶颈，前一步释放出的性能又成为下一步优化的基础。

## 四、Shared L2 的主要工作，是少存数据并保住公共前缀

### 4.1 不再把大块 SWA 缓存全部写入 L2

> DeepSeek-V4.1-Flash 同时使用完整上下文注意力和滑动窗口注意力。SWA 是 Sliding Window Attention 的缩写，每个 token 只关注附近的一段上下文，仍需保存对应的窗口状态。

项目提交记录显示，V4.1-Flash 的一个 SWA 页约为 5.7MB，是 FULL KV 页的 24 倍。如果把这些页全部写入 Mooncake Shared L2，会占用大量主机内存，并产生可观的写入流量和大页碎片。

新的 Shared L2 v2.6[5] 不再持久化和查询这些大块 SWA 页，GPU L1 中仍保留精确的 SWA 状态；少量 L2 命中需要恢复时，通过 SWA branch replay 重放一个 256 token 页面。项目记录显示，这一改动将 L2 内存占用和写入流量降低约 57%，也是消融图中 goodput 从 2826 跳到 7259 的主要改动之一。

### 4.2 公共前缀软固定，减少共享缓存被误删

> Agent 请求常共享系统提示词、工具定义和早期对话前缀。这些内容是前缀树的根部或分支节点，后续大量请求都可能继续使用。

Shared L2 v2.6 为这些公共节点加入 soft-pinning，可以把它理解为“尽量保留，但不永久锁死”。缓存空间紧张时，系统优先清理未被固定的临时叶子节点，避免一次普通淘汰就删掉大片请求共同依赖的前缀。

12 个节点合计提供约 5.5 TB Shared L2 后，测试阶段进一步实现了 zero eviction。这里的含义是本次负载下没有再靠驱逐释放空间，并不代表任何规模和任意时长都不需要淘汰缓存。

![文章插图](/articles/2026-12-11-deepinfer-ttft-lt-5-tps-a588a0bf/images/04.jpg)

::: image-caption
图 4：DeepSeek V4.1 Flash 推理系统参考架构。DeepSeek 公布的 V4.1-Flash 推理系统采用 Vision Encoder、Prefill、Decode 分离部署，并配置独立 KVCache Storage。此次 Evolving Infra 的对照实验把缓存落到 48 块本地 NVMe SSD；新方案则利用 12 个节点的主机内存组成共享 L2，通过 GPUDirect RDMA 跨节点读取，两种数据路径在容量、读取延迟和写入开销上各有约束。
:::

## 五、PD 与宽 EP 协同，路由和推测解码继续压低延迟

### 5.1 高并发增加 Prefill 资源，权重无需跨节点搬运

这次公开配置提供了两种有代表性的布局。高并发 `c=6k–7.7k` 使用 7P:5D 和 EP20，把更多节点分给 Prefill；较低并发、强调输出速度时使用 5P:7D 和 EP28，把更多资源分给 Decode。

EP 是专家并行，将 MoE 模型的不同专家分配到多张 GPU 上。Decode 采用更大的 EP，可以增加每批请求覆盖的专家副本，减少单卡权重读取压力。Evolving Infra 在每个节点保持一致的专家权重布局，调整 PD 角色时无需跨节点移动权重，保留了原论文对称引擎的核心优势。

::: block-1
**公开部署技能** 目前要求这些 EP20、EP24、EP28 布局在不带 `--planner` 的情况下启动。也就是说，这次发布的是可切换的对称 PD 配置，目前还不能直接把它描述成所有布局都已启用论文中的在线自动规划。
:::

### 5.2 Router v2 处理排队，SpecPilot 改善输出速度

> 缓存问题解决后，请求调度继续影响 TTFT。Router v2 在 Prefill 前评估请求代价，并配合有界尾延迟的排队策略和 60 秒缓存租约。官方消融图将这一阶段的 TTFT 改善标为 82%，goodput 从 8128 增至 8730。

最后加入的 zero-sync L2 offload 减少了缓存卸载过程中的同步等待；SpecPilot 使用 `γ=6` 的推测解码配置，一次验证多个草稿 token。两项改动共同将 goodput 推至 8921，并在视频中对应约 6.6% 的 TPOT 改善。

::: block-1
这条优化顺序很清晰：:mdnice-highlight[先让 KV 找得到、读得快，再让 Prefill 和 Decode 的比例适合当前并发，最后处理排队和单步输出效率]。任何一环积压，严格 SLO 都会把损失放大。
:::

## 六、Agent 可以协助部署，硬件和配置门槛仍然存在

> 项目还新增了 `launch-dsv41-flash-gb300`[6] 技能。Claude Code、Codex 等 coding agent 可以按文档检查 GPU、RDMA、模型目录和端口，解析 YAML 配置，在 12 个节点上启动服务，再检查 Chat Completion、Mooncake Shared L2 和运行日志。

通过 Agent “一键部署” 更接近自然语言驱动的标准操作流程。当然，用户仍需准备 GB300 NVL72 集群😅、RDMA 网络、模型文件和容器环境，并决定测试完成后继续跑基准回放还是释放资源。它减少了手工拼接启动命令和逐项排查的工作量，没有消除大模型集群本身的部署门槛。

这次结果也仍属于项目方自测。DeepInfer 对照组使用磁盘缓存，Evolving Infra 使用 5.5 TB 主机内存，两者 GPU 数量相同，缓存介质和容量不同；**DeepSeek 又尚未完整开源线上 KV 管理与负载均衡组件。后续若能看到相同缓存容量、更多模型和第三方复现，3.10 倍这个数字会更有比较价值。**

## 七、这次更新验证了系统优化的实际分量

> Evolving Infra 原论文证明了 Agent 感知的动态 PD 和 KV 管理可以超过通用 Dynamo。**新测试进一步展示，面对针对具体模型深度优化的 DeepInfer，缓存与调度依然能贡献明显的服务层收益。**

3.10 倍严格 SLO goodput 与约 18% 峰值输出吞吐提升需要放在一起看。前者反映了七千级并发下更多请求能够同时满足 TTFT 和 TPOT，后者说明两套系统在纯粹生成能力上的差距没有三个倍数那么夸张。

::: block-1
这次真正的增量也由此清楚起来：:mdnice-highlight[Evolving Infra 将论文中的架构思路推进到 DeepSeek-V4.1-Flash 和 48 卡 GB300，通过 Shared L2 v2.6、宽 EP 布局、Router v2 和 SpecPilot 逐项消除高并发瓶颈]。它提供了一套值得复现的 Agent 推理优化路径，也让缓存管理和请求调度在模型专用引擎之外再次成为性能讨论的中心。
:::

::: related-title
**参考资料**
:::
[1] Evolving Infra 官方测试视频: *https://github.com/user-attachments/assets/0692dc32-8660-48a8-8672-7bc081489d4a*

[2] 原论文《Evolving Infra: Agent-Adaptive LLM Serving at Scale》: *https://arxiv.org/abs/2611.12304*

[3] 部署问答: *https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md*

[4] 项目最新测试说明: *https://github.com/mit-han-lab/EvolvingInfra*

[5] Shared L2 v2.6: *https://github.com/mit-han-lab/EvolvingInfra/commit/b53d08a92c*

[6] `launch-dsv41-flash-gb300`: *https://github.com/mit-han-lab/EvolvingInfra/blob/main/skills/launch-dsv41-flash-gb300/SKILL.md相关推荐*

::: related-title
**相关推荐**
:::

::: related-links
- **[AscendInfraBench：首个面向 RSI-Infra 的昇腾 NPU 全栈基准，覆盖预训练、RL、推理、性能优化、模型适配全链路](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447909002&idx=1&sn=ee53e14f55251a8503a82d5b3749d45a&scene=21#wechat_redirect)**
- **[从 19 项推理优化探索到 30.60% 延迟下降：开源项目 InferRSI 的 B300 优化实践](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908785&idx=1&sn=e77dce1c78dcb0b5cc43be2374d2445a&scene=21#wechat_redirect)**
- **[MIT 开源 RLX：一个基于 Rust 的统一后端张量编译器与分布式运行时，从 MCU 到 TPU 全栈覆盖 16 类硬件](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907283&idx=1&sn=28265922e8195a2d3852a09cb3a0070b&scene=21#wechat_redirect)**

:::
