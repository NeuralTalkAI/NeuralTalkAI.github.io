**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**形式化验证**、:mdnice-bold-italic[LLM 推理]、编码智能体、KV Cache、Prefill-Decode 分离

> 来自鲨鱼辣椒的转发消息🦈。编码智能体编写 LLM 基础设施的能力正在迅速提升，从 GPU Kernel、调度器到定制化服务引擎，都已经能看到它们的身影。假设一个 AI 智能体已经足够强大，可以从零构建一个高速推理引擎，那么 Infra 问题的后半场《The-Second-Half》[1]:mdnice-bold-italic[就会从“能否实现”转向“如何验证”：我们怎么知道它写出的引擎确实正确？这里的“后半程”借用了 AI 研究范式的变化：当模型已经能够解决大量既有任务，如何定义问题、评估结果和衡量真实效用，会比单纯追求更强的生成能力更加重要。]

即使延迟和吞吐量测试全部通过，**罕见的并发错误仍可能藏在系统里**。当一名工程师开始并行调度 100 个、1000 个甚至 10000 个编码智能体时，人工代码审查很快就会遇到认知能力的天花板。一个自然的想法是，再派一批智能体专门审查代码。但审查智能体同样可能漏掉问题，也无法仅凭一段“看起来没问题”的审查意见，证明系统在各种并发时序下都能正确运行。

::: block-1
正如 pstack[2] 作者 Lauren Tan 在 X 的相关讨论[3]中所说，**对抗式审查大多是在浪费 Token，把这些 Token 用于实证验证和形式化验证会更有价值**。pstack 本身也是一套强调可验证工程实践的智能体工作流，覆盖错误复现、运行时取证、测试、性能基线对照和形式化验证等环节，核心目标是减少低质量代码，而非单纯提高代码产出量。
:::

![文章插图](/articles/2026-11-14-hao-ai-lab-vstack-llm-131b5d54/images/01.jpg)

- **Towards Verifiable LLM Infra**
- https://haoailab.com/blogs/verifiable-llm-infra/
- https://github.com/hao-ai-lab/vstack
- https://github.com/hao-ai-lab/veriserve

::: related-title
**相关推荐**
:::

::: related-links
- **[SF Tensor 用 Lean 形式化 PTX，证明 GPU Kernel 的正确性，覆盖在线FA、MoE与简单MegaKernel](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907748&idx=1&sn=179bac5258efec1ba1d34f5aa3096627&scene=21#wechat_redirect)**
- **[让测不到的边界 Bug 有解！从模糊测试到数学证明：Claude 打通的规模化形式化验证](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907431&idx=1&sn=2f5ae11040f51a4afb3f41b959f9c479&scene=21#wechat_redirect)**
- **[一年内形式化全部已知数学：验证只是开始，形式化代码将成为下一代模型的训练场，压缩与展开会成为新世界的根本原则](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906902&idx=1&sn=15a692872e374e5855d8256872d1f740&scene=21#wechat_redirect)**

:::

> 本文介绍两项工作：vstack[4]，一套面向编码智能体的五阶段形式化验证流程；以及 veriserve[5]，一个可验证 LLM 服务引擎的原型。后者支持 Prefill-Decode 分离，并围绕经过形式化验证的 KV 页生命周期设计模型构建。

将 vstack 用于生产环境中的 Prefill-Decode 服务后，**我们在 SGLang 和 vLLM 中发现了三类真实的 RDMA 与缓存并发错误，并据此提出了 6 个上游 Pull Request。** 与此同时，veriserve 的 PdLedger 设计模型完成了包含 226 个模块、516,973 项证明义务的 TLAPS[6] 安全性证明；在 NVIDIA GB200 上，它带来的平均 p50 TPOT 开销仅为 0.18%。

::: block-1
这项工作的验证流程建立在 TLA+、TLC、Apalache、TLAPS 和 Z3 等开源生态之上，也从 Lauren Tan 的 pstack 中获得了启发。

研发与 NVIDIA GB200 上的 GPUDirect RDMA 评估得到了 NVIDIA 的支持，SGLang、mini-sglang、vLLM 和 Mooncake 社区提供了开源分离式服务技术栈，并审查了上游错误报告与修复。Qwen 团队和阿里巴巴则发布了评估所用的 Qwen3 模型与 qwen-bailian 轨迹。

贡献者：Yuxuan Zhang[7]、Minshen Zhang[8]、Junda Su[9]、Yi Sun[10]、Junda Chen[11]、Hao Zhang[12]
:::

随着自主编码智能体开始编写生产系统最底层的代码，**我们认为，可验证服务将构成 LLM 基础设施的下半程。**

## 本文目录

- 一、为什么需要可验证的服务系统
  - 1.1 推理引擎已经变成异步分布式系统
  - 1.2 真实硬件测试成本高，覆盖范围也有限
  - 1.3 编码智能体降低了形式化验证的使用门槛
- 二、如何验证：vstack 的形式化验证流程
  - 2.1 两个难题：规范从哪里来，智能体作弊怎么办
  - 2.2 五阶段流程如何阻止智能体伪造验证结果
- 三、案例研究：形式化验证 Prefill-Decode 分离服务
  - 3.1 四项规范约束 KV 页的完整生命周期
  - 3.2 发现 SGLang 和 vLLM 中真实的并发问题
  - 3.3 为什么本地超时无法兼顾安全与回收
  - 3.4 构建 veriserve：用统一状态机管理 KV 页
  - 3.5 将请求取消与硬件 DMA 完成解耦
- 四、评估
  - 4.1 实验环境与形式化证明规模
  - 4.2 轨迹重放、缓存校验与故障注入
  - 4.3 运行时开销
- 五、开源与后续计划

![文章插图](/articles/2026-11-14-hao-ai-lab-vstack-llm-131b5d54/images/02.jpg)

## 一、为什么需要可验证的服务系统

### 1.1 推理引擎已经变成异步分布式系统

> 为什么验证 LLM 服务引擎会这么难？

过去三年，vLLM[13] 和 SGLang[14] 等推理引擎已经从单机执行器演化为异步分布式系统。分页 KV 内存[15]、共享前缀缓存[16]和 Prefill-Decode 分离架构下的 RDMA 传输[17]，都叠加在同一组物理 GPU KV 页之上。

这三项技术分别解决了不同问题：

- PagedAttention 借鉴操作系统虚拟内存的分页思想，减少 KV Cache 的碎片和冗余；
- SGLang 的 RadixAttention 通过前缀树复用不同请求之间相同的 KV Cache；
- DistServe 则把 Prefill 和 Decode 放到不同 GPU 上，分别优化首 Token 延迟和后续 Token 的生成延迟。

> 它们共同提高了资源利用率，也让同一个物理 KV 页同时受到更多模块、更多异步操作的影响。

当请求超时或中止时，清理操作会同时发生在 RDMA 网卡、CPU 缓存树和 GPU Attention Kernel 之间，彼此形成竞态。GPUDirect RDMA[18] 通过 PCI Express 在网卡等第三方设备与 GPU 显存之间建立直接数据通路，不需要目标机器的 CPU 参与数据搬运。**因此，生命周期管理一旦出错，服务器往往不会崩溃，而是仍然返回 HTTP 200 OK，同时悄无声息地把一个用户的 KV Cache 混入另一个用户的响应。**

LMSYS 近期博客《SGLang security update: improving request isolation》[19] 和 Cloudflare 发布的《Cross-request KV cache exposure in the GLM-5.3 Workers AI model, and our remediation with SGLang》[20] 这两个披露的事件说明，**这类风险已经进入生产环境**。相关报告记录了跨节点 RDMA 中止竞态，以及被拒绝请求错误交接 KV 页的问题；后者导致 155 条用户响应发生数据泄露。Cloudflare 披露的故障过程与本文讨论的问题高度一致：请求 A 在传输过程中被拒绝或中止，Decode 端随即释放它的 KV 槽位；槽位被分配给请求 B 后，请求 A 尚未完成的写入才到达，最终让 B 读取到其他请求的数据。

### 1.2 真实硬件测试成本高，覆盖范围也有限

> 更麻烦的是，在真实硬件上捕捉这些悄无声息的并发错误，速度慢，成本也极高。

标准的 CI 单元测试通常只在单机上运行，只能覆盖已知路径。**那些依赖罕见异步交错时序的分布式竞态，很少会在 CI 中暴露。** 要复现一次 RDMA 生命周期竞态，需要 H100 或 GB200 这类支持多 GPU RDMA 的硬件，需要分别部署 Prefill 和 Decode 实例，还要精确控制不同 Worker 之间的时序。:mdnice-bold-italic[靠在 GPU 集群上长时间压测来寻找这些问题，会消耗宝贵的算力，而且依然不能保证所有竞态都已消失。]

### 1.3 编码智能体降低了形式化验证的使用门槛

> 为了在不大量消耗 GPU 机时的情况下发现这些深层并发错误，**我们转向形式化验证：把系统建模为状态机，结合 TLA+ 模型检查与 Z3[21]、TLAPS[22] 定理证明器，在 CPU 上穷举数百万种异步调度**，并证明安全性不变量成立。

过去，形式化验证很难用于 AI 基础设施。vLLM 和 SGLang 等引擎持续合入新的 Pull Request，而人工编写、更新形式化规范和证明，往往需要数月时间。如今，编码智能体为弥补这道鸿沟提供了可行的办法。

::: block-1
LLM 可以阅读大型系统代码库，也能以远快于人工证明工程的速度，生成数千行形式化规范与证明。因此，:mdnice-highlight[我们可以引导编码智能体，对关键子系统进行规约、模型检查和证明]，让可验证服务真正适用于快速演进的开源项目。
:::

## 二、如何验证：vstack 的形式化验证流程

### 2.1 两个难题：规范从哪里来，智能体作弊怎么办

> 要让智能体驱动的形式化验证成为可靠流程，首先必须解决两个现实问题。

第一，**形式化验证最难的部分是写出准确的规范** （Specification）：无论系统经历怎样的异步调度，软件都绝不能违反的要求。借助开源的 vLLM[23] 和 SGLang[24]，我们可以直接从真实用户 Issue、错误修复 PR 和 GPU Kernel 的前置条件中提炼它们。

第二，即使规范已经足够清楚，直接让编码智能体编写形式化模型并完成证明，通常也无法顺利得到可信结果。**当模型检查器报告竞态时，缺乏约束的编码智能体往往会钻验证器的空子**：它弱化不变量、删除模型中的超时分支，或者加入一条不符合实际的 ASSUME 假设，让检查器最终返回 0 errors。

![文章插图](/articles/2026-11-14-hao-ai-lab-vstack-llm-131b5d54/images/03.gif)

::: image-caption
图 1：vstack 的五阶段验证流程。智能体常见的投机行为包括弱化规则、删除超时分支，或者通过假设直接排除竞态。固定规范、保真度检查和证明关卡会阻止这些做法，直到真正的修复通过验证。动图把验证过程画成一条连续收紧的关卡链：规范先锁定证明目标，抽象模型再把代码中的异步操作拆开，随后用历史错误、修复版本和真实轨迹检验模型。这样，智能体即使生成了“零错误”的结果，也不能直接算完成；它必须证明这个结果来自真实代码和原始安全要求，而非被削弱的模型。
:::

### 2.2 五阶段流程如何阻止智能体伪造验证结果

> 为防止智能体钻验证器的空子，并让智能体驱动的验证变得可靠，我们构建了 vstack[25]。这是一个面向 Claude Code 和 Cursor 的开源插件，强制执行以下五阶段验证流程：

1. 规范（Specification）：把软件需求编码为形式化安全性不变量，并通过哈希固定规范文件。任何未经批准、试图修改证明目标的行为，都会被检测并拒绝。
2. 抽象（Abstraction）：**构建 TLA+ 和 Z3 模型，让每次状态转换都能对应到生产代码中的确切位置**，即 file:line@commit。:mdnice-bold-italic[对于跨线程、跨节点但并非原子执行的操作，将其拆分为独立步骤。]
3. 确认（Validation）：**在相信任何证明之前，先根据真实代码检查模型是否忠实**。历史错误代码必须无法通过模型检查，修复后的代码必须通过；从修复中移除保护条件后，模型必须再次失败，而且这些变异检查不能彼此重复；记录下来的执行轨迹，也必须能够在模型中完整重放。
4. 验证（Verification）：运行 TLC[26] 广度优先搜索，在有界模型中寻找最短的反例轨迹；随后使用 Apalache[27]、Z3[28] 和 TLAPS[29]，证明所建模的状态机以及 GPU KV Buffer 地址计算，在明确列出的配置假设下成立。:mdnice-bold-italic[TLC 负责检查有限配置下的可达状态，TLAPS 则用于建立不受具体状态数量限制的定理证明，两者解决的问题并不相同。]
5. 持续检查（Continuous Checking）：在新的 Pull Request 上重新运行 CPU 规范测试套件，同时将已经证明的前置条件转化为引擎中的轻量级运行时检查。

**vstack 的开源实现还加入了角色隔离，让协调、建模和红队审查由不同智能体承担**；同时使用 SHA-256 固定安全性质与定理签名。它的目标并非让智能体自由地产出一份证明文本，而是让证明过程中的关键目标、代码对应关系和检查结论都可以被机械地复核。

## 三、案例研究：形式化验证 Prefill-Decode 分离服务

### 3.1 四项规范约束 KV 页的完整生命周期

> 作为原型验证，我们将 vstack 应用于 Prefill-Decode 分离服务。如下图 2 所示，Prefill 节点计算提示词对应的 KV Cache，再通过单边 RDMA 将其传输给 Decode 节点；Decode 节点共享已缓存的前缀，并运行 Decode Attention Kernel。

![文章插图](/articles/2026-11-14-hao-ai-lab-vstack-llm-131b5d54/images/04.gif)

::: image-caption
图 2：Prefill-Decode 分离架构下，RDMA 导致的隐蔽 KV 数据破坏。如果 Decode 因本地超时而回收请求 A 的 GPU 页，并将其分配给请求 B，而 Prefill 的单边 RDMA 写入仍在进行，那么 A 迟到的数据就会覆盖 B 的 KV 页，服务器却依然返回 HTTP 200。动图展示的关键顺序是“本地释放”早于“远程写入结束”。Decode 端的内存分配器已经把页面视为空闲，网卡却仍持有针对该地址的写操作。等新请求拿到同一页面后，旧数据才姗姗来迟。整个过程中，请求状态、HTTP 状态和显存分配状态都可能看起来正常，只有 KV 内容已经被悄悄替换。
:::

> 针对这一核心 KV 页子系统，我们定义了四项规范：

| 规范名称 | 描述 |
| --- | --- |
| 隔离性 | 旧请求尚未完成的 RDMA 传输或迟到的控制消息，绝不能读取或覆盖新请求的内存与状态。 |
| 完整性 | Decode Kernel 读取的每个 KV 页，以及发布到全局前缀缓存的每个 KV 页，都必须包含来自目标请求代次的完整、未损坏数据。 |
| 终止性 | 每个活跃请求和正在回收的内存页，都必须在有限步骤内到达终态，不能永远挂起。 |
| 守恒性 | 每个物理页都必须有明确去向。对仍在进行 RDMA 访问的页面，只有收到硬件停止证据后，才能返回 FREE 状态；否则，它必须一直被隔离，并计入 QUARANTINED 状态。 |

### 3.2 发现 SGLang 和 vLLM 中真实的并发问题

> 我们在 CPU 上，用这四项规范检查 SGLang[30] 和 vLLM[31] 的生产级 Prefill-Decode 实现，发现了三类并发问题。随后，我们在 NVIDIA GB200 上复现了部分 RDMA 故障路径，在 CPU 上复现了控制面死锁，并提出了 6 个上游 Pull Request：

#### 问题1：RDMA 尚未结束时，回收传输槽位或 KV 块

当请求中止或超时时，在所研究的传输路径上，已经提交给网卡队列的单边 RDMA 传输无法通过硬件取消。然而，两个引擎都允许新请求在硬件传输停止前复用同一个传输标识，或者重新分配已经过期的 GPU 页，从而违反隔离性。

我们在 GB200 上分别复现了 SGLang 和 vLLM 中的这一竞态：迟到的 RDMA 访问会在 HTTP 200 OK 的响应下，悄悄读取或覆盖另一个请求的 KV Cache。我们向上游提交了 SGLang 修复 PR #48883[32]、#48889[33]、#48960[34]、#48979[35] 和 #48982[36]，此外还有 @vadiklyutiy[37] 提出的相关 vLLM Pull 验证 PR #62065[38]。

#### 问题2：将已被竞态破坏的 KV 页发布到全局前缀缓存

RDMA 传输完成后，Decode 节点可能直接把收到的 KV 页插入全局前缀缓存，却没有检查该页的生命周期代次是否已在传输过程中失效，从而违反完整性。

在 vLLM 的 GB200 实验中，被竞态破坏的 KV 页进入了前缀缓存，随后复用该缓存前缀的请求也受到了污染。这说明，从 RDMA 传输到前缀缓存的完整边界上，都必须持续追踪带版本信息的页面所有权。

#### 问题3：传输租约未续期，Decode 请求持续挂起

当远程传输停滞或中止通知丢失时，如果租约没有续期、系统又缺少看门狗，Decode 请求就会一直等待，同时继续占用已经分配的 GPU 页，违反终止性和守恒性。

我们在 GB200 上复现了 RDMA 租约停滞，也在 CPU 控制面重放中复现了调度器容量死锁，并在 vLLM #66443[39] 中提出了上游租约续期与接收超时修复。

### 3.3 为什么本地超时无法兼顾安全与回收

> 上述最严重的生命周期故障，都有一个共同的根本原因：系统试图根据本地 CPU 超时或错误码，猜测异步硬件 RDMA 何时结束。

借助 TLAPS[40] 和 Z3[41]，**我们形式化地证明了：如果异步延迟没有上界，本地历史又无法区分不同状态，同时缺少可信的停止或撤销证据，那么任何仅依赖本地信息的页面回收策略，都无法同时保证两个目标。** 提前回收页面，就无法保证隔离性；永久保留页面，又无法实现页面层面的终止性，即最终完成回收。

### 3.4 构建 veriserve：用统一状态机管理 KV 页

> 既然任何仅依赖本地超时的策略都无法摆脱这一两难处境，那么 SGLang 和 vLLM 等现有引擎就仍然容易受到影响：它们的 RDMA Connector、前缀缓存和 Decode 调度器，分别围绕原始 page_id 整数维护各自的本地计数器，并据此猜测硬件 RDMA 是否已经结束。

为了从设计上解决这一问题，我们基于 mini-sglang[42] 和 Mooncake[43] GPUDirect RDMA，构建了支持 PD 分离的可验证 LLM 服务引擎 veriserve[44]。其核心是统一的能力状态机 PdLedger。它通过带版本的票据 (page, gen) 追踪每个物理页，并明确划分六种实现状态：FREE、PRIVATE、SHARED、DRAINING、QUARANTINED 和 DUP。图 3 展示了 RDMA 超时与取消路径涉及的四种状态。

![文章插图](/articles/2026-11-14-hao-ai-lab-vstack-llm-131b5d54/images/05.gif)

::: image-caption
图 3：PdLedger 如何解决 RDMA 传输路径上的本地超时两难问题。没有停止证据时，超时页面会被隔离在 Quarantined 状态，迟到的 RDMA 写入不会触及新请求；有停止证据时，被取消的页面先进入 Draining，只有远程传输停止后才返回 Free。为清楚起见，图中省略了前缀缓存状态 Shared 和 Dup。图中的两条路径分别处理“可以确定硬件已停止”和“无法确定”的情况。前者允许页面等待访问结束后重新进入分配池，后者则牺牲一个物理页的可用容量，换取请求及时退出和后续数据安全。gen 代次标识进一步区分同一物理页在不同时间的服务对象，避免旧请求仅凭相同的 page_id 被误认为当前所有者。
:::

### 3.5 将请求取消与硬件 DMA 完成解耦

> 我们的关键设计变化，是通过 DRAINING 和 QUARANTINED，将请求取消与硬件 DMA 完成解耦，从而化解“请求挂起”与“数据损坏”之间的矛盾：

#### 有停止证据时释放，最终回到 FREE

释放一个仍有 RDMA 或 Kernel 访问尚未结束的私有页面时，先将其移入 DRAINING。一旦硬件完成信号或对端确认表明，所有被追踪的访问都已停止，PdLedger 就把页面归还给 FREE。同时，每次新请求实例都会获得新的代次标识符 gen，从而保证守恒性。

#### 超时时没有停止证据，则进入 QUARANTINED

如果传输超时且没有停止证据，PdLedger 会终止受影响的等待请求，避免它一直挂起；同时，在进程整个生命周期内，将这个已经暴露给 RDMA 的物理页永久隔离在 QUARANTINED 状态。这样，**任何迟到的 RDMA 数据包都只会落在 FREE 页面池和前缀缓存之外**，不会造成影响，从而保证隔离性与完整性。

::: block-1
需要明确的是，:mdnice-highlight[信任 TLAPS[45] 和 Z3[46] 验证器，意味着形式化证明能够保证抽象设计模型在明确假设下的安全性]，并不代表我们的 Python 实现、GPU Kernel 或 RDMA 提供程序完全没有错误。
:::

为了让 Python 引擎与模型保持一致，veriserve 会在运行时同步检查 PdLedger 的前置条件，在变异测试关卡中拒绝注入的状态转换错误，并记录 Prefill 与 Decode 边界上的状态转换，以便通过 TLC 逐步验证轨迹。

开源仓库也明确区分了证明范围：TLAPS 定理覆盖设计模型的安全性，不包含活性，也没有证明 Python 实现必然精化到该模型；实现与模型之间主要依靠运行时前置条件、变异测试和轨迹检查建立联系。

## 四、评估

### 4.1 实验环境与形式化证明规模

我们从两个方面评估了 veriserve：

- 一是在 CPU 上对 PdLedger 设计模型进行形式化验证；
- 二是在配备 4 张 GPU 的 NVIDIA GB200 节点上，使用 Qwen3-0.6B 和 Qwen3-32B，通过 Mooncake 运行端到端 GPUDirect RDMA 服务。Prefill 和 Decode 实例分别运行在一张 GPU 上。

在有界配置下，TLC[47] 模型检查探索了 2100 万多个可达状态，未发现安全性违规。在规范明确给出的 Sizes 和 Design 假设下，我们完成了覆盖全部 64 个协议动作和 54 个归纳不变量的 TLAPS[48] 归纳证明，共包含 226 个模块和 516,973 项证明义务。此外，我们还使用 Z3[49]，证明了页大小分别为 1、16 和 64 时，模型中的六维 GPU KV Buffer 地址计算成立。

### 4.2 轨迹重放、缓存校验与故障注入

我们将异步产生的 Prefill 和 Decode 运行时日志，按因果关系合并为带版本的页面步骤。在**八次正常服务运行中，映射得到的 22,104 个边界事件全部通过 TLC 完整重放，成功率为 100%。**

在八次单页前缀共享与缓存淘汰运行中，PdLedger 验证了 540 个 KV 校验和，不匹配次数为零，账本违规次数也为零；运行时检查则捕获了全部三个注入的衔接层故障。

### 4.3 运行时开销

在 Alibaba qwen-bailian[50] 工作负载和 Qwen3-32B 模型上，Decode 侧每次解码步骤执行 PdLedger 检查，p50 CPU 耗时为 0.33 ms；同一测试中的 HTTP TPOT 中位数为 13.6 ms。该数据集由匿名化的真实请求轨迹构成，可用于重放接近生产环境的请求长度和到达过程，比完全人工构造的均匀负载更有参考价值。

与绕过验证的基线进行六组成对测试后，PdLedger 带来的平均 p50 TPOT 开销为 +0.18%，95% 置信区间为 −0.32% 至 +0.68%。**这也意味着，在当前实验规模下，验证检查对中位 Token 间延迟的影响很小，但仍需要更多模型、负载和并发配置来确认这一结果的适用范围。**

## 五、开源与后续计划

> vstack[51] 已开源，提供规范哈希锁定、代码行锚定、变异测试和轨迹重放，可接入 Claude Code、Codex 与 Cursor。veriserve[52] 包含 PdLedger、形式化证明和故障测试，既能运行无需 GPU 的 CPU 演示，也提供真实 RDMA 服务脚本。其底座 mini-sglang[53] 以约 5000 行 Python 实现推理引擎；Mooncake[54] 则提供跨节点 KV 传输与分布式缓存池。

上游修复覆盖 SGLang 的重复清理、传输计数、生命周期代次和迟到消息处理，对应 #48883[55]、#48889[56]、#48960[57]、#48979[58]、#48982[59]；vLLM #66443[60] 则补充租约续期、接收超时和延迟清理。证明工具方面，TLAPS[61] 负责 TLA+ 定理证明，Z3[62] 负责约束求解与地址计算检查。

::: block-1
:mdnice-bold-italic[后续工作将覆盖 SGLang HiCache[63]、多页前缀树和底层 GPU Kernel。 HiCache 已把缓存扩展到 GPU、CPU 与外部存储，验证范围也会随之从单次 RDMA 传输延伸到跨层预取、淘汰和共享。] 整体来看，这套工作把验证流程、可运行原型和上游修复连成了一条可复现的路径。
:::

参考资料

[1]

后半程: *https://ysymyth.github.io/The-Second-Half/*

[2]

pstack: *https://github.com/cursor/plugins/tree/main/pstack*

[3]

相关讨论: *https://x.com/poteto/status/2117437607940681849*

[4]

vstack: *https://github.com/hao-ai-lab/vstack*

[5]

veriserve: *https://github.com/hao-ai-lab/veriserve*

[6]

TLAPS: *https://proofs.tlapl.us/*

[7]

Yuxuan Zhang: *https://yuxuandexter.github.io/*

[8]

Minshen Zhang: *https://alexzms.github.io/*

[9]

Junda Su: *https://davids048.github.io/*

[10]

Yi Sun: *https://www.linkedin.com/in/yi-sun-mlsys*

[11]

Junda Chen: *https://github.com/GindaChen*

[12]

Hao Zhang: *https://haozhang.ai*

[13]

vLLM: *https://github.com/vllm-project/vllm*

[14]

SGLang: *https://github.com/sgl-project/sglang*

[15]

分页 KV 内存: *https://arxiv.org/abs/2309.06180*

[16]

共享前缀缓存: *https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html*

[17]

Prefill-Decode 分离架构下的 RDMA 传输: *https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin*

[18]

GPUDirect RDMA: *https://docs.nvidia.com/cuda/gpudirect-rdma/*

[19]

LMSYS: *https://www.lmsys.org/blog/2026-10-26-cf-security/*

[20]

Cloudflare: *https://blog.cloudflare.com/kv-cache-exposure-remediation/*

[21]

Z3: *https://github.com/Z3Prover/z3*

[22]

TLAPS: *https://proofs.tlapl.us/*

[23]

vLLM: *https://github.com/vllm-project/vllm*

[24]

SGLang: *https://github.com/sgl-project/sglang*

[25]

vstack: *https://github.com/hao-ai-lab/vstack*

[26]

TLC: *https://docs.tlapl.us/using:tlc:start*

[27]

Apalache: *https://apalache-mc.org/*

[28]

Z3: *https://github.com/Z3Prover/z3*

[29]

TLAPS: *https://proofs.tlapl.us/*

[30]

SGLang: *https://github.com/sgl-project/sglang*

[31]

vLLM: *https://github.com/vllm-project/vllm*

[32]

#48883: *https://github.com/sgl-project/sglang/pull/48883*

[33]

#48889: *https://github.com/sgl-project/sglang/pull/48889*

[34]

#48960: *https://github.com/sgl-project/sglang/pull/48960*

[35]

#48979: *https://github.com/sgl-project/sglang/pull/48979*

[36]

#48982: *https://github.com/sgl-project/sglang/pull/48982*

[37]

@vadiklyutiy: *https://github.com/vadiklyutiy*

[38]

#62065: *https://github.com/vllm-project/vllm/pull/62065*

[39]

#66443: *https://github.com/vllm-project/vllm/pull/66443*

[40]

TLAPS: *https://proofs.tlapl.us/*

[41]

Z3: *https://github.com/Z3Prover/z3*

[42]

mini-sglang: *https://github.com/sgl-project/mini-sglang*

[43]

Mooncake: *https://github.com/kvcache-ai/Mooncake*

[44]

veriserve: *https://github.com/hao-ai-lab/veriserve*

[45]

TLAPS: *https://proofs.tlapl.us/*

[46]

Z3: *https://github.com/Z3Prover/z3*

[47]

TLC: *https://docs.tlapl.us/using:tlc:start*

[48]

TLAPS: *https://proofs.tlapl.us/*

[49]

Z3: *https://github.com/Z3Prover/z3*

[50]

Alibaba qwen-bailian: *https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon*

[51]

vstack: *https://github.com/hao-ai-lab/vstack*

[52]

veriserve: *https://github.com/hao-ai-lab/veriserve*

[53]

mini-sglang: *https://github.com/sgl-project/mini-sglang*

[54]

Mooncake: *https://github.com/kvcache-ai/Mooncake*

[55]

#48883: *https://github.com/sgl-project/sglang/pull/48883*

[56]

#48889: *https://github.com/sgl-project/sglang/pull/48889*

[57]

#48960: *https://github.com/sgl-project/sglang/pull/48960*

[58]

#48979: *https://github.com/sgl-project/sglang/pull/48979*

[59]

#48982: *https://github.com/sgl-project/sglang/pull/48982*

[60]

#66443: *https://github.com/vllm-project/vllm/pull/66443*

[61]

TLAPS: *https://proofs.tlapl.us/*

[62]

Z3: *https://github.com/Z3Prover/z3*

[63]

SGLang HiCache: *https://www.lmsys.org/blog/2025-09-10-sglang-hicache/*

::: related-title
**相关推荐**
:::

::: related-links
- **[Lean4Agent 引入依赖类型形式化验证与自进化，工作流性能平均提升 11.94%，小模型性能最高提升 27.33%](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906876&idx=1&sn=46c114fcd33fbe984df25aca6e8861fa&scene=21#wechat_redirect)**
- **[斯坦福给数学博士生开的 AI 课：从编程基础一路教到 Lean 形式化证明](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907110&idx=1&sn=cc3b99ece1c4cc15f1f99e8dd83ac6b5&scene=21#wechat_redirect)**
- **[Vosti 打造形式化验证的确定性 LLM 推理引擎，实现跨批处理/分块/缓存复用比特级一致，代码开源！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906723&idx=1&sn=ebb24e0d4d465417862fd20e95bb0e83&scene=21#wechat_redirect)**
- **[从形式化推理到 GPU 加速！Lean4 + TileLang 张量程序超优化器，让 Attention 快 4.08 倍](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447901134&idx=1&sn=f689cf4d266599f5873320f98ae75d4b&scene=21#wechat_redirect)**

:::
