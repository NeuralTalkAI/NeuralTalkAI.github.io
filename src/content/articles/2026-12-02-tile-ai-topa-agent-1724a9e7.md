**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**TileFoundry**、topa、:mdnice-bold-italic[TileOPs]、Agent、**算子库**

传统手写算子库方式确实到头了，算子优化就是每天自动跑测试，持续跟踪性能领先的开源实现，找出落后的算子，再交给 agent 分析、优化并提交 PR。人仍然负责改进工具和审查（bei guo）。

> 在 agent 时代，kernel 可以被不断重新生产。一个算子库真正要长期维护并被关注，应是**标准（Spec）、编译器和撑起这一套东西的管线。**

经由专家优化的算子库，其价值在两个地方：kernel 代码，和专家的优化经验。当出现了更快的算子性能基线实现，或者新的输入形状，要有好的性能，依旧需要人回去重写；人走了，经验也跟着走。

![文章插图](/articles/2026-12-02-tile-ai-topa-agent-1724a9e7/images/01.jpg)

- **TOPA: A compiler and an operator library, evolving together.**
- :mdnice-bold-italic[在线 Live：https://tile-ai.github.io/TileOPs.github.io/live/]
- 开源项目：https://github.com/tile-ai/topa

::: related-title
**相关推荐**
:::

::: related-links
- **[Tile-AI 开源 TileFoundry：基于 Tile、面向跨硬件自动生成高性能程序的 Agentic 平台](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447903753&idx=1&sn=3a2d3176bb846bb22f9edb192f6f26a7&scene=21#wechat_redirect)**
- **[速度：大模型推理的下一个 Scaling Law，深度解析 TileRT 高性能推理引擎及 GLM-5.1 生产级实践](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447901538&idx=1&sn=f3055a8ef80e376c63335de3ccce42ad&scene=21#wechat_redirect)**
- **[Together AI 生产级 Agent 持续编译框架 TKCC，创下单 batch TPS 世界纪录！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908697&idx=1&sn=60c13b0ed7dccc0357dd5b2690690c56&scene=21#wechat_redirect)**

:::

> TileOPs[1]、TileFoundry[2] 和 topa[3] 把这件事倒了过来。TileOPs 是标准：它规定每个算子什么算对、多快才够，并且每晚把全库和对照库比一遍。TileFoundry 是编译器：它把"怎样才能快"的知识做成 agent 可以调用的分析。topa 是管线：哪个算子落后了，就让 agent 用编译器、按标准重新生产它，并且拿出证据。

在这套系统里，一份 kernel 落后了就被换掉。**留下来并且越积越多的，是更全的标准、更强的编译器和支撑起这一套东西的可靠管线。**

::: block-1
从 2026 年 8 月中到 12 月 2 日，这样产生并合入 TileOPs 的 PR[4] 已有 345 个：298 个把已有算子的 kernel 换成了更快的，46 个是新增算子或扩展。
:::

## 本文目录

- 一、手写算子库的瓶颈是专家人手
  - 1.1 一次性能维护要面对 1970 行测量结果
  - 1.2 性能因此有了类似 CI 的持续检查
- 二、三个项目接成了一条生产线
  - 2.1 TileOPs 定义标准，TileFoundry 提供分析，topa 组织执行
  - 2.2 人的位置从写 kernel 扩展到写标准和工具
- 三、345 个已合并 PR 提供了生产记录
  - 3.1 这条管线既优化旧算子，也生成新算子
  - 3.2 小幅改善也会被完整记录
- 四、一个分页 KV Cache 算子的完整生产过程
  - 4.1 任务来自 nightly，执行过程没有人工干预
  - 4.2 TileFoundry 在写代码前后分别提供判断
  - 4.3 最终实现缩短了写入前的依赖访问链
- 五、agent 写的 kernel 通过多层检查建立可信度
  - 5.1 性能轮次不能修改测量目标
  - 5.2 实现和评审使用不同的 agent 会话
  - 5.3 合并之后还要接受下一晚的复测
- 六、失败记录会变成编译器的需求列表
  - 6.1 一轮工作同时暴露 kernel 问题和工具问题
  - 6.2 系统积累的不只是合入的代码
- 七、管线上的四个常用功能
  - 7.1 找任务和发任务
  - 7.2 记录活动和展示结果
- 八、这套生产方式仍然需要人
- 结语

![文章插图](/articles/2026-12-02-tile-ai-topa-agent-1724a9e7/images/02.jpg)

## 一、手写算子库的瓶颈是专家人手

### 1.1 一次性能维护要面对 1970 行测量结果

> TileOPs 是基于 TileLang 的大模型算子库。每个算子用 YAML spec 声明接口和参考语义，再用测试、benchmark workload 和对照库描述验收条件。spec 规定“怎样算才对”，benchmark 和对照库回答“跑到什么程度算够快”。

以下图 2026 年 11 月 24 日的 Perf Tracker[5] 为例，当晚在 NVIDIA H200 上测量了 212 个算子，共 1970 行 workload 结果。每行都会和可用的对照实现比较，最终有 25 个算子、51 行结果被判定为落后。

![文章插图](/articles/2026-12-02-tile-ai-topa-agent-1724a9e7/images/03.jpg)

::: image-caption
算子性能问题统计表，统计各算子滞后情况。包含算子名称、类别、优先级、最差比率、滞后行数、连续滞后夜数。优先级 P0 最高，TopPMaskFwdOp、CausalConv1dUpdateFwdOp（P0）最差比率最低；RoPE 相关算子连续滞后夜数偏高，用于追踪算子稳定性、定位高频故障算子。
:::

![文章插图](/articles/2026-12-02-tile-ai-topa-agent-1724a9e7/images/04.jpg)

::: image-caption
三类算子的性能基准测试，对比 TileOps 与最优参照实现的耗时（微秒）及比值。TopPMaskFwdOp、CausalConv1dUpdateFwdOp、MoEGroupedGEMMMXFP4FwdOp 在不同模型、精度负载下测试，比值普遍小于 1，代表 TileOps 耗时更长，性能弱于对照方案，可用于算子优化定位。
:::

这里的“一行”对应一个具体输入场景。**相同算子换一组形状或数据类型，就可能呈现不同的性能瓶颈。** 1970 行还只是一次 nightly 的规模；硬件和模型继续增加，需要人工检查的 combination 也会随之增加。:mdnice-bold-italic[这里的 combination 指“算子、workload、数据类型、硬件”的一组具体组合。]

Perf Tracker 使用“最快对照耗时 ÷ TileOPs 耗时”衡量差距，低于 0.99 才进入落后判断。**最快对照低于 10 微秒时，还要求前一晚同样低于 0.99，以减少极短测量中的波动干扰**。随后系统按每个算子最差一行的比例划分 P0 到 P4 优先级。

### 1.2 性能因此有了类似 CI 的持续检查

> 软件项目常用 CI 在每次改动后运行测试，防止已有功能悄悄失效。TileOPs 的 nightly 将类似思路用在性能上：**每晚重新测量全库，把落后项写入队列；优化 PR 合入后，下一晚再测一次，确认新的 main 是否真正改善。**

**这让性能成为可以持续维护的属性**。开发者不需要等用户报告明显变慢，才开始寻找问题；队列会保留落后算子、具体 workload、差距和连续落后晚数。**人的工作随之转向维护测量标准和处理队列，agent 则可以接手其中一个界限清楚的任务。**

## 二、三个项目接成了一条生产线

> 要把 nightly 中的一行落后结果变成一个可信 PR，需要标准、分析工具和执行管线共同工作。三个项目各自承担其中一层。

![文章插图](/articles/2026-12-02-tile-ai-topa-agent-1724a9e7/images/05.jpg)

::: image-caption
图 1：TileOPs、TileFoundry 与 topa 的持续生产闭环。nightly 将全库测量结果写入 Perf Tracker，topa 从队列启动一轮任务，agent 调用 TileFoundry 完成分析与实现，再把代码、测试和性能证据提交为 PR。PR 合并后回到 nightly 复测；轮次中发现的 findings 则流向 TileFoundry，用于改进后续生产。（图片来源：topa 工作流文档[6]，据图重绘）
:::

### 2.1 TileOPs 定义标准，TileFoundry 提供分析，topa 组织执行

- **TileOPs 是标准层。** 人在这里写 spec、维护参考语义、测试、workload 和对照规则。agent 最终交付的 kernel 必须回到这些公开条件中验收。
- **TileFoundry 是分析层。** 它把性能下界、数据放置、调度和一致性检查做成 agent 可以查询的编译器工具。专家经验因此可以沉淀在工具里，供一轮又一轮任务重复使用。
- **topa 是生产线，也是两者之间的桥。** 有了 TileFoundry，还需要有人把 TileOPs 的任务、代码环境、GPU、agent 和 PR 接起来。topa 将一轮工作组织成 round：每轮拥有独立分支、worktree、TileFoundry checkout、容器和记录目录。每个容器使用一张 GPU；多轮可以共用一张卡，计时时通过加锁避开干扰。

在这条管线上，人从任务启动到 PR 发布之间不需要亲自写 kernel。启动轮次、决定是否合并 PR、提炼可复用知识仍由人完成。

### 2.2 人的位置从写 kernel 扩展到写标准和工具

> TileFoundry README[7] 对这种分工的概括很直接：“Hand the compiler to the agent”。可以译成“把编译器交给 agent”。

README 里这句话强调的是使用关系。**编译器仍是工具，agent 负责调用它；agent 没有变成编译器，也没有被塞进编译器充当其中一个 pass。**

::: block-1
对应到算子库生产，**人依然决定正确性、性能目标和工程约束**。变化发生在实现环节：agent 读取标准和分析结果，尝试具体 kernel，再把测量与检查证据交回来。:mdnice-highlight[编译器越能准确表达专家经验，agent 就越不需要在每一轮重新猜测优化方向。]
:::

## 三、345 个已合并 PR 提供了生产记录

### 3.1 这条管线既优化旧算子，也生成新算子

> 截至 2026 年 12 月 2 日，345 个经 TileFoundry 产生并已合并的 TileOPs PR 中，Perf 有 298 个，Feat 有 46 个，BugFix 有 1 个，时间跨度为 2026 年 8 月 14 日至 12 月 1 日。这里的 **foundry 标签表示 kernel 经 TileFoundry 产生**。

298 个 Perf 说明持续优化已经进入日常合入流程。46 个 Feat 更直接地展示了生产能力：**agent 可以依据 spec 补齐接口、实现、测试和 benchmark，让原本只有规范的算子进入可用状态**。这条管线处理的因此不只是“把已有代码调快”，还包括“从标准生成一份新的实现”。

### 3.2 小幅改善也会被完整记录

> 新上线的 Live Rounds[8] 将这些轮次中的公开 trace 做成网页。它展示阶段、测量、模型、硬件、base commit、PR 和性能曲线，agent 的正文对话则会被清理。

![文章插图](/articles/2026-12-02-tile-ai-topa-agent-1724a9e7/images/06.jpg)

::: image-caption
图 2：Live Rounds 中的 PagedKVCacheWriteFwdOp 优化记录，即公开轮次整理成可浏览页面。左侧选择算子，中间绘制相对 main 的历史最好加速曲线和阶段时间条，右侧列出模型、硬件与 workload。图中 PagedKVCacheWriteFwdOp 的最好成绩为 1.683×，整轮持续 2 小时 17 分，并关联 PR #3149。（图片来源：TileOPs Live Rounds[9]）
:::

页面上既有明显加速，也有收益很小的轮次。例如 RoPEFwdOp 的 ropefwd-r5 历史最好几何平均加速为 1.004×。图上可以看到很多系统的实际测量记录。对于每轮是否达到目标，还要回到具体 workload 和 PR 中判断。

## 四、一个分页 KV Cache 算子的完整生产过程

345 个 PR 给出了整体规模，PagedKVCacheWriteFwdOp 则适合用来观察一轮具体工作。它的公开 JSON[10]、TileOPs PR #3149[11] 和 Live Rounds 曲线可以互相对照。

### 4.1 任务来自 nightly，执行过程没有人工干预

> 这个算子负责把新 Token 的 K、V 数据写入分页 KV Cache 中由 `slot_mapping` 指定的位置。KV Cache 保存历史 Token 的 Key 和 Value；分页机制把缓存划分为固定大小的 page，便于推理系统管理显存。它只负责写入缓存，不执行 attention 计算。

在 2026 年 11 月 24 日的 Perf Tracker 中，**它有两个 workload 落后 FlashInfer，最差比例为 0.9107，被标为 P3。topa 据此启动一轮 perf 任务**，固定 base commit `cba1671de`，准备独立代码环境和容器。

::: block-1
**这一轮在一张 NVIDIA H200 上运行，模型为 `claude-opus-5-5`，推理强度为 `high`。从 REQ 到 DONE 约 2 小时 17 分，执行中无人干预**。公开记录包含 291,530 个由 agent 生成的 Token、307 次思考和 376 次工具调用；Token 字段不包含全部输入消耗。:mdnice-highlight[最终 PR 标记为 `bar met`，并已于 2026 年 11 月 24 日合并。]
:::

### 4.2 TileFoundry 在写代码前后分别提供判断

> agent 先用名为 HIR 的程序表示写出算子的数学定义，再用 TileFoundry 和参考实现对拍。随后进入 FLOOR 阶段，**比较至少两种数据放置方案，并估计各 workload 的性能下界。**

PR 的 “TileFoundry Description” 评论保留了这些分析。以 llama-8b-decode 为例，最终方案让每个线程处理 Token 的 K、V 两行中各一个 8 元素向量，每个 block 使用 128 个线程。TileFoundry 预测这一放置耗时 0.722 微秒，而 main 的 16×128 tile、两轮处理方案为 14.240 微秒。预测值随后仍需接受真实测量，不能直接当成最终性能。

**进入实现后，调度决定具体指令怎样安排**。`twin_check` 会检查调用生产 kernel 的 runtime twin 是否与 HIR 一致，确认实际交付路径执行了同一份数学定义。floor、placement、HIR 对拍和 twin check 因而覆盖了不同问题：理论空间有多大、数据怎样分、语义是否对齐、生产代码是否被正确验证。

### 4.3 最终实现缩短了写入前的依赖访问链

> main 的实现分两轮处理 tile，每轮都读取 slot、判断分支并加载数据，decode 场景会形成较长的依赖内存访问链。新实现让每个线程先读取 slot 以及 K、V 向量，再用 slot 条件控制写入。无法整齐切成 16 字节向量的行，会使用更窄的向量或逐元素路径。

![文章插图](/articles/2026-12-02-tile-ai-topa-agent-1724a9e7/images/07.jpg)

::: image-caption
图 3：TileOPs PR #3149 将优化说明与测试验收材料放在连续评论中。Summary 描述提前读取 slot、K 和 V 向量的实现，并列出 7 个 workload 的优化前后耗时；Test Plan 记录真实 GPU 测试。后续评论继续给出 TileFoundry 的 floor、placement、预测误差与工具缺口，便于把性能变化追溯到分析和代码。（图片来源：TileOPs PR #3149[12]）
:::

这一轮包含 1 次 base 测量和 3 次候选测量，几何平均加速依次为 1.677×、1.683×、1.677×。**1.683× 是历史最好成绩**，来自第二个候选 commit `e95bb1c1b`；最后一次测量是 **1.677×**。

在取得历史最好成绩的那次测量中，llama-8b-decode 从 3.136 微秒降至 1.504 微秒，qwen3-235b-fp8-fp16 从 7.168 微秒降至 2.976 微秒，llama-8b-prefill 从 17.025 微秒降至 16.224 微秒。它们与 1.683× 属于同一次测量。

*注：这些加速只描述该算子在指定 base commit、7 个 workload 和 H200 上的变化。*

## 五、agent 写的 kernel 通过多层检查建立可信度

生产过程可以自动推进，验收条件却不能随之放松。topa 的状态机、gate 和独立评审回答的是同一个实际问题：这份 agent 生成的代码为什么可以进入算子库。

### 5.1 性能轮次不能修改测量目标

> topa 把一次独立任务称为一轮（round）：优化已有算子的性能属于 perf，为只有规格、尚无实现的算子补上实现属于 new-op，让已有算子支持原先无法处理的输入情形则属于 extend。perf 轮次遵循下面的状态链，它记录一项优化从接收任务到合并前检查的工作进度：

```
REQ -> HIR -> FLOOR -> IMPL -> CLEAN -> REVIEW -> FINAL -> PR -> CI -> DONE
```

*agent 从接收任务（REQ）开始，依次完成数学定义与参考实现对拍（HIR）、性能下界估计和数据放置分析（FLOOR）、代码实现与调度（IMPL），再经过代码清理、独立评审和最终整理（CLEAN、REVIEW、FINAL），随后提交 PR、等待 CI 检查，最后进入 DONE。*

new-op 和 extend 会在 FLOOR 后增加 OP 状态，用来处理新算子或新增输入情形涉及的接口与能力扩展；perf 只优化已有实现，因此没有这个阶段。每次转换都会留下记录，未满足进入条件就不能继续。

这套进入和转换条件由 gate 自动检查。对于 perf，gate 禁止修改 `benchmarks/`、`workloads/`、manifest、`scripts/` 和 `.github/`。agent 因而不能通过改 workload、换对照实现或调整 CI 来制造收益，改动必须落在生产 kernel 上。性能表还要绑定具体 commit、目标行和 DRAM floor。

即使部分行没有达到对照目标，只要候选实现超过 main 且没有任何目标行变慢，仍可提交 PR，并在“结果与限制”（Result And Limitations）一栏写明未达标项。连这些条件也不满足时，轮次会停止并留下报告。

### 5.2 实现和评审使用不同的 agent 会话

> 轮次内 reviewer 是配置中的另一个 coding agent。它使用独立的新会话，**以只读方式检查 diff，也不会读取实现 agent 的自评。** 这样可以减少同一会话写完代码后直接给自己放行的问题。

- topa 另有 `topa review <PR>`，用于对指定编号的 TileOPs PR 做一次评审。它每次开启新会话，在 PR head 的独立 worktree 上工作，最后发布 COMMENT review。
- `topa round review <PR>` 则持续跟踪 PR 变化，直到结果稳定。

这两种 PR 评审入口与轮次内 reviewer 使用场景不同。

### 5.3 合并之后还要接受下一晚的复测

> 评审和 CI 通过仍不是性能故事的终点。**PR 合并后，nightly 会基于新的 main 再跑全库。性能改善能否保留、其他 workload 是否受到影响，会重新进入公开测量。**

由此形成三道相互补充的检查：轮次内验证语义和实现，独立 reviewer 检查代码，合并后的 nightly 检查性能是否持续成立。

## 六、失败记录会变成编译器的需求列表

### 6.1 一轮工作同时暴露 kernel 问题和工具问题

> TileOPs PR #3149[13] 的 “TileFoundry Findings” 评论列出了多项工具缺口：评估器缺少 FP8 `IndexCopy`，分析会把整个目标池的写入计入开销，调度完成工具会把寄存器复制放到不相关的 store 后面，性能模型也还没有描述依赖加载链。

这些发现解释了预测与实测之间的差距，也为 TileFoundry 后续改进提供了具体入口。agent 在某一轮遇到的失败，不必只留在该轮报告里；它可以转成编译器 issue，修复后服务下一轮。

topa 会把一轮中的 TileFoundry findings 先记到 `tile-ai/topa` 的 issue，再由计划任务转发。项目布局文档[14]还定义了 TileLang、ptxas 和评审经验的保存位置。**知识条目由人从轮次报告和评审报告中提炼，再加入后续轮次读取的文件。** `topa lessons` 汇总的是持续评审轮次中已经确认修复的问题。

### 6.2 系统积累的不只是合入的代码

> 一份 kernel 合入后，后续改动仍可能让它落后；一条关于性能模型或调度的经验，却可以影响许多后续任务。findings 和知识文件让生产系统保留这些经验，编译器也在真实算子需求中持续修正。

换到其他硬件后重新生产一批 kernel，是这套方向自然引出的展望。不过，当前公开证据还不足以证明跨硬件重生产已经完成，需要和现有结果分开看。

## 七、管线上的四个常用功能

### 7.1 找任务和发任务

- `topa hunt` 读取最新 Perf Tracker，显示当前落后队列、具体 workload 和已有轮次。
- `topa round start <Op>` 固定 upstream main 的 commit，创建分支、worktree、TileFoundry checkout、容器和 round 目录，再把任务交给 agent。

除 perf 外，round 也支持 new-op、extend 和 general issue。它们共享任务组织方式，但采用不同的准入条件和 PR 约束。

### 7.2 记录活动和展示结果

> ledger 保存状态转换和关键事件，trace 汇总阶段、TileFoundry 分析、测量与会话。

`topa round trace` 导出本机完整记录，`topa trace clean` 生成公开版本，`topa trace publish` 将清理后的 JSON 发布到 Live Rounds。

有文档站写权限时，发布命令会提交文件并触发部署；没有写权限时，命令通过用户 fork 创建 PR，没有 fork 时会先提示创建。PR 合入后还要等待站点的每日部署。公开文件保留结构化阶段和测量标题，清理 agent 正文对话，因此测量标题也不能写入内部地址或密钥。

完整环境准备涉及 x86_64 Linux、支持 CUDA 13.2 或更新版本的 NVIDIA 驱动、配置 NVIDIA runtime 的 Docker、Claude Code、另一个评审 agent、GitHub CLI 和本地仓库。CUDA 工具链位于容器镜像中。具体安装不再展开，直接按 topa 安装与使用文档[15]执行即可。

## 八、这套生产方式仍然需要人

> 人目前至少承担五类工作：写 spec 和验收标准，改进 TileFoundry，启动轮次，审查并合并 PR，以及从报告中提炼知识。**所谓全自动，指的是从已启动任务到形成 PR 的过程中不需要人写代码**，不包括取消这些工程责任。

当前 topa 环境仍要求 NVIDIA GPU 和相应容器工具链，公开 Live Rounds 也主要呈现 H200 上的记录。不同轮次可能使用不同 base commit、模型和 workload，比较时必须先对齐条件。:mdnice-bold-italic[不是每一轮都会成功，单算子加速也不能直接换算成端到端吞吐提升。]

对这个项目感兴趣，想参与的小伙伴们，可以从两条路径进入：

- 维护标准和测量，阅读 TileOPs 文档站[16]；
- 运行一轮任务或发布公开 trace，阅读 topa 命令说明[17]与安装文档。

## 结语

::: block-1
这套组合尤为有趣的，:mdnice-highlight[是算子库开始拥有持续生产自己的能力：nightly 找出问题，agent 借助编译器生成实现，PR 留下证据，findings 再改进工具。] 下一次需要一份 kernel 时，人们可以重新启动生产过程，同时保留此前积累的标准与经验。
:::

::: related-title
**参考资料**
:::
[1] TileOPs: *https://github.com/tile-ai/TileOPs*

[2] TileFoundry: *https://github.com/tile-ai/TileFoundry*

[3] topa: *https://github.com/tile-ai/topa*

[4] TileOPs 的 PR: *https://github.com/tile-ai/TileOPs/pulls?q=is%3Apr+is%3Amerged+label%3Afoundry*

[5] 2026 年 11 月 24 日的 Perf Tracker: *https://github.com/tile-ai/TileOPs/wiki/Perf-Tracker-2026-11-24*

[6] topa 工作流文档: *https://github.com/tile-ai/topa/blob/main/docs/workflow.md*

[7] TileFoundry README: *https://github.com/tile-ai/TileFoundry*

[8] Live Rounds: *https://tile-ai.github.io/TileOPs.github.io/live/*

[9] TileOPs Live Rounds: *https://tile-ai.github.io/TileOPs.github.io/live/#PagedKVCacheWriteFwdOp*

[10] 公开 JSON: *https://github.com/tile-ai/TileOPs.github.io/blob/traces/rounds/pagedkvcachewritefwd-r1-cba1671de.json*

[11] TileOPs PR #3149: *https://github.com/tile-ai/TileOPs/pull/3149*

[12] TileOPs PR #3149: *https://github.com/tile-ai/TileOPs/pull/3149*

[13] TileOPs PR #3149: *https://github.com/tile-ai/TileOPs/pull/3149*

[14] 项目布局文档: *https://github.com/tile-ai/topa/blob/main/docs/layout.md*

[15] topa 安装与使用文档: *https://github.com/tile-ai/topa/blob/main/docs/usage.md*

[16] TileOPs 文档站: *https://tile-ai.github.io/TileOPs.github.io/*

[17] topa 命令说明: *https://github.com/tile-ai/topa/blob/main/docs/commands.md*

::: related-title
**相关推荐**
:::

::: related-links
- **[vLLM 创始团队公开 Agent V 技术实践：用共享记忆和 GPU 竞价组织推理工程，探索推理系统持续自我改进](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908511&idx=1&sn=874267da56581f24f7a518198d81b99e&scene=21#wechat_redirect)**
- **[较 SGLang 1.21 倍提速！ForgeMegakernel 开启 AI 推理 MegaKernel 的自动化锻造时](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447905880&idx=1&sn=d33d843035f0dfc0a9af3f02f2811a94&scene=21#wechat_redirect)**
- **[对标英伟达全栈！DeepSeek 全栈开源昇腾组件：TileLang 带队，性能直逼硬件极限！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906438&idx=1&sn=352245cf68832f9c3220966a610d95e6&scene=21#wechat_redirect)**

:::
