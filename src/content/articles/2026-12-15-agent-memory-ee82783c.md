**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**Agent Memory**、事件日志、**Agentic Search**、FTS5、:mdnice-bold-italic[持续学习]

> 当模型足够聪明，Agent 还需要提前整理记忆吗？

Hatchery 研究员 Arjun Kumar[1] 在 2026 年 12 月发表的《The bitter lesson for agent memory》[2]中，给出了一组值得关注的实验：**保留完整事件日志，让 Agent 用 SQL 和全文搜索自行查找历史，在多项测试中可以匹配或超过专门设计的记忆系统，成本也更低**。:mdnice-bold-italic[模型能力增强后，额外整理 Wiki 的收益还会逐渐缩小。]

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/01.jpg)

::: image-caption
Time is a river which sweeps me along, but I am the river. ——Jorge Luis Borges, A New Refutation of Time
:::

- **The bitter lesson for agent memory**
- https://hatchery.build/blog/the-bitter-lesson-for-agent-memory

::: related-title
**相关推荐**
:::

::: related-links
- **[vLLM 创始团队公开 Agent V 技术实践：用共享记忆和 GPU 竞价组织推理工程，探索推理系统持续自我改进](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908511&idx=1&sn=874267da56581f24f7a518198d81b99e&scene=21#wechat_redirect)**
- **[记忆是被重构的而非重放的！浙大提出 MemHarness，用 GRPO 炼出超越 GPT-4o 的 7B 智能体](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447904205&idx=1&sn=d511f9fea5385a822ac1844841af6596&scene=21#wechat_redirect)**
- **[LLM负责思考，SLM负责记忆。LightMem小模型天团重塑 Agent 记忆，延迟仅 83 毫秒](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447900501&idx=1&sn=2311904700b9bfd0c8da1f96e2e98a4b&scene=21#wechat_redirect)**

:::

> 这个实验很容易让人联想到克里斯托弗·诺兰执导的电影《记忆碎片》。主人公莱纳德·谢尔比患有顺行性遗忘症，无法形成新的长期记忆，只能依靠拍立得照片、纸条和纹身维持上下文。**今天的大模型也面临类似处境：模型状态停留在训练结束时，跨会话经历需要外部系统保存。**

但计算机与人脑有一个关键差别：人可以留下的感官原始记录很有限，计算机却能保存 Agent 生命周期内的大量事件。**如果历史可以完整保留，记忆系统还需要在写入时做多少压缩和整理？**

::: block-1
博尔赫斯在《时间的新反驳》中写道：“**时间是一条裹挟我前行的河流，但我就是这条河**。”对 Agent 来说，事件日志同样构成了它经历过的连续时间。:mdnice-highlight[Hatchery 的实验尝试让 Agent 直接回到这条河流中寻找答案。]
:::

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/02.jpg)

::: image-caption
图 1：原始日志方案只保留两个动作：每一轮把事件逐字追加到日志中，需要时再由 Agent 通过 SQL 和 FTS5 检索。FTS5 是 SQLite 自带的全文搜索模块。整个流程没有事实抽取、摘要生成和后台整理，历史记录也不会因为写入记忆库而被提前改写。
:::

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/03.jpg)

::: image-caption
图 2：DolphinBench 成本与准确率。在DolphinBench 的 600 个任务上，原始日志方案取得 85.7% 的通过率和 4.73 美元总成本；Graphon V1 为 84.0% 和 11.84 美元。Mem0、Honcho、Supermemory 等方案分布在更高成本区间。横轴采用对数刻度，因此图中相近位置对应的实际费用差距可能很大。
:::

## 本文目录

- 一、记忆系统如何编码、整理和检索经验
  - 1.1 编码经验
  - 1.2 整理经验
  - 1.3 检索经验
  - 1.4 主流系统对比
- 二、实验设置：只给 Agent 一套可搜索的事件日志
  - 2.1 原始日志与 Wiki 两组方案
  - 2.2 五项基准与模型设置
- 三、实验结果：原始日志在成本与准确率上占据优势
  - 3.1 智能体式搜索匹配或超过专门系统
  - 3.2 模型能力增强后，原始日志的收益继续扩大
  - 3.3 强模型上，“做梦”整理没有带来额外收益
- 四、讨论：把压缩推迟到查询发生时
  - 4.1 提前整理需要猜测未来的问题
  - 4.2 用缓存和索引降低搜索成本
- 五、结论：记忆系统的重点是降低历史搜索成本

## 一、记忆系统如何编码、整理和检索经验

> Anthropic 近期在 Agent Memory 的组成研究[3]中，**将记忆描述为 Agent 从经验中获得、并能跨会话保留的知识**。信息论提供了更精确的定义：记忆是来自过去、能够降低未来不确定性的信息；记忆系统负责编码、整理和检索这些信息。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/04.jpg)

::: image-caption
图 3：记忆降低未来不确定性。没有记忆时，Agent 只能从当前状态推测未来，合理结果分布得很散；加入过去的信息后，可能的未来会收窄到更接近真实情况的区域。这里的“降低不确定性”指减少完成任务时需要猜测的内容，并不保证每次检索都能命中正确答案。
:::

认知神经科学[4]为记忆研究提供了一套通用框架：编码经验、整理经验、检索经验。三个过程构成持续循环，Agent 的新行动又会产生下一轮经验。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/05.jpg)

::: image-caption
图 4：记忆系统的三个过程。编码把经历写入存储，整理把已有存储改成更适合后续使用的形式，检索再从存储中取出当前任务需要的上下文。原始日志方案取消了前两个过程中的主动加工，只保留追加写入和查询时检索，这也是它与多数记忆系统的结构差异。
:::

在每个过程中，还可以按照控制理论[5]把系统分成开环和闭环。开环系统按照预设指令运行，不观察输出后调整行为；闭环系统会测量结果，把误差反馈到后续动作中。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/06.jpg)

::: image-caption
图 5：开环与闭环。开环流程由控制器直接驱动记忆过程，执行后不根据结果修正。闭环流程多了测量与反馈通道，Agent 可以检查检索结果是否充分，再改写查询、扩大读取范围或继续搜索。它带来了更多模型调用，也增加了延迟和费用的变化。
:::

### 1.1 编码经验

> 编码的目标，是从经历中提取一种表示，用来降低未来未知任务的不确定性。未来任务尚未出现，系统必须提前猜测哪些信息值得保留。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/07.jpg)

::: image-caption
图 6：经验编码流程。典型编码流程有两条写入路径。后台模块可以从最近对话轮次中抽取信息，Agent 也能在当前循环里调用写入工具。存储形式可以是事实、图结构或笔记；历史记录则仍以 SQL、JSON 等形式存在，是否保留原文取决于具体系统。
:::

主要记忆存储包括向量嵌入、图与本体的组合，以及摘要和笔记。开环系统按照预设条件和人工设计的领域模型决定何时写入，Mem0、Supermemory 和 Mastra[6]都属于这一类。

Supermemory[7]默认异步批量处理多个对话轮次，也支持逐轮抽取，再把抽到的事实编码为时间图。Mem0[8]则由运行框架把每个新轮次交给抽取模型，蒸馏成原子事实，嵌入向量数据库。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/08.jpg)

::: image-caption
图 7：Mem0 编码与检索。Mem0 在写入阶段调用一次 LLM，把对话提炼成可独立使用的事实，原始措辞随后被丢弃。查询阶段只把向量搜索得到的前 k 条事实注入上下文。信息损失主要发生在写入时：未来问题尚未出现，抽取器已经决定了哪些细节不再保留。
:::

上下文压缩也可以看作一种记忆编码。它在上下文窗口接近上限时触发，把当前窗口内与目标有关的信息提炼成摘要，带入下一个窗口。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/09.jpg)

::: image-caption
图 8：上下文压缩。压缩流程把较旧轮次整理成摘要，同时保留最近的原始对话尾部。这样可以释放上下文空间，但旧轮次中未被摘要保留的细节，后续将无法直接恢复。它解决的是窗口容量问题，也承担了部分跨阶段记忆功能。
:::

闭环编码则让 Agent 通过工具调用更新记忆库。这种方式会在当前轮次内增加推理计算，因此成本和延迟都不固定。

::: block-1
实际产品往往采用混合方案。Claude、Codex 和 Letta 在延迟敏感的任务中，让 Agent 用 Shell 和文件工具做小规模闭环更新；在交互之间的空闲时间，再运行开环后台流程，做更深的整理和清理。
:::

### 1.2 整理经验

> 整理的目标是改进已经编码的记忆表示，让未来未知任务更容易检索。编码负责从经历中提取信息，整理则处理已经存入的信息。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/10.jpg)

::: image-caption
图 9：空闲时间整理记忆。整理器在会话边界或空闲阶段读取历史日志和已有记忆库，合并重复内容、改写摘要，再把结果写回存储。整理不会增加新的原始经历，它改变的是已有信息的组织形式，以及后续检索需要经过的路径。
:::

Letta 的研究者在“睡眠时间计算”论文[9]中，借用大脑在睡眠期间整理记忆的类比，把这类过程称为 sleep-time compute。

Claude、Codex 和 Letta 采用了不同的整理方式。Claude 的托管 Agent 会在交互间隙反思过去并更新记忆库，Anthropic 将这个过程称为“做梦”。Codex[10]则异步总结空闲的历史会话，把 Markdown 摘要写入 `/memories` 目录，并链接到原始对话记录。目录中还有一份用户摘要，以及按优先级排列的会话摘要索引。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/11.jpg)

::: image-caption
图 10：Codex 记忆整理结构。Codex 启动时重建记忆索引，始终把 `memory_summary.md` 注入上下文。摘要不足时，Agent 再通过 grep 和文件读取查看会话摘要与原始 JSONL 记录。使用次数、Git diff 等信息参与整理阶段，原始对话仍作为细节核查的入口。
:::

闭环整理还可以利用历史事件反馈改进记忆库。例如，系统可以生成多个记忆库变体，在不同历史检查点上反复回放任务，选择误差最小的版本。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/12.jpg)

::: image-caption
图 11：闭环整理实验。三个候选版本分别执行合并重复事实、重写摘要和删除过期事实。系统把它们放回相同的历史检查点运行，比较任务误差，再提升表现最好的版本。这里的记忆库优化依赖可重放任务与可计算误差，实施成本高于一次性后台摘要。
:::

### 1.3 检索经验

> 检索的目标，是针对一个已经明确的查询，找到与任务有关的过去信息，降低当前问题的不确定性。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/13.jpg)

::: image-caption
图 12：经验检索流程。检索同样有两条路径，运行框架可以自动查询记忆库并注入结果，Agent 也能主动调用查询工具，必要时继续读取历史。前者减少了当前轮次的模型决策，后者允许 Agent 根据中间结果调整搜索方向。
:::

开环检索不会根据反馈调整行为。Mem0 用当前查询搜索记忆库，再把 `top_k` 条匹配结果注入上下文。Mastra 的观察式记忆和上下文压缩也属于开环方式：运行框架总结历史，然后把结果推入上下文。

Tardigrade 的 log 库[11]采用闭环检索。Agent 可以查询自己的事件日志，对事件执行 FTS5 搜索，直到获得足够的任务相关信息。

Letta 也采用闭环方式。Agent 除了用 Shell 工具读取由 Git 管理的记忆库，还可以直接编辑 `/system` 目录中的 Markdown 文件，修改自己的系统提示词。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/14.jpg)

::: image-caption
图 13：Letta 检索结构。`/system` 中的文件会被固定到每轮系统提示词中，`/notes` 则保存在磁盘上，需要时通过 grep 和 read 读取。固定内容每轮都占用上下文，按需内容则增加一次工具访问，两者分别对应持续可见和主动检索。
:::

### 1.4 主流系统对比

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/15.jpg)

::: image-caption
表 1：主流系统对比表。七类方案的主要差别集中在三个位置：写入时是否抽取，空闲时是否整理，查询时是否允许 Agent 根据反馈继续搜索。原始日志方案省略了前两类加工，把更多工作留到检索阶段；Codex 等混合结构则保留原始记录，作为摘要之外的回查通道。
:::

## 二、实验设置：只给 Agent 一套可搜索的事件日志

### 2.1 原始日志与 Wiki 两组方案

> 研究团队想弄清楚：**一个记忆系统究竟需要多少工程设计？** 如果理查德·萨顿在《苦涩的教训》[12]中的判断同样适用于 Agent Memory，那么，更多利用模型自身能力的简单系统，应该有机会超过依赖人工领域知识的复杂系统。

沿着这个方向，他们测试了一套没有编码和整理步骤的记忆系统。检索阶段，Agent 可以直接对自己的事件日志运行 SQL 查询和 FTS5 搜索。完整设置已发布在开源项目 clavia-labs/agent-memory-benchmarks[13]。

这套原始日志方案的结构见前文图 1：每一轮逐字追加事件，Agent 在需要时查询，没有专门的事实抽取和后台整理。

根据基准测试使用单会话还是跨会话上下文，系统分成两种形式。

跨会话测试中，Agent 通过 Tardigrade 库[14]访问所有历史会话，并使用四个工具。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/16.jpg)

::: image-caption
表 2：跨会话工具。四个工具分别负责定位会话、全文搜索、逐字读取和执行 SQL。FTS5 搜索先返回带位置的片段，Agent 再用 `sessions_read` 查看完整上下文；只凭片段不够时，还能继续扩大时间范围或改变查询条件。
:::

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/17.jpg)

::: image-caption
图 14：跨会话原始日志结构。每个历史会话对应一个独立的 SQLite 与 FTS5 日志。当前会话只接收 Agent 选中的历史内容，跨会话库保持只读。会话列表、搜索、读取和 SQL 查询共用同一套原始记录，不需要另建事实库。
:::

单会话测试中，Agent 使用 log 库[15]，工具缩减为三个。两种形式都支持 FTS5 搜索和 SQL 查询。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/18.jpg)

::: image-caption
表 3：单会话工具。`describe` 先帮助 Agent 理解日志里有哪些事件和字段，避免在未知结构上盲目写 SQL；`search` 适合按措辞定位事件，`query` 则用于按序号、类型和字段筛选。三者共同构成对单会话历史的只读访问。
:::

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/19.jpg)

::: image-caption
图 15：单会话原始日志结构。当前上下文仍可能经过窗口压缩，但完整事件日志独立保存在 SQLite 中。Agent 可以把最近轮次与日志检索结合起来：近期内容直接读取，较早内容通过搜索恢复，从而绕开上下文摘要造成的信息损失。
:::

研究团队还参照 Anthropic 的方法实现了“做梦”流程：每个任务结束后、下一个任务开始前，运行一次反思循环，让做梦 Agent 根据事件日志和任务反馈创建笔记与 Wiki。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/20.jpg)

::: image-caption
表 4：Wiki 工具。这套 Wiki 工具同时支持页面搜索、双向链接和日志来源引用。任务 Agent 只留下简短笔记，做梦 Agent 负责读取笔记、改写页面并发布顶层索引。Wiki 因而承担整理后的导航层，原始日志仍保留具体证据。
:::

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/21.webp)

::: image-caption
图 16：日志与 Wiki 流程。任务结束后，系统把任务评分作为反馈，与事件日志一起交给反思流程。反思结果写入 Wiki，供下一个任务搜索。这个实验臂用来检验：在原始日志之外增加后台整理，能否帮助 Agent 把上一次任务的经验迁移到后续任务。
:::

### 2.2 五项基准与模型设置

> 研究团队借用认知科学中的分类，把记忆测试分成回忆与迁移。回忆检查 Agent 能否找回历史事件中的信息；迁移检查它能否把过去学到的一般规则或概念应用到新情境。

记忆基准通常提供用户与助手的对话历史，或者 Agent 的任务轨迹，再测试模型对过去的回忆与迁移。实验选择了五项基准，覆盖不同历史类型、规模和测试目标。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/22.jpg)

::: image-caption
表 5：五项基准设置。DolphinBench[16]、LongMemEval V1[17]、LongMemEval V2[18]、BEAM[19]和 Continual Learning Bench[20]既包含对话中的事实与偏好，也包含网页、企业软件和 SQL 任务轨迹。历史规模从约 11.5 万 token 延伸到 1000 万 token。单会话测试使用 log 库，跨会话测试使用 sessions 库，持续学习实验另设 Wiki 对照组。
:::

研究团队用 BEAM-100K 数据集中的 20 个问题，调整了 BEAM-100K、500K 和 1M 的提示词，因为仅从问题本身很难看出评分细则。他们表示，这与其他系统运行基准时的做法一致。

为了比较模型能力带来的变化，实验使用了 OpenAI 前沿模型系列中的 GPT-6.1 Sol、GPT-6.1 Terra 和 GPT-6 Luna。持续学习基准还加入 Anthropic 的 Opus 5.5、Sonnet 5.5 和 Haiku 5.5，用来与 Anthropic 公布的结果比较。

> DolphinBench 同时测试事实回忆和偏好迁移。下面这个例子中，一句多年前随口提到的咖啡馆，决定了多年后的下单参数。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/23.jpg)

::: image-caption
图 17：DolphinBench 示例。测试历史包含约 3400 个会话和 50 万 token。2023 年的一句“如果出门够早，我还是会去 Blue Bottle”，与 2026 年的新对话共同决定下单地点。Agent 必须跨越大量无关事件找到这句旧偏好，再把 restaurant 参数设为 Blue Bottle。
:::

持续学习基准的例子则测试跨会话迁移。Agent 在早期问题中探索过数据库结构，后续遇到相似问题时，能否直接复用已经掌握的表名和字段？

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/24.jpg)

::: image-caption
图 18：持续学习基准示例。第 2 题中，GPT-6.1 Terra 还不知道数据库结构，经过四次探索查询仍选错字段。到第 18 题，它从日志中复用早期探索结果，直接查询 `items_g2` 中的 `prc`，一次得到正确答案。这里迁移的是数据库结构知识，而非上一题的具体数值。
:::

## 三、实验结果：原始日志在成本与准确率上占据优势

### 3.1 智能体式搜索匹配或超过专门系统

> **让 Agent 对原始事件日志运行 SQL 和 FTS5 搜索，在成本与准确率上形成了帕累托前沿**，匹配或超过直接把历史放入上下文的裸 ICL，以及多种专门记忆系统。ICL 指 in-context learning，这里具体指把可用历史直接放进提示词，让模型在当前上下文中作答。

在前文图 2 所示的 DolphinBench 对比中，各系统使用榜单上的 GPT-5.6 Luna。原始日志方案得分 85.7%，总成本 4.73 美元；Graphon V1[21]得分 84.0%，成本 11.84 美元。**原始日志的准确率略高，成本不到对方一半。**

Mem0[22]得分 70.7%，成本 96.21 美元，**原始日志方案的成本约为其二十分之一**。图中还列出了内置方案[23]、Hindsight[24]、Honcho[25]和 Supermemory[26]的结果。

**原始日志方案还在 LongMemEval V1 上取得领先**，S 集为 94.6%，M 集为 92.2%；在 BEAM 的四种上下文规模上也全部领先，最大达到 1000 万 token。

LongMemEval V2 上，该系统得分 79.8%，略低于 AgentRunbook-C 的 81.2%。后者同样采用对原始对话记录的智能体式搜索，只是用 grep 搜索文件，而非用 SQL 查询事件。

### 3.2 模型能力增强后，原始日志的收益继续扩大

> 保持其他条件不变，五项基准的成绩都会随模型能力增强而提高。

DolphinBench 上，**模型从 GPT-6 Luna 升级到 GPT-6.1 Terra 和 GPT-6.1 Sol 后，原始日志方案的准确率从 87.2% 提升到 90.5% 和 93.8%，成本分别为 2.47、20.32 和 36.38 美元**。每个模型档位都超过直接把约 50 万 token 放入上下文的裸 ICL，成本约为其十分之一。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/25.jpg)

::: image-caption
图 19：模型能力与成本。实验包含 600 个任务，采用高推理强度，由 GPT-5.6 Sol 担任评分模型。蓝线为原始日志，灰线为裸 ICL。GPT-6.1 Sol 使用原始日志时达到 93.8%，成本 36.38 美元；裸 ICL 为 91.7%，成本 309.15 美元。较弱模型上的成本差距也很明显，说明搜索结果减少了需要塞入当前窗口的无关历史。
:::

**历史越长，强模型的优势越大**。从 GPT-6 Luna 升级到 GPT-6.1 Sol，BEAM-100K 增加 6.4 个百分点，BEAM-1M 增加 9.9 个百分点，BEAM-10M 增加 13.8 个百分点，从 53.2% 提升到 67.0%。LongMemEval V1-S 增加 8.8 个百分点，V1-M 增加 10.8 个百分点。

研究团队认为，强模型更擅长编写 SQL 查询，这种能力直接转化为回忆成绩。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/26.jpg)

::: image-caption
图 20：模型升级带来的分数增量。纵轴是 GPT-6.1 Sol 相对 GPT-6 Luna 的分数增量。BEAM-500K 的增幅为 4.9 个百分点，低于相邻测试点，因此整体并非严格随历史长度单调上升；但 BEAM-10M 和 LongMemEval V1-M 的较大增幅，仍显示长历史更能利用强模型的查询能力。
:::

### 3.3 强模型上，“做梦”整理没有带来额外收益

> 持续学习基准的 `database_exploration` 套件包含 40 个有状态 SQL episode，运行中途会发生一次数据库结构迁移。只使用原始日志，就能让前沿模型的平均奖励接近翻倍：Opus 5.5 从无状态基线的 0.422 提升到 0.768，GPT-6.1 Terra 从 0.282 提升到 0.727。

**加入睡眠时间 Wiki 整理后，较弱和中等模型收益明显**：Sonnet 5.5 增加 0.227，Haiku 5.5 增加 0.134，GPT-6 Luna 增加 0.118。到了 GPT-6.1 Sol，增幅缩小到 0.039，处于多次运行的波动范围内；最强的两组模型上没有收益，GPT-6.1 Terra 为 -0.004，Opus 5.5 为 -0.011。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/27.jpg)

::: image-caption
图 21：Wiki 整理消融实验。实验采用中等推理强度。空心柱是无状态基线，蓝柱是原始日志，灰柱是原始日志加 Wiki，误差线表示多次运行的最小值与最大值。Wiki 对弱模型的支撑更明显；强模型更能从原始事件里重建所需知识。除 Sonnet 5.5 的原始日志组运行三次外，其余结果取五次运行均值。
:::

研究团队据此**把 Wiki 看作弱模型的脚手架：模型能力较弱时，提前整理能指出该看什么**；模型能力足够强时，它可以从原始事件日志中自行找到需要的内容。

## 四、讨论：把压缩推迟到查询发生时

### 4.1 提前整理需要猜测未来的问题

> 记忆系统在编码和整理阶段，把原始事件压缩成某种存储形式，希望检索时降低未来查询的不确定性。问题在于，**这个阶段必须猜测未来会出现哪些查询，猜测错误就可能丢掉有价值的信息。**

对事件日志进行智能体式搜索，把信息压缩推迟到查询发生时。随着模型能力增强，它们更擅长直接从原始日志中找到与当前任务有关的信息。

持续学习基准中有一个具体例子：任务要求查询商店库存数据库，计算电子产品价格的平均绝对偏差。陷阱在于，数据库迁移后，相关表中同时存在 `prc`、`prc_usd` 和 `prc_v2` 三个价格字段。

即使拥有日志和做梦 Wiki，Sonnet 5.5 仍执行了四次数据库查询并答错。它的笔记没有记录这次特定查询在迁移后应该使用哪个字段，最后只能猜测。

Opus 5.5 使用原始日志，一次数据库查询就得到正确答案。它先在事件日志中搜索“electronics price”，在第 67—68 个事件附近发现 `items_g2` 和 `prc_v2`，再执行一条类似下面的查询，读取迁移后的准确尾部记录：

```
SELECT ... FROM eventsWHERE position >= 76 OR record LIKE '%prc_v2%'
```

确认表名和字段后，它运行了下面的 SQL，一次算出数量、平均价格和平均绝对偏差。`AVG(ABS(...))` 用来计算每个价格与平均价格之差的平均值，结果再除以 100，把以美分保存的数值换算成美元。

```
SELECT   COUNT(*),   AVG(prc_v2) / 100.0 AS avg_d,   AVG(ABS(prc_v2 - (SELECT AVG(prc_v2) FROM items_g2 WHERE prc_v2 > 0))) / 100.0 AS mad FROM items_g2 WHERE prc_v2 > 0;
```

Letta 的睡眠时间计算论文[27]也观察到类似现象：当查询可以根据上下文预测时，离线预计算记忆库最有帮助；查询难以预测时，测试时计算更合适。在 Stateful GSM-Symbolic 和 Agentic SWE-Features 基准上，**只要提供更高的测试时计算预算，直接对原始上下文进行测试时计算，就能超过预先计算的记忆存储。**

### 4.2 用缓存和索引降低搜索成本

> 这是否意味着不再需要记忆系统？

从理论上看，让每个查询都搜索事件日志可能带来更好的效果，但实际任务还要考虑延迟。面向用户的应用通常不希望每轮都增加大量推理计算。

主动推断[28]为记忆系统提供了一个有用的框架。认知觅食指闭环系统主动搜索信息，降低对世界的不确定性；认知价值则指某个动作预计能减少多少与任务有关的不确定性。

**记忆存储的目标，可以表述为提高搜索事件日志的认知价值**。具体有两条路径：把频繁访问的信息缓存起来，减少搜索跳数；为其余信息增加“信息气味”，让 Agent 用更少步骤找到目标。信息气味指搜索者能够利用的局部线索，例如表名、搜索片段和索引标题。

> 第一种方式是把记忆看作历史事件的缓存。它可以被理解为针对频繁查询生成的物化视图，让 Agent 不必逐层搜索就能拿到结果。

例如，个人助理需要处理日常任务，用户所在地会在对话事件中透露。以后每次订会议都搜索完整日志，再据此设置时区，成本显然过高。系统可以把用户所在地缓存起来，同时记录它来自哪些事件，并直接放入上下文。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/28.jpg)

::: image-caption
图 22：事件日志上的缓存。Agent 从第 1042 和 1187 个事件推断用户位于里斯本，把位置和时区缓存为 `Europe/Lisbon`，同时保留来源序号。以后预订会议时直接读取缓存即可。如果新事件表明用户已经搬家，旧缓存就应失效，并链接到新的原始事件。
:::

当新事件与缓存冲突时，缓存需要失效，并关联到新事件。这个设计还支持更复杂的模式，例如经过一定时间后自动让某条信息失效。

::: block-1
:mdnice-highlight[Transformer 架构中也有相似的取舍。线性注意力在未来查询尚未出现时，把过去的 token 压缩进固定大小的状态矩阵；完整自注意力保留全部 KV 历史，等查询到来后再进行匹配]。Kimi K3[29]等混合模型用线性注意力提高速度，同时保留完整注意力层支持准确回忆。
:::

> 第二种方式是把记忆看作历史事件的索引。高信息气味能降低搜索成本，也能减少 Agent 过早放弃搜索的问题。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/29.jpg)

::: image-caption
图 23：信息气味减少搜索跳数。灰色路径缺少线索，觅食者经过八次跳转后放弃；蓝色路径利用局部线索，三次到达目标。对 Agent 来说，FTS5 片段、SQL 查询结果和表名都能提供类似线索，帮助它判断下一次应该读取哪个会话或事件区间。
:::

除这些线索外，事件日志中逻辑片段的摘要也可以充当索引。Codex 的分层组织就是一个例子：根记忆摘要连接到会话摘要，会话摘要再连接到原始会话。

::: block-1
顺着这个思路，:mdnice-highlight[作者提出了一套符合“苦涩的教训”方向的记忆系统：在不可变事件日志之上，建立分层派生视图。] 它与计算机存储层次相似，从速度快、容量小的 CPU 缓存，一直延伸到内存和磁盘。
:::

- **L0 热缓存**：保存物化视图，零跳读取，根据访问频率决定容量。
- **L1 索引**：保存指向事件日志的高气味线索，一次跳转到达原始记录。
- **L2 事件日志**：保存无损事实来源，容量可以持续扩展。

![文章插图](/articles/2026-12-15-agent-memory-ee82783c/images/30.jpg)

::: image-caption
图 24：三层记忆结构。Agent 优先读取 L0，未命中时通过 L1 找到日志位置，最后回到 L2 核查完整事件。越往下容量越大、访问成本越高；越往上内容越接近当前任务，但都是可重新生成的派生视图，原始日志始终保留在最底层。
:::

这篇文章没有继续讨论该设计的具体实现和性能，作者把这部分留给了后续工作。

## 五、结论：记忆系统的重点是降低历史搜索成本

> 如果《记忆碎片》中的谢尔比能把自己一生的每一帧都录下来并保存，他或许可以通过搜索录像，更好地完成目标。

设计 Agent 记忆系统时，我们继承了生物系统的许多隐含约束。**生物的资源和存储空间有限，必须充分利用可用容量**；原始感官事件转瞬即逝，无法重新访问，因此每个事件都要先编码成压缩形式，之后再解码和整理。

计算机受到的约束不同。:mdnice-bold-italic[在 Agent 的生命周期内，存储全部事件所需的空间通常可以扩展。记忆系统因而可以把重点放在降低不可变事件日志的搜索成本上。]

::: block-1
原文最后也介绍了作者团队的产品：如果正在构建或评估 Agent 记忆系统，并希望对自己的任务和轨迹运行自定义基准，可以尝试 Hatchery[30]。
:::

::: related-title
**参考资料**
:::
[1] Arjun Kumar: *https://x.com/arjunkmrm*

[2] 《The bitter lesson for agent memory》: *https://hatchery.build/blog/the-bitter-lesson-for-agent-memory*

[3] Agent Memory 的组成研究: *https://www.anthropic.com/research/components-of-agent-memory*

[4] 认知神经科学: *https://doi.org/10.1152/physrev.00032.2012*

[5] 控制理论: *https://fbsbook.org/*

[6] Mastra: *https://mastra.ai/docs/memory/observational-memory*

[7] Supermemory: *https://supermemory.ai/docs/concepts/graph-memory*

[8] Mem0: *https://arxiv.org/abs/2504.19413*

[9] “睡眠时间计算”论文: *https://arxiv.org/abs/2504.13171*

[10] Codex: *https://github.com/openai/codex/tree/main/codex-rs/memories*

[11] Tardigrade 的 log 库: *https://tardigrade.sh/docs/libraries/log*

[12] 《苦涩的教训》: *http://www.incompleteideas.net/IncIdeas/BitterLesson.html*

[13] 开源项目 clavia-labs/agent-memory-benchmarks: *https://github.com/clavia-labs/agent-memory-benchmarks*

[14] Tardigrade 库: *https://tardigrade.sh/docs/concepts/libraries*

[15] log 库: *https://tardigrade.sh/docs/libraries/log*

[16] DolphinBench: *https://github.com/mem0ai/dolphinbench*

[17] LongMemEval V1: *https://arxiv.org/abs/2410.10813*

[18] LongMemEval V2: *https://arxiv.org/abs/2605.12493*

[19] BEAM: *https://arxiv.org/abs/2510.27246*

[20] Continual Learning Bench: *https://github.com/pgasawa/continual-learning-bench*

[21] Graphon V1: *https://github.com/mem0ai/dolphinbench/pull/12*

[22] Mem0: *https://github.com/mem0ai/dolphinbench/tree/main/results/hermes/gpt-5.6-luna/mem0*

[23] 内置方案: *https://github.com/mem0ai/dolphinbench/tree/main/results/hermes/gpt-5.6-luna/builtin*

[24] Hindsight: *https://github.com/mem0ai/dolphinbench/tree/main/results/hermes/gpt-5.6-luna/hindsight*

[25] Honcho: *https://github.com/mem0ai/dolphinbench/tree/main/results/hermes/gpt-5.6-luna/honcho*

[26] Supermemory: *https://supermemory.ai/research/dolphinbench/*

[27] 睡眠时间计算论文: *https://arxiv.org/abs/2504.13171*

[28] 主动推断: *https://www.tandfonline.com/doi/abs/10.1080/17588928.2015.1020053*

[29] Kimi K3: *https://arxiv.org/abs/2607.24653*

[30] Hatchery: *https://hatchery.build/*

::: related-title
**相关推荐**
:::

::: related-links
- **[构建面向 LLM 的下一代记忆管理系统，开源项目 Hypatia：为大模型装上“结构化外脑”](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447900194&idx=1&sn=e79ae72e71b12737574b362096704177&scene=21#wechat_redirect)**
- **[Agent 知识工程实践：让 Coding Agent 像人一样学习、记忆和成长](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447898504&idx=1&sn=a1cf34af9e395a3fb2431de79ea2a30e&scene=21#wechat_redirect)**
- **[技能即记忆：AutoSkill 让 LLM 智能体从交互经验中自我进化，实现终身学习，代码开源！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447898295&idx=1&sn=6bf15a2f47d940cea0165f5d1f50aa61&scene=21#wechat_redirect)**
- **[NVIDIA, UCB提出Kernel Blaster：记忆增强上下文 RL 让 CUDA 内核几何平均1.43×-2.50×加速！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447897594&idx=1&sn=7b2a26eda203fb62c3c7f6aa75e8d046&scene=21#wechat_redirect)**

:::
