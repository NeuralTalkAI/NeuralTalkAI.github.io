**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**AI Agent**、Claude Code、**Agent Harness**、:mdnice-bold-italic[LLM 推理]、SGLang

> 大模型 Agent 的教程已经很多。大部分内容会告诉你怎样接入工具、组织上下文、编排多个 Agent，再选一个现成框架把流程跑起来。

哈佛大学在 2026 年秋季开设的 CS2680 提供了另一种学习路径：学生先观察 Claude Code 怎样工作，然后自己实现 Agent 的运行循环，优化 Token 消耗和任务调度，**最后在一张 32GB 显卡上部署模型，修改推理引擎，让整套系统完成更多任务、跑得更快。**

![文章插图](/articles/2026-11-29-ai-cs2680-agent-loop-sglang-152c7ad6/images/01.jpg)

- **CS2680 Modern AI Systems: Agents and System Optimizations, Fall 2026**
- :mdnice-bold-italic[课程主页与完整课表：https://cs2680.seas.harvard.edu/]
- Agent 评测与 Benchmark 参考材料：https://cs2680.seas.harvard.edu/notes/agent-evaluation.html
- 课程计算环境与 GPU 使用说明:https://cs2680.seas.harvard.edu/computing.html

::: related-title
**相关推荐**
:::

::: related-links
- **[斯坦福 Agent 工程课 CS329Z：把 Agent 从可运行演示推进到可验证系统](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908535&idx=1&sn=e2c203af3dfb03c1a38fb99036fa93a8&scene=21#wechat_redirect)**
- **[《深入理解 AI Infra：量化分析与系统设计》开源：用量化推导与配套实验，理解大模型如何运行](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906586&idx=1&sn=d0ab6eda2e3e7c821d6bdba4a1c26043&scene=21#wechat_redirect)**
- **[模型量化也被 Agent 干碎了，Song Han团队的 QDA 来了。。。](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908610&idx=1&sn=550dde00d5ea4f698fc8d2659378bd99&scene=21#wechat_redirect)**
- **[vLLM 创始团队公开 Agent V 技术实践：用共享记忆和 GPU 竞价组织推理工程，探索推理系统持续自我改进](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908511&idx=1&sn=874267da56581f24f7a518198d81b99e&scene=21#wechat_redirect)**

:::

> 这门课名为 Modern AI Systems: Agents and System Optimizations，由哈佛 MaDSys 系统研究组的 Juncheng Yang 授课。**五次作业围绕同一套系统展开，每次拿掉一层封装，让学生接管更多组件。**

上下文会影响推理负载，推理服务会限制 Agent 并发，引擎配置也可能改变任务结果。**模型、运行框架、评测方法和推理服务中的任何一层，都可能成为瓶颈。**

![文章插图](/articles/2026-11-29-ai-cs2680-agent-loop-sglang-152c7ad6/images/02.jpg)

::: image-caption
图 1：五次作业递进总览。五次作业依次为 Mads-Lens、Mads-Loop、Mads-Opt、Mads-Serve 和 Mads-Stack。任务从观察 Claude Code 开始，逐步进入运行循环、成本与延迟优化、自有模型服务，最后开放全栈调整。箭头表示后一次作业继承前一次的代码与测量结果。
:::

![文章插图](/articles/2026-11-29-ai-cs2680-agent-loop-sglang-152c7ad6/images/03.jpg)

::: image-caption
图 2：CS2680 完整课表分为前后两部分。前半部分覆盖 Coding Agent、上下文、工具、多 Agent、记忆、可靠性和评测；后半部分转向 GPU、Batching、KV Cache、投机解码、量化、调度与负载均衡。右侧还标出了各次作业和期末项目的时间安排。
:::

## 本文目录

- 一、先观察 Agent 的完整运行过程
- 二、自己实现 Loop，才会遇到框架里的难题
- 三、模型保持不变，优化上下文、调用和调度
- 四、在一张 32GB 显卡上接管推理服务
- 五、全栈开放以后，泛化能力成为新的约束
- 六、Agent 优化需要一张完整的系统图

![文章插图](/articles/2026-11-29-ai-cs2680-agent-loop-sglang-152c7ad6/images/04.jpg)

## 一、先观察 Agent 的完整运行过程

本节作业：Assignment 1 — Experience a coding agent：体验 Coding Agent[1]

> 第一次作业叫 Mads-Lens。学生要用 Claude Code 开发一个网页，通过它启动真实的 Agent 会话，并把执行过程展示出来。

![文章插图](/articles/2026-11-29-ai-cs2680-agent-loop-sglang-152c7ad6/images/05.jpg)

::: image-caption
图 3：Agent 运行轨迹界面示意图把主 Agent 的读写、搜索和编辑操作按时间排列，右侧大纲用于快速跳转。子 Agent 的事件嵌在对应 Task 调用下面，长结果可以折叠。页面底部同时保留会话输入区，让一次任务能够延续到下一轮。
:::

页面要显示每次工具调用的名称、输入、结果和状态，并在运行结束后给出费用、耗时和轮数。子 Agent 的事件挂到对应的工具调用下面，形成可折叠的执行树；用户还能继续原有会话。

作业说明还要求网页本身也交给 Claude Code 辅助开发。:mdnice-bold-italic[学生一边让 Agent 写代码，一边观察它如何读取文件、运行测试、修改实现，再从这些轨迹中决定页面应该展示什么。]

::: block-1
**这个任务的技术规模不大，观察对象却选得很准**。只和聊天窗口交互时，用户通常看到最后一段回答，容易把中间过程理解成一次比较长的模型生成。:mdnice-highlight[展开轨迹以后，一次任务会呈现为许多具体动作：先读哪个文件，为什么运行这条命令，测试失败后回到哪里，哪一步开始重复，哪些上下文被带进了下一轮。]
:::

第一次作业因此建立了一个基本习惯：**先拿到可检查的执行记录，再讨论 Agent 的行为表现是否聪明**。后续优化判断都需要结合轨迹、费用、耗时和轮数，否则只能凭最后一次输出的观感判断改动有没有效果。

## 二、自己实现 Loop，才会遇到框架里的难题

本节作业：Assignment 2 — Build an agent harness：搭建 Agent 运行框架[2]

> 第二次作业把现成 Agent 运行框架拿掉，要求学生围绕模型 API 实现一个最小 Coding Agent。

这里所说的 Loop，是模型与工具之间反复执行的循环：模型提出下一步动作，运行框架执行工具，再把结果交还模型，直到任务完成或满足停止条件。工具怎样描述、结果怎样写回上下文、失败后是否重试、什么时候终止，都由学生自己处理。

作业使用 SWE-bench Pro 软件修复任务：Agent 根据问题描述修改代码、生成补丁，再由测试检查结果。提供的接口、工具和提示词只是起点，**学生需要质疑并修改**。部分任务可能无法解决，Agent 还要识别这种情况。**第二次作业的隐藏测试主要检查运行框架，不直接测试模型。**

**这个安排把 Agent 开发中容易被忽略的部分暴露出来。** 模型输出可能不符合工具格式，工具可能返回错误，命令可能超时，上下文可能塞满无效日志。系统还要判断一次失败值得继续修复，还是应该尽早结束。

只看最后的回答，很难区分“模型不会解决”和“框架弄失败了一次可行尝试”。工具结果丢失会让模型基于残缺信息推理，停止条件过早也会误杀接近完成的任务。

::: block-1
到这里，学生接管的仍是模型外部的控制逻辑。:mdnice-highlight[第三次作业则开始追问：同一个模型、同一批任务，运行框架能把成本和速度优化到什么程度？]
:::

## 三、模型保持不变，优化上下文、调用和调度

本节作业：Assignment 3 — Harness competition：Agent 运行框架优化竞赛[3]

> 第三次作业 Mads-Opt 继续使用课程提供的黑盒 API。学生不能修改模型，只能优化它周围的系统。

![文章插图](/articles/2026-11-29-ai-cs2680-agent-loop-sglang-152c7ad6/images/06.jpg)

::: image-caption
图 4：作业三系统架构，Agent 容器负责 Loop、提示词、工具和记忆，任务容器提供独立代码仓库与沙箱服务。Dispatcher 负责任务领取、补丁提取和结果提交，评测容器在干净环境中运行隐藏测试。模型请求只能通过代理访问课程 API，各组件的职责和网络出口都被明确限定。
:::

可调整的部分包括减少不必要的 Token 和模型调用，给不同步骤选择不同价位的模型，并行执行工具，压缩或重组上下文，以及重新设计控制流程。**目标也很明确：保持任务成功率，同时降低成本和延迟。**

课程提供三档不同价位的模型。:mdnice-bold-italic[强模型全程参与容易实现，却会把费用花在读取文件、整理状态等简单步骤上；全部使用便宜模型又可能增加失败重试。学生需要为不同任务和步骤选择合适的模型。]

> 作业环境还把调度问题做成了明确约束。

- Agent 最多可以同时打开五个任务，每个任务运行在独立容器中；
- 一次补丁评测可能需要等待，整轮运行则受四小时时限约束。 学生可以决定同时处理多少任务、何时提交评测、失败后继续尝试还是转向其他任务，以及哪些经验可以带到后续任务中。

排行榜同时考察解决任务数、每个已解决任务的成本和耗时。排名采用帕累托分层：只有当一次提交在三个指标上都不差于另一次，并且至少一项更好时，才构成全面优势。第三次作业因此没有提供一个可以无限追求的单项分数。**多解决任务、少花钱、缩短时间，经常需要相互权衡。**

Agent Harness 是包裹在模型外面的运行框架，负责上下文、工具、状态、重试和调度。模型不变时，多余扫描仍会增加 Token，串行命令会拉长等待，失败信息丢失则会让模型重复错误。

不过，黑盒 API 仍遮住了一个重要部分：模型请求进入服务以后，时间究竟花在哪里？第四次作业开始处理这个问题。

## 四、在一张 32GB 显卡上接管推理服务

本节作业：Assignment 4 — Mads-Serve: own the model：在单张 GPU 上部署并优化模型服务[4]

> 第四次作业 Mads-Serve 移除了课程 API。学生要在一张 RTX PRO 4500 32GB 显卡上自行部署模型，再把第三次作业完成的 Agent 接过去。

![文章插图](/articles/2026-11-29-ai-cs2680-agent-loop-sglang-152c7ad6/images/07.jpg)

::: image-caption
图 5：作业四单卡推理评测流程。提交包同时包含 Agent 与推理服务。评测时，服务在新的 RTX PRO 4500 节点上启动，Agent 的所有模型请求只能发往这套服务。底部时间线区分了排队、启动和正式运行，端到端耗时从服务就绪开始，到最后一个任务结束为止。
:::

**课程提供 Qwen3.6-35B-A3B 的 NVFP4 量化权重，以及 SGLang 推理框架的基础环境**。学生可以修改 SGLang 或 vLLM 的配置和允许范围内的源码，也可以调整 Agent 使用服务的方式，但模型权重必须保持不变。:mdnice-bold-italic[第四次作业由此把问题限制在推理服务和 Agent 负载上：同一个模型，怎样让整组任务更快完成？]

起跑阶段要求同时打开全部任务，持续采集服务指标和 Agent 日志，并记录解决任务数与整组任务的端到端耗时。学生还要运行 SGLang 自带的推理 Benchmark，把结果与真实 Agent 运行时的数据放在一起比较。

通用 Benchmark 通常使用固定的请求长度和并发模式；Agent 负载却随执行不断变化。读取文件带来长输入，生成补丁带来长输出，工具执行时又没有模型请求。**多个任务并行后，固定的每秒 Token 数很难解释整组任务为什么变慢。**

**课程要求每次只修改一个因素，先记录观察到的数据，再写出改动理由和预期效果，最后用相同任务重新测量。** 没有带来改善的尝试也要保留。优化报告因此接近一份实验日志，而非几条经验结论。

::: block-1
课程后半段的 Batching、Paging 和 KV Cache 在这里有了直接用途。:mdnice-highlight[Batching 合并多个请求以提高硬件利用率；KV Cache 保存生成的中间状态，减少重复计算，也会占用显存。它们共同影响 Agent 的并发数、等待时间和显存分配。]
:::

## 五、全栈开放以后，泛化能力成为新的约束

本节作业：Assignment 5 — Mads-Stack: optimize the full stack：优化完整 Agent 技术栈[5]

> 第五次作业 Mads-Stack 进一步开放模型和推理引擎。学生可以继续修改 Agent，也可以更换模型、量化或蒸馏模型，加入投机解码等机制，硬件仍然限制为一张 RTX PRO 4500。

最终测试增加了 Terminal-Bench 2.0。这个基准包含软件工程、系统管理、安全、数据科学和模型训练等任务，与此前集中修复代码仓库的场景有明显差别。**同一个 Agent 还要重新面对第四次作业的软件修复任务，用来检查改动是否具有通用性。**

任务形式的变化也会迫使运行框架调整。此前系统可以调用课程提供的评测接口检查补丁；在 Terminal-Bench 中，Agent 需要自己编写并运行检查，在结束前确认文件、服务或其他结果处于题目要求的状态。长时间任务要放到后台执行并持续检查，交互式程序需要另行处理，每个任务的时间预算也要纳入调度。

第五次作业禁止把特定题目的解法写进 Agent，也禁止利用隐藏测试、参考答案或针对评测任务的训练。允许保留的是通用经验，例如怎样检查源码、如何组织验证、哪些策略容易失败。这样设计是为了把优化对象留在通用系统上，避免排行榜变成对固定题目的记忆比赛。

学生最后还要公开撰写博客，记录测量结果、有效改动和失败尝试。结课成绩反映的是整套系统在成功率、成本、速度和泛化能力上的综合表现。

## 六、Agent 优化需要一张完整的系统图

> CS2680 的课表后半部分还包括投机解码、KV Cache 优化、模型架构、剪枝与量化，以及面向 Agent 负载的调度、前缀缓存、路由和负载均衡。通过以上，可以看到一条清楚的工程链路：**模型决定能力上限，Harness 决定模型怎样获取信息和执行动作，评测决定哪些结果算作成功，推理服务决定这些动作需要多少时间和资源。**

四层之间存在持续的相互作用：

- 上下文压缩可能减少输入，却也可能丢掉关键信息；
- 提高并发可能改善硬件利用率，也可能增加排队；
- 换一个更快的小模型可以缩短单次生成，却可能需要更多重试。

因此，Agent 出现问题时，先定位层面比马上更换模型更重要。任务没有完成，可能来自模型判断，也可能来自工具结果丢失、上下文组织或停止条件；运行缓慢，可能来自生成速度，也可能来自串行工具调用和无效重试；费用过高，则要看模型选择、重复输入和失败任务消耗。

::: block-1
:mdnice-highlight[这门课提供的经验可以压缩成一句工作方法：保留轨迹，建立评测，拆出指标，每次只改一层，再回到完整任务上检查结果]。可以说，Agent 系统的许多改进，都可以从这套朴素而严格的流程里产生。
:::

::: related-title
**参考资料**
:::
[1] Assignment 1 — Experience a coding agent：体验 Coding Agent: *https://cs2680.seas.harvard.edu/assignments/assignment1*

[2] Assignment 2 — Build an agent harness：搭建 Agent 运行框架: *https://cs2680.seas.harvard.edu/assignments/assignment2*

[3] Assignment 3 — Harness competition：Agent 运行框架优化竞赛: *https://cs2680.seas.harvard.edu/assignments/assignment3*

[4] Assignment 4 — Mads-Serve: own the model：在单张 GPU 上部署并优化模型服务: *https://cs2680.seas.harvard.edu/assignments/assignment4*

[5] Assignment 5 — Mads-Stack: optimize the full stack：优化完整 Agent 技术栈: *https://cs2680.seas.harvard.edu/assignments/assignment5*

::: related-title
**相关推荐**
:::

::: related-links
- **[vLLM 创始团队公开 Agent V 技术实践：用共享记忆和 GPU 竞价组织推理工程，探索推理系统持续自我改进](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908511&idx=1&sn=874267da56581f24f7a518198d81b99e&scene=21#wechat_redirect)**
- **[让 GPU 优化 Agent 灵活就业！伯克利开源 Evolving Agent Teams：从零生成超越生产级的 GPU 内核，比 KDAgent 省钱！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907485&idx=1&sn=8b620deafea6f7f9758c2cd4b76271ff&scene=21#wechat_redirect)**
- **[MIT Han Lab 开源 Evolving Infra，将 Agent 推理延迟降低 4.1 倍](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908238&idx=1&sn=815788f7da0840577a9d65eb214f2918&scene=21#wechat_redirect)**
- **[斯坦福给数学博士生开的 AI 课：从编程基础一路教到 Lean 形式化证明](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907110&idx=1&sn=cc3b99ece1c4cc15f1f99e8dd83ac6b5&scene=21#wechat_redirect)**

:::
