**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**Agentic Coding**、:mdnice-bold-italic[后训练数据合成]、SWE 与 Terminal 任务、TeleGym 沙箱、**昇腾国产算力**

叠甲：文中的观点仅代表个人，与公司无关。

> 相信不少朋友已经看到我们最近开源的 **Xing4.1-Preview**，以及我们在机器之心、新华网连续三天做的技术直播。注：文末是天翼AI基础模型组介绍和 LLM算法工程师（代码智能体方向）招聘要求。

Xing4.1-Preview 最特别的地方，是它的整条训练链路都跑在纯国产基础设施上。

::: block-1
**算力是 8192 张昇腾 910C，训练框架是国产的 MindSpore**，数据构建与 Rollout[1] 依托自研的分布式训练沙箱 TeleGYM，训好的模型 API 再接入自研的智能体框架 TeleAgent，交付给开发者和用户。:mdnice-highlight[从硬件、软件到应用层，这条链路真正闭合成环。]
:::

![文章插图](/articles/2026-12-14-8192-coding-agent-infra-03eac8da/images/01.jpg)

- **我的 2026 Agentic Coding 基模训练总结（数据、算法与 Infra）**
- 作者：魔法学院的 Chilia
- https://zhuanlan.zhihu.com/p/2111095034460348849
- 相关文章：TeleChat to Xing4: Advancing Frontier Agentic Models on Domestic Chips and Frameworks
- https://arxiv.org/pdf/2611.22115

::: related-title
**相关推荐**
:::

::: related-links
- **[AscendInfraBench：首个面向 RSI-Infra 的昇腾 NPU 全栈基准，覆盖预训练、RL、推理、性能优化、模型适配全链路](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447909002&idx=1&sn=ee53e14f55251a8503a82d5b3749d45a&scene=21#wechat_redirect)**
- **[高并发爆杀 DeepInfer？TTFT &lt; 5 秒、单用户 TPS &gt; 160，Evolving Infra goodput 提升 3.1 倍，达 8921 tok/s/GPU！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447909195&idx=1&sn=b3784ce61db2d30caa60654ad512e177&scene=21#wechat_redirect)**
- **[Agent 吞吐最高领先 DeepInfer 31.8%！RSI 原生推理引擎 RSInfer：通用热更新底座与专用性能分支](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447909084&idx=1&sn=968a46ed4082836e47c08123747d5d9d&scene=21#wechat_redirect)**

:::

> 今年我主要负责 **Agentic Coding** 的优化，带着一个规模不算大的 Coding 基模团队，把 **自研模型的 Agentic Coding 能力从无到有做了出来**。过程中踩的坑数不清，Infra[2] 层面、算法层面、数据层面都有，好在一步步都走过来了。

这篇文章想把其中可以公开的技术细节梳理一遍。**我主要做 Post-Train[3]，所以全文也聚焦在 Post-Train**：从数据 Rollout Pipeline 的设计与迭代，到智能体框架、沙箱基础设施，讲讲我们是怎么把模型的 Agentic Coding 能力提上去的，希望能给做相关方向的朋友带来一点启发。

先说效果。

- **在内部众测盲评中，Xing4.1-Preview 在办公场景软件开发上已对标**
- DeepSeek-V4-Flash 0731[4]**和 GLM 5.3 Flash**；
- 作为一款 Flash 模型，它在办公场景工程开发中的表现相当不错，实际使用中也收到了不少用户的好评。

::: block-1
当然，它现在还只是个 **预览版**，在 SVG、3D 作图这类局部 Domain 上仍有明显短板 —— 大家喜闻乐见的鹈鹕骑单车就在其中。:mdnice-bold-italic[后面我会具体讲为什么模型会在这些场景上偏弱，以及这类 Badcase 的优化思路。 我们计划在 12 月底再发一版优化模型]，对 SVG、3D 建模等已知弱项做专项加强，也希望大家**对纯国产自研模型多一些包容。**
:::

## 本文目录

- 一、SWE 类软件开发任务与Terminal 类终端任务
  - 1.1 SWE 类软件开发任务
  - 1.2 issue-PR 爬取与过滤 / 分级
  - 1.3 沙箱环境的构建 & 题目的构建
  - 1.4 解题 Agent 与防作弊
  - 1.5 Terminal 类终端任务
  - 1.6 任务构建：多样性和难度都很重要
- 二、真实代码使用场景
  - 2.1 “封闭域” 与 “开放域” 的区别
  - 2.2 如何把 “开放域” 变成 “封闭域”？
  - 2.3 Xing-4.1 模型的定位与能力
- 三、沙箱 Infra 基础设施
  - 3.1 异步采样
- 四、国产算力：自主可控没有捷径
- 天翼AI基础模型组社招啦，大模型“国家队”欢迎你的加入！
  - 岗位：LLM算法工程师（代码智能体方向）
  - 我们希望你

![文章插图](/articles/2026-12-14-8192-coding-agent-infra-03eac8da/images/02.jpg)

## 一、SWE 类软件开发任务与Terminal 类终端任务

提到 Agentic Coding，一定离不开的就是 SWE 类软件开发任务、以及 Terminal 类终端任务[5]。这两类任务考察的能力维度不同，训练与数据合成的方式也很不一样，因此我将拆开单独介绍（其实这些大部分都是标准做法，只不过很少有人这样详细地去写过）。

### 1.1 SWE 类软件开发任务

SWE（Software Engineering）任务指的是给模型一个真实的代码仓库和一段问题描述然后在几十上百个文件里定位到真正出问题的部分，并进行修改，直到问题解决。当然，开发新的 Feature、重构一个模块（比如 SWE-atlas 的 RF section）甚至从零开始搭建一个完整的 Repo（比如NL2Repo[6]），这些都算广义上的 SWE 类软件开发任务。

模型最终交付的是能够应用到仓库上的代码补丁，即 patch。这类任务与开发者的日常工作是比较接近的。

### 1.2 issue-PR 爬取与过滤 / 分级

GitHub[7] 上的 issue 和 PR 提供了大量真实的工程需求。issue 记录了问题或者预期的功能 / Feature；issue 关联的已合并 PR 记录了工程师是如何处理的；test suite[8]则提供了代码的行为是如何被验证的。

**这些材料经过社区协作和代码审查，比较适合作为任务的起点**。但不同的 Repo-issue-PR 三元组的质量差别很大，即便是维护者认为值得合并的一次改动，也未必适合拿来训练模型。所以，我们首先要对 Repo 和 Issue/PR 进行过滤。

> 我们首先从 star 数大于 1000、PR 数和 issue 数均大于 100 的仓库中爬取候选 issue-PR 对，用仓库热度和活跃度建立初步的质量筛选。随后通过 12 条启发式机械过滤规则，检查样本是否满足基本的结构和信息要求；最后再由 LLM 对任务价值和难度打分，并剔除 build-only、auto-generated 等低价值 PR，这里筛选的重点是任务是否包含值得学习的工程问题。

通过初筛的样本，还需要结合仓库热度、issue 描述质量、patch 质量和社区参与度做综合评分。Issue 描述质量反映了需求是否清楚，patch 质量帮助判断改动范围与问题是否对应，讨论和审查记录则提供了一些额外的工程背景。单看 star 数或者改动行数，都不足以判断一条任务的训练价值。

之后我们将这些 Repo-Issue 对按照 easy、medium、hard 又进行了难度分级。质量和难度在这里是两个不同的维度：简单任务也可以有清楚的需求和可靠的测试，复杂任务也可能因为信息缺失而无法使用。将两者分别评估，才能在后续训练中调整难度配比。

### 1.3 沙箱环境的构建 & 题目的构建

> 环境构建往往需要花费不少精力，因此必须由一个专门负责环境构建的 Agent 来负责。真实仓库可能依赖特定版本的语言运行时、系统库和构建工具，依赖声明也未必完整，所以我们让环境构建 Agent 在沙箱内循环执行 “构建 → 诊断报错 → 安装依赖或修改配置 → 重试” 的循环，逐步补齐基础镜像需要的环境，直到构建和相关测试能够正常执行。

这一阶段的交付要求是环境必须可以重新构建。如果咱们在造题的时候手动安装过某个依赖、或者生成过某个文件，但是却没有把这个操作写入环境配置，那么就会出现造题沙箱里的测试能够运行、但换到新的解题沙箱就会失败的问题。

为此，必要的依赖安装、环境变量和配置步骤都需要记录下来，并全部记录到Dockerfile[9] 中。否则，后续我们看到的所谓 “失败” 可能只是环境缺失，而并不是模型解题能力差导致的，这就会导致假阴性了。

> 环境准备好之后，造题 Agent 会对题目本身和测试用例进行改写。

- **测试用例改写：** Agent 会生成**F2P（Fail-to-Pass）** 用于验证本次修复或新增功能是否成功，要求在修复前 F2P 的 case 失败、应用参考补丁后通过；此外P2P[10]（Pass-to-Pass）用于测试已有行为是否没有变更（即回归测试），要求修复前后都通过。
- **问题描述（Instruction）：** 为什么一般需要改写 Issue 呢？为什么不能直接使用原生的 Issue 呢？这是因为原生的 Issue 往往存在各种各样的问题，比如经常把需求、讨论、猜测和实现建议混在一起，有些关键信息只存在于评论或外链中；而且绝大部分的 Issue 和 test suite 并不能够严丝合缝地对上的，也就是说【Issue 的描述并不足够清晰，并不能够提供足够的信息，指导模型生成能够通过 test suite 的代码】。这句话可能有点绕，举个例子：比如说我的 Instruction 写的是 “写个快排”，但是 Instruction 里面又没有指定函数的名字和接口；那么如果这个时候的测试是`assert quicksort(arr) = xxx` ，那么这个就是有问题的。因为你在题目里面都没有说清楚测试的接口，模型怎么知道具体该如何写呢？如果模型把函数名字写成`QuickSort` ，那么就通不过这个测试。这就是为什么我们需要改写 Instruction，**让它的描述足够清楚，以至于让一个完美的模型拥有足够多的信息，写出能通过测试用例的代码**。

### 1.4 解题 Agent 与防作弊

> 解题阶段使用新建的沙箱，从零回放 Dockerfile，恢复任务对应的仓库状态和依赖环境。为了防止模型作弊，比如偷看 test case（好比提前看考试卷子）、直接找到对应的 PR commit（好比直接看了答案）、上网找到对应的 PR commit（好比考试的时候带手机查原题），我们对解题侧做了一些限制。

- 首先，环境构建时不上传本任务额外提供的评测测试目录，等 Agent 提交 patch 之后，再延迟注入测试并执行判定，保证最终用于评分的测试不会提前暴露给模型。
- 其次，清除原始 commit 历史和相关线索，避免 Agent 通过 git log、git show 等操作直接找到已经公开的修复；同时也可以关闭网络或者 prompt 中禁止模型在网络上查相关的 repo 和 commit。

> 整个 SWE 任务的优化链路如下图所示：

![文章插图](/articles/2026-12-14-8192-coding-agent-infra-03eac8da/images/03.jpg)

::: image-caption
图 1：SWE 类任务的数据合成全链路。从 GitHub 筛仓库，经 12 条规则和 LLM 打分得到 10 万条分级 repo-issue 对；环境 Agent 循环构建与修复，产出可复现镜像；造题 Agent 做 F2P/P2P 验证并重写描述；解题 Agent 在无测试、无历史的环境中作答。
:::

### 1.5 Terminal 类终端任务

> 这类任务考察的是 Agent 在终端环境中完成实际任务的能力，输入和交付形式都比较灵活。模型拿到一段任务说明，以及完成任务需要的文件、数据和运行环境，随后通过终端命令[11]、脚本和程序推进工作。

比如，给 Agent 一批来自不同来源的日志，让它识别格式、处理异常记录[12]、合并数据并生成报告，最终需要交付的可能是脚本和结果文件；或者给它一个存在故障的服务环境，让它检查配置、定位错误并恢复运行。

### 1.6 任务构建：多样性和难度都很重要

> 终端里可以完成的事情很多，理论上来说几乎所有的任务都可以在终端上完成。所以这就需要我们构建的数据足够地**多样**。

如果只让模型自由生成题目，数据很容易坍缩到几个常见模式，这样即使我们生成了很多题目，反复考察的也可能是相近的能力。

**为了能够生成足够多样的数据，我们建立了包含 19 个一级类目的体系**，覆盖基础编程、算法与数据结构[13]、文本与文件处理、图形与多媒体等方向，又生成了 2w 多个二级、三级类目；再结合实现、补全、重构、优化等 8 种操作类型、十余种编程语言，组织起更细的任务标签。

任务覆盖扩大之后，还需要解决**难度** 的问题。我们在早期合成中遇到的一个常见现象就是，题面虽然看起来复杂也很长，但是模型却能很快完成，:mdnice-bold-italic[这也说明了题目的难度和题目的长度并不成正比关系。]

> 为此，我们设计了 12 种从不同维度增加难度的策略，包括逆向还原、资源约束、跨领域集成、交互式环境、多步依赖、专业知识、精确数值或格式要求等。每次造题的时候会随机抽取其中 5 种策略展示给造题 Agent，要求它至少选择 3 种融合到任务中。

为了保证题目的难度，我们还要求核心素材通过 wget、git clone 等方式从公网获取**真实资源**，而不是用自己造一些合成的素材。涉及代码理解的任务使用真实项目，数据处理任务使用真实数据，涉及模型或二进制程序的任务则使用相应的实际文件。真实材料中的目录结构、依赖关系、格式细节和异常情况，会让 Agent 面对更接近工程工作的输入。

> Terminal 任务的优化链路如下图所示：

![文章插图](/articles/2026-12-14-8192-coding-agent-infra-03eac8da/images/04.jpg)

::: image-caption
图 2：终端类任务的多难度数据合成框架。19 个一级类目乘 8 种操作类型，去重得到 12 万个二级标签；造题走「采样 → 描述 →Dockerfile→test.sh→golden-run 自验」五步漏斗，每步用 valid 校验剔除失败样本；12 种难度策略随机展示、至少融合 3 种。
:::

每一版模型训练完成后，我们会汇总内部测试组和外部评测发现的问题，分析失败集中在哪些语言、框架和任务类型，再定向增加相关数据。分析时也需要区分模型能力、题目质量和环境问题，避免把依赖下载失败或测试配置错误误判成模型不会解题。

## 二、真实代码使用场景

### 2.1 “封闭域” 与 “开放域” 的区别

> 其实我一直认为刷榜并没有更那么重要，更加重要的真实的用户使用体验。只是每个模型发布的时候一般都需要体现一下自己的模型很厉害，那么必须得有一些大家都认可的量化指标。在我看来，标准榜单的作用也就只限于此了。（发表一些暴论）

众所周知，榜单中涉及到的那些任务和用户真实使用场景还是差距非常大的。一个在标准榜单上表现优异的模型，并不一定能在实际使用场景中同样出色。

当然，这也不一定是因为模型故意地去刷榜或者过拟合啊，更多情况下是因为数据 OOD （Out-of-Distribution）所导致的。即训练时更多关注榜单所涉及的场景，却忽略了真实用户的使用场景。比如说，我不相信一个只训练了大量的 SWE 和 Terminal 终端类数据的模型能够具备很好的前端能力。

**对于 “榜单” 和 “用户体验” 这两个评价维度，我提出过一组概念，就是“封闭域（closed domain）” 和 “开放域（open domain[14]）”**。榜单对应的场景就是一个典型的 “封闭域”，我拿到这个榜单就知道它的数据分布，那么我只要去构建和这个分布比较相似的其它数据，理论上就可以把榜单对应场景的能力提升上去；:mdnice-bold-italic[而真实用户使用的场景就是 “开放域” 了，因为用户可能会问包罗万象、各种各样的问题，只要是这个世界上合理的问题，用户都可能会问到，我们是不知道它的数据分布的]。或者说，这个数据分布是一个全集，任何可能的问题都被囊括其中。

### 2.2 如何把 “开放域” 变成 “封闭域”？

> 那是不是意味着 “开放域” 的使用场景很难优化呢？

很遗憾的是，如果你没有足够的用户回流数据，确实是很难做到面面俱到的。充其量只能是对一些能够想到的垂域场景尽可能去覆盖而已。然而我们要知道的是，用户的想象力是无穷无尽的，仅仅凭借着有限个工程师的脑子是绝对无法覆盖所有的用户场景的。

所以，要想把开放域当成封闭域来优化，前提是我们要有足够多真实的用户数据回流。有了回流的数据，我们才能知道用户实际在做什么，哪些任务出现得最多、现有的模型在哪里失败。

星辰超级智能体[15]TeleAgent[16]也是我们自研的 AI 智能体产品，我们分析了线上用户的问题以及数据分布，这有助于指导我们构建近似分布的数据。

然而，这些数据只能提供碎片化的线索，难以完整重现用户当时的任务环境（Task Environment）。用户的任务往往深度依赖其特有的文件系统状态、代码库上下文、第三方依赖以及运行时信息。孤立地看一个被截取的问题描述（如 “帮我修改这个页面的布局”），其有效执行所需的背景信息已经丢失了。

::: block-1
因此，我们的方法会启动一个模拟再现与扩展（Simulation & Augmentation）的流程，让一个 Agent 去尽量反推和重建用户当时面临的任务环境。

比如说，一个用户的 prompt 要求模型在一个现有的、包含数十万行代码的 Web 服务项目仓库中找出所有可能存在 SQL 注入风险的点，然而我们并没法完全复现这样的环境，只能模拟出类似的任务。因此，我们在准备物料的时候可以提供一个真实感强的项目代码仓库，使用 1.1 小节中类似的方式去配置环境；同时提供可自动验证的测试 / 检查脚本确认结果准确性。
:::

此外，还可以在核心场景的基础上生成多样化（如不同难易度、不同干扰项、不同输入形式）的任务变体，模拟用户可能的各种提问方式和环境组合。

通过这种方法，我们努力将**开放域** 中海量未知的用户需求，逐步转化为有相对清晰边界和优化方式的 “**准封闭域** ”，持续提升模型在真实世界的表现力。

### 2.3 Xing-4.1 模型的定位与能力

> 我们这个模型做出来的初衷，是帮助开发人员解决日常工作场景的各种代码问题，比如说排查线上服务的问题、根据产品文档实现一个新功能、或重构一段代码以提升可维护性等等。不过在模型发出来之后，才发现很多人拿到模型经常会测画图的能力，比如画个鹈鹕啥的。

作为这款模型的碳基妈咪，我很了解它的优势与目前的不足。

先说优势吧。Xing-4.1 在办公场景的软件开发任务中表现还是不错的，这在各项评测中得到了验证：在内部的众测盲评中，模型**在办公场景软件开发的效果已对标 DeepSeek-V4-Flash 0731 和 GLM 5.3 Flash**；在外部的SuperCLUE[17]代码场景测评基准中，Xing4.1-Preview 以 73.3 分的成绩**超过 DeepSeek-V4-Flash-0731，位列排行榜第三**。（见 SuperCLUE 2026.11 月评测榜）

一个 Preview 版本最明显的不足，就是它在 3D 建模和 SVG 画图等前端场景表现不佳。这主要是因为我们回流的数据中大家都是在用模型认真办公啊！很少有人经常用它来画画 /(ㄒ o ㄒ)/~~

当然了，这也正说明了回流数据分布的重要性。即使是在看似 “通用” 的场景下，模型的能力依然是高度受限于数据来源的。我们的回流数据虽然丰富，但依然是来自特定的人群与使用场景，本质上更像一个” 半开放域 “，而非真正意义上的、覆盖一切人类表达的” 全开放域 “。

这正是我们下一阶段优化的重点，我们会根据这些发现的弱项，构建相应的模拟任务，从而持续提升它在更开放、多元的真实世界中的适应能力。

## 三、沙箱 Infra 基础设施

> 前面说过，面对智能体所需的长程、复杂任务训练，我们基于自研的分布式训练沙箱 TeleGYM 构建了一套解耦、异步且可扩展的基础设施，并且用它来支撑模型的数据构建与 Rollout。

![文章插图](/articles/2026-12-14-8192-coding-agent-infra-03eac8da/images/05.jpg)

::: image-caption
图 3：TeleGym 平台架构。左侧是数据合成、评测、RL 三类任务引擎；中间编排层分批量与交互引擎，黑盒适配器接入 OpenClaw、Claude Code，白盒适配器接入自研 TeleAgent；右侧是模型 API、镜像仓库与硬件池；底部是沙箱管理、会话状态与虚拟化引擎。
:::

TeleGym 既能无缝接入 Claude Code、OpenClaw 等业界主流的智能体框架，也能完全支持自研的 TeleAgent。无论是日常的数据合成任务、模型评测，还是强化学习训练，都能够复用同一套执行环境，保证了一致性与效率。

为了提升系统的灵活性和维护性，我们**将系统设计为三层解耦架构：任务适配层、沙箱适配层与算法层。其核心理念是让 “任务格式的变化”、“底层沙箱的变化” 和 “训练算法的变化” 这三件事互不干扰**。当需要接入一个新的外部任务框架时，只需在任务适配层编写对应的适配器；当底层的基础设施升级或更换时，也只需编写新的沙箱适配器；而替换或升级强化学习算法时，三层架构都无需变动。![文章插图](/articles/2026-12-14-8192-coding-agent-infra-03eac8da/images/06.jpg)

::: image-caption
图 4：训练闭环的数据流。TeleGym 跑任务产出交互与结果；中间的 Server 记录 token、logprob 和策略版本，对齐上下文与掩码，再按奖励组装成完整训练组；右侧 Slime 消费训练组做策略优化，底部 SGLang 负责生成，权重同步时按中断、更新、恢复的顺序推进。
:::

### 3.1 异步采样

> 在长程任务训练中，不同任务的耗时差异极大，例如可能 80% 的任务在 10 分钟内完成，但总有少数任务需要运行数小时。这也带来了训练的瓶颈，训练进程必须等待最慢的那个任务完成，导致昂贵的计算集群长时间闲置。

为了解决这个问题，TeleGYM 将整个系统的执行流程进行了异步化改造。具体来说，**异步采样设备** 池持续地执行任务，生成任务轨迹；而**Policy 更新** 设备池则无需等待所有任务结束，只要收集到足够数量的有效轨迹，就可以开始进行一轮模型权重的更新，大幅提升了集群的整体利用率。

**为了进一步缓解数据饥饿、等待慢任务的问题，我们引入了 “有界超额采样” 策略**。这个意思就说，:mdnice-bold-italic[假如我们需要 100 条轨迹来更新一次模型，那么系统会提前启动更多（比如 130 个）候选任务]。这样，即使其中 30 个任务非常缓慢，依然能保证训练侧能及时拿到所需数据。这里的 “有界” 意味着额外任务的数量是精心计算的，而不是无限多的，来避免占用过多沙箱、推理和存储资源。

> 对于那些执行时间极长、甚至会跨越几次模型权重更新的超长任务，我们实现了 “分段采样续接（Partial Rollout）” 机制。**允许在模型权重同步时，安全地暂停正在运行的任务，之后用更新后的新模型权重从这个断点状态继续执行任务，完成的剩余部分**。这解决了两个核心问题：

- 第一，避免了因模型更新而丢弃已经投入了大量计算资源的任务；
- 第二，使得任务的后续决策能够受益于更新后的、能力更强的模型，从而提升最终轨迹的质量。

![文章插图](/articles/2026-12-14-8192-coding-agent-infra-03eac8da/images/07.jpg)

::: image-caption
图 5：分段续接的时序。一条长轨迹先用策略 k 生成，权重发布时暂停并保留进度，之后用策略 k+1 接着跑完；其它任务先完成的 A、B、C 三组进就绪缓冲，A 支撑第 k+1 轮更新，多出来的 B、C 留到下一轮，避免训练侧等最慢的任务。
:::

在强化学习的背景下，分段续接带来了一个细微但重要的技术需求：必须准确记录每一段轨迹是由哪个模型版本、以多大的概率生成的。

::: block-1
假设一个任务的前半段由模型 V1 生成，后半段由更新后的模型 V2 生成。在进行策略梯度计算时，前半段的概率需要绑定 V1，后半段需要绑定 V2，绝不能混淆。系统会为每一段轨迹片段忠实地记录下原始生成的 “旧策略概率”，这是后续训练算法（如 PPO）能够准确计算损失函数的关键前提。
:::

## 四、国产算力：自主可控没有捷径

> 最后是国产算力，这也是最重要的一块。受篇幅所限，这里不展开，细节可以看技术报告[18]：TeleChat to Xing4: Advancing Frontier Agentic Models on Domestic Chips and Frameworks[19]

其实**早在 2024 年，我们就把模型训练整体往国产算力上迁了**。我之前也做过 MoE 模型[20] 在国产卡上的适配和训练，切身体会是难：:mdnice-bold-italic[适配一个新的模型结构或算子，往往要多花一轮周期；精度对齐经常出问题；训练拉起来之后，稳定性也不好保证。]

![文章插图](/articles/2026-12-14-8192-coding-agent-infra-03eac8da/images/08.jpg)

::: image-caption
图 6：285B 模型架构取舍。45 层 Transformer 里 43 层 MoE、2 层 Dense，注意力用 MLA 压 KV，再叠 DSA 与 IndexShare 减少 KV 访问和重复索引，Top-K 索引每四层刷新一次。这些选择一定程度上都是冲着昇腾 910C 矩阵算力强、向量与带宽偏紧去的。
:::

> 但只有真正用国产算力训出自己的模型，才谈得上自主可控。

所以这两年我们一直没松手，坚持在国产算力上做，最终拿下了 **国产万卡集群的长稳训练**：集群利用率提升到 98%，长稳运行超过 20 天；单节点故障不影响训练，分钟级即可断点续训。这件事相当了不起。

## 天翼AI基础模型组社招啦，大模型“国家队”欢迎你的加入！

### 岗位：LLM算法工程师（代码智能体方向）

关于我们：

TeleAI（中电信人工智能科技公司）成立于2023年，中国电信集团一级全资子公司，正厅级单位。专注于AI赛道各个子方向的技术研发，争当央企AI行业主力军，大模型国家队，技术布局涵盖语音语义、多模态理解/生成、具身智能、AI infra等领域。

::: block-1
**我们团队是NLP基础模型组，专注于自研LLM基础模型预训练与后训练**，包括数理能力、代码能力、agent能力优化等课题。:mdnice-highlight[我们此前已经开源了3B~115B的dense模型、代码模型、万卡万亿MoE模型等大语言模型系列。整个自研基础模型的训练都在我们组，所以我们会通过全链路优化的方式来提升效果。]
:::

代码智能体（Coding Agent）是基础模型中至关重要的一个优化方向，我们不仅会端到端优化模型在标准榜单（如SWE、terminal-bench）上的能力，更致力于提升用户实际的使用体验，目标是在我们的Agent框架（TeleAgent）上使用并推广。在这个过程中，我们也会开源自己的模型。

### 我们希望你

- 熟悉LLM的SFT数据构建与训练流程；
- 熟悉代码Agent框架（如swe-agent、terminus-2等），并有评测、训练的经验；或者：使用过代码Agent框架（如claude code等）做过较大规模的rollout并了解主流Agent框架（如opencode、claude code、openclaw）的原理。（必须有Coding Agent经验哦~）
- 工程能力强，能够独立负责某一个完整方向的代码Agent能力提升。

工作年限不做要求，不管你是工作1~3年的青年才俊，还是工作7年+的专家，都可以在这里找到自己的位置。

- 简历投递📫：wangzh54@chinatelecom.cn，也可以后台直接发我哦～
- 工作时间：8：30-17：30，双休
- 工作地点：北京市西城区西直门金融科技中心

::: related-title
**参考资料**
:::
[1] Rollout: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=Rollout&zhida_source=entity*

[2] Infra: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=Infra&zhida_source=entity*

[3] Post-Train: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=Post-Train&zhida_source=entity*

[4] DeepSeek-V4-Flash 0731: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=DeepSeek-V4-Flash+0731&zhida_source=entity*

[5] Terminal 类终端任务: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=Terminal%E7%B1%BB%E7%BB%88%E7%AB%AF%E4%BB%BB%E5%8A%A1&zhida_source=entity*

[6] NL2Repo: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=NL2Repo&zhida_source=entity*

[7] GitHub: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=GitHub&zhida_source=entity*

[8] test suite: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=test+suite&zhida_source=entity*

[9] Dockerfile: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=Dockerfile&zhida_source=entity*

[10] P2P: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=P2P&zhida_source=entity*

[11] 终端命令: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=%E7%BB%88%E7%AB%AF%E5%91%BD%E4%BB%A4&zhida_source=entity*

[12] 异常记录: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=%E5%BC%82%E5%B8%B8%E8%AE%B0%E5%BD%95&zhida_source=entity*

[13] 算法与数据结构: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=%E7%AE%97%E6%B3%95%E4%B8%8E%E6%95%B0%E6%8D%AE%E7%BB%93%E6%9E%84&zhida_source=entity*

[14] open domain: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=open+domain&zhida_source=entity*

[15] 星辰超级智能体: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=%E6%98%9F%E8%BE%B0%E8%B6%85%E7%BA%A7%E6%99%BA%E8%83%BD%E4%BD%93&zhida_source=entity*

[16] TeleAgent: *https://ta.teleai.com.cn/?fr=20260714001*

[17] SuperCLUE: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=SuperCLUE&zhida_source=entity*

[18] 技术报告: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A&zhida_source=entity*

[19] TeleChat to Xing4: Advancing Frontier Agentic Models on Domestic Chips and Frameworks: *https://arxiv.org/abs/2611.22115*

[20] MoE 模型: *https://zhida.zhihu.com/search?content_id=288627937&content_type=Article&match_order=1&q=MoE%E6%A8%A1%E5%9E%8B&zhida_source=entity*

::: related-title
**相关推荐**
:::

::: related-links
- **[《深入理解 AI Agent》开源！把 Agent 系统设计全景，拆成十个动手实验：从核心公式、Coding Agent 到自我进化与多 Agent 协作](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447903768&idx=1&sn=fe2f78bbf4926e215d4c6420c2f90287&scene=21#wechat_redirect)**
- **[从 CUDA 迁移到昇腾 910 部署千亿 MoE 血泪实录！附国产卡移植指南](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447905761&idx=1&sn=45d3b4f00af42d486ba27df7847fa840&scene=21#wechat_redirect)**
- **[国产 GPU 与端侧芯片的晶圆代工依赖及本轮台积电限制影响](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447909160&idx=1&sn=47e6e6d6c7b8aeb993aef4c20b5ea355&scene=21#wechat_redirect)**

:::
