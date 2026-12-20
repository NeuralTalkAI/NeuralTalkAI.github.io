**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**DeepSeek**、Anthropic、OpenAI、:mdnice-bold-italic[芯片设计]、**数字后端**、EDA、**Agent 训练数据**

::: related-title
**相关推荐**
:::

::: related-links
- **[Anthropic 挖来谷歌 TPU 创始人，大模型公司集体转无晶圆厂芯片公司](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447904745&idx=1&sn=45ff740c3c0c43f38b93fbf7f5afa4ac&scene=21#wechat_redirect)**
- **[OpenAI 公布 AI 辅助芯片设计结果：Jalapeño 面积缩减，AMD 旗舰 GPU 的 PPA 最高提升 14%，五个月取得约一年的优化进展](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908289&idx=1&sn=23ec77c3d07105e209059ff72c51fb30&scene=21#wechat_redirect)**
- **[VLSI、GPU、编译器、算法出身的人，分别会怎么设计 LLM 推理芯片？](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907850&idx=1&sn=210f5ee70430a5b92251b9f46abc46b4&scene=21#wechat_redirect)**

:::

> DeepSeek 官网出现了一个很具体的岗位：**Agent 数据策略工程师，招聘方向包括芯片、安全、游戏、具身和机械**。其中，芯片方向明确招聘有**数字后端** 经验的工程师，工作内容包括:mdnice-bold-italic[布局布线、时序、DRC 和 LVS]。

这条招聘信息很容易被归到“DeepSeek 造芯”的新闻里。细看岗位描述，芯片专家的主要工作落在了另一处：把真实设计问题转化为训练任务，搭建工具链和自动验证流程，采集、合成、清洗数据，再用评测结果改进模型。

芯片只是其中一个切口。安全、游戏、机器人和机械专家也被放进同一个团队，说明 :mdnice-bold-italic[DeepSeek 正在搭建一套跨专业的 Agent 数据生产方法。OpenAI、Anthropic 和 Google DeepMind 的官方招聘中，也能看到相近安排：科学数据、芯片设计、安全、生命科学和机器人专家，正在进入模型训练、数据获取与真实环境反馈环节。]

> 这些岗位共同指向一个变化。模型训练所需的数据已经超出文本和答案，逐步扩展到专家示范、工具操作、执行环境、验收标准和失败案例。**行业专家参与训练的方式也随之改变：他们要决定模型学什么、在哪里练，以及怎样算做对。**

![文章插图](/articles/2026-12-09-deepseek-eda-76c79dfb/images/01.jpg)

::: image-caption
图 1：DeepSeek 官方“Agent 数据策略工程师”职位要求。红框标出了团队使命、训练任务设计、强化学习环境、训练数据改进，以及芯片方向的专业要求。岗位同时招聘芯片、安全、游戏、具身和机械方向，芯片要求覆盖数字前端、数字后端与模拟／混合信号，并明确列出布局布线、时序、DRC、LVS 和实际流片经验。红框为后加标注，文字保留官方原文。
:::

## 本文目录

- 一、DeepSeek 同时招聘五类工程专家
- 二、芯片领域缺的是能够自动判分的数据
- 三、OpenAI、Anthropic 和 Google 都在把行业经验接入训练
  - 3.1 Anthropic 直接招聘芯片设计 RL 工程师
  - 3.2 OpenAI 同时建设科学数据获取与安全专家反馈
  - 3.3 Google DeepMind 把人类动作数据用于机器人基础模型
- 四、芯片 Agent 还要接上已有的 EDA 技术积累
- 五、自研芯片传闻与模型训练岗位需要分开
- 六、专家数据路线仍有四道难关

## 一、DeepSeek 同时招聘五类工程专家

> DeepSeek 官方招聘页：Agent 数据策略工程师（模型数据策略）[1]将这一岗位归在“模型数据策略”类别，工作地点为北京，**实习和全职均可投递**。第三方职位镜像保存的Agent 数据策略工程师完整岗位描述[2]显示，该职位最迟在 2026 年 10 月 14 日已经出现。

**团队目标是让大模型进入真实、复杂的工程场景，独立解决实际工程问题**。五个方向的专业要求不同，训练方法却高度一致：从真实任务中提炼问题，配置工具环境，定义验收标准，再让模型在反复执行和检查中改进。

| 方向 | 要求 |
| --- | --- |
| 芯片 | **要求数字前端、数字后端或模拟／混合信号经验**。数字后端需具备布局布线、时序、DRC、LVS能力；:mdnice-bold-italic[有实际流片经验、EDA工具开发或Agent流程搭建经验者优先]。EDA是电子设计自动化软件的统称，DRC检查版图是否符合制造工艺规则，LVS核对版图与电路原理是否一致。 |
| 安全 | 要求漏洞研究、攻防或数字取证等实践，能将真实安全问题转化为可复现、可衡量的评测任务。高价值数据来自漏洞是否成立、攻击路径能否复现、修复是否有效，工具环境天然参与判分。 |
| 游戏 | 要求完整参与过项目研发与上线，熟悉Unity、Unreal、Godot或自研引擎。游戏任务可借助引擎运行，但:mdnice-bold-italic[最终交付需兼顾操作手感、系统相互作用和可玩性，自动测试与专家评价需配合]。 |
| 具身 | **强调仿真任务、奖励函数、真机数据及仿真与真机对照验证**。机器人执行结果是否成功，:mdnice-bold-italic[需同时检查物理状态、动作过程和环境变化]，单一文本答案无法覆盖。 |
| 机械 | **要求CAD建模或CAE工程仿真经验，并经历从设计出图到装配验证的完整项目**。CAD是计算机辅助设计，CAE是计算机辅助工程。模型生成的结构需接受尺寸、约束、仿真与实物检查，专家需将这些工程要求写入任务和评分过程。 |

这五类岗位揭示了一条共同路线：**DeepSeek 在寻找能够“把专业工作变成训练系统”的人**。普通数据标注侧重判断单条答案，这批岗位还要搭建工具、设计任务、制造失败案例并定义评价方式。芯片设计因流程严谨、工具完备而成为一个清晰样本，团队覆盖的行业范围则不止芯片。

::: block-1
这种安排也把数据放到了与算法同等的位置。李飞飞在斯坦福 HAI 发布的访谈《AI pioneer Fei-Fei Li: ‘I’m more concerned about the risks that are here and now’》[3]中回顾 ImageNet 时提到，:mdnice-highlight[ImageNet 提供了深度学习所需的大规模数据，2012 年 AlexNet 与这套数据结合，才带来可靠的视觉识别能力]。算法与数据共同促成了这次突破。

她后来谈到 ImageNet 的偏见问题，又说明数据规模和数据质量是两项独立工作，数量扩大不会自动修正标签与采样中的问题。**放到芯片 Agent 上，模型算法需要真实任务、工具反馈和判分数据配合，数据也需要合适的训练方法才能转化为工程能力。**
:::

## 二、芯片领域缺的是能够自动判分的数据

> 互联网上有不少 RTL 代码、芯片设计教材和开源项目。RTL 是寄存器传输级代码，常用 Verilog 等语言描述数字电路怎样工作。它们可以帮助模型学习语法、架构和常见模块，却很难完整还原芯片后端的日常工作。

一名后端工程师需要在频率、功耗、面积、拥塞和工艺规则之间反复权衡。一次工具运行可能产生大量报告，工程师先判断哪些告警真正影响收敛，再修改约束或流程，等待下一轮结果。很多关键知识存在于失败记录、参数调整、工具日志和验收决定中。真实项目还涉及保密的 PDK、标准单元库、设计代码和签核报告。PDK 是晶圆厂提供的工艺设计套件，包含特定工艺下设计与验证所需的规则和模型。

所以，“缺芯片数据”继续往下拆，实际是缺少三类可以进入训练流程的材料：

- 有明确输入和约束的真实任务，不能脱离运行环境做成知识问答。
- 能重复运行的工具环境，让模型可以执行操作并观察结果。
- 能判断交付质量的验收标准，包括不能破坏的约束和需要优化的指标。

**数字后端适合建立这种环境，因为许多结果可以由工具检查**。模型给出修改方案后，流程可以重新运行时序分析和物理验证，再比较违例数量、频率、功耗或面积的变化。语言模型负责理解问题、规划步骤和生成工具操作，EDA 工具负责给出工程结果，人工专家负责定义任务与评分方式。

按照这份 JD 可以推演一类训练任务：**给定设计、时序约束和初轮报告，要求 Agent 找出关键违例，选择工具操作并迭代修复，最后同时检查时序改善和 DRC、LVS 等约束**。

::: block-1
评分设计会直接决定模型学到什么。如果只奖励时序改善，模型可能采用增加面积、抬高功耗或引入新物理违例的方案。:mdnice-highlight[专家的价值就在于写清哪些指标可以优化、哪些条件绝不能破坏，以及工具报告里的哪些结果足以判定任务完成。]
:::

## 三、OpenAI、Anthropic 和 Google 都在把行业经验接入训练

DeepSeek 之外，三家海外模型公司的官方岗位呈现了不同切入点，覆盖从数据采购、任务设计到真实世界采集的多个环节。

### 3.1 Anthropic 直接招聘芯片设计 RL 工程师

> Anthropic 官方招聘系统中的 Research Engineer, Chip Design RL[4]写得非常直接：**把芯片设计经验转成模型可以学习的任务和信号，为 Agent 的 RTL 生成、设计验证、物理设计优化建立强化学习环境和评测，并处理 EDA 工具延迟和代理奖励**。应聘者需要:mdnice-bold-italic[熟悉 ASIC 或 FPGA、业界 EDA 流程，并有从规格到流片的经历。]

这与 DeepSeek 芯片方向形成了清晰对照。两家公司都在招聘懂芯片的人建立任务、环境和奖励，**Anthropic 还明确提到生产训练，以及工具运行速度与代理奖励这两个落地问题。由此可以看出，芯片 Agent 的技术竞争已经进入训练环境建设阶段**，单纯展示模型能写 Verilog 或回答 EDA 问题，只覆盖了其中一小部分。

Anthropic 的 Life Sciences Operator, External Research[5]则把真实实验纳入模型改进。该岗位要把研究想法转成有里程碑和成功标准的实验计划，组织内外部专家执行，再把 AI 研究规划的不足整理成评测、数据集和失败案例，反馈给模型与产品团队。这里的数据来自实验执行和科学判断，获取周期与成本都高于普通文本采集。

![文章插图](/articles/2026-12-09-deepseek-eda-76c79dfb/images/02.jpg)

::: image-caption
图 2：Anthropic“Research Engineer, Chip Design RL”岗位的职责与任职要求。依次为 RL 团队介绍、岗位职责和任职要求。红框标出了 RTL 生成、设计验证、物理设计优化的 RL 环境与评测，EDA 工具延迟与代理奖励，以及生产训练要求。任职要求还包括 ASIC／FPGA、综合、布局布线、时序收敛、PPA 优化和流片经验。
:::

### 3.2 OpenAI 同时建设科学数据获取与安全专家反馈

> OpenAI 的 Data Program Manager, Science[6]属于 Research Data 团队，**重点涉及生物学和化学。岗位要把研究目标、模型缺陷和评测缺口转成数据需求，寻找科研机构与产业合作方**，检查样本来源、背景、质量和完整性，并推进授权、交付和后续研究使用。

这个岗位说明，**稀缺数据获取已经包含科研判断、商务合作、隐私安全和知识产权处理**。专家数据无法从网上下载后直接进入训练集，数据来源是否可靠、使用权限是否清楚、研究价值是否匹配，都需要专业人员持续判断。

![文章插图](/articles/2026-12-09-deepseek-eda-76c79dfb/images/03.jpg)

::: image-caption
图 3：OpenAI 科学数据岗位的任职要求。左、中、右三栏并排，阅读顺序为从左到右。红框标出了生物学、化学等科学背景，直接检查陌生数据文件并使用 Python、SQL 和 API 调查质量问题，以及科学、技术与合作经验可以有不同组合。岗位还涉及跨机构合作、证据判断和敏感问题转交。
:::

OpenAI 的 Offensive Security Agent Engineer[7]要求资深攻防专家把工作流程和直觉转成工具、技能、测试框架与内部知识库，让 Agent 学习资深安全人员的决定、纠正和反馈，并用漏洞修复、攻击面覆盖和评测结果衡量效果。**它与 DeepSeek 安全方向都强调可复现任务，OpenAI 更进一步要求生产系统持续运行，并为危险操作保留人工审批。**

### 3.3 Google DeepMind 把人类动作数据用于机器人基础模型

> Google DeepMind 曾发布 Research Scientist, Human Data, Robotics 岗位。官方职位页在当前访问环境中无法直接读取，《Research Scientist, Human Data, Robotics, DeepMind》完整 JD 存档[8]保留了岗位职责与任职要求。

**岗位要求研究者把人类视频动作数据、可穿戴设备采集数据与其他数据源结合，用于机器人基础模型，并设计数据采集设备、数据集和建模方法**。可穿戴设备包括动作捕捉手套等工具。这里的专家经验以动作示范进入训练，数据质量还受到采集设备、动作覆盖、现实环境和标注方式影响。

![文章插图](/articles/2026-12-09-deepseek-eda-76c79dfb/images/04.jpg)

::: image-caption
图 4：Google DeepMind 机器人人类数据研究岗位的最低要求与优先条件。最低要求包括强化学习、模仿学习、多模态模型和生成模型经验；优先条件进一步指向采集方法、数据集设计、真实机器人、灵巧操作及触觉等多模态传感。VLA 指视觉—语言—动作模型，WAM 指世界动作模型。
:::

> 把四家公司的岗位放在一起，可以看到“行业数据”至少有四种形态：

- DeepSeek 与 Anthropic **侧重可复现任务、工具环境、强化学习信号和验收标准。**
- OpenAI 的科学岗位侧重稀缺数据来源、合作获取、质量审查和研究使用。
- Anthropic 的生命科学岗位把外部实验结果与失败案例送回模型团队。
- Google DeepMind 的机器人岗位把人的动作和真实世界采集变成可扩展数据源。

各家组织方式不同，**共同点是行业专家已经参与训练过程的设计**。模型公司需要的不只是几份专业语料，还需要持续生产任务、反馈和评价的工作系统。

## 四、芯片 Agent 还要接上已有的 EDA 技术积累

> 近年的芯片 AI 工作已经延伸到 Agent 闭环和参数优化两条路线：前者让模型根据工具反馈反复修改设计，后者让算法在既定设计空间中寻找更好的参数。

英伟达在 2026 年 7 月发布《NVIDIA Nemotron 3 Ultra Leads Open Models on Accuracy and Efficiency in Agentic RTL Coding》[9]，**公开了 ACE-RTL 与 Nemotron 3 Ultra 的组合。ACE-RTL 由生成器、反思器和协调器组成，按照“生成—测试—反思”循环工作**：模型生成或修改 RTL，调用仿真与验证工具，再根据错误和上一轮结果调整方案。其《ACE-RTL》开源仓库[10]提供 Agent 技能、角色组件和基准接入脚本。

这套工作的训练数据也与本文讨论的方向一致。英伟达从公开 RTL 种子设计生成规格到代码、代码编辑和调试任务，向设计中注入状态机、握手和时序等错误，再通过语法检查、评测集去污染和语义一致性评分过滤样本。模型由此学习读取失败状态并修复代码，训练过程直接围绕工具可检查的任务展开。

![文章插图](/articles/2026-12-09-deepseek-eda-76c79dfb/images/05.jpg)

::: image-caption
图 5：ACE-RTL 智能体的生成—测试—反思工作流程。生成器负责编写或修改 RTL，仿真与验证工具返回执行结果，反思器分析失败原因，协调器整理有效上下文并决定后续迭代。这个流程把代码生成、工具反馈和错误修复接成闭环，与 DeepSeek、Anthropic 招聘岗位中的训练任务、专业工具环境和自动验证要求相互对应。
:::

英伟达与 Siemens EDA 在 2026 年 10 月发布的《Optimizing Agent Reliability and Tool Calling Efficiency for Chip Design Using NVIDIA NeMo Gym》[11]进一步处理最终交付物的判分。双方为标准单元特征化 Agent 建立验证器，检查 Liberty 文件是否完整有效、单元与 PVT 条件是否齐全、时序和功耗数值是否合格，并识别复用或截断结果等行为。**其开发基准的综合评分从约 55% 提高到约 95%，说明工具描述、接口和评分器都会直接影响 Agent 的交付质量。**

新思科技的 DSO.ai 和楷登电子的 Cerebrus 则让算法在 EDA 流程中反复试验，围绕 PPA 寻找更好的方案。PPA 指功耗、性能和面积。新思科技在《2023 in Review: AI Takes Center Stage in the Eternal Quest for Innovation》[12]中宣布，DSO.ai 已支持首批 100 次商用流片。楷登电子的《Cadence Cerebrus AI-Based Solution Delivers Transformative Results on Next Generation Customer Designs》[13]同样**强调强化学习引擎、工具选项优化和 PPA 改进。**

![文章插图](/articles/2026-12-09-deepseek-eda-76c79dfb/images/06.jpg)

::: image-caption
图 6：新思科技汇总的 DSO.ai 客户案例结果，覆盖数据中心 CPU、消费级 GPU、通信 CPU、移动 CPU 和汽车 SoC。图中列出频率、功耗、漏电、收敛时间和团队投入等改进，例如消费级 GPU 案例标出功耗降低 12%、结果产出速度提高 5 倍，移动 CPU 案例标出频率提高 200 MHz、功耗降低 28%。这些数字来自不同客户、不同设计目标的厂商案例汇总，测试条件并不统一，适合观察 DSO.ai 的优化维度，不能直接当作产品之间的横向跑分。
:::

领域大模型擅长理解文本、代码和工程师意图，强化学习工具擅长在既定空间中搜索参数。**DeepSeek 与 Anthropic 的新岗位把需求理解、任务规划、工具使用、自动验证和奖励信号放进同一个训练过程，目标延伸到完整任务交付**。EDA 厂商已有的流程和验证积累不会因此失去价值，反而会成为 Agent 获取可靠反馈的基础设施。

## 五、自研芯片传闻与模型训练岗位需要分开

> 2026 年 7 月 7 日，路透社援引三位匿名知情人士报道称，DeepSeek 正在开发面向推理场景的 AI 芯片，**项目处于早期阶段，并在近几个月以非公开方式招聘芯片设计工程师**。路透社页面当前未能直接打开，相关转述经量子位《DeepSeek 秘密造芯！专攻推理，一年前已启动，招聘全程不公开》[14]与 IT 之家《消息称 DeepSeek 正在自研 AI 芯片：面向推理场景，减少依赖英伟达、华为》[15]交叉核对；截至报道发出时，DeepSeek 未回应置评请求。

这条报道和公开 JD 指向两个方向。**前者讨论自研推理芯片及芯片设计人员招聘，消息来自匿名知情人士；后者讨论大模型如何获得芯片设计能力，** 有公开岗位描述可查。两者可能产生协同，例如设计 Agent 可以服务内部芯片研发，真实芯片项目也能提供高价值任务，但目前没有公开材料证明它们属于同一个项目，也没有材料证明芯片数据策略岗位就是自研芯片团队的一部分。

::: block-1
把两件事直接合并，容易得到一个过度完整的叙事：:mdnice-highlight[DeepSeek 可能为了制造自己的芯片而招聘后端专家，再让这些专家提供训练数据]。公开 JD 只能支持后半句，匿名报道只涉及前半句，中间的因果连接仍待确认。
:::

## 六、专家数据路线仍有四道难关

- **第一道难关是合法且持续的数据来源**。高质量芯片任务依赖真实设计和专业工具，科学数据涉及合作机构与实验成果，机器人数据依赖采集设备。DeepSeek 等公司怎样取得使用权限，怎样保护知识产权和敏感信息，会决定专业数据能扩展到多大范围。
- **第二道难关是任务与环境的成本**。生成一段 EDA 脚本很快，完整工具流程可能要运行很久，还涉及商业软件授权和计算资源。真实生物实验和机器人测试的成本更高。Anthropic 在芯片岗位中单独列出 EDA 工具延迟优化，说明执行速度已经影响训练效率。任务规模、验证深度和数据产量之间需要做取舍。
- **第三道难关是评分失真**。代理奖励过度优化、仿真与现实差异、专家之间判断不一致，都会让训练信号偏离真实目标。解决办法不能只靠增加数据量，还要保留独立评测、失败案例审查和真实项目回归测试。
- **第四道难关是专家经验能否规模化**。资深工程师、科学家和安全专家的时间有限，把经验整理成任务、工具与标准也很慢。模型可以辅助合成数据，却仍需要专家检查合成任务是否真实、答案是否正确、评价是否完整。若缺少稳定复核，规模化也可能放大错误。

后续判断这项工作的进展，可以持续观察五类变化：是否拆出更细的专业岗位；是否公开任务集或评测；是否与行业企业、EDA 厂商、科研机构建立数据合作；是否展示真实工具流程中的成功率与成本；是否披露流片、实验或生产项目中的使用情况。招聘可以说明投入方向，无法代替产品能力的验收结果。

**从芯片到安全、游戏、机械，再到生命科学和机器人，模型公司正在把行业专家放进训练循环**。专家定义问题、搭建环境、提供示范、检查结果，模型则通过执行与反馈积累能力。数据工作由此从语料整理延伸到一整套专业训练系统。

::: block-1
DeepSeek 能否做好芯片设计 Agent，现在还没有答案。这份 JD 已经划出了一块具体位置：:mdnice-highlight[先把芯片工程师的经验变成可复现的任务、可执行的环境和可检查的结果，再谈模型独立完成设计。] 放在全球招聘中看，这也是**多家前沿模型公司正在共同补的一层能力。**
:::

::: related-title
**参考资料**
:::
[1] DeepSeek 官方招聘页：Agent 数据策略工程师（模型数据策略）: *https://talent.deepseek.com/*

[2] Agent 数据策略工程师完整岗位描述: *https://levelselect.io/jobs/cp-deepseek-a4ad8628-286e-4395-ac3e-b8117ac695c6*

[3] 《AI pioneer Fei-Fei Li: ‘I’m more concerned about the risks that are here and now’》: *https://hai.stanford.edu/news/ai-pioneer-fei-fei-li-im-more-concerned-about-risks-are-here-and-now*

[4] Research Engineer, Chip Design RL: *https://job-boards.greenhouse.io/anthropic/jobs/5459098008*

[5] Life Sciences Operator, External Research: *https://job-boards.greenhouse.io/anthropic/jobs/5490502008*

[6] Data Program Manager, Science: *https://openai.com/careers/data-program-manager-science-san-francisco/*

[7] Offensive Security Agent Engineer: *https://openai.com/careers/offensive-security-agent-engineer-remote-us/*

[8] 《Research Scientist, Human Data, Robotics, DeepMind》完整 JD 存档: *https://uk.talent.com/view?id=646393079228533266*

[9] 《NVIDIA Nemotron 3 Ultra Leads Open Models on Accuracy and Efficiency in Agentic RTL Coding》: *https://developer.nvidia.com/blog/nvidia-nemotron-3-ultra-leads-open-models-on-accuracy-and-efficiency-in-agentic-rtl-coding/*

[10] 《ACE-RTL》开源仓库: *https://github.com/NVlabs/ACE-RTL*

[11] 《Optimizing Agent Reliability and Tool Calling Efficiency for Chip Design Using NVIDIA NeMo Gym》: *https://developer.nvidia.com/blog/optimizing-agent-reliability-and-tool-calling-efficiency-for-chip-design-using-nvidia-nemo-gym/*

[12] 《2023 in Review: AI Takes Center Stage in the Eternal Quest for Innovation》: *https://www.synopsys.com/blogs/chip-design/semiconductor-industry-trends-2023.html*

[13] 《Cadence Cerebrus AI-Based Solution Delivers Transformative Results on Next Generation Customer Designs》: *https://www.design-reuse.com/news/12368-cadence-cerebrus-ai-based-solution-delivers-transformative-results-on-next-generation-customer-designs/*

[14] 《DeepSeek 秘密造芯！专攻推理，一年前已启动，招聘全程不公开》: *https://www.qbitai.com/2026/07/445883.html*

[15] 《消息称 DeepSeek 正在自研 AI 芯片：面向推理场景，减少依赖英伟达、华为》: *https://www.ithome.com/0/973/810.htm*

::: related-title
**相关推荐**
:::

::: related-links
- **[Cerebras CTO Sean Lie 深度访谈：推理的下一个前沿、Jalapeno 的真正看点、3D DRAM 堆叠、模型与芯片协同设计、芯片之外的战场](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906739&idx=1&sn=9f5d1eb21f3757c41f0f2c9185d0f3f1&scene=21#wechat_redirect)**
- **[颠覆传统 EDA 流程！AI 设计的 Redwood 芯片反向优化下一代硬件架构，能效超 Jetson 3.4 倍！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447905246&idx=1&sn=edf9b23c44cca0bcf127fd98bcff45b0&scene=21#wechat_redirect)**
- **[从 EDA 软件到硬件 RTL：NVIDIA 仓库级代码自进化智能体框架 HORIZON，重构大模型芯片设计演化范式](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447903526&idx=1&sn=52728aef42e16a67281889d8c21d54fe&scene=21#wechat_redirect)**
- **[NPU 设计的系统级艺术：权衡、适配与协同优化](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447897198&idx=1&sn=4013a7097a200009e9439429e7ea61b9&scene=21#wechat_redirect)**

:::
