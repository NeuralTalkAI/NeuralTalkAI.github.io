**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**DeepSeek Harness**、编程智能体、**Matriarc**、:mdnice-bold-italic[代码审查]、智能体团队协作

> 让一个模型写代码，再让另一个模型决定它是否完成，这种分工正在从一套具体工具扩展成编程智能体的常见设计。Humanize[1] 是这条路线中较早且影响较大的开源实践之一：它把计划、实现、审查和学习分开，默认让 Claude Code 实现、Codex 独立审查，并通过固定流程控制返工与交付。审查者来自另一家模型厂商，可以在新的上下文中检查代码，减少实现者带着原有思路自我确认的问题。

这套思路随后被移植到更多运行环境。dsh-humanize[2] 将 Humanize 的循环带入 DeepSeek Harness，由 DeepSeek V4 Flash Max 实现、Codex 审查。国产模型的组合中，也有人采用 DeepSeek 写代码、Kimi 找问题并做最终确认[3] 的分工。不同项目对计划约束、审查频率和交付权限的处理并不相同，共同点是把“生成”和“验收”交给两个相对独立的角色。

![文章插图](/articles/2026-11-19-deepseek-harness-1f4fabb8/images/01.jpg)

::: image-caption
图 1：Matriarc 插件项目名称来自虎鲸群的母系首领。图中的领航的虎鲸首领，以及随行鲸群，鲸群对应第二个智能体和 DSH 执行团队的分工。该形象作为项目原创，与代码一样采用 MIT 许可证。（图片来源：simveit/dsh-matriarc[4]）
:::

- **Matriarc: a second model plans and reviews the work of a DeepSeek Harness (dsh) session, through a DSH subagent plugin that runs another coding agent.**
- https://github.com/simveit/dsh-matriarc

::: related-title
**相关推荐**
:::

::: related-links
- **[跑掉四五千万人民币等值 Token 之后，两位英伟达工程师重新理解了 Agent：代码不是护城河，时间才是](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906785&idx=1&sn=28a960b4c341e8bf26543827b92694a9&scene=21#wechat_redirect)**
- **[MLSys 三赛道前三、奥赛四项满分背后大杀器：多智能体编码框架 Humanize 的"裁判工程"（Judgement Engineering）](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906854&idx=1&sn=9ef26460d72547889ed619ce42711323&scene=21#wechat_redirect)**
- **[MIT Han Lab 开源 Evolving Infra，将 Agent 推理延迟降低 4.1 倍](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908238&idx=1&sn=815788f7da0840577a9d65eb214f2918&scene=21#wechat_redirect)**

:::

> Matriarc（也可以说是鲸鱼大王）插件也沿用了这个方向。开源项目 simveit/dsh-matriarc[5] 是 DeepSeek Harness（下文简称 DSH）的第三方插件。**启用后，DSH 会话会在动手前把任务交给另一个编程智能体拆解，完成修改后再请它对照原始需求审查。** 项目把这个角色称为“领航员”：:mdnice-bold-italic[它提供路线和第二意见，具体修改仍由当前会话完成。它没有集成 Humanize，实现比完整的 Humanize 循环更轻]，主要保留任务前的规划和交付前的审查。

![文章插图](/articles/2026-11-19-deepseek-harness-1f4fabb8/images/02.jpg)

::: image-caption
图 2：项目工作流程。Matriarc 插件将一次任务分成规划、执行和审查三个阶段。规划发生在修改之前，审查发生在最终回答之前；如果审查要求调整，会话会完成修改并再次请求审查。开启 DSH 的智能体团队协作后，可以并行的子任务会交给队友，串行部分仍由当前会话处理。（图片来源：根据 Matriarc 工作原理[6] 重绘）
:::

项目的**设计重点是把计划和审查固定到工作流程里**。

- 规划结果包含子任务、依赖关系、涉及文件和完成条件；
- 审查结果则直接决定会话可以交付、需要返工，还是必须询问用户。

它还衔接了 DSH 的智能体团队协作，让能够并行的子任务分配给不同队友。项目目前处于 0.1.2 版本，采用 MIT 许可证，由独立开发者 simveit 维护，并非 DeepSeek 官方制作或认可的插件。

![文章插图](/articles/2026-11-19-deepseek-harness-1f4fabb8/images/03.jpg)

::: image-caption
表 1：本项目的审查结论。README 给出的三种审查结论构成了一个明确的状态机。PASS 只代表领航员阅读代码后认为完成标准已满足，会话仍需运行指定检查；ADJUST 会触发返工和下一轮审查；BLOCKED 则把技术方案之外的决定交还用户。审查轮数没有上限，但每多一轮都会增加等待时间。（数据来源：Matriarc README[7]）
:::

## 本文目录

- 一、给 DSH 增加了两次外部检查
- 二、计划把任务拆成可以验收的子任务
- 三、审查先看原始需求，再看计划和代码改动
- 四、安装只需一个包名，使用前还要准备领航员
- 五、一个文档修改任务怎样走完整个流程
- 六、适合较大任务，也要接受延迟与数据外发

![文章插图](/articles/2026-11-19-deepseek-harness-1f4fabb8/images/01.jpg)

## 一、给 DSH 增加了两次外部检查

> DSH 是 DeepSeek 开源的智能体运行环境，插件可以为其增加工具和界面能力。本项目安装后提供两个入口：模型菜单里的“启用 Matriarc”（鲸鱼首领）插件开关，以及 `/matriarc` 命令。开关按会话保存，默认关闭；只有根智能体可以看到它，派生出的子智能体和团队成员无法绕过这个分工自行调用领航员。

**这里的“领航员”也不是 Matriarc 插件内置的某个固定模型。它来自用户已经启用的 DSH 子智能体插件，可以是另一个编程智能体。** Matriarc 插件只负责调用 DSH 的子智能体服务，把请求、仓库状态和固定提示词送过去。因此，实际使用哪家模型、拥有哪些权限、如何登录，都由对应的子智能体插件决定。**安装多个提供方后，用户可以在菜单中选择领航员，也可以输入 `/matriarc on <领航员>` 指定。**

::: block-1
:mdnice-highlight[这种接法让模型分工保持灵活。用户可以让一个推理能力较强的模型规划，再让 DSH 当前会话执行；也可以换一个提供方做交叉审查。] 代价同样清楚：请求、Git 状态和代码 diff 会发送给第二家厂商，领航员通常还需要几分钟才能返回结果。
:::

## 二、计划把任务拆成可以验收的子任务

> 每项实际工作开始前，会话会以 `plan` 阶段调用 Matriarc 插件。插件发送三类信息：规划提示词、用户请求和仓库状态。用户请求会保留上一次成功规划以来的全部消息，避免“好的，开始吧”这类后续回复脱离上下文。仓库状态包含当前分支、提交和 `git status`，领航员随后可以从会话工作目录读取代码。

规划输出采用固定格式，主要包括：

- `APPROACH`：整体做法，以及选择这条路线的原因。
- `SHARED`：所有子任务都需要知道的文件路径、接口和项目约定。
- `S1`、`S2` 等子任务：目标、修改细节、前置依赖、涉及文件和完成条件。
- `DONE WHEN`：判断整个任务完成的测试命令或可观察行为。
- `OPEN`：没有安全默认值、必须阻塞等待用户决定的问题。

子任务数量由领航员决定，小任务可以只有一项。能够并行的任务应修改不同文件，降低多个智能体同时写入同一位置的冲突。**开启智能体团队协作后，规则要求会话先一次性启动所有可并行的队友，再处理剩余工作**；普通会话则按顺序执行。

计划之外，Matriarc 插件不会持续监督每一步。两次调用之间如何编码、运行哪些中间检查，仍由 DSH 会话决定。**这个插件约束的是任务的入口和出口**，没有接管完整的执行过程。

## 三、审查先看原始需求，再看计划和代码改动

> 文件发生修改后，会话必须在最终回答前以 `review` 阶段再次调用 Matriarc。领航员会收到制定计划时的原始请求、保存下来的完整计划，以及计划之后的 Git 状态和 diff。新增文件也会列出来，由领航员自行读取。需要覆盖多个仓库时，会话最多可以补充八个位于工作目录内的仓库。

**审查提示词要求先对照用户请求，再对照计划**。风格偏好和无关润色不应成为返工理由，因为每次 ADJUST 都会让用户多等一轮。领航员主要通过阅读 diff 和文件作出判断，测试由 DSH 会话运行；审查回复末尾必须列出会话交付前需要执行的检查。

::: block-1
PASS、ADJUST 和 BLOCKED 分别对应通过、返工和等待用户决定。

- 若领航员超时、没有空闲子智能体名额或提供方失效，插件会让会话自行继续；
- 审查未能完成时，会话还需要明确告知用户。

PASS 因而只能算作一次独立复核，不能被理解为代码正确性的证明。
:::

## 四、安装只需一个包名，使用前还要准备领航员

> 本项目要求 DSH 0.2.2-rc.3 或更高的 0.2.x 版本，会话目录中最好可用 Git。安装前还需要一个已启用并登录的子智能体插件，用来运行外部编程智能体。项目建议使用该插件的自动权限模式，让领航员能够读取网页并运行只读命令，但不建议直接跳过所有权限检查。

在 DSH 应用中，打开“插件”→“添加插件”，输入 `dsh-matriarc`，从 npm 官方源安装并启用即可。桌面端也可以使用命令行：

```
dsh plugin --profile desktop add dsh-matriarc
```

`dsh web` 用户将 profile 改成 `web`。希望安装仓库当前代码时，可以使用 `github:simveit/dsh-matriarc`。软件包附带预构建代码，正常安装不需要本地编译。

随后在一个 Git 仓库中打开会话，通过模型菜单或下面的命令开启：

```
/matriarc on
```

开启智能体团队协作后，较大任务中的并行子任务会分给队友。项目还建议使用“标准模式”Agent 预设：PTC 模式会在代码运行中调用本插件，而 DSH 默认的代码运行时限可能先于领航员返回，当前不建议两者一起使用。

## 五、一个文档修改任务怎样走完整个流程

> README 给出了完整的操作步骤，但没有提供具体任务实录或性能对比。**下面用一个假设场景说明它的工作方式**，实际计划和审查结论取决于所选模型与仓库内容。

假设用户对 DSH 会话说：“给这个 TypeScript 工具补充 `--version` 参数，输出 package.json 中的版本；更新 README，并添加命令行测试。不要改动其他参数的行为。”

领航员首先读取入口文件、测试结构和 package.json，可能给出两个子任务：S1 修改命令行入口并添加版本读取逻辑，S2 更新文档和测试；如果两者会修改同一测试配置，就应标明依赖并串行执行。`DONE WHEN` 可以写成运行命令后显示的版本与 package.json 一致，同时现有测试全部通过。

DSH 会话随后修改代码并运行检查。审查阶段，领航员会检查 diff 是否覆盖参数解析、文档和测试，是否误改了其他参数。

- 若发现 `--version` 与其他参数组合时行为不清，而原需求没有约定，它可以返回 BLOCKED；
- 若只是漏了测试，则返回 ADJUST，会话补齐后再次审查。

最终 PASS 后，会话运行领航员列出的检查，再向用户报告修改和审查结果。

::: block-1
:mdnice-highlight[这个例子的收益是多了一次计划校准和独立复查，尤其适合需求较长、涉及多个文件、能够拆成并行工作的任务。] README 没有公布准确率、token 成本或开发提速数据，因此暂时不能据此宣称它能减少多少错误。只改一行代码时，数分钟的规划开销很可能得不偿失，作者也建议先关闭 Matriarc。
:::

## 六、适合较大任务，也要接受延迟与数据外发

> Matriarc 这个插件**最值得尝试的场景，是子任务边界清楚、完成条件可以验证、又希望引入第二个模型复核的编码工作。团队协作与计划格式天然契合**：依赖关系决定执行顺序，`touches` 提前标出写入范围，`done when` 给每项工作留下验收标准。

使用前还有几项实际限制。

- 领航员看不到完整会话对话，只接收用户消息和仓库，所以链接、报错与约束应写进用户消息或仓库文件；
- 计划之后才发送的新消息不会进入本轮审查。
- 无关改动应先提交或 stash，避免 diff 混入其他工作。每次领航员调用最长 30 分钟，同一会话不能并发运行两次调用。

安全方面，插件关闭了读取 Git 时可能触发程序执行的仓库钩子、外部 diff、过滤器和网络传输等途径，但领航员本身的文件写入限制主要依赖提示词和提供方权限。启用跳过权限检查的模式后，它仍可能修改文件。代码、用户消息乃至未忽略文件中的密钥都可能发送给第二家厂商，选择提供方前需要把这些因素算进去。

::: block-1
:mdnice-highlight[Matriarc 插件的思路很朴素：把“先想明白再动手”和“交付前换一双眼睛看看”写成工具必须经过的流程。它是否值得常驻，取决于任务规模、审查模型质量，以及用户愿不愿意用额外延迟和费用换取这次复核]。项目目前不接受 Pull Request，使用问题和改进想法可以提交到 dsh-matriarc Issues[8]。
:::

::: related-title
**参考资料**
:::
[1] Humanize: *https://arxiv.org/html/2610.08900v2*

[2] dsh-humanize: *https://github.com/dsh-external/dsh-humanize*

[3] DeepSeek 写代码、Kimi 找问题并做最终确认: *https://juejin.cn/post/7668608790368288803*

[4] simveit/dsh-matriarc: *https://github.com/simveit/dsh-matriarc/blob/master/docs/assets/mascot.svg*

[5] 开源项目 simveit/dsh-matriarc: *https://github.com/simveit/dsh-matriarc*

[6] Matriarc 工作原理: *https://github.com/simveit/dsh-matriarc#工作原理*

[7] Matriarc README: *https://github.com/simveit/dsh-matriarc#审查*

[8] dsh-matriarc Issues: *https://github.com/simveit/dsh-matriarc/issues*

::: related-title
**相关推荐**
:::

::: related-links
- **[KDA²：Kernel Design Agents 优化 Kimi Delta Attention](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906834&idx=1&sn=53fcb953cfd29bf2cffbb8d2631ba4b5&scene=21#wechat_redirect)**
- **[陈天奇领衔 MLC 社区推出 TIRx Harness：面向智能体 GPU 编程的开源编译支撑框架（Compiler Harness）](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906450&idx=1&sn=9620af3802c9d3536f08680baf337cf1&scene=21#wechat_redirect)**
- **[NVIDIA 开源 SoL-Pi 用递归自进化把 Agent Harness 成本压低 50%–54%](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447905961&idx=1&sn=9ca43c638ab7ca5cc429ae6b076a9173&scene=21#wechat_redirect)**
- **[JIT-Agent：重新定义 Agent 能力边界，Harness 智能成为第三增长曲线](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447905032&idx=1&sn=c6ec05be0a2f7040510364185f40ae43&scene=21#wechat_redirect)**

:::
