**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**OpenVoice**、:mdnice-bold-italic[Qwen3-ASR]、**vLLM Metal**、本地语音输入、MCP

> 在邮件里轻按左 Option，说完一句，停顿后，整理好的文字就出现在光标处。左 Command 会把每句话翻译成目标语言并粘贴译文；左 Control 则打开 Agent 窗口，用语音提问、看文字回答，还可以继续追问。当前问答不会开口朗读，也不会把回答粘贴到其他应用。

ThinkFlowLab 的 OpenVoice[1] 正在把这套交互做成本地 Mac 应用。它和 MyShell 的同名语音克隆项目没有关系，采用 Apache-2.0 许可证。

![文章插图](/articles/2026-12-11-openvoice-mac-vllm-win-b60319d9/images/01.jpg)

- **开源语音输入法与语音精灵，Powered by vLLM/vLLM-Omni。**
- 开源代码：https://github.com/ThinkFlowLab/OpenVoice
- **想马上试用**，下载 0.1.158 macOS 预发布版：https://github.com/ThinkFlowLab/OpenVoice/releases/tag/macos-v0.1.158
- 要求：macOS 15 及以上、16 GB 内存。首次使用：在“模型”页下载 7 GB 基础模型，快速语音模型可另行安装。注：该版本尚未完成 Apple 公证，首次打开需在“系统设置 → 隐私与安全性”中选择“仍要打开”。

::: related-title
**相关推荐**
:::

::: related-links
- **[MiniMax-H3-Image 模型近 100G，4G 内存 + 2G 显存能跑 BF16 全精度，N卡、A卡、Intel和Mac 都能用！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908467&idx=1&sn=42d1a22377b5d88ef2f35fd68723e5d8&scene=21#wechat_redirect)**
- **[现在，48GB Mac 也能运行 122B 模型！腾讯优图 Palm-Infra：用图执行、W4 量化与 SSD 专家缓存，重写端侧大模型推理边界](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447903951&idx=1&sn=bfd72198361820fa5a2655a4ea3d32e8&scene=21#wechat_redirect)**
- **[Mac 跑大模型还能再快 56%？BaseRT 揭开 Apple Silicon 被低估的推理天花板](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447903934&idx=1&sn=6fc8ce61bb96dbf9cfeaf99bdfe37c8d&scene=21#wechat_redirect)**

:::

> 下面这段官方演示可以看到浮窗草稿、停顿后的文字写入，以及翻译和 Agent 问答的实际界面。

*OpenVoice 官方演示短片，很有趣😉。*

下载版可直接体验听写清理、翻译、Agent 文字问答、个人词库和模型下载，也可以手动开启本地历史。Host 已有总结接口，Mac 客户端尚无独立总结模式；笔记检索需要配置文件夹和本地向量服务；客户端能显示工具确认，但标准安装默认没有启用 MCP 或联网工具。功能差距跟踪[2]列出了这些边界。

> 看完使用过程，再往前追一步：刚才这句话，在 Mac 上经历了哪些处理？

![文章插图](/articles/2026-12-11-openvoice-mac-vllm-win-b60319d9/images/02.jpg)

::: image-caption
图 1 | OpenVoice 架构。OpenVoice 把系统分成端侧、Personal Host 和推理服务。端侧处理麦克风、快捷键、浮窗与文字写入；Personal Host 是本机的 Agent 运行时，依次管理语音处理、上下文与记忆、Agent 编排。
:::

上图 1 中的“云端接口按处理阶段单独授权”属于项目设计，当前公开版尚无可供用户配置的逐阶段云服务入口。TTS、跨设备接力和部分会议能力也属于后续阶段。

![文章插图](/articles/2026-12-11-openvoice-mac-vllm-win-b60319d9/images/03.jpg)

::: image-caption
图 2 | OpenVoice 模型流程
:::

语音和内容走两条入口。语音经过音频前端和流式 ASR 后，再分去听写、翻译等任务；已经获准读取的文章、新闻等内容，则可在后续“说”阶段进入摘要和语音合成流程。当前主体集中在上方的“听”，会议、插话与定时播报展示了项目准备扩展的方向。

## 本文目录

- 一、一句话怎样从麦克风走到光标处
- 二、Qwen3-ASR 负责听写，4B 文本模型只在需要时出手
- 三、项目自测：快速模式少等约 105 ms，混合录音错误率略有上升
- 四、进阶玩法：让语音助手用上笔记和工具
  - 本地笔记：参与问答，也给后续听写补充术语
  - MCP 工具：只读可以直接运行，改变状态需要先确认
- 五、本版 Mac 应用使用 vLLM Metal，模型仍需另行下载
- 六、可以用一句自我更正，试试识别和清理分别做了什么

![文章插图](/articles/2026-12-11-openvoice-mac-vllm-win-b60319d9/images/01.jpg)

## 一、一句话怎样从麦克风走到光标处

> OpenVoice 的 macOS 客户端是一个 SwiftUI 菜单栏应用。麦克风采集到的连续音频，通过本机 `/v1/listen` WebSocket 传给 Personal Host，后者监听 `127.0.0.1:8765`。应用还需要输入监控和辅助功能权限，分别用于识别全局快捷键和把文字写入其他应用。

Host 先判断用户哪里在说话、哪里已经停顿。语音会话文档[3]显示，连续听写使用 Silero VAD。VAD 是语音活动检测，每 32 毫秒处理一个音频块，把停顿切成句子。Host 大约每积累 0.6 秒新语音，会在上一次草稿识别完成后尝试更新；浮窗实际出现新文字的时间，还取决于识别速度。为了避免音频无限堆积，Host 最多让四段完整语句排队，超过后便暂停读取音频流。

::: block-1
一句话被切分后，Qwen3-ASR 先完成识别。只有文本里出现口头禅、重复、自我更正、词库别名或明确风格要求时，Host 才按需调用文本模型清理。处理结果返回客户端，再由客户端把 `text` 写入光标处。用户说话时，下一句的草稿识别可以与上一句的后续处理并行。
:::

Host 还保留 `raw`，即识别模型听到的原文；`text` 则保存清理、翻译或回答后的结果。后续模型失败、输出被截断或改写检查没有通过时，Host 会退回原文。不过，Host 的返回值与客户端最终写进输入框的内容要分开看。例如翻译失败时，浮窗会显示听到的原文，客户端不会把它当作译文粘贴。

这个设计对应语音输入里一个实际风险：识别错尚可修改，模型悄悄改掉数字、否定或问题，用户可能直到发送后才发现。**保留原文和失败提示，给客户端留出了处理空间。**

## 二、Qwen3-ASR 负责听写，4B 文本模型只在需要时出手

> **当前默认语音模型是 Qwen3-ASR-1.7B。** ASR 即自动语音识别，输入音频，输出文字。OpenVoice 提供准确和快速两条路径，快速路径保留官方语音模型的音频编码器，:mdnice-bold-italic[只把 decoder 量化成 4bit，以避开社区整模量化版本与 vllm-metal 权重布局不兼容的问题]。这里的 decoder 是模型中逐步生成文字的部分，4bit 量化则用更低精度的数字保存权重，换取更低的内存占用和更快的运行速度。

识别之后，项目先过滤咳嗽、喷嚏、声音标签，以及只有“嗯”“呃”的整段无效语句。个人词库会作为识别上下文送进去，帮助模型处理名字、术语和缩写。

**接下来的口语清理由 Qwen3-4B-Instruct 4bit 负责**。Qwen3-ASR 本身已经会加标点和处理大小写，Host 因此先判断这句话有没有需要清理的内容。:mdnice-bold-italic[项目文档称，大约 30% 的语句需要进入清理模型，其余语句可少等约 190 毫秒。]

清理结果还要过一道检查。模型如果把用户口述的问题直接答了，或者改得离原文太远，结果会被丢弃。Host 的总结接口也采用类似限制：输出必须完整结束、比原文短、语言一致，而且不能出现原文没有的数字，否则返回原始转写并附上失败提示。当前 Mac 客户端没有独立总结入口，不能把这项 Host 能力写成下载后即可点击使用的功能。

这些检查无法证明清理效果已经稳定，却能看出项目在处理一个很实际的问题：小模型可以参与文字整理，但最终写入应用的文本需要保留回退路径。

## 三、项目自测：快速模式少等约 105 ms，混合录音错误率略有上升

> OpenVoice 的 ASR Pipeline 文档[4]给出了一组速度与精度对照。在 M1 Max、32 GB 内存、模型已加载的条件下，快速模式把 Host 请求的**中位耗时从准确模式的 320 ms 降到 215 ms**；在另一组中英混合录音测试中，**MER 从 7.98% 升到 8.86%。** MER 统计中英混合文本的识别错误，数值越低越好。

这里的耗时只覆盖 Host 请求，不含停顿检测和客户端粘贴，也不能理解为从开口到落字的完整时间。准确率评测使用 320 段 ASCEND 真实录音，与延迟测试分开统计。

![文章插图](/articles/2026-12-11-openvoice-mac-vllm-win-b60319d9/images/04.jpg)

::: image-caption
图 3 | OpenVoice 项目自测结果
:::

图中还列出了 P90 延迟、英文 WER、中文 CER 和 Whisper large-v3 对照。P90 表示 90% 的请求不超过对应数值，WER 统计英文词错误，CER 统计中文字符错误。这些数字都来自项目自己的测试。

## 四、进阶玩法：让语音助手用上笔记和工具

> 笔记检索和 MCP 工具都需要额外配置。前者要指定本地笔记目录并启动向量服务；后者要配置 MCP 服务。标准安装默认没有启用它们，也没有开启天气和网页查询。**配置之后，两个最值得关注的问题是：哪些服务可以接收笔记相关内容，哪些工具调用需要用户确认。**

### 本地笔记：参与问答，也给后续听写补充术语

OpenVoice 的本地知识库文档[5]显示，目前主要支持 Markdown 和文本笔记。用户要在配置文件中明确写出允许读取的文件夹。**Host 会跳过隐藏文件和符号链接，按标题与段落切分文本，再用 Qwen3-Embedding-0.6B 生成向量**。向量可以理解为把一段文字转换成便于计算相似度的数字列表，检索时用这些数字找出与当前问题相近的笔记。

问答模式最多取四段达到分数阈值的笔记放进请求。笔记参与回答后，内置天气和网页查询会停用；MCP 服务也只有显式设置 `notes: true` 才能获得这类请求，避免私人笔记随工具参数离开本机。即使追问的历史中仍含有基于笔记生成的回答，Host 也会继续限制联网工具。

**笔记还会反向帮助听写** （:mdnice-bold-italic[这个功能很给力呀] 😄）。一次语句处理完成后，系统在后台查找相关笔记，把其中的人名和术语补进后续识别上下文，用户不需要为了一次检索停下说话。项目在一次测试中观察到，第一次被听成“OpenJin”的名称，从后续语句开始识别为“openJiuwen”。

### MCP 工具：只读可以直接运行，改变状态需要先确认

MCP 是一套把外部工具介绍给模型的协议，例如查询时间、打开网址、运行快捷指令或创建提醒事项。用户完成配置后，Agent 才能调用这些服务；Mac 客户端已经能显示需要确认的工具操作。

OpenVoice 把工具分成只读和会改变状态两类。只读工具可以直接运行，其他工具需要先得到确认；用户可以点击允许，也可以在当前语音会话里回答“是”或“否”。等待 60 秒没有答案，操作自动拒绝。语音回答只绑定当时等待确认的操作，后续新问题不会顺带放行旧操作。

这里仍有一个需要写清楚的边界：默认 `auto` 配置会信任 MCP 服务给出的 `readOnlyHint` 标记。如果服务把有副作用的工具错标成只读，Host 可能不再询问。对不完全信任的服务，用户应把 `confirm` 设成 `always`，让所有调用都先确认。项目自身的 MCP 文档[6]也明确提示了这一点。

## 五、本版 Mac 应用使用 vLLM Metal，模型仍需另行下载

> 本版 Mac 应用内置 vLLM 与 vllm-metal，在本机运行“听”阶段的模型。vllm-metal 是 vLLM 面向 Apple Metal 的插件，底层使用 MLX。vLLM-Omni 列在后续运行时规划中，用于“听”的后续版本以及语音输出和全双工阶段。

最短安装路径如下：

1. 准备 Apple Silicon Mac、macOS 15 及以上系统；项目列出的内存要求为 16 GB。
2. 下载 DMG，把 OpenVoice 拖入“应用程序”。App 安装后约 2.5 GB，已内置 Host 和模型运行时。
3. 首次打开时按提示允许麦克风、输入监控和辅助功能；在“模型”页下载约 4.7 GB 的 ASR 模型和 2.3 GB 的文本模型。
4. 如需快速转写，再安装约 2.1 GB 的快速语音模型。它由本机生成，项目给出的安装时间约一分钟。

因此，装好 DMG 后还需要下载模型才能开始听写。每次启动也会把模型加载进内存，项目称最多可能需要一分钟。

模型运行文档[7]还给出了两组不同口径的内存测量：准确语音模型、4bit 文本模型和可选服务同时运行时，整套 Listen 配置的内存峰值接近 11 GB；把 ASR 进程可复用的 MLX 缓存限制到 128 MiB 后，另一项测试中的峰值从 12 GB 降到 5.9 GB，320 段录音的转写结果保持一致。5.9 GB 不能理解为整套应用的稳定占用。系统内存不足时，闲置后的请求可能因为重新调入权重而等待 6 ～ 10 秒。

**Windows、HarmonyOS 和移动端仍在后续计划中** （:mdnice-bold-italic[期待尽快上线(✧∀✧)！]），完整会议、TTS、多模态与全双工对话也尚未进入当前主线。

## 六、可以用一句自我更正，试试识别和清理分别做了什么

> OpenVoice 在一周内从产品文档推进到 macOS 客户端、Host、模型服务与公开预发布安装包。接下来更值得验证的是连续使用表现：在 16 GB Mac 上，首次加载和闲置后首句要等多久？中英混说时，人名和术语能否稳定写对？清理会不会改掉否定、数字或自我更正？

安装后可以做个小实验，试着说：

::: block-1
周二下午三点，不对，周三下午三点开会。
:::

先看看浮窗里先后出现了什么，再看停顿后最终写入的日期和时间。前半句检验语音识别有没有听清，后半句则观察文本模型有没有理解“不对”是在纠正前文，最后有没有只保留“周三下午三点”。**这个小实验也对应了 OpenVoice 当前最关键的一条链路：先尽量听准，再在需要时整理，同时给失败结果保留回退路径。**

本文对照公开预发布版 0.1.158[8] 与 2026 年 12 月 9 日的 `main` 文档[9]，性能数字来自项目自测。

::: related-title
**参考资料**
:::
[1] OpenVoice: *https://github.com/ThinkFlowLab/OpenVoice*

[2] 功能差距跟踪: *https://github.com/ThinkFlowLab/OpenVoice/issues/166*

[3] 语音会话文档: *https://github.com/ThinkFlowLab/OpenVoice/blob/main/docs/subsystems/voice-sessions.md*

[4] ASR Pipeline 文档: *https://github.com/ThinkFlowLab/OpenVoice/blob/main/docs/subsystems/asr-pipeline.md*

[5] 本地知识库文档: *https://github.com/ThinkFlowLab/OpenVoice/blob/main/docs/subsystems/knowledge-base.md*

[6] MCP 文档: *https://github.com/ThinkFlowLab/OpenVoice/blob/main/docs/subsystems/mcp-tools.md*

[7] 模型运行文档: *https://github.com/ThinkFlowLab/OpenVoice/blob/main/docs/subsystems/model-workers.md*

[8] 0.1.158: *https://github.com/ThinkFlowLab/OpenVoice/releases/tag/macos-v0.1.158*

[9] `main` 文档: *https://github.com/ThinkFlowLab/OpenVoice/tree/02036fe*

::: related-title
**相关推荐**
:::

::: related-links
- **[466 token/s 之外，MNN-Pocket-0.3B 的真实端侧性能与小模型设计工程取舍](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907807&idx=1&sn=54f0e243bd4f27e949482822a0411d4b&scene=21#wechat_redirect)**
- **[国产 GPU 与端侧芯片的晶圆代工依赖及本轮台积电限制影响](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447909160&idx=1&sn=47e6e6d6c7b8aeb993aef4c20b5ea355&scene=21#wechat_redirect)**
- **[为模型定制推理引擎，正在变成端侧推理的标配打法！田渊栋新公司发布 rec 推理引擎与 40B 编码模型，性能 1.4–2.6 倍于 llama.cpp](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907264&idx=1&sn=0bfc467fb17ecb67aee85ac91f975656&scene=21#wechat_redirect)**

:::
