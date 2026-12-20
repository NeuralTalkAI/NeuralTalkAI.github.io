**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：韩松、**MIT HAN Lab**、AI Infra、**模型压缩**、:mdnice-bold-italic[推理优化]

此前，我们推送过不少与 MIT HAN Lab 有关的研究工作和开源项目，比方随便抽了三条：

[模型量化也被 Agent 干碎了，Song Han团队的 QDA 来了。。。](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908610&idx=1&sn=550dde00d5ea4f698fc8d2659378bd99&scene=21#wechat_redirect)

[突破NVFP4量化性能瓶颈！MIT与NVIDIA提出Four Over Six开源方案：近BF16困惑度与2%推理开销兼得！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447895052&idx=1&sn=7bd638a89f18e3a5c66c5bf67cc22aeb&scene=21#wechat_redirect)

[MLSys 三赛道前三、奥赛四项满分背后大杀器：多智能体编码框架 Humanize 的"裁判工程"（Judgement Engineering）](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906854&idx=1&sn=9ef26460d72547889ed619ce42711323&scene=21#wechat_redirect)

这些项目覆盖模型压缩、量化、推理加速和高效部署，也是观察 AI Infra 技术演进的一组重要样本。今天，我们把视线从论文和代码移向背后的人与公司，梳理韩松本人、实验室校友及相关研究者参与的六家创业公司，看看这些研究如何变成产品，又如何走向平台收购或独立经营。

> 韩松的研究经历很容易被压缩成几个关键词：模型压缩、量化、稀疏计算、神经架构搜索。把这些关键词与 DeePhi、OmniML、Eigen AI、Inco AI、Nunchux AI、SkyPilot 放在一起，会看到一条更完整的工程路径：**先让模型适应真实芯片，再把这种能力封装成客户可以调用的产品，最后继续向上管理分散在不同云和集群里的算力。**

这条路径上既有韩松本人创办的公司，也有学生、博士后和实验室校友创办的公司。**下面的图谱先给出人物与公司的全貌，正文再沿技术、产品和商业模式逐层展开。**

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/01.jpg)

::: image-caption
图 1 ｜韩松、HAN Lab 与六家核心创业公司的关系总览。左侧为韩松直接联合创办的公司，右侧为实验室博士、博士后和研究校友参与创办的公司。吴章昊曾在 HAN Lab 任研究助理，之后在 UC Berkeley 读博，SkyPilot 的技术源自 Berkeley，图中用虚线区分这段经历。Di Jin 和 Jun-Yan Zhu 不按 HAN Lab 学生处理。无问芯穹与正行创新属于 DeePhi 早期合伙人的后续创业，另列在左侧。人物关系依据 HAN Lab 团队页[1]、吴章昊个人主页[2]及各公司官网。注：学术谱系不代表股权、任职或知识产权授权。
:::

## 写在前面：六家公司，一条逐渐延长的工程链

> 韩松的技术主线有很强连续性。Deep Compression 和 EIE 处理压缩模型与稀疏硬件，ProxylessNAS 和 MCUNet 把硬件约束引入模型设计，SmoothQuant、AWQ、QServe、SVDQuant 则面向大语言模型和扩散模型。**研究对象一直在变，核心问题始终稳定：算力、显存、带宽和能耗有限，模型怎样才能跑得动、跑得快，同时守住精度。**

六家公司把这条研究主线接到了不同的产品接口上。DeePhi 交付 FPGA 推理方案，OmniML 交付自动化模型部署平台，Eigen AI 组合数据、后训练和托管推理，Inco AI 用 Agent 持续优化模型与芯片的适配，Nunchux AI 面向图像、视频和 world model 提供优化器、引擎与模型 API，最新演示又把同一优化栈延伸到笔记本和机器人端侧。SkyPilot 再向上走一层，统一管理跨云、跨集群和不同加速器上的训练与推理任务。**客户买到的也不再只是一个压缩后的模型文件，还包括编译、kernel、训练后处理、在线服务、本地部署、持续运维和算力治理。**

其中，DeePhi 和 OmniML 是韩松直接参与联合创办的公司；Eigen AI、Inco AI、Nunchux AI 属于实验室校友创业；SkyPilot 联合创始人兼 CTO 吴章昊曾在 HAN Lab 任研究助理，随后在 UC Berkeley 读博并参与创建 SkyPilot。DeePhi 于 2018 年进入 Xilinx，OmniML 于 2023 年进入 NVIDIA，Eigen AI 于 2026 年进入 Nebius。:mdnice-bold-italic[三次退出为这条技术路线提供了产业验证，也留下一个值得继续观察的问题：当模型优化能力进入大平台之后，独立公司的空间会落在哪里。]

::: block-1
Inco AI、Nunchux AI 和 SkyPilot 正处在这个阶段。:mdnice-bold-italic[它们需要证明的不只是论文加速比，还包括跨模型适配、生成质量、GPU 利用率、客户续费和单位经济性。 理解这些新问题，需要先回到韩松早期研究中已经形成的工程方法。]
:::

*资料更新至 2026 年 12 月 19 日。论文实验、公司自报数据与第三方验证在正文中分别标明。*

## 本文目录

- 写在前面：六家公司，一条逐渐延长的工程链
- 一、韩松的研究起点：让算法正视硬件约束
- 二、从论文到推理系统：技术栈怎样逐层落地
  - 2.1 SmoothQuant 与 AWQ：量化开始进入通用软件栈
  - 2.2 QServe：低比特收益要经过 serving 系统兑现
  - 2.3 StreamingLLM：长上下文首先也是缓存问题
  - 2.4 SVDQuant 与 Nunchaku：把低比特推理带进扩散模型
- 三、六家公司，分别接住了技术链的哪一段
- 四、从 FPGA 到跨云控制平面：六次产品化实践
  - 4.1 DeePhi：压缩算法最终要成为一套推理系统
  - 4.2 OmniML：把硬件感知模型设计交给平台自动完成
  - 4.3 Eigen AI：把数据、后训练与托管推理连成一体
  - 4.4 Inco AI：让 Agent 接手持续推理优化
  - 4.5 Nunchux AI：多模态推理需要另一套优化组合
  - 4.6 SkyPilot：优化单个工作负载之后，还要统一分散算力
- 五、公司背后的人：学术谱系怎样延伸成创业团队
- 六、客户到底在买什么：六种商业模式的差别
- 七、这条创业脉络里的五个工程与商业判断
  - 7.1 真正可复用的能力是完整工程链
  - 7.2 NVIDIA 是技术扩散与人才流动的核心节点
  - 7.3 后训练与推理正在合并
  - 7.4 论文性能只是生产验证的起点
  - 7.5 平台收购与独立服务会长期并存
- 八、结语：硬件约束没有消失，只是换了形态

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/02.jpg)

## 一、韩松的研究起点：让算法正视硬件约束

> 韩松在 MIT HAN Lab 的个人介绍[3]中列出的身份是 MIT EECS 终身副教授，NVIDIA Research 的个人页面[4]则显示他同时担任研究总监并领导 Efficient AI 团队。他本科就读于清华大学微电子专业，随后在斯坦福大学取得电机工程硕士和博士学位，博士导师为 Bill Dally；MIT MTL 在 2018 年的介绍[5]还记录了他于当年 7 月 1 日加入 MIT EECS 的时间。

他的早期代表工作 Deep Compression[6] 将剪枝、量化和霍夫曼编码串联起来。其论文报告 AlexNet 从 240 MB 压缩到 6.9 MB，VGG-16 从 552 MB 压缩到 11.3 MB，分别对应 35 倍和 49 倍的模型体积缩减，并在论文实验设置下保持准确率。这项成果后来入选 ICLR 2016 官方档案记录的最佳论文[7]。

压缩后的模型仍要执行。EIE[8] 接着把权重稀疏、激活稀疏和权重共享映射到专用推理硬件，减少无效计算与访存。**这两项工作放在一起，已经具备后来 HAN Lab 研究的基本形状：算法改动、数据表示、存储访问和执行硬件需要一起设计。**

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/03.jpg)

::: image-caption
图 2 ｜韩松从模型压缩到推理服务研究与相关公司的发展时间线。DeePhi 的创业发生在韩松加入 MIT 之前；OmniML 将硬件感知模型优化平台化；2024 年以后，校友公司的方向进一步延伸到后训练、多模态推理和 Agent 驱动优化。SkyPilot 于 2026 年发布商业化平台，将讨论带到跨云算力调度。无问芯穹和正行创新属于 DeePhi 早期合伙人的后续创业，与六家核心公司分开标注。
:::

::: block-1
这条时间线也解释了为什么相关公司很少停留在单一算法授权。:mdnice-highlight[模型变小只是第一步，真正部署还要穿过编译器、内核、内存系统和运行时。HAN Lab 后续的研究版图，正是沿这条执行链向下展开。]
:::

## 二、从论文到推理系统：技术栈怎样逐层落地

> HAN Lab 官网[9]列出的方向包括高效模型、模型压缩、神经架构搜索、TinyML、大模型与生成模型推理等。**从部署角度看，这些工作可以放进四个相互衔接的层级。** 其中，SkyPilot 又补上资源调度与治理层，但它源自 UC Berkeley，还不能归为 HAN Lab 自有技术。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/04.jpg)

::: image-caption
图 3 ｜相关技术与产品落地的对应关系。上层改动模型表示和结构，中间负责 kernel、执行与服务，底层继续处理跨云、跨集群和异构加速器。实际产品往往同时跨越多层，单项算法很难独立完成交付。SkyPilot 放在这里用于说明产品链的延伸，其技术归属仍是 UC Berkeley Sky Computing Lab。
:::

### 2.1 SmoothQuant 与 AWQ：量化开始进入通用软件栈

> 大模型时代，权重、激活和 KV cache 同时成为约束。SmoothQuant[10] 面向 W8A8 后训练量化，通过数学等价变换将激活中的部分量化难度迁移到权重，缓解逐通道异常值带来的误差。AWQ[11] 则强调保护对模型输出更重要的权重通道，以低比特权重量化兼顾模型质量与推理效率，并获得 MLSys 2024 最佳论文。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/05.jpg)

::: image-caption
图 4 ｜ SmoothQuant 的核心变换。论文按平滑因子重新缩放激活与权重，将部分量化难度从激活迁移到权重；运行时激活不再需要额外缩放。图片为 SmoothQuant 原论文[12]图 5。
:::

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/06.jpg)

::: image-caption
图 5 ｜ AWQ 的显著权重保护方法。左侧是直接量化，中间将少量显著权重保留为 FP16，右侧通过逐通道缩放达到相近的误差控制，同时保持硬件友好的低比特格式。图片为 AWQ 原论文[13]图 2。
:::

> 两项工作的影响力还体现在软件生态。

- AWQ 项目页列出 TensorRT-LLM、AMD、Google Vertex AI、Amazon SageMaker、Intel Neural Compressor、vLLM、Hugging Face TGI、LMDeploy 等采用；
- SmoothQuant 项目页另列出 TensorRT-LLM、AMD、Amazon SageMaker 等。

NVIDIA NeMo 量化文档[14]也独立确认了 INT8 SmoothQuant 和 INT4 AWQ 支持。进入通用框架后，算法才有机会成为工程师日常可调用的基础设施。

### 2.2 QServe：低比特收益要经过 serving 系统兑现

> 量化并不自动带来端到端加速。QServe[15] 将 W4A8KV4 量化与 GPU serving 系统协同设计，处理低比特计算、反量化、内存访问和调度之间的配合。

其项目报告，在输入 1024 token、输出 512 token、关闭 in-flight batching 等设置下，Llama-3-8B 吞吐达到 TensorRT-LLM 的 1.2—1.4 倍，Qwen1.5-72B 达到 2.4—3.5 倍；约 3 倍成本节约来自特定 L40S 与 A100 配置比较。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/07.jpg)

::: image-caption
图 6 ｜ QServe[16] 的 W4A8KV4 精度映射，在一个 LLM block 内的精度分配。GEMM 接收 W4A8 输入并输出 FP16，KV cache 使用 INT4，归一化和激活层同时承担激活量化。
:::

### 2.3 StreamingLLM：长上下文首先也是缓存问题

> StreamingLLM[17] 利用 attention sink 现象保留初始 token 的 KV 状态，使有限上下文窗口训练的模型能够处理持续流式输入。它解决的是流式部署中的缓存与稳定性问题，不能简化成“无损支持无限上下文”。这类工作把研究问题进一步推向在线服务：模型能力之外，还要处理状态保存、窗口调度和持续运行。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/08.jpg)

::: image-caption
图 7 ｜ StreamingLLM[18] 与既有注意力方法（稠密注意力、窗口注意力和滑动窗口重计算）的差别。它保留少量初始 token 作为 attention sink，同时保留最近 token 的 KV cache，以稳定持续流式输入。
:::

### 2.4 SVDQuant 与 Nunchaku：把低比特推理带进扩散模型

> 扩散模型同样面临异常值和低比特误差。SVDQuant 用高精度低秩分支吸收权重和激活中的异常值，再将主要计算放入低比特分支；Nunchaku 将低秩与低比特分支融合进内核，降低额外访存。Nunchaku 官方仓库[19]将 SVDQuant 标为 ICLR 2025 Spotlight，并报告 SVDQuant 可将 12B FLUX.1-dev 的模型体积缩减约 3.6 倍；显存占用和端到端加速另有测试口径，不能沿用这个数字。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/09.jpg)

::: image-caption
图 8 ｜ SVDQuant[20] 的低秩分支方法的三步思路：先平滑激活，将量化难度迁向权重；再用 SVD 拆出高精度低秩分支；剩余权重和激活进入低比特计算。
:::

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/10.jpg)

::: image-caption
图 9 ｜ Nunchaku 的内核融合设计，如何压低低秩分支的额外访存。Down Projection 与 Quantize 共享输入，Up Projection 与 4-Bit Compute 共享输出，分别融合后可减少中间结果的读写。
:::

**SVDQuant 后来成为 Nunchux AI 最清晰的技术起点之一**。至此，从模型压缩到在线服务的技术链已经展开，接下来的差别主要体现在创始团队选择哪一段切入，以及把产品做到哪一层。

## 三、六家公司，分别接住了技术链的哪一段

> 把公司放回技术栈中，可以看出它们的产品切口并不相同。DeePhi 靠近硬件与行业方案，OmniML 靠近模型设计和部署自动化，Eigen AI 继续向数据和后训练延伸，Inco AI 强调持续优化，Nunchux AI 选择计算强度更高的多模态负载，并向笔记本和机器人端侧延伸，SkyPilot 则处理组织内部的跨云算力分配与治理。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/11.jpg)

::: image-caption
图 10 ｜六家核心公司的关系、产品与状态总览。韩松直接创业、实验室校友创业和短期研究经历分开呈现；Di Wu、Huizi Mao 与韩松共同创办 OmniML，但现有公开资料不足以把二人统称为韩松在 MIT 的学生。无问芯穹与正行创新属于 DeePhi 早期合伙人的后续创业，未计入六家核心公司。
:::

带着这张总览，可以逐家公司看技术怎样变成产品，又在哪里遇到经营约束。

## 四、从 FPGA 到跨云控制平面：六次产品化实践

### 4.1 DeePhi：压缩算法最终要成为一套推理系统

> DeePhi 成立于 2016 年，韩松担任联合创始人兼首席科学家。MIT MTL 对韩松的介绍将其创业基础追溯到 Deep Compression 所代表的模型压缩路线，以及面向具体硬件的系统级优化。

Xilinx 2017 年投资公告[21]将 DeePhi 的能力概括为深度压缩、编译工具链和系统级优化，并指向 FPGA 上的机器学习推理。产品可概括为 DPU、DNNDK、FPGA 加速卡，以及面向安防、语音、视频和数据中心的方案。客户获得的是一条完整链路：压缩模型、映射硬件、通过编译工具生成可执行方案，再进入行业设备或服务器。

Global University Venturing 2017 年报道[22]称，DeePhi 当年完成约 4000 万美元 A+ 轮融资，由蚂蚁金服和三星领投。2018 年 7 月，该机构的收购报道[23]确认 Xilinx 收购 DeePhi，交易金额未披露。部分清华材料和媒体曾给出约 3 亿美元的说法。

DeePhi 面对的机会来自早期 AI 推理对能效和边缘部署的需求，挑战则来自 FPGA 开发门槛、客户定制成本以及 GPU 软件生态的快速成熟。被 Xilinx 收购后，算法和工具链获得了更直接的硬件平台入口。

> 这段经历已经说明，单纯压缩模型很难形成完整交付。编译器、运行时、硬件 IP 和行业方案都要跟上。后来几家公司不再自研 FPGA，却仍以 GPU kernel、部署平台和托管 API 的形式处理同一条执行链。

DeePhi 早期团队后来还走出了两条新公司线。

- 汪玉在 2023 年推动成立无问芯穹，清华大学个人主页[24]将其方向概括为面向大模型的软硬件联合优化平台。公司把业务分为算力集散中心、Token 工厂和行业解决方案，继续处理多种芯片的接入、调度、模型训练与推理。上海徐汇区政府披露[25]，无问芯穹于 2026 年 10 月完成 23 亿元 C 轮融资，累计融资 43 亿元。它属于汪玉及其清华团队的再创业，不计入 HAN Lab 学生创业公司。
- 另一条线离推理基础设施更远。DeePhi 前 CEO 姚颂与正大集团、清华学者于超在 2026 年初联合发起正行创新，方向转向世界动作模型、强化学习和机器人落地；公司同年 6 月宣布完成近亿美元天使轮系列融资[26]。

### 4.2 OmniML：把硬件感知模型设计交给平台自动完成

> OmniML 由 Song Han、Di Wu 和 Huizi Mao 于 2021 年创办。公司 2022 年 3 月发布的融资公告[27]显示，其种子轮规模为 1000 万美元，由 GGV Capital 领投，Qualcomm Ventures、Foothill Ventures 等参与。

Omnimizer 产品公告（Financial Post 转载）[28]显示，这套平台面向移动设备、汽车、机器人和 IoT，自动完成模型优化和部署，目标是在不同硬件上平衡精度、延迟和成本。其研究背景可追溯到 ProxylessNAS[29] 等硬件感知神经架构搜索：直接围绕目标任务和硬件搜索网络结构。

边缘 AI 的难点在于碎片化。**芯片种类多，算子支持不同，同一模型放到不同设备上可能需要重新调整结构。平台若能自动搜索并部署模型，就能减少客户重复做适配工程**。The Information 的收购报道[30]称，NVIDIA 于 2023 年 2 月收购 OmniML，交易金额未公开。NVIDIA 后续技术内容也能佐证部分 OmniML 成员随收购加入。

::: block-1
与 DeePhi 相比，OmniML 减少了自研硬件负担，把产品重心移向自动化模型设计和 MLOps。代价是需要持续维护多种芯片工具链。:mdnice-highlight[等到大模型成为主要负载，问题又从“为每台设备找到合适模型”，逐渐转向“为每项任务持续优化模型和推理服务”]。Eigen AI 正好接在这里。
:::

### 4.3 Eigen AI：把数据、后训练与托管推理连成一体

> HAN Lab 团队页显示，Ryan Hanrui Wang 于 2024 年博士毕业并创办 Eigen AI，任联合创始人兼 CEO；Wei-Chen Wang 是实验室博士后校友，曾参与 AWQ 和 MCUNetV3。Nebius 的收购公告[31]显示，Di Jin 为 MIT CSAIL 博士，曾参与 Meta Llama 3 和 Llama 4 的后训练。PyTorch Foundation 当前资料[32]则显示，Ryan 已任 Nebius Applied AI 高级副总裁，负责推理、后训练和 agentic systems。

从 Eigen 官方文档[33]可以看到，公司提供 OpenAI 兼容 API、监督微调、图像编辑、专属 GPU endpoint，以及 EigenData CLI 数据生成能力；微调文档[34]中的 Agent RL 仍标注为“即将推出”。**由此可以将其业务理解为三层：Eigen Data 处理训练数据，Eigen Train 处理后训练，Eigen Inference 处理部署和调用。客户得到的是适合自身任务并可在线调用的模型，数据、训练和 serving 被放进同一套流程。**

2026 年 3 月 17 日，Nebius 与 Eigen AI 宣布合作[35]，共同优化开源模型并接入 Token Factory；Eigen 同期公告[36]把技术分工写得更具体：EigenInference 负责量化、投机解码、自定义 CUDA／Triton kernel 和 KV cache 优化，Token Factory 提供自动扩缩容、专属 endpoint 与后训练工具。收购之前，双方已经在同一产品链上合作。

Nebius 于 2026 年 5 月 1 日发布的签约公告给出约 6.43 亿美元现金加 Nebius A 类股的口径，价格可调整；**Eigen 的后训练与推理优化层将并入 Nebius Token Factory**，对应 SEC Form 6-K[37]保存了同一公告。交易于 6 月 10 日完成，6 月 16 日发布的完成公告[38]确认了这一日期。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/12.jpg)

::: image-caption
图 11 ｜ Eigen AI 收购的公告规模、收购对价和后续薪酬。资料来自 Nebius 2026 年前九个月财务附件[39]及 Q1 后续事项披露[40]。两类金额的范围与会计处理不同，差额不能直接解释为交易降价。
:::

> Nebius 在 2026 年前九个月财务披露中给出了更细的拆分，会计上认定的收购代价由三部分组成：

- **交割现金 840 万美元**，即交易正式完成时支付的现金；
- **递延现金 2430 万美元**，即按照约定在此后支付的现金；
- **价值 2.987 亿美元的 A 类股**，约 140 万股，按收购日每股 211.68 美元估值。

除此之外，Nebius 还向部分员工发行约 240 万股，分四年归属，也就是员工需要持续服务才能分批获得这些股票。这部分股票的公允价值为 5.081 亿美元；另有 1050 万美元现金和 3060 万美元递延现金，同样与员工后续服务挂钩。这些支出都计入收购后的薪酬费用，不计入收购对价。

同一份披露还显示，Eigen 已形成的技术成果初步估值为 600 万美元，并确认商誉 3.474 亿美元。**商誉是收购对价超过可辨认净资产公允价值的部分，反映了收购方对团队、业务协同和未来收益的预期**，并非另外支付的一笔现金。

::: block-1
股价、交割调整、递延安排和留任条件共同影响两种口径。:mdnice-highlight[较高的商誉和后续留任安排也说明，团队、协同与未来服务能力在交易中占据重要位置。并入 Nebius 后，Eigen 获得算力供给和 Token Factory 分发能力，独立品牌与产品边界则会逐步弱化。]
:::

### 4.4 Inco AI：让 Agent 接手持续推理优化

> Eigen 将后训练和推理合并，Inco AI 则把关注点放在持续优化上。Inco 官网的创始人介绍[41]显示，Zhijian Liu 任联合创始人兼首席科学家，同时任 UCSD 助理教授；Lucas Liebenwein 任联合创始人兼 CEO，曾任 OmniML 创始工程师兼首席架构师，之后在 NVIDIA 从事模型优化和推理工作。这条人员链把 HAN Lab、OmniML、NVIDIA 和新创业公司连接起来。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/13.jpg)

::: image-caption
图 12 ｜ Inco AI 创始人 Zhijian Liu 与 Lucas Liebenwein。
:::

> **Inco 官网将目标描述为让系统学习每个模型在每种芯片上的运行方式，由 Agent 持续分析芯片、kernel、内存、模型和调度瓶颈，再把部署经验反馈到后续优化**。团队公开技术经历包括 AWQ、DFlash 和 TensorRT-LLM。如果这种机制能够稳定工作，每次部署都会增加下一次自动优化的先验知识，形成跨模型、跨硬件的经验积累。

截至本次更新:mdnice-bold-italic[，Inco 产品页[42]还列出最高 99% cache hits、1M-token context、100% reference accuracy 和可选 zero data retention，明显面向需要反复携带长上下文的 Agent 工作负载。] 这些均为官网产品声明。

::: block-1
DFlash 在这里需要单独说明归属。原论文[43]来自 UCSD Z Lab，作者为 Jian Chen、Yesheng Liang 和 Zhijian Liu，还不是 HAN Lab 自有成果。它使用轻量级 block diffusion drafter 并行生成候选 token，目标模型并行验证；Z Lab 项目页[44]进一步解释了目标模型隐藏状态特征融合和逐层 KV injection，以及复用目标模型 embedding 与 LM head、只训练少量中间层的设计。

论文报告超过 6 倍的无损加速，相对 EAGLE-3 最高 2.5 倍。需要说明的是，这里的“无损”指保持目标模型输出分布，实际收益依赖接受长度、任务、batch size 和 serving stack。NVIDIA 后续技术博客[45]展示了 DFlash 在 Blackwell 上的集成，具体“最高 15 倍”也要绑定其硬件、模型和测试条件。
:::

Inco 2026 年 12 月 8 日的发布公告（Business Wire，Morningstar 转载）[46]确认，公司完成 4500 万美元种子轮，由 B Capital、E14 和 Tectonic 领投，融资主要用于扩充 GPU 与推理芯片供给以及核心工程团队。TechCrunch 同日报道[47]补充，**当时公司成立约六个月，按 token 收费，向承诺用量的客户提供折扣，并向大客户提供专属推理容量；管理层希望租用算力或在客户硬件上运行，以保持相对轻资产。**

同一篇报道中，:mdnice-bold-italic[公司自称每日处理约 4 万亿 token，企业和 AI-native 公司贡献 70%—80% token 量；CEO 称收入 run rate 自 2026 年 8 月以来接近每月翻倍，但未披露收入绝对值和客户数]。这些数字来自公司自述，尚无独立审计或客户侧验证。

::: block-1
:mdnice-highlight[Inco 接下来要跨过的是单位经济性这一关。推理优化带来的单位成本下降，还要覆盖 GPU 空闲、峰谷调度、短期租赁溢价和长期承诺折扣。] Agent 能否稳定找到高质量方案，优化结果能否泛化到新模型和新芯片，客户又是否愿意把核心推理栈交给一家新公司，都会直接影响毛利与续费。
:::

### 4.5 Nunchux AI：多模态推理需要另一套优化组合

> Nunchux AI 将低比特与稀疏计算带向图像、视频和 world model，近期演示进一步延伸到机器人策略模型和端侧设备。Nunchux 团队页[48]列出的核心成员包括 CEO Muyang Li、CTO Yujun Lin、首席系统架构师 Zhekai Zhang 和首席科学家 Jun-Yan Zhu；前三位具有 HAN Lab 研究背景，Jun-Yan Zhu 为 CMU 教授。团队技术谱系覆盖 SVDQuant、Sparse VideoGen、DeltaQuant 和 Radial Attention。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/14.jpg)

::: image-caption
图 13 ｜ Nunchux AI 核心创始团队 Muyang Li、Yujun Lin、Zhekai Zhang 和 Jun-Yan Zhu。照片来自 Nunchux AI 官网 About 页面，图中仅收录与这条技术主线直接相关的四位核心成员。
:::

Nunchux 的公开发布公告[49]将产品分为 Nunchux Model Optimizer 和 Nunchux Engine，覆盖 NVIDIA、AMD GPU 和移动设备；公告同时列出 Radical Speed 与 Radical Value 两档服务，分别面向速度和成本偏好。Modelverse[50]进一步提供优化模型和合作方 API。

12 月 10 日，公司在单台笔记本上演示本地视频与图像生成[51]，硬件为 Lenovo Legion Pro 7 和单张 RTX 5090 Laptop GPU，显存 24 GB。公司自报三个视频模型的生成速度都快于播放，直播风格化达到 1.21 倍实时，草图生成图像的预览更新约 0.3 秒。12 月 17 日，另一篇公告[52]将同一优化栈用于单台 AMD Ryzen AI Halo Box 上的 Cosmos 3 Nano、π0.5、LingBot-VLA 2.0 和 GR00T N1.7。公司称，默认步数下三者明显超过 20 Hz 控制回路的实时要求，减少步数后第四种模型也达到实时，并保持基线 LIBERO 任务准确率。两组结果均来自公司测试，分辨率、生成步数和任务设置会直接影响结论；**它们目前更能说明产品验证已从云端 API 延伸到本地生成与机器人端侧，不过，还不能替代客户部署数据。**

::: block-1
这条产品链内部有明确分工：SVDQuant 处理扩散模型低比特量化中的异常值，Nunchaku 负责内核融合，Sparse VideoGen 和 Radial Attention 针对视频生成的注意力成本，DeltaQuant 延续模型压缩方向。Nunchux 试图把优化器、引擎和模型 API 组合成跨模型、跨云端与端侧的服务，而非停留在单模型 demo。
:::

Nunchux 发布公告确认领投方包括 Emergence Capital 和 E14 Fund，其他机构包括 Archerman Capital、Scale Asia Ventures、Tectonic Ventures、KungHo Fund、Plaid Matrix Fund。公开二级资料只支持“数百万美元”量级的融资表述，精确金额和估值尚未公开（虽然官网未直接显示公告日期，二级资料指向 2026 年 9 月公开亮相）。

::: block-1
多模态推理的计算和显存压力大，量化与稀疏化有明确需求；模型迭代快、输入分辨率变化大、质量评价又带有主观性，通用优化更难标准化。:mdnice-highlight[对 Nunchux 来说，还需要持续跟进新模型，同时证明加速后仍能满足客户对画质、一致性和可控性的要求。]
:::

### 4.6 SkyPilot：优化单个工作负载之后，还要统一分散算力

> SkyPilot 把问题从单个模型和单个集群继续向上推。大型企业往往同时使用公有云、GPU 云、自建 Kubernetes 集群和不同代际的加速器，模型与 kernel 优化得再好，任务找不到可用 GPU、集群之间无法统一治理，整体效率仍然上不去。

联合创始人兼 CTO 吴章昊与 HAN Lab 有直接研究经历。他的个人主页写明，他曾在 MIT HAN Lab 跟随韩松任研究助理，参与 HAT、Lite Transformer 和 DataMix 等工作，之后进入 UC Berkeley 攻读博士。上海交大致远学院的介绍[53]进一步记录了他的本科经历和 MIT 交流背景，准确说法是“曾在 HAN Lab 做研究的创业者”。

SkyPilot 官网团队页[54]列出的五位创始人是 CEO Zongheng Yang、CTO Zhanghao Wu、CPO Romil Bhardwaj、董事长 Ion Stoica 和 Scott Shenker。项目源自 UC Berkeley Sky Computing Lab，**创始团队要解决的问题是让研究者不必分别适配每家云，就能把分散算力放进同一个资源池。**

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/15.jpg)

::: image-caption
图 14 ｜ SkyPilot 五位创始人 Zongheng Yang、Zhanghao Wu、Romil Bhardwaj、Ion Stoica 和 Scott Shenker。吴章昊的 HAN Lab 研究助理经历构成他与韩松的直接人员联系，SkyPilot 的研究与产品源头仍在 UC Berkeley。照片来自 SkyPilot 官网 Company 页面，角色以官网为准。
:::

商业产品 SkyPilot Platform 提供统一控制平面。**控制平面可以理解为放在各类算力之上的一层管理系统，负责接入集群、调度任务、监控 GPU 健康、处理故障、分配团队配额和提供权限管理**。平台采用 BYOC，即“自带算力”：客户保留自己的云账号、集群和加速器，:mdnice-bold-italic[SkyPilot 负责统一管理，支持开发、训练、强化学习、评测、批量推理和多集群生产服务。]

公司 2026 年 7 月 21 日的发布公告[55]显示，SkyPilot 结束隐身状态并获得 2000 万美元种子轮融资，由 Lux Capital 领投，Amplify Partners、Coatue、Foundation Capital 等参与。截至本次更新，公司官网自报开源项目下载量超过 2000 万、贡献者超过 300 人，**头部机构部署规模超过 1 万块 GPU。**

::: block-1
:mdnice-bold-italic[SkyPilot 与前几家公司面对的经营问题也不相同。Inco 和 Nunchux 更接近按推理用量或优化产品收费，SkyPilot 销售的是自有算力之上的企业管理平台。它需要把开源用户转成企业客户，同时面对云厂商原生调度工具、Kubernetes 生态和客户内部平台团队的竞争]。跨云兼容、生产稳定性和治理功能能否形成持续付费，决定这条产品化路径能走多远。
:::

## 五、公司背后的人：学术谱系怎样延伸成创业团队

> 六家公司看下来，人物关系已经比单纯的技术列表更重要。研究方向决定团队熟悉什么问题，共同研究经历则影响团队怎样分工：有人做模型，有人做系统，有人负责后训练，也有人把技术推向客户。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/16.jpg)

::: image-caption
图 15 ｜学生、博士后与研究校友人物表。人物实验室身份依据 HAN Lab 团队页和吴章昊个人主页，公司角色依据 Eigen／Nebius 资料、Inco 官网、Nunchux 团队页与 SkyPilot 团队页。吴章昊的研究助理经历与博士、博士后身份分开标注。
:::

> 这张人物图也显示，HAN Lab 的创业外溢并非简单复制同一个项目。Eigen 的团队组合偏向后训练和服务，Inco 组合了模型优化与推理工程经验，Nunchux 围绕生成模型量化、视频注意力和系统架构展开，SkyPilot 则把研究经历带进 Berkeley 的跨云系统团队。每个团队都在重新组合研究积累。

把人物放回产品和产业结果中，六条转化链会更加清楚。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/17.jpg)

::: image-caption
图 16 ｜研究到产业的六条转化链，“研究—人物—公司—产品—产业结果”的六条转化链。图中表达的是可追溯的技术与人员联系，不代表每家公司拥有相应论文的全部知识产权，也不代表技术由该公司独家商业化。SkyPilot 一行的技术底座明确标为 UC Berkeley，MIT 经历只放在人物节点。
:::

::: block-1
越靠近当前，转化链越长。:mdnice-highlight[DeePhi 从压缩算法走到 FPGA 系统，Eigen 已经从量化研究延伸到数据、后训练和 API，Inco 加入 Agent 持续优化，SkyPilot 则继续接管跨云算力治理。] 产品链延长后，商业模式和经营风险也随之改变。
:::

## 六、客户到底在买什么：六种商业模式的差别

> 对工程师来说，**产品接口决定了技术以什么形式进入生产环境**；对公司来说，同一个接口也决定了成本结构和经营风险。FPGA 项目、模型部署平台、后训练 API 和持续推理服务，看起来都属于模型优化，实际生意却很不相同。

![文章插图](/articles/2026-12-19-mit-han-lab-nvidia-ai-5ac3312e/images/18.jpg)

::: image-caption
图 17 ｜六种商业模式与竞争位置，可以看到六家核心公司的交付对象、收费方式、技术壁垒与主要经营风险。产品从一次性硬件和软件交付，逐步走向持续在线服务与算力控制平面，GPU 利用率、客户续费、模型更新和跨云治理随之成为核心问题。SkyPilot 的具体企业报价未公开，表中只列交付方式，不推测收费标准。
:::

> 沿技术链向下看，产品接口发生了六次变化：

1. **从模型文件到硬件系统。** DeePhi 将压缩、编译工具和 FPGA 执行链一起交付。
2. **从单次优化到自动化平台。** OmniML 将硬件感知搜索与压缩封装成工具，减少每台设备上的重复工程。
3. **从推理接口到模型生产流程。** Eigen AI 将数据、后训练和推理组合，让客户围绕具体任务持续改造模型。
4. **从人工专家优化到 Agent 持续优化。** Inco AI 尝试自动分析芯片、kernel 和调度，并积累跨部署经验。
5. **从云端多模态服务到端侧生成与机器人控制。** Nunchux AI 将量化、注意力和 kernel 优化用于图像、视频与 world model，并把同一套优化栈延伸到笔记本和机器人端侧。
6. **从单集群任务优化到跨云算力治理。** SkyPilot 将分散的云、集群和加速器接入统一控制平面，客户继续使用自己的算力。

::: block-1
:mdnice-highlight[产品越靠近持续服务，客户切换成本可能越高，公司承担的运行责任也越重。] 理解这一点，才能进一步判断这条创业版图的产业位置。
:::

## 七、这条创业脉络里的五个工程与商业判断

### 7.1 真正可复用的能力是完整工程链

> Deep Compression、AWQ 和 SVDQuant 都容易被概括为“压缩算法”，**产业价值却还要依赖算子、内核、编译、内存管理和运行时**。HAN Lab 校友的创业团队普遍同时具备论文研究与系统实现能力，这种组合比单项算法更接近可复用的创业资产。

这也解释了为什么**相关论文往往会同时出现模型方法、系统实现和硬件实验**。论文中的端到端结果，需要整套工程链支撑；公司则把同一套能力继续向稳定性、模型覆盖和客户适配延伸。

### 7.2 NVIDIA 是技术扩散与人才流动的核心节点

> 韩松本人领导 NVIDIA Efficient AI 团队；OmniML 被 NVIDIA 收购；AWQ、SmoothQuant 进入 NVIDIA 软件栈；Inco 团队成员具有 NVIDIA 经历；DFlash 和 Nunchaku 又在 NVIDIA 硬件上展示性能。NVIDIA 同时提供研究职位、收购出口、开发工具和硬件生态。

这个节点加快了技术扩散，也抬高了独立公司的差异化门槛。只适配单一硬件和单一模型，很容易被通用软件栈吸收；**跨硬件能力、模型覆盖速度、客户工作负载数据和持续服务，更有可能形成独立价值。**

### 7.3 后训练与推理正在合并

> Eigen AI 的产品结构说明，**开源模型 API 的竞争力已经扩展到数据生成、微调和任务适配**。

- 只提供低价 token，很容易受到模型和算力同质化影响；
- 后训练、专属 endpoint 与推理优化结合，能够提高客户迁移成本。

Nebius 收购 Eigen，正是将这一层补进 Token Factory。对客户而言，模型质量、任务适配和调用成本可以在同一平台优化；对平台而言，推理服务也获得了更长的客户生命周期。

### 7.4 论文性能只是生产验证的起点

低比特、投机解码和稀疏注意力的收益都受工作负载影响。长输出与短输出、低 batch 与高 batch、交互服务与离线批处理，对延迟和吞吐的偏好不同。采购方还会考察精度回退、故障恢复、可观测性、模型更新周期和安全合规。

::: block-1
因此，论文和官网中的加速数字适合作为技术能力证据，不能直接换算成客户成本或公司收入。:mdnice-highlight[工程团队真正需要的是自己工作负载下的基准测试，以及模型升级后仍能维持的优化收益。]
:::

### 7.5 平台收购与独立服务会长期并存

DeePhi 进入 Xilinx，OmniML 进入 NVIDIA，Eigen 进入 Nebius，说明模型优化能力与硬件或算力平台结合后具有明显协同。**平台能够提供芯片、算力、开发工具和分发入口，优化团队则补全模型和系统能力。**

::: block-1
Inco、Nunchux 与 SkyPilot 选择了另一条路：前两家继续承担模型服务、算力供给和客户 SLA，**SkyPilot 管理客户自有算力上的任务与集群**。两条路径会长期并存。:mdnice-highlight[平台收购验证技术的战略价值，独立公司则检验这种能力能否形成持续经营的业务。]
:::

## 八、结语：硬件约束没有消失，只是换了形态

> 韩松及 HAN Lab 相关研究者的创业版图，已经形成一条**从模型到算力治理的基础设施谱系**。早期公司连接压缩模型与硬件，中期公司处理跨设备自动部署，**近期公司进一步进入后训练、在线推理、持续优化、多模态生成和跨云调度。**

模型规模和应用形态不断变化，底层问题依然熟悉：算力有限、显存有限、带宽有限，延迟和成本又必须可控。变化的主要是产品接口。过去交付 DPU、编译工具和模型优化平台，现在交付微调服务、token、专属推理容量、多模态 API 和统一算力控制平面。

::: block-1
DeePhi、OmniML 和 Eigen 的退出，说明这类能力能够被硬件和算力平台吸收。接下来，Inco、Nunchux 与 SkyPilot 三家公司的产品进展和经营结果，将继续检验三个更具体的问题：:mdnice-bold-italic[Agent 能否把专家优化变成可规模化的生产流程，低比特与稀疏计算能否跟上多模态与机器人模型的迭代速度，统一控制平面能否把跨云兼容和集群治理转化为持续付费。 这些问题的答案，最终不会只写在论文里，还会体现在 GPU 利用率、客户续费，以及每一次真实请求的延迟与成本中。]
:::

::: related-title
**参考资料**
:::
[1] HAN Lab 团队页: *https://hanlab.mit.edu/team*

[2] 吴章昊个人主页: *https://zhanghaowu.me/*

[3] MIT HAN Lab 的个人介绍: *https://hanlab.mit.edu/songhan*

[4] NVIDIA Research 的个人页面: *https://research.nvidia.com/person/song-han*

[5] MIT MTL 在 2018 年的介绍: *https://www.mtl.mit.edu/news/new-mtl-core-faculty-song-han*

[6] Deep Compression: *https://arxiv.org/abs/1510.00149*

[7] ICLR 2016 官方档案记录的最佳论文: *https://iclr.cc/archive/www/doku.php%3Fid=iclr2016:main.html*

[8] EIE: *https://research.nvidia.com/publication/2016-06_eie-efficient-inference-engine-compressed-deep-neural-network*

[9] HAN Lab 官网: *https://hanlab.mit.edu/*

[10] SmoothQuant: *https://hanlab.mit.edu/projects/smoothquant*

[11] AWQ: *https://hanlab.mit.edu/projects/awq*

[12] SmoothQuant 原论文: *https://arxiv.org/abs/2211.10438*

[13] AWQ 原论文: *https://arxiv.org/abs/2306.00978*

[14] NVIDIA NeMo 量化文档: *https://docs.nvidia.com/nemo-framework/user-guide/latest/model-optimization/quantization/quantization.html*

[15] QServe: *https://hanlab.mit.edu/projects/qserve*

[16] QServe: *https://arxiv.org/abs/2405.04532*

[17] StreamingLLM: *https://hanlab.mit.edu/projects/streamingllm*

[18] StreamingLLM: *https://arxiv.org/abs/2309.17453*

[19] Nunchaku 官方仓库: *https://github.com/nunchux-ai/nunchaku*

[20] SVDQuant: *https://arxiv.org/abs/2411.05007*

[21] Xilinx 2017 年投资公告: *https://www.prnewswire.com/news-releases/xilinx-invests-in-machine-learning-pioneer-deephi-tech-300459811.html*

[22] Global University Venturing 2017 年报道: *https://globalventuring.com/blog/2017/10/24/corporates-help-sink-40m-into-deephi/*

[23] 该机构的收购报道: *https://globalventuring.com/university/xilinx-digs-up-deephi-acquisition/*

[24] 清华大学个人主页: *https://web.ee.tsinghua.edu.cn/wangyu/zh_CN/index/2129/list/*

[25] 上海徐汇区政府披露: *https://www.xuhui.gov.cn/xwzx_zwxx/20261014/576960.html*

[26] 公司同年 6 月宣布完成近亿美元天使轮系列融资: *https://news.pedaily.cn/202606/565442.shtml*

[27] 公司 2022 年 3 月发布的融资公告: *https://www.businesswire.com/news/home/20220329005364/en/OmniML-Secures-10-Million-to-Accelerate-AI-Computing-on-Edge-Devices*

[28] Omnimizer 产品公告（Financial Post 转载）: *https://financialpost.com/pmn/press-releases-pmn/business-wire-news-releases-pmn/omniml-launches-platform-that-reimagines-mlops-for-edge-ai*

[29] ProxylessNAS: *https://github.com/mit-han-lab/proxylessnas*

[30] The Information 的收购报道: *https://www.theinformation.com/articles/nvidia-acquired-ai-startup-that-shrinks-machine-learning-models*

[31] Nebius 的收购公告: *https://nebius.com/newsroom/nebius-agrees-to-acquire-eigen-ai-strengthening-nebius-token-factory-as-a-frontier-inference-platform*

[32] PyTorch Foundation 当前资料: *https://pytorch.org/governing-board/*

[33] Eigen 官方文档: *https://docs.eigenai.com/*

[34] 微调文档: *https://docs.eigenai.com/platform/fine-tuning*

[35] Nebius 与 Eigen AI 宣布合作: *https://nebius.com/blog/posts/nebius-and-eigen-ai-partner-to-accelerate-frontier-open-source-ai-inference*

[36] Eigen 同期公告: *https://www.eigenai.com/blog/2026-03-17-eigen-ai-nebius-partnership*

[37] 对应 SEC Form 6-K: *https://www.sec.gov/Archives/edgar/data/1513845/000110465926053464/tm2613296d1_6k.htm*

[38] 6 月 16 日发布的完成公告: *https://www.sec.gov/Archives/edgar/data/1513845/000110465926074352/tm2618059d1_ex99-1.htm*

[39] Nebius 2026 年前九个月财务附件: *https://www.sec.gov/Archives/edgar/data/1513845/000110465926126238/nbis-ex99d2.htm*

[40] Q1 后续事项披露: *https://www.sec.gov/Archives/edgar/data/1513845/000110465926064092/nbis-20260331xex99d2.htm*

[41] Inco 官网的创始人介绍: *https://inco.ai/about/*

[42] Inco 产品页: *https://inco.ai/*

[43] 原论文: *https://arxiv.org/abs/2602.06036*

[44] Z Lab 项目页: *https://z-lab.ai/projects/dflash/*

[45] NVIDIA 后续技术博客: *https://developer.nvidia.com/blog/boost-inference-performance-up-to-15x-on-nvidia-blackwell-using-dflash-speculative-decoding/*

[46] Inco 2026 年 12 月 8 日的发布公告（Business Wire，Morningstar 转载）: *https://www.morningstar.com/news/business-wire/20261208039220/inco-ai-emerges-from-stealth-with-45-million-seed-round-to-help-solve-the-agentic-ai-inference-bottleneck*

[47] TechCrunch 同日报道: *https://techcrunch.com/2026/12/08/inco-ai-wants-to-speed-up-ai-inference-using-you-guessed-it-ai-agents/*

[48] Nunchux 团队页: *https://www.nunchux.ai/about*

[49] Nunchux 的公开发布公告: *https://www.nunchux.ai/blog/building-the-frontier-of-multimodal-inference*

[50] Modelverse: *https://www.nunchux.ai/modelverse*

[51] 公司在单台笔记本上演示本地视频与图像生成: *https://www.nunchux.ai/blog/real-time-video-generation-on-a-single-laptop-locally*

[52] 另一篇公告: *https://www.nunchux.ai/blog/real-time-vla-models-on-amd-ryzen-ai-halo*

[53] 上海交大致远学院的介绍: *https://en.zhiyuan.sjtu.edu.cn/en/news/3126/detail*

[54] SkyPilot 官网团队页: *https://skypilot.ai/company*

[55] 公司 2026 年 7 月 21 日的发布公告: *https://skypilot.ai/news/skypilot-launches-with-20m*

::: related-title
**相关推荐**
:::

::: related-links
- **[模型量化也被 Agent 干碎了，Song Han团队的 QDA 来了。。。](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908610&idx=1&sn=550dde00d5ea4f698fc8d2659378bd99&scene=21#wechat_redirect)**

:::

::: related-links
- **[MIT Han Lab 开源 Evolving Infra，将 Agent 推理延迟降低 4.1 倍](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908238&idx=1&sn=815788f7da0840577a9d65eb214f2918&scene=21#wechat_redirect)**
- **[突破NVFP4量化性能瓶颈！MIT与NVIDIA提出Four Over Six开源方案：近BF16困惑度与&lt;2%推理开销兼得！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447895052&idx=1&sn=7bd638a89f18e3a5c66c5bf67cc22aeb&scene=21#wechat_redirect)**
- **[2 倍解码加速与近 3 倍 KV 容量提升！Song Han 团队提出 Jet-QSparse 方案，实现 NVFP4 高精度免训练稀疏注意力](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908319&idx=1&sn=19954355c085275ac2ce2c6195f7768c&scene=21#wechat_redirect)**
- **[KDA²：Kernel Design Agents 优化 Kimi Delta Attention](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906834&idx=1&sn=53fcb953cfd29bf2cffbb8d2631ba4b5&scene=21#wechat_redirect)**
- **[无问芯穹、Databricks、Qwen3.8 都登过顶：SOL-ExecBench 半年榜史与含金量拆解](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906936&idx=1&sn=d17749cd7cf9149c3f3cf0dbb79bdd33&scene=21#wechat_redirect)**
- **[6.S965 | TinyML and Efficient Deep Learning, MIT HAN Lab](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447886356&idx=1&sn=da5850f31e132bebbcd78b9407192475&scene=21#wechat_redirect)**

:::
