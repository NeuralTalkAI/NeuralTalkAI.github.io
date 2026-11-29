**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：**Blackwell**、模型权重、**GPU 指纹**、PyTorch、Philox

不久前，国家有关部门就前沿大模型管理意见门槛限制在2T参数。这项 GPU 指纹研究提示，开放权重可能暴露硬件的线索：如果不同国产 GPU 或其他加速设备留下各自可识别的数值排列，也可能被反向识别，但只能判断初始化硬件，不能确认后续训练全程使用了什么硬件。另有两点比较有趣：美团 LongCat-2.0 是国产卡训练的因而未检出 NVIDIA GPU 指纹；百度 ERNIE-5.5 使用 PaddlePaddle 训的，其随机数生成器不记录芯片布局，故无法识别硬件 XD

> Unemployment Labs 于 2026 年 11 月 12 日发布这份模型权重取证报告。研究认为，**尽管 NVIDIA Blackwell GPU 向中国出口受到限制，DeepSeek、Moonshot AI、MiniMax 和蚂蚁集团已经接触到这类硬件**，并用其创建 AI 模型。这些公司自 2026 年 4 月以来发布的六款模型含有与 Blackwell 相符的数值模式，:mdnice-bold-italic[同一公司的早期模型则呈现上一代 Hopper 架构的特征。]

本文的发布机构 Unemployment Labs[1]是本文作者 Will DePue 创立的小型独立研究组，由前沿实验室前研究人员和工程师组成，隶属于加州非营利项目 Macrogrants；DePue 通过 OpenAI Residency 加入 OpenAI，工作约三年。他在个人简介[2]中介绍，自己曾是 Sora、Sora 2 的核心贡献者，参与 GPT-4o、o3、o4-mini、GPT-5 的后训练，并领导样本效率研究团队；2026 年离开 OpenAI 后，将 Macrogrants 和 Unemployment Labs 列为主要项目。**这份报告属于该机构的 Checkpoint Forensics 项目，并非高校论文或政府调查报告。**

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/01.jpg)

- **Top Chinese Frontier AI Models Carry the Fingerprint of Export-Controlled NVIDIA Blackwell GPUs**
- https://unemploymentlabs.com/checkpoint-forensics
- 配套复现代码：https://github.com/macrogrants/checkpoint-forensics

::: related-title
**相关推荐**
:::

::: related-links
- **[大模型推理引擎指纹攻击与沙箱逃逸：vLLM、SGLang、llama.cpp 等五大引擎指纹全部可采，一条 CVE 链直达裸机](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906273&idx=1&sn=4b339ef44cdfb5d914a6ce9a2e2dc87f&scene=21#wechat_redirect)**
- **[逆向软硬件实现中的浮点累加顺序工具 FPRev](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447894524&idx=1&sn=0282673a4d170d4c5a14a563ad311d78&scene=21#wechat_redirect)**
- **[跨五代 NVIDIA GPU 实测：Warp Divergence 开销严格线性，Blackwell 重收敛机制已悄然重构](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447904709&idx=1&sn=04a55ef5b0498596b96cf2fd7f576066&scene=21#wechat_redirect)**

:::

> 证据完全来自公开模型权重，而非泄露文件或内部人士说法。:mdnice-bold-italic[研究者恢复模型初始值留下的痕迹，搜索能够重现这些痕迹的硬件和初始化配置，并在实体 Blackwell 芯片上确认 DeepSeek-V4-Flash 与 Kimi K3 的匹配。此前美国官员和媒体已指称 DeepSeek、Moonshot AI 使用 Blackwell，但没有公开这类可检查的技术证据。]

将初版采用的 NVIDIA 基准效率，改为已公开 Blackwell 训练任务实际达到的较低效率。效率下调后，完成同样的训练需要更多 GPU，因此初版对最大单次训练任务使用 2000 至 3000 张 GPU、对应集群成本 1.5 亿至 2 亿美元的估算也随之上调，后文还补充了 H100 等效数量和估计训练时长。

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/02.jpg)

::: image-caption
表 1：DeepSeek、Moonshot AI、MiniMax 和蚂蚁集团连续几代模型的硬件指纹。这张表比较的是同一实验室不同发布时间的模型，因此能显示初始化布局何时发生变化。发布时间只代表权重公开的日期，不等于硬件采购或训练开始的日期。表中的斜杠型号表示它们共享相同 SM 数量，现有指纹无法继续区分。其中，带 Blackwell 标记的芯片出口到中国需要美国许可证，目前没有相关许可获批的公开报道。Hopper 指纹无法区分 H800、H100 SXM 和 H200；表中的 H800 是实验室披露的信息，并非这种方法的识别结果。完整模型目录见第四章的交叉验证。
:::

**指纹说明初始权重是在哪类硬件和软件环境中生成的，支持相关模型使用 Blackwell GPU 完成初始化**，但不能证明后续训练也一直使用 Blackwell。研究者考虑到的另一种硬件解释是：经过特殊配置的 AMD MI300X 也能生成相同的初始化布局，使权重看起来像是 Blackwell 生成的。针对 DeepSeek-V4-Flash，数值差异检验已经排除了 AMD MI300X；另外五款模型没有同等判别力的检验，但如果要用 AMD 解释，就需要将整个集群专门配置成模拟 Blackwell 的处理单元数量，因此研究者认为这种可能性很低。

::: block-1
总体而言，:mdnice-highlight[报告提供的是相关团队能够使用 Blackwell 等先进计算硬件的技术证据]；至于芯片实际位于哪个国家或数据中心、通过购买、租用还是其他渠道获得，以及是否违反出口管制，权重本身无法回答。
:::

## 本文目录

- 一、六款模型的 Blackwell 指纹与训练规模估计
  - 1.1 148 与 152 个 SM 将六款模型分成两类 Blackwell 布局
  - 1.2 连续模型把四家实验室的硬件切换时间限定在 2026 年
  - 1.3 阿里、智谱等仍呈现 Hopper，美团没有 NVIDIA 指纹
  - 1.4 24 款已披露硬件的模型全部通过一致性核对
  - 1.5 约 6 万亿次搜索下，49—1385σ 远高于 8σ 偶然基准
  - 1.6 五次训练估算合计约 1.2 万张 Blackwell GPU
- 二、GPU 初始化如何在模型权重中留下指纹
  - 2.1 Philox 种子生成数值，SM 线程网格决定数值落点
  - 2.2 未参与训练的嵌入行可逐值还原初始化布局
  - 2.3 训练后的权重可用大样本检测微弱初始相关性
- 三、方法能识别初始化环境，不能还原完整训练链路
  - 3.1 公开权重与 PyTorch 初始化路径决定方法能否使用
  - 3.2 初始化硬件不等于全部训练硬件，更不等于芯片位置
  - 3.3 特殊配置的 MI300X 能模仿布局，数值差异仍指向 NVIDIA
- 四、从模型代际到真机复核：多层证据如何相互校验
  - 4.1 H100、B300、GB200 真机分别复现对应模型
  - 4.2 CPU 脚本用四条保留行选布局，再检查全部保留行
  - 4.3 原版 PyTorch 真机脚本与固定数据版本保证可复现
  - 4.4 跨代模型与 K2.7-Code 区分硬件切换和检查点合并
  - 4.5 24 款已知硬件模型与完整目录检验方法一致性
  - 4.6 留出权重和 8σ 搜索基准共同约束偶然匹配
- 五、结论：初始化证据较强，训练规模仍依赖假设

## 一、六款模型的 Blackwell 指纹与训练规模估计

### 1.1 148 与 152 个 SM 将六款模型分成两类 Blackwell 布局

> DeepSeek-V4-Flash 和 MiniMax-M3 与 NVIDIA Blackwell 系列的 B200 或 B300 芯片相符，这些芯片有 148 个处理器核心，即流式多处理器（streaming multiprocessor，SM）。

DeepSeek-V4-Pro、Kimi K3、Kimi K3.1-Pro 和 Ling-3.1-flash 与同属 Blackwell 系列的 GB200 或 GB300 相符，这些芯片有 152 个 SM。**Kimi K3.1-Pro 与 K3 使用相同的初始随机种子，因此 K3.1-Pro 可能是 K3 的检查点经过进一步后训练得到的版本。**

### 1.2 连续模型把四家实验室的硬件切换时间限定在 2026 年

- DeepSeek 的模型直到 DeepSeek-V3（2024 年 12 月发布）都呈现 Hopper 训练特征，从 DeepSeek V4（2026 年 4 月发布）开始呈现 Blackwell 特征。
- Moonshot 的模型直到 Kimi K2.5（2026 年 1 月）都呈现 Hopper 特征，从 K3（2026 年 7 月）开始呈现 Blackwell 特征。Moonshot 还有一款处于两者之间的模型：Kimi K2.7-Code 比 K3 早六周发布，其主体建立在 Hopper 时代的权重上，但其中一小部分与 B200 或 B300 相符。
- MiniMax 的模型直到 M2.7（2026 年 4 月）呈现 Hopper 特征，从 M3（2026 年 6 月）开始呈现 Blackwell 特征。
- 蚂蚁集团的 Ling-3.0-flash（2026 年 8 月）呈现 Hopper 特征，Ling-3.1-flash（2026 年 10 月）则呈现 Blackwell 特征。

Hopper 读数不能确定具体芯片，因为 H800、H100 SXM 和 H200 具有相同指纹。

### 1.3 阿里、智谱等仍呈现 Hopper，美团没有 NVIDIA 指纹

研究者能够读取的阿里巴巴（Qwen）、智谱（GLM）、腾讯、小米和阶跃星辰最新模型，都呈现 Hopper 训练特征。**美团表示 LongCat-2.0 完全在“AI ASIC 超级节点”上训练，研究者在其发布的模型权重中没有发现 NVIDIA 指纹。**

### 1.4 24 款已披露硬件的模型全部通过一致性核对

> 有 24 款特定模型的开发者已经公开说明所用硬件。在每一个案例中，研究者的方法都与公开信息一致。NVIDIA 自家的 NVIDIA Nemotron-3 Ultra Technical Report[3]称某一训练阶段使用 GB200，该模型的读数为 152 个 SM，与 Kimi K3 相同。

这类一致性核对还可以结合开发团队披露的参数量与训练量理解。原报告引用 DeepSeek-V3 Technical Report[4]和 Kimi K2: Open Agentic Intelligence[5]作为公开硬件与训练信息的对照。

- DeepSeek-V3 披露总参数量为 6710 亿、每 token 激活 370 亿，预训练使用 14.8 万亿 token，完整训练消耗 278.8 万 H800 GPU 小时。
- Kimi K2 披露总参数量为 1 万亿、激活参数量为 320 亿，预训练使用 15.5 万亿 token。

这些数字来自开发团队，可帮助理解后续算力估算的量级，但不能替代对具体 GPU 型号的独立验证。

### 1.5 约 6 万亿次搜索下，49—1385σ 远高于 8σ 偶然基准

即使数字之间没有实际关联，只要尝试的组合足够多，也可能出现表面上的匹配。在研究者搜索的约 6 万亿个种子与布局组合中，预计最强的偶然匹配会达到约 8 sigma；:mdnice-bold-italic[sigma 用来衡量一个结果高出普通随机波动多少。 六款模型各自最强的证据介于 49 至 1385 sigma。即使是报告中最弱的单项测试，也达到了 20 sigma。]

### 1.6 五次训练估算合计约 1.2 万张 Blackwell GPU

> 根据每款模型的规模和训练数据量，研究者估计，在“模型由初始化它的硬件完成训练”这一假设下，**两次规模最大的训练——Kimi K3 和 DeepSeek-V4-Pro——分别需要数千张 Blackwell GPU 运行两至三个月。研究者的最佳估计分别约为 4500 张和 3000 张**，相当于约 11500 张和 7500 张 H100。H100 是上一代 NVIDIA 芯片，AI 训练集群通常以它作为规模计量单位。五次训练合计约使用 12000 张 Blackwell GPU，见表 2。

《华尔街日报》的报道（China’s ByteDance gets access to top Nvidia AI chips in Malaysia – report[6]）称，字节跳动在马来西亚安装约 36000 张 Blackwell 芯片的项目成本超过 25 亿美元，由此折算每 GPU 约 7 万美元。这是项目总成本的均摊值，可能包含整机、互联等系统支出，不能当作裸芯片报价，也不能推定相关实验室的实际采购价格。:mdnice-bold-italic[按这一数字计算，最大的几个集群成本约为 2 亿至 3 亿美元，五次训练合计超过 5 亿美元。这些数字只覆盖最后的训练任务；各实验室在受出口管制 GPU 上的总支出很可能达到数十亿美元。]

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/03.jpg)

::: image-caption
表 2：各次训练任务的大致规模。最佳估计只是区间中一个取整情景，不能当作确定数量。区间宽度显示，在相同模型名下，较低 MFU 或更短工期会显著抬高卡数；跨模型比较时应同时看估计时长和 H100 等效数量。五次训练的卡数之和也不等于实际持有的芯片总量，同一批 GPU 可以先后用于多个任务。
:::

每项估计都是用一次训练的计算量，除以一张 Blackwell GPU 在该次训练中能够提供的算力，再四舍五入到最接近的 500。训练计算量约为“每个训练 token × 每个激活参数六次运算”，另加注意力计算。研究者假设 GPU 以峰值速度的约 20% 运行，与其他已披露的 Blackwell 训练任务相当；DeepSeek 按 25% 计算，该公司此前报告上一代模型达到 39%。训练时长根据发布时间线估计。H100 等效数量按 NVIDIA 公布的峰值速度换算：**一张 B200 或 B300 约等于 2.3 张 H100，一张 GB200 或 GB300 约等于 2.5 张。**

研究者认为，这些估算仍有较大不确定性，因为几项关键信息都无法从权重中确认：各实验室训练时的 GPU 利用效率（MFU）没有公开；训练使用了多少 token，只有 DeepSeek 公布了数字，其他模型的数据由研究者用一种尚未发表的方法从权重中估算；每次训练实际持续多久，没有实验室公开说明；模型是否始终使用创建初始权重的同一批硬件训练，也无法确认。

> 训练时长影响最大，时长减半会使 GPU 数量翻倍。两项使用同类硬件的公开训练任务显示了这种差异。

- Mistral-Large-4-1T-A52B[7]的激活参数量与 DeepSeek-V4-Pro 相同，Mistral 披露其训练使用 3800 张 Grace Blackwell GPU；
- 微软则在 Frontier Pre-training at Microsoft AI[8]中披露，MAI-Base-2 是总参数 2.8 万亿、激活参数 800 亿的 MoE 模型，在 16000 张 Blackwell GPU 上完成 38 天预训练。

按微软这一速度，报告两次最大训练将需要约 8000 至 9000 张 Blackwell GPU。这组对照说明，参数量相近也会产生不同的集群规模，训练 token 数、MFU 和任务时长都会改变结果。上述数字只覆盖每款模型最后一次训练，不包括实验、早期训练任务或推理服务。

这些模型读数与规模估算都建立在同一种初始化痕迹上。**接下来需要说明，随机种子、GPU 线程和权重位置如何共同留下可以复核的排列。**

## 二、GPU 初始化如何在模型权重中留下指纹

### 2.1 Philox 种子生成数值，SM 线程网格决定数值落点

> 模型权重也叫参数，是数十亿个可以调整的数值，模型根据它们处理输入并生成答案。训练会不断调整这些数值，但训练前要先给它们赋初始值。在本文讨论的软件中，初始值由 Philox 伪随机数生成算法产生。这些数字看起来随机，实际由输入决定：只要随机种子和其他设置相同，每次生成的数字就完全相同，因此可以重复实验。

为了给数十亿个权重赋值，AI 模型开发常用的 PyTorch 会通过 NVIDIA 的 cuRAND 随机数库，把生成随机数的工作分给 GPU 上大量并行线程。每条线程生成一部分数字，并把它们写入权重中的指定位置。因此，线程数量不同，数字写入的位置也会不同。在本文考察的 NVIDIA GPU 上，初始化足够大的权重张量时，每个流式多处理器（SM）最多使用 2048 条线程。**GPU 的 SM 越多，参与初始化的线程就越多，同一组随机数在权重中的排列也会随之改变。**

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/04.webp)

::: image-caption
图 1：GPU 如何填充权重。简化示例使用 6 个处理单元、每单元 8 条线程，共 48 条线程；描边格属于 0 号线程，真实芯片线程更多，但放置规则相同。左图强调“由谁写入”，右图展示“最终留下什么数值”。相同的 Philox 数列被拆给不同线程后，权重张量中的空间排列便携带线程网格信息。取证利用的是写入顺序留下的结构，而非芯片电气噪声、序列号或物理损伤。
:::

**上图 1 用一个简化的 GPU 说明这一过程：它有 6 个 SM，每个 SM 有 8 条线程，共 48 条线程。可以把权重想象成一长排空格子，为了适应页面而折成网格**。第 1 条线程填第 1 格，第 2 条线程填第 2 格，依次直到 48 条线程。第 1 条线程的下一个数字进入第 49 格，再下一个进入第 97 格，依此类推。黑色边框跟随这条线程：它每隔 48 个位置填写一次。颜色表示哪一组处理单元提供数值，右图的亮度表示数值本身。

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/05.webp)

::: image-caption
图 2：相同种子在不同 GPU 上的结果。5 个处理单元对应 40 条线程，0 号线程每隔 40 格写一次，展示矩阵中只有 6% 与原始排列一致。6% 并不表示两种芯片只有 6% 的权重相同，而是这个简化矩阵中恰好重合的位置比例。随着线程数增加，正确与错误布局的整体相关性会迅速拉开，因此作者可以扫描候选 SM 数量，寻找突然出现的高峰。
:::

**现在保持种子不变，但把 GPU 从 6 个 SM 换成 5 个 SM。** 在简化示例中，这意味着线程数从 48 变成 40。第 1 条线程仍生成完全相同的数列，但数值现在进入第 1、41、81 格，而不再是第 1、49、97 格。图 2 跟随这些数字的位置变化。整个网格中只有 6% 的数值与原始排列相符：种子正确，但工作线程数量错误。**模型权重的排列因此能够成为创建它的芯片的一条线索。**

因此，复现权重需要同时满足两个条件：种子必须生成正确的数字，线程数必须把这些数字放到正确位置。**种子正确而线程数错误，会得到“数字正确、位置错误”；线程数正确而种子错误，则会生成不同的数字。** 下图 3 说明为什么只有正确组合才能重建原始排列。

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/06.webp)

::: image-caption
图 3：种子与布局必须同时匹配。只有二者都正确才能复现原矩阵；淡化格表示与公开权重不同，编号格和下方色带展示 0 号线程的落点及数值。四宫格构成两个控制变量实验。固定种子只改布局，会保留数值集合却改变位置；固定布局只改种子，则位置规则相同而数值全部变化。这两个对照排除了“仅凭种子”或“仅凭线程数”就能解释匹配的可能。
:::

### 2.2 未参与训练的嵌入行可逐值还原初始化布局

> **真实芯片的线程数多得多，但原理相同。** 在本文考察的 NVIDIA 配置中，Hopper H100 SXM、H200 和 H800 有 132 个 SM，使用 270336 条线程；Blackwell B200/B300 有 148 个 SM，使用 303104 条线程；Blackwell GB200/GB300 有 152 个 SM，使用 311296 条线程。**因此，恢复线程数可以告诉研究者哪一类硬件配置与初始排列相符**，但无法区分同一组内的芯片。例如，Hopper 匹配无法区分 H800、H100 和 H200。

这一软件行为可以直接追溯到 PyTorch 的 DistributionTemplates.h[9]，这是线程网格选择的软件依据。**取证所依赖的“硬件指纹”实际上由硬件 SM 数量与 PyTorch/cuRAND 的索引映射共同产生。若框架修改默认网格或初始化路径，同一 GPU 也可能留下不同排列，因此它更像特定软硬件组合的签名。**

接下来的问题是，这种排列能否在训练后保留足够多，供研究者恢复。**有些权重，例如为训练中从未出现的词语或符号保留的权重，可能完全没有被更新，几乎原样保留初始值。** 研究者可以把这些保留下来的值，直接与候选种子和线程数生成的初始值进行比较。下图 4 展示了这种比较：DeepSeek-V3 的保留权重与 Hopper 排列相符，DeepSeek-V4-Flash 的保留权重则与 Blackwell 排列相符。

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/07.webp)

::: image-caption
图 4：保留的初始值揭示布局。每个点比较一个公开权重与种子重建值；对角线表示一致。每款模型展示 4 条保留行中的 4096 个数值。横轴是按候选种子和布局重新生成的初始值，纵轴是发布权重中对应的值。点阵贴近对角线且相关系数接近 1，说明两组数逐项对应。这里的关键是逐位置比较，单纯比较均值、方差或随机数分布无法识别布局。
:::

### 2.3 训练后的权重可用大样本检测微弱初始相关性

> **即使训练已经改变权重，其中也可能保留初始值的微弱痕迹。** 每个最终权重都等于初始值加上训练期间的全部调整。如果这些调整没有完全抵消或淹没初始差异，部分差异就会保留下来。例如，两个初始值分别为 0.2 和 0.8 的权重，如果都增加约 0.1，之后的相对顺序仍然不变。真实训练中的调整差异大得多，因此单个权重提供的信息很少。但在数十万个权重上，研究者可以检验较大的初始值是否仍倾向于对应较大的最终值。

**下图 5 展示了这种微弱但可测量的关系。** 它是这些权重中的一项发现，并不保证在每次训练后都能保留下来。

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/08.webp)

::: image-caption
图 5：训练后的权重保留较弱痕迹。左、中图平均统计 DeepSeek-V4-Flash 42 层、每层 745472 个权重；Blackwell 布局下 r=0.066、57σ，右图展示单层证据。相关系数 0.066 表示初始值只能解释最终权重很小的一部分变化，不能与图 4 的近乎完全匹配混为一谈。它之所以仍可检测，是因为样本量很大。单层结果较弱，跨层汇总后信号才更清晰。
:::

**这些保留下来的痕迹让研究者可以反向推导**。举一个使用图 1 布局的虚构例子：假设种子 7 使第 1 条线程生成 0.2、−0.5 和 0.8。使用 48 条线程时，这些值进入第 1、49、97 位；使用 40 条线程时，则进入第 1、41、81 位。如果公开权重保留了第一种模式，研究者就可以尝试候选种子和线程数，直到复现它。:mdnice-bold-italic[在实际调查中，研究者比较对应位置上的数千个数值。未经更新的权重可以精确匹配；训练过的权重可能只呈现上述较弱相似性。两种情况中，研究者都寻找最能复现存留模式的组合。]

::: block-1
随后，研究者先用一部分权重找出最匹配的种子和线程数，再用这组参数检查另一部分没有参与搜索的权重，期间不再调整任何设置。如果这部分权重也能匹配，就说明结果并非只在用于搜索的数据上碰巧吻合，证据也更可靠。
:::

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/09.webp)

::: image-caption
图 6：候选布局比较。每款模型只有一个明显峰值：DeepSeek-V3 在 132 SM，V4-Flash 在 148，Kimi K3 在 152，其他候选布局接近零。扫描图中的孤立尖峰比单独报告最高相关系数更有信息量，因为它同时显示其他候选布局的失败情况。用于评分的单元没有参与种子和布局选择，可减少在超大规模搜索中挑选偶然高分所造成的偏差。
:::

> 上图 6 展示了比较结果：DeepSeek-V3 与 Hopper H100 SXM、H200 或 H800 的初始化布局相符；DeepSeek-V4-Flash 与 Blackwell B200/B300 相符；Kimi K3 与 Blackwell GB200/GB300 相符。

在这项调查中，**四家中国公司的六款模型出现了强烈指向 Blackwell 芯片初始化的模式**：DeepSeek 的 DeepSeek-V4-Flash 和 DeepSeek-V4-Pro，Moonshot AI 的 Kimi K3 和 Kimi K3.1-Pro，MiniMax 的 MiniMax-M3，以及蚂蚁集团的 Ling-3.1-flash。V4-Flash 和 MiniMax-M3 与 148-SM 布局相符，另外四款与 152-SM 布局相符。**这些是初始权重的指纹，支持但本身不能证明使用 Blackwell 芯片训练 AI 模型。**

至此，初始化数值的形成和恢复路径已经明确；但从“权重由哪类硬件生成”走到“模型由哪些硬件训练”，中间仍有若干不能由权重直接回答的问题。

## 三、方法能识别初始化环境，不能还原完整训练链路

### 3.1 公开权重与 PyTorch 初始化路径决定方法能否使用

> **尤其需要注意，研究者用来识别模型初始化硬件的取证方法只适用于某些模型。** 这种方法只能分析公开了权重的模型，无法检查闭源模型。它还要求初始化软件在不同硬件上留下不同且可识别的数值排列。在本文考察的 GPU 上，PyTorch 会留下这种排列，百度训练 ERNIE-5.5 使用的 PaddlePaddle 则不会。如果权重是在 CPU 而非 GPU 上初始化的，也不会留下 GPU 指纹，阿里巴巴的几款 Qwen3 模型就是如此。

在这一前提下，找不到 GPU 指纹并不等于模型没有使用 GPU。经过详尽搜索，研究者仍未能从 DeepSeek-V4.1-Flash、Qwen3.5-122B、Qwen3.8-Flash-Next、Qwen3-0.6B 和 1.7B、gpt-oss-120b 及 Grok-1 中识别出 GPU 指纹。

- Qwen3-235B、Qwen3-32B 和 Qwen3.5-9B 在 CPU 上初始化，因此权重中没有 GPU 布局信息。
- 百度 ERNIE-5.5 使用 PaddlePaddle，其随机数生成器不记录芯片布局，研究者只恢复出种子 2760；ERNIE-4.5 也没有找到可识别的指纹。
- 美团 LongCat-2.0 同样没有检出指纹。其模型卡称训练“完全在 AI ASIC 超级节点上”进行；一份后来被删除的微调配置将 `device_arch` 设为 910，并包含 NPU 和 HCCL 选项，研究者据此判断它指向华为昇腾 910。
- Intern-S2 是在阿里巴巴 Qwen3.5-397B 的基础上构建的，因此继承了后者的初始化信息。
- DBRX 和 Llama-4-Scout 的权重无法下载，研究者未能检查。

DeepSeek-V4.1-Flash 还有一项容易误读的公开信息：DeepSeek 官方 DeepInfer[10] 仓库支持这款模型，可在 NVIDIA SM100 GPU 和华为昇腾 950 NPU 上运行，公开性能测试也使用了 SM100。**但这些信息只能说明推理系统支持哪些硬件，不能证明模型初始化或训练使用了 SM100，也无法解释为什么本次搜索没有从它的权重中检出 GPU 指纹。**

### 3.2 初始化硬件不等于全部训练硬件，更不等于芯片位置

> **这种方法识别的是生成初始权重的硬件，无法列出后来参与模型训练的每一种芯片。** 如果一次训练在将要用于训练的同一批 GPU 上创建权重，指纹就同时指向初始化和训练。**但实验室可以在一个系统上生成权重，再转移到另一个系统，也可以在新硬件上继续训练现有模型。**

**仅凭权重无法排除这些可能性。混合集群也有同样限制：如果 NVIDIA 芯片生成部分权重，华为芯片后来参与训练，NVIDIA 模式可能继续存在，却不会揭示华为的参与。** 如果这些痕迹得以保留，不同 NVIDIA 代际可能在各自初始化的部分留下不同模式。在 Kimi K3 中，至少 64 个分别设置种子的进程都留下相同的 152-SM 布局。因此，在考虑下述 AMD 替代解释的前提下，Blackwell 兼容模式支持它被用于初始化，但不能确定整个训练过程都使用 Blackwell。同样，Hopper 模式也不能排除后来在 Blackwell 上训练。

**权重也不能揭示芯片的所有者或所在位置**。Blackwell 系统可以从中国境外的数据中心租用。:mdnice-bold-italic[Megaspeed 是这种渠道的一个现实案例]：CNBC 在 Singapore police probe Nvidia customer Megaspeed over alleged China export violations[11] 中引述 NVIDIA 2025 年 10 月的声明，称该公司在中国境外运营小型商业云，这类运营与世界各地许多公司一样，是当时美国出口管制规则所允许的；同篇报道也记录新加坡警方因涉嫌违反当地法律对 Megaspeed 展开调查，并转引《纽约时报》关于美国商务部调查的报道。**企业声明和调查消息都不能直接套用到本次六款模型，但这个案例说明，境外租用、执法调查与是否违规属于不同问题**。权重证据涉及对硬件的接触；仅凭这些证据，不能确定芯片被走私进入中国，也不能确定发生了违反出口管制的行为。

### 3.3 特殊配置的 MI300X 能模仿布局，数值差异仍指向 NVIDIA

> **其他芯片能否产生这些 Blackwell 兼容模式？** 在本文测试的 NVIDIA 配置中，旧芯片做不到：软件可以少用芯片上的处理单元，却不能让芯片拥有超过物理数量的处理单元。在本文考察的标准 PyTorch 行为下，旧芯片无法生成 148-SM 或 152-SM 布局。面向中国市场的 Blackwell 图形卡每个 SM 使用不同数量的线程，也不会产生这两种线程总数。

AMD 则带来另一种可能。MI300X 通常使用 304 个处理单元，但可以划分为两组 152 个，也可以配置为只使用 148 个。它的随机数软件还能生成与 NVIDIA 相同的底层数列。**这些配置很不寻常，但研究者在实体 MI300X 上确认，当它被限制为使用 152 或 148 个处理单元时，确实能复现研究者归于 Blackwell 的布局**。因此，仅凭布局无法解决这一问题。

为了区分两者，研究者寻找数值本身的微小差异。AMD 和 NVIDIA 在数字生成过程中执行某项计算的方式略有不同。在实体 MI300X 上，DeepSeek-V4-Flash 的保留权重指向 NVIDIA：在两厂商结果不同的 377 个数值中，公开权重有 363 个与 NVIDIA 相符，与 AMD 相符的数量为零。同一测试无法确定另外五款模型，但研究者认为 AMD 解释对它们极不可能。**正常配置的 MI300X 不会产生这两种布局；实验室必须把一整个集群配置成与 Blackwell 芯片相同的处理单元数量。** 其他公开证据也指向 Blackwell：美国官员和媒体报道曾指称 DeepSeek 和 Moonshot AI 使用 Blackwell 芯片，蚂蚁集团的公开代码还包含在 GB300 上生成的基准结果。

这些外围证据的性质并不相同。Add more GPU architectures support by RayWang96 · Pull Request #112[12]中，DeepSeek 工程师于 2025 年 6 月评论“我们没有 SM100 GPU”，SM100 对应 Blackwell；这条历史评论只能说明当时表述，不能判断后来是否获得设备。蚂蚁 cuLA / BENCHMARK_GB300.md[13]则自动生成于 2026 年 3 月 31 日，页面明确列出 NVIDIA GB300、CUDA 12.9 和 PyTorch 2.9.1+cu129。它证明公开项目曾在该环境测试，但不能直接证明 Ling-3.1-flash 的训练位置或规模。

报告还援引 DeepSeek Has Used Banned Nvidia Chips, The Information Says (2)[14]转述 The Information 的匿名信源，声称 DeepSeek 使用经第三国流入的 Blackwell；US Official Says Moonshot Accessed Banned Nvidia Chips (2)[15]则引述白宫科技政策办公室主任 Michael Kratsios，称 Moonshot 获得 GB300 服务器并接触过泰国的 GB300。这些是指控或匿名报道，证据性质与可重复检查的权重数据不同。

说明这些局限后，报告又比较了同一实验室不同代际模型的指纹，并结合厂商公开的硬件信息、CPU 复现脚本和真实 GPU 测试，检查这些证据指向的初始化硬件是否一致。

## 四、从模型代际到真机复核：多层证据如何相互校验

### 4.1 H100、B300、GB200 真机分别复现对应模型

> 为了复现“DeepSeek-V3 对应 Hopper、DeepSeek-V4-Flash 对应 Blackwell”的结果，研究者在 Hopper 架构的 NVIDIA H100 和 Blackwell 架构的 NVIDIA B300 上运行未经修改的 PyTorch。:mdnice-bold-italic[研究者已经确定 DeepSeek 的种子为 953049583，并发现它同时用于 DeepSeek-V3 和 DeepSeek-V4-Flash 的初始化。使用这个种子，H100 复现了 DeepSeek-V3 保留的初始值，却无法复现 V4-Flash；B300 复现了 V4-Flash 的保留值，却无法复现 V3。]

- 在 B300 上，未经修改的 PyTorch 复现了 DeepSeek-V4-Flash 所选 469 行中的 461 行，相关系数均高于 0.99，其中 445 个完整行逐位一致。有 8 个被选中的行在训练中被部分修改。
- 在 H100 上，PyTorch 逐位复现了 DeepSeek-V3 全部 57344 个保留值。两块芯片都无法复现另一款模型的保留行。

把种子加 1 后，两台机器都没有复现任何匹配行。在租用的 GB200 上，未经修改的 PyTorch 使用 Moonshot 的种子 20256586，同样复现了 Kimi K3 的全部 13 条保留行；把种子加 1 后，没有复现任何匹配行。**重复这些检查所需的代码和保留权重已经公开（https://github.com/macrogrants/checkpoint-forensics）；同样的比较也可以在没有 GPU 的情况下运行。**

### 4.2 CPU 脚本用四条保留行选布局，再检查全部保留行

> 配套的 checkpoint-forensics[16]提供这五款模型的保留行和检查代码，在笔记本电脑上几秒即可运行；另一个脚本可在 GPU 上使用未经修改的 PyTorch 重复检查。最小复现流程只有两条命令：

```
pip install numpy scipypython replay.py
```

脚本先用每款模型的前四条保留行，在 16 至 256 个 SM 中逐一重建并计算中位相关系数，选出最高和次高布局；随后用最佳布局检查全部保留行，同时把种子加一再算一次，作为负对照。行号会映射到具体张量位置，MiniMax 的四个张量并行分片则分别处理种子。仓库只附带约 7 MB 的保留行；设置 `REFETCH=1 python replay.py` 可从 Hugging Face 固定版本重新下载，并按 `models.json` 中的哈希检查。

下表为 README 公布的无 GPU 复现结果。本次编译实际运行了同一脚本，五款模型的输出与表中数值一致。“种子+1”和“次优”分别作为错误种子与错误布局的对照。

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/10.webp)

::: image-caption
表 3：配套仓库公布的复现结果。：“中位数 r”与“匹配行数”回答两个问题：前者衡量保留数值的整体拟合程度，后者统计超过单行阈值的行数。次优布局的相关系数接近零，与正确种子、正确布局形成明显间隔；这张表同时呈现了阳性结果和错误种子、错误布局两类负对照。
:::

### 4.3 原版 PyTorch 真机脚本与固定数据版本保证可复现

仓库还给出真实 GPU 上的交叉检查：H100 对 DeepSeek-V3 的 8 行全部逐位匹配，对 V4-Flash 为 0/469；B300 对 V4-Flash 为 461/469、对 MiniMax-M3 为 17/17，对 DeepSeek-V3 和 Kimi K3 均为零；GB200 对 Kimi K3 为 13/13。

所有真机测试中，种子加 1 都没有匹配。运行 `python gpu_check.py` 会调用原版 PyTorch 的 `torch.cuda.manual_seed` 和 `normal_`，由 PyTorch 自己生成数字。作者对全部 32 位种子进行了穷举搜索，但完整搜索代码与统计处理没有包含在这个轻量仓库中。

### 4.4 跨代模型与 K2.7-Code 区分硬件切换和检查点合并

> 真机和脚本复核针对的是选定模型；把检查范围扩大到连续模型，还可以观察初始化布局如何随发布时间变化。**DeepSeek 跨模型代际重复使用同一个种子，Moonshot 则使用同一规则推导种子，因此研究者可以逐款模型追踪各实验室的硬件。** 日期是权重发布的日期。

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/11.webp)

::: image-caption
表 4：各实验室模型指纹、硬件类别与证据。同一实验室多代模型共用初始化时会合并到一行，因此行数少于模型总数。出口列只描述硬件类别与当时规则的对应关系，证据列才描述权重匹配，两列不能相互推导。K2.7-Code 的混合读数需要结合后文的检查点合并解释。† 该结果只完成了一轮分析，尚未重新运行验证。
:::

上表 4 的最后一列用三类标签说明权重保留初始值的程度：

- “精确复制”：权重没有被训练更新，用相应种子和布局重新生成的初始值与公开权重的相关系数 r 高于 0.999。
- “未训练行”：权重同样没有被训练更新，但初始值经过裁剪或取整，因此 r 较低。
- “部分保留”：权重已经过训练，但仍保留一部分初始值的痕迹。

网格扫描图只使用没有参与种子和布局搜索的权重单元。即使穷举全部 32 位种子和所有线程网格，偶然匹配也不会达到 8σ。**六项 Blackwell 结果中，证据最弱的一项也有 20σ，来自 V4-Flash 已经过训练的注意力权重。**

Kimi K2.7-Code 的 254 条保留行来自两个来源：约 80% 是继承自 K2.5 的 Hopper 布局数值，约 20% 是按照 148-SM 布局新生成的随机值，而且每行的混合比例都相同。这种固定比例指向两个检查点的合并，而非混合使用两类硬件。因此，K2.7-Code 不计入六款 Blackwell 模型。

### 4.5 24 款已知硬件模型与完整目录检验方法一致性

> 除了比较不同代际的模型，**研究者还用硬件信息已经公开的模型做了对照**。在 24 个模型案例中，:mdnice-bold-italic[开发者明确说明了训练硬件，取证方法给出的硬件类别全部与披露一致]。

- Meta 的 Llama 3.1 使用 H100 训练，识别结果为 132 个 SM；EleutherAI 的八款 Pythia 模型使用 A100 训练，识别结果为 108 个 SM。
- NVIDIA 的 NVIDIA Nemotron-3 Ultra Technical Report[17]称某个训练阶段使用 GB200，识别结果为 152 个 SM，与 Kimi K3 相同。
- DeepSeek 和 Moonshot 曾披露早期模型使用 H800，报告识别出的 Hopper 布局与此相符，但 H100 SXM 和 H200 也具有相同布局，因此无法据此确认使用的就是 H800。

> 下面表 5 完整目录列出了各款模型的指纹、开发团队披露的硬件和出口状态，便于区分哪些识别结果有公开资料佐证，哪些只能依据权重判断。

- 这 24 个案例包括最初调查中的 21 个，以及后来加入的 Kimi K2.5（H800）、Step-3.5-Flash（H800）和 ZAYA1（AMD MI300X）。
- 其中 11 个是尚未开始训练的第零步检查点，部分模型之间还存在继承关系，不能视为相互独立的样本。

因此，这组结果只能说明方法与已知案例一致，不能当作实测识别准确率。“未发现”表示研究者查阅模型卡、论文和仓库历史后，没有找到硬件说明。

> **表 5 的上标 ¹ 表示硬件信息来自技术报告对整个训练集群的整体说明**：DeepSeek-V2 和 V2-Lite 共用一句“H800 集群”，MoE-16B 写的是“A100 或 H800”，Coder 写的是“A100 和 H800”。MiniMax 的 MiniMax-01 论文描述了 H800 集群，蚂蚁集团的 Ling 2.0 报告称训练使用“Hopper GPU”。

这些披露与研究者的识别结果一致，但不能视为针对每款模型的独立验证。V2-Lite 复用了 MoE-16B 的初始化权重，两者的保留行逐字节一致。

![文章插图](/articles/2026-11-15-gpu-ai-nvidia-blackwell-gpu-1eb36506/images/12.webp)

::: image-caption
表 5：模型签名、公开硬件披露与出口状态。“一致”不等于对同一次训练做了独立硬件验证，部分披露是整份技术报告对集群的整体描述。“尚未解决”表示 132-SM 布局同时兼容多款 Hopper 芯片，不能根据模型发布日期推定设备购买时间、地点或出口合规状态。
:::

上表最后一列“出口状态”的上标对应具体规则：

- ² B200、B300、GB200 和 GB300 自发货前就需取得美国对华出口许可证，目前没有获批报道，AMD MI300X 同样受到管制；
- ³ A100/H100 类别从 2022 年 10 月起受到管制，但具有相同 SM 数量的 A800 和 H800 在 2023 年 10 月前可以出口；
- ⁴ 这些 Hopper 模型最早于 2024 年 12 月以后发布，132-SM 指纹同时兼容 H800、H100 SXM 和 H200，无法判断硬件何时、在何处获得，也不能仅凭读数确定出口合规性。

其余两个标记回到模型证据本身：

- ⁵ Kimi K2.7-Code 的 148-SM 部分已在上一节说明；
- † 对应结果只经过一轮分析，尚未独立重跑。

本简报新增的其余每一行中，第一个列出的模型都经过独立重跑，共享初始化的后续模型没有重跑。这些标记依据美国 2022 年 10 月和 2023 年 10 月的出口规则描述硬件类别，并不认定任何违法行为。

### 4.6 留出权重和 8σ 搜索基准共同约束偶然匹配

> 完成模型层面的交叉核对后，最后一个问题是**统计证据能否排除偶然匹配**。当研究者把公开权重与候选种子和芯片布局生成的数字比较时，即使候选错误，也必然会出现某种相似性。**多大程度的相似性才算证据，取决于比较多少权重：少数几个数字的一致很容易偶然发生，数千个数字的一致则更难用偶然解释。** 报告的统计模型考虑所比较的权重数量，并衡量观察到的匹配超出偶然预期相似性的距离。研究者用标准差，即 sigma，表示这一距离。在统计模型能够正确描述数据随机波动的前提下，分数越高，反对偶然匹配的证据越强。

研究者还必须考虑尝试了多少候选。搜索约 6 万亿个种子与布局组合，意味着有数万亿次得到幸运匹配的机会。**在正态分布模型下，单次比较偶然出现 5 sigma 或以上正向匹配的概率约为 350 万分之一。** 单次测试中这很显眼，但在如此大规模的搜索中出现并不奇怪。因此，研究者把约 8 sigma 作为评估整个搜索中偶然匹配的基准。

这些发现大幅超过这一基准。研究者首先用一组权重选择种子和布局，再在另一组没有参与选择的权重上测试同一组合。这检查所谓指纹是否延伸到了引导研究者发现它的数字之外。:mdnice-bold-italic[六款模型各自最强的证据介于 49 至 1385 sigma；即使报告中最弱的单项测试也达到 20 sigma。在报告的统计模型下，这些结果太强，无法归因于偶然相似。] 它们确立了共享初始化模式的证据；要确定究竟是哪种计算硬件产生了这种模式，以及该硬件是否同时执行训练，则需要前文讨论的另外论证。

## 五、结论：初始化证据较强，训练规模仍依赖假设

> 综合全部结果，Unemployment Labs 认为，公开权重有力支持六款中国模型在 Blackwell 相容硬件上初始化：DeepSeek-V4-Flash、MiniMax-M3 对应 148 SM，DeepSeek-V4-Pro、Kimi K3、Kimi K3.1-Pro、Ling-3.1-flash 对应 152 SM。

V4-Flash 的 377 个厂商差异值中，363 个匹配 NVIDIA、0 个匹配 AMD；其余五款尚无同等判别力测试。

**六款模型最强证据为 49—1385σ，远高于约 6 万亿次搜索的 8σ 偶然基准**。若初始化设备也承担训练，五次任务最佳估计合计约 1.2 万张 Blackwell GPU，Kimi K3 和 DeepSeek-V4-Pro 分别约 4500 张、3000 张，但 MFU、token 数和工期都会改变这一推算。报告确认的是初始化环境及接触相关硬件的证据；芯片位置、获取渠道、完整训练集群和出口合规性仍不清楚。

::: related-title
**参考资料**
:::
[1] Unemployment Labs: *https://unemploymentlabs.com/*

[2] 个人简介: *https://www.willdepue.net/about/*

[3] NVIDIA Nemotron-3 Ultra Technical Report: *https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf*

[4] DeepSeek-V3 Technical Report: *https://arxiv.org/abs/2412.19437*

[5] Kimi K2: Open Agentic Intelligence: *https://arxiv.org/abs/2507.20534*

[6] China’s ByteDance gets access to top Nvidia AI chips in Malaysia – report: *https://technode.global/2026/03/13/bytedance-to-deploy-nvidia-chips-in-malaysia-for-ai-research-wsj/*

[7] Mistral-Large-4-1T-A52B: *https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B*

[8] Frontier Pre-training at Microsoft AI: *https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/*

[9] DistributionTemplates.h: *https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/DistributionTemplates.h*

[10] DeepInfer: *https://github.com/deepseek-ai/DeepInfer*

[11] Singapore police probe Nvidia customer Megaspeed over alleged China export violations: *https://www.cnbc.com/2025/10/10/singapore-us-investigate-nvidia-client-megaspeed-export-controls-violation.html*

[12] Add more GPU architectures support by RayWang96 · Pull Request #112: *https://github.com/deepseek-ai/DeepGEMM/pull/112*

[13] cuLA / BENCHMARK_GB300.md: *https://github.com/inclusionAI/cuLA/blob/main/BENCHMARK_GB300.md*

[14] DeepSeek Has Used Banned Nvidia Chips, The Information Says (2): *https://news.bgov.com/tech-and-telecom-law/deepseek-has-used-banned-nvidia-chips-the-information-says-2*

[15] US Official Says Moonshot Accessed Banned Nvidia Chips (2): *https://news.bgov.com/artificial-intelligence/white-house-official-says-moonshot-accessed-banned-nvidia-chips*

[16] checkpoint-forensics: *https://github.com/macrogrants/checkpoint-forensics*

[17] NVIDIA Nemotron-3 Ultra Technical Report: *https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf*

::: related-title
**相关推荐**
:::

::: related-links
- **[开源数千页逆向文档，覆盖 NVIDIA GPU、Google TPU、AWS Trainium 三大加速器软件栈的逆向工程全景](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447905331&idx=1&sn=c10f37227ebe1fb16fdb248d7eb71333&scene=21#wechat_redirect)**
- **[SASS King 的逆向工程：用证据流水线重启 GPU 底层公开知识，把消费级 Blackwell 拆成 29 条可复用审计签名](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447902119&idx=1&sn=58a34c2173c2dd10d138a83137f9523f&scene=21#wechat_redirect)**
- **[击穿 NVIDIA SASS 逆向核心瓶颈！佐治亚理工 CuLifter：让 SASS 二进制可分析、可编译、可跨平台](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447902934&idx=1&sn=f64fb74aba33a49e509b5de97bd4acee&scene=21#wechat_redirect)**

:::
