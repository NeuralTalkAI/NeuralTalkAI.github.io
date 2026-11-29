**C投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

![文章插图](/articles/2026-11-16-ai-infra-tpu-deepseek-llm-ed423974/images/01.webp)

https://allrouter.cc/sign-up?aff=rw9_ki2sqfio

> AI Infra 简报串联起过去一周半导体、模型架构、基础设施工程与具身智能等全链路动态，核心技术与行业洞察聚焦九大关键方向。

硬件端，谷歌单年推出 4 款第八代 TPU 系统，8i Max 采用双芯片封装实现算力与 HBM 带宽翻倍，主打长上下文与高密度部署；8tx 集成硬件级机密计算，延迟较前代最高降低 50%。

::: related-title
**相关推荐**
:::

::: related-links
- **[LLM 推理系统综述：从内存管理、系统架构到严峻挑战](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447892359&idx=1&sn=8c14f38e11cc07e5daa5c298e1f99c22&scene=21#wechat_redirect)**
- **[KernelWiki：Blackwell 内核调优的 Wikipedia，将2179个PR、48篇综述、20篇博客、11篇官方文档和7场竞赛，压缩成结构化技能](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447901711&idx=1&sn=ded74b498ed6a51e8b99b82244cd2f0e&scene=21#wechat_redirect)**
- **[硬件视角下 LLM 推理加速综述（第三篇）：各硬件平台加速方法之算子优化、异构协作、同构协作](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447889230&idx=1&sn=65063cc2cc1ef1e591cb8d68b4477d01&scene=21#wechat_redirect)**

:::

> 架构与推理优化层面，**119 页行业综述系统拆解 Transformer 之后的下一代 LLM 设计空间**，归纳四大方向十大设计维度，明确规范解码器仍是当前行业基线；**腾讯优图开源 DSpine 并行投机解码方案**，通过逐层注入相邻因果特征将平均接受长度提升 27.8%，SGLang 吞吐平均提升 23.3%。

工程生态与前沿研究双线推进：英伟达资深工程师撰文澄清 **CUDA 并非技术护城河，本质是全链路客户体验，核心壁垒在于人才积累与战略愿景**；两篇行业复盘分别**拆解 AI Infra 博士求职的两类面试范式**，以及从算子竞赛切入大厂实习的成长路径。:mdnice-bold-italic[社区侧去审查版 9B DeepSeek 蒸馏模型] 将拒答率降至 3% 且性能损耗极小，登顶 Hugging Face 趋势榜；doubleAI 团队验证**编程智能体可介入训练循环完成 “机制干预” 与自我架构调整**，实现性能阶跃提升。

::: block-1
研究综述维度，80 页 **AI4AI 综述** 按决策控制权划分 L0-L3 四级体系，提出递归自我改进需经独立验证方可成立；:mdnice-highlight[具身智能 AEI 综述划定 L0-L5 人机责任阶梯，指出行业瓶颈不在模型而在基建、安全契约与数据飞轮]，长期无人值守的 L4 阶段尚未得到实证支撑。
:::

## 本文目录

> :mdnice-bold-italic[注：前两章是 AI 投融资和半导体相关的新闻，不感兴趣可直接跳过]

- 一、产业、资本与政策
- 二、半导体、芯片与硬件供应链
- 三、模型、架构与 AI 产品
- 四、训练、推理与基础设施工程
- 五、Agent 系统与自动化科研
- 六、具身智能与机器人
- 结语：从单点突破走向系统验证

![文章插图](/articles/2026-11-16-ai-infra-tpu-deepseek-llm-ed423974/images/02.webp)

## 一、产业、资本与政策

关键词：公司治理、**融资上市**、:mdnice-bold-italic[产业投资]、**政策目标**、商业兑现

- 英伟达：被指通过向台积电超额下单、补贴客户采购“自导自演”GPU 缺货潮，当前已锁定的晶圆与内存库存压力陡增，同时核心大客户正加速转向自研芯片。
- Anthropic 启动 IPO 路演，拟发行 8.25 亿股普通股、发行价 70–78 美元，最高估值约 1.4 万亿美元；谷歌、英伟达等科技巨头合计认购 260 亿美元特殊股份，公司 10 月底年化收入约 810 亿美元。
- OpenAI 2026 年 Q3 营收约 100 亿美元、环比增近 50%（年化约 500 亿美元），同期经营亏损达 109 亿美元；本轮募资目标从超 300 亿美元下调至最高 200 亿，截至 11 月中旬累计募资约 150 亿美元。
- 阿里巴巴拟分拆平头哥赴港交所独立上市，已获联交所确认；平头哥覆盖 AI 芯片、CPU、SSD 主控等产品线，真武芯片累计出货 56 万片，年化营收达百亿元，国内 AI 加速卡份额 7%居国产第二，机构估值区间 200 亿–830 亿美元分歧显著。
- Alphabet：美国 SEC 13F 文件显示，Alphabet 截至 2026 年 9 月末持有高通 297.7 万股股份，对应季末市值约 5.48 亿美元，占其总持仓比例仅 0.6%。
- Mercor：作为 AI 评测与后训练服务商，完成 7.5 亿美元 D 轮融资，投后估值 200 亿美元，英伟达、Salesforce 等参投；平台专家网络超 500 万人，年化毛收入 30 亿美元，推理支出已达员工薪酬 3 倍，资金投向评测基建与智能体训练环境。
- 北京具身：发布 2026—2028 年具身智能产业行动方案，目标 2028 年培育 5 家以上国际一流人形机器人整机企业，京津冀整机产能占全国 25%、关键零部件配套率超 60%，配套建设超 5 万 PFlops 专用算力与百万小时场景数据集。
- 曦选创智：沐曦与优必选联合发起的曦选创智完成 5 亿元天使轮融资，投后估值 40 亿元；主打机器人“大小脑一体”主控 SoC，以国产 GPGPU 为核心技术路线对标英伟达 Thor，计划 2027 年推出验证平台、2028 年实现量产。
- 通芯智能：朱松纯团队孵化成立半年完成 AGI 芯片架构立项，基于 CUV 认知框架打造三核混合存算架构，云端产品对标 B300、端侧对标 Thor，预计 2026 年 12 月完成 FPGA 原型验证，已获数亿元融资。

## 二、半导体、芯片与硬件供应链

关键词：**先进制程**、EUV 产能、存储供给、**先进封装**、芯片架构

- 台积电：2026 年 10 月合并营收 5868.9 亿新台币（环比+14.7%、同比+59.7%），创单月历史新高；前 10 月累计 4.49 万亿新台币（同比+43.3%），增长主因 AI 需求强劲与 2nm 工艺爬坡，四季度营收指引 523–543 亿美元。
- ASML：确认 2027–2028 年 EUV 光刻机产能无法满足需求，三星、SK 海力士各投入 10–20 万亿韩元争抢交付顺位；SK 海力士已签订 11.95 万亿韩元采购单（2027 年底交付），三星配合平泽 P5 产线提前布局，ASML 2026 年 EUV 出货约 65 台，两年各扩产 30%仍存缺口。
- 特斯拉与 SpaceX：规划 2032 年后晶圆月产能达 100 万片（约 70 万片存储、30 万片计算芯片），存储规模接近三星 DRAM 总产能；计划 2027 年奥斯汀产出 SRAM 测试芯片、2028 年下半年量产，一期投资 168 亿美元，产能落地节奏与分配方案尚不明确。
- Synopsys 刊文指出 2nm 节点大型 SoC 设计成本预计达 7.25 亿美元，执行风险（流片延期、重流片）已取代 IP 授权费成为核心成本变量；3nm 数据中心 SoC 延期 7.2 个月损失约 1.04 亿美元，单次重流片总敞口达 1.12 亿美元，建议采用统一验证的 Foundation IP 平台降低整合风险。
- 特斯拉将 AI 加速器：全线更名“SI（Super Intelligence）”系列，SI5（台积电 3nm/三星 2nm、MCM 封装）算力达 SI4 的 40 倍、接近量产；SI6 采用 2nm 工艺（三星代工至 2033 年），目标 80 倍算力与 144GB 内存，2029–2030 年推出；Dojo D3 回归，放弃晶圆级架构改用芯粒+堆叠 HBM 方案，面向太空与训练场景优化。
- 谷歌：发布第八代 TPU 两款新系统，8i Max 采用双芯片封装，算力、SRAM 与 HBM 带宽翻倍，主打百万 token 长上下文与单机柜高密度；8tx 集成硬件级机密计算，延迟较 8t 最高降低 50%；系谷歌首次单年推出 4 款 TPU 系统，全球客户近百家。
- AMD：Zen 架构师 Mike Clark 透露 Zen 6c 定位从“密度核”反转升级为性能核，32 核配置 128MB L3 缓存，SPECint 2026 性能追平 Zen 5 服务器 CPU 且频率显著更低；架构优化调度器、向量带宽与分支预测，新增 VNNI 指令适配端侧 AI 负载。
- 华为：发布麒麟 9050 系列芯片，首发“逻辑折叠”三维协同设计技术，晶体管密度提升 53.5%；CPU 多核性能+23%，NPU 算力+140%、功耗-66%，可端侧运行 30B MoE 大模型，GPU 性能+40%，支持 2 亿像素 AI 融合拍照，目前已量产。

## 三、模型、架构与 AI 产品

关键词：模型发布、专用决策、多模态、架构综述、AI 产品

### 3.1 通用与轻量模型新品：阿里 Qwen4-Max 预览版、谷歌 Gemini 4 Hydrogen、Meta Muse Ember 轻量模型

#### 阿里官宣 Qwen4：正式版还没来，Qwen4-Max 预览版先上桌，只卖订阅、11 月 25 日下线 | 阿里云千问官方

- 溯源链接：https://x.com/Alibaba_Qwen/status/2120335993643684315

> 11 月 11 日 10 时，千问官方账号宣布 Qwen4 即将发布，只给方向——知识理解更深、世界感知更立体、Coding 与 Agentic 进阶——未给日期。

同一刻，旗舰 Qwen4-Max 预览版（qwen4-max-preview）在阿里云百炼 Token Plan 上线：1M token 上下文，最大输出 393,216 token（思考与回答共享），支持文本、图片、视频输入与工具调用，兼容 OpenAI 与 Anthropic 接口。

预览期仅到 11 月 25 日 24 时，期间不变更、结束后下线；只支持订阅，不开放按量计费。Lite 39 元/月、新客 19.5 元/月，预览期用量低至 2 折、夜间再 4 折。参数规模、基准跑分、开源与正式定价均未公布。这是"文档先行"的抢跑：两周窗口换真实反馈，同时把用户圈进订阅制——能评估，不可押注。

#### Meta 发布最小模型 Muse Ember：三分之一成本追平 Claude Haiku 5.5，智能指数同为 36 | Meta AI

- Muse Ember: High-Efficiency Agentic Modeling
- 溯源链接：https://research.meta.ai/blog/muse-ember

> Meta 于 2026 年 11 月 9 日发布 Muse Ember，称其为自家最小、最高效的模型。

**它瞄准的是智能体一天里反复执行上百次的动作**：工具调用、编码子任务、路由、信息抽取和长文档解析。模型以 muse-ember-1.0 上线 Muse Code 与 Meta Model API，:mdnice-bold-italic[每百万输入 token 收费 0.10 美元、缓存输入 0.004 美元、输出 0.50 美元，支持 100 万 token 上下文和 51.2 万 token 输出，原生理解文本、图像、音频与视频。]

官方称它以约三分之一成本追平 Claude Haiku 5.5 的最好成绩，Artificial Analysis 智能指数 36 分与 Haiku 并列、高于 GPT-6 Luna 的 28 分，单任务成本约 0.14 美元，约为自家 Muse Spark 1.3（2.39 美元）的十七分之一，并称全榜单没有模型能在更低成本下拿到更高分。

#### 谷歌发布 Gemini 4 Hydrogen：1M 上下文、四档思考，比 3.8 Flash 快 2.5 倍 | Google

- 溯源链接：https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-hydrogen/

> 2026 年 11 月 12 日，谷歌发布 Gemini 4 家族第三款模型 Hydrogen，定位日常主力，专攻高频编程与智能体任务。它提供 100 万 token 统一上下文和低、中、高、超高四档思考，定价为每百万输入 1.5 美元、输出 7.5 美元，并首次让 Gemini 4 进入免费层：应用与接口均免费。

谷歌称其默认档比上一代 3.8 Flash 快 2.5 倍，编造事实减少逾八成。第三方 AA 智能指数上，它默认档 51 分、最高档 54 分，超过自家旗舰 Argon 的 50 分，但低于 Carbon 的 60 分与 Sonnet 5.5 的 55 分。同批上线的编排器让 Carbon 规划、Hydrogen 执行，官方测试成功率接近纯 Carbon，额度消耗少 24%、速度快 19%。真正被改写的是执行层：智能体单任务成本与延迟被重新定价，多模型分工从概念走向产品化。

### 3.2 专用模型

#### 谷歌发布首个决策模型 Gemini Decision 1：一次调用回答 1000 道判断题，输出免费 | Google DeepMind

- 溯源链接：https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/

> 2026 年 11 月 11 日，**Google DeepMind 发布首个决策模型 Gemini Decision 1，同步上线 Gemini Decisions API——它只做判断，不写回答。**

面对同一份多模态输入（文本、图像、音频、视频、PDF，上下文 256K），**一次前向推理最多并行回答 1000 个结构化问题**：是非题、最多 255 个选项的多选题、最多 255 级的打分题；每题都返回概率与置信度，:mdnice-bold-italic[整轮延迟约 150–250 毫秒，可用来做工具选择、策略校验、模型路由、上下文质量评估等批量判断。]

**计费只算输入，0.1 美元/百万 Token，输出免费，已在 Google AI Studio 发放免费额度**。谷歌自己公布的 9 项评测中，Gemini Decision 1 有 7 项高于 Jev 1.14 与 OpenAI Decisions API，JevBench 高 2.2 个百分点，音频与视频两项只有它有成绩，并称同等评测下比 Gemini 3.5 Flash-Lite 便宜约 5 倍；但第三方 Artificial Analysis 给出的决策指数只有 66 分，与 Jev 并列，落后榜首 73 分，每百万任务成本 345 美元，价格偏高。

决策模型正成为独立品类：OpenAI 的 Decisions API 在 10 月刚转正，微软也推出了 Microsoft-Decision-1。

#### 去审查版 DeepSeek：把拒答拆掉之后，DeepSeek 蒸馏的 9B 模型登顶 HF 趋势榜 | Hugging Face

- DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic
- 溯源链接：https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic
- 相关项目：https://heretic-project.org

> 10 月 30 日，社区开发者 xtools-at 在 Hugging Face 发布去审查版 **9B 模型 DeepSeek-V4-Pro-Qwen3.5-9B。**

底座由 Jackrong 用 DeepSeek-V4-Pro 生成约 25 万条数学与理工科样本、先 SFT 再用 GSPO 强化学习微调的蒸馏模型；其后用 Heretic 2.0 做无训练改造，只在第 9–24 层做任意秩消融。

模型卡自测：拒**答由 100/100 降至 3/100，KL 散度仅 0.0422，几乎不再拒绝、偏移极小。** 底座 GSM8K 四次均值 94.50%、MMLU-Pro 三科均值 90.53%，**比 Qwen3.5-9B 高 0.93 分，答对一题少用 36.1% token。两周获 7372 点赞、2.4 万下载登顶趋势榜。** 可见拒答更像可剥离的行为层而非能力，但这仍是未做全面安全评估的社区实验模型。

### 3.3 架构综述与前沿观点

#### 「AI 就是计算，计算就是 AI」：李飞飞与苏姿丰在 CoRL 2026 聊了什么 | CoRL 2026

- 溯源链接：https://www.youtube.com/watch?v=vzyHMAlvglU

> 11 月 11 日下午，CoRL 2026 进入第三天，李飞飞在奥斯汀发布 World Labs 的统一世界模型 Atlas：从零预训练的多模态自回归扩散 Transformer，用相机位姿预测下一视角，一个模型打通稠密重建、稀疏重建与纯生成；据她现场披露，第三方 Rapidata 约 50 万次人工判断的相机控制评测中 Atlas 排名第一。

随后她与 AMD CEO 苏姿丰对谈：**苏姿丰称物理 AI 是未来数年数千亿美元级机会、仍处极早期，并表示会拿部分算力支持高校与长期研究；李飞飞称机器人会把算力推向下一个台阶。** 两人都不押注单一范式，也都认为 AI 再强，人类智能与好奇心依然稀缺。

#### 综述：Transformer 之后的下一代大模型架构

- Survey of Large Language Model Architectures beyond Transformers
- 溯源链接：https://www.preprints.org/manuscript/202610.1532
- 开源信息：SurveyLLMArch/LLMArchitectureSurvey

> 这份 119 页、16 章的综述并不提出新架构，而是把默认解码器还原为一组可改的假设：固定分词与位置编码、每层同一种混合算子、稠密前馈、所有 token 同深度、只追加的 token 级 KV cache、只预测并立即提交下一个 token。

正文梳理高效注意力与 KV cache 管理（token、head、维度、层）、线性复杂度序列模型（RNN、fast weights、SSM、线性化注意力，常与 softmax 注意力按约 3:1 交错）、MoE、激活与归一化/残差、位置编码与分词、多 token 预测与自适应/循环深度，并以 LLaMA、DeepSeek-V2/V3、Jamba、Qwen3-Next、Kimi Linear 等开源家族归纳四种组合模式。

第 15 章据此重写为 4 个方向（处理结构、变换动力学、状态管理、输出承诺）下的 10 个设计维度。三个结论：规范解码器仍是基线；该比较的是联合配置而非模块清单；设计空间由负载均衡、kernel、信用分配与缓存界定。

## 四、训练、推理与基础设施工程

关键词：硬件计时、推理加速、强化学习、系统安全、工程生态

### tencent/dspine: DSpine: 并行起草，逐层条件！腾讯优图开源 DSpine，把相邻因果注入做进投机解码的每一层 | 腾讯优图

- DSpine: Parallel Speculative Decoding via Sequential Causal Injection
- 溯源链接：https://arxiv.org/abs/2609.36173
- 开源信息：https://github.com/tencent/dspine

> 并行投机解码一次前向草拟整块候选，但各位置独立选词，容易拼出互相矛盾的 token；前缀一旦被拒，整块草稿随之作废。**作者先对 DFlash 做诊断：浅层早位置已能读出可恢复的预测，把正确前缀特征从早层持续注入**，连续正确 token 数相对提升 6.7%；仅把相邻前驱换成草稿预测，后继准确率平均下降 31.8 个百分点，而同一个正确前驱越早注入，后继准确率比越晚注入高 14.8 个百分点。

据此提出 DSpine：每层用门控相邻注入把前驱的预测特征写进后继，用目标模型 LM head 的输出嵌入构造统一迁移空间，并以逐层余弦监督让特征在浅层成形；解码端用 K=16 的转移缓存并行算完全部候选对，把串行条件解码降为查表。

在 Qwen3-4B/8B 的七项数学、代码、对话基准上，Qwen3-8B 的平均接受长度由 DFlash 的 3.77 升至 4.82（+27.8%），SGLang 吞吐比 DFlash 平均高 23.3%，每轮注入开销不超过 0.15 ms。

### FireFlash: GLM-5.3-Flash 全参数强化学习配方，单任务成本降至 Fable 5 三十分之一 | AgentEconomics.org

- Agentic RL Recipe: Scaling GLM-5.3-Flash with Asynchronous Full-Parameter RL
- 溯源链接：https://agenteconomics.org/posts/agentic-rl-recipe

> FireFlash **从 GLM-5.3-Flash 做 320B 全参 RL，用 64 张 B300、不到 5 天即达性价比前沿**：Terminal-Bench 4.0 从 35.8% 升到 46.2%，追平 Fable 5；DeepSWE v1.1 至 68.8%。按基座挂牌价单次试验 0.72，Fable5 最高努力档 0.72，Fable5 最高努力档 22.02，单任务成本差 30 倍以上。

配方五点：训练与采样各占一半 GPU、全异步，容忍 6 个版本陈旧的 rollout；留初始通过率 15%–85% 的任务，零信号组由 48% 降到 10.2%；九道闸门滤掉坏任务，长度奖励使解算 token 降到 0.84 倍而不损精度；训练与评测共用同一 harness（高 Claude Code 4.4 分），压缩与后台执行再省三分之一成本；GRPO 配截断重要性采样与 score centering，免 KL 惩罚。

### Blackwell 的硬件级 kernel 计时：CUPTI HES 实测，高并发开销不到 1% | 知乎 @SuSun

- 溯源链接：https://zhuanlan.zhihu.com/p/2101788423593911018

> Blackwell 新增硬件可观测能力 HES：kernel 的起止时间戳由 GPU 自己写入，CUPTI 只需在创建 CUDA context 前设好 ENABLE_HES、再订阅 CONCURRENT_KERNEL，就能通过异步缓冲拿到纳秒级起止时间。

作者把它接进自研运行时 Kern，按 manifest 的 call 名归位，一次 decode forward 的数千个 kernel 被拆成 compute、comm、idle 计数，每 30 分钟落一个 Parquet，33 ms 的 batch 每秒可产出约 30 份拆解。

DP4/EP4 的 DeepSeek-V4.1 Flash 上，人为拖慢 rank 2 后看板立刻显示该卡 compute 尖峰与他卡通信抬升；prefill 侧量出 DPLB 损耗接近 13%，各层 MoE 5.66–8.05 ms。开销方面，graph 单节点 0.8 μs 降到 0.6 μs，P99 1344 ns 降到 704 ns；Qwen3-4B 上 c1 每步多 115 μs，c48 只多 64 μs、低于 1%。

限制也很直接：MPS/MIG 不可用、不能晚挂、开启后关不掉，128 MB 硬件 buffer 需自行定期 flush。稳定性上，CUDA 13.4 才修掉 HES 的堆损坏、graph 实例化竞态崩溃与每个 kernel 记录约 100 B 的泄漏，作者在 13.3 上跑下来也没遇到太多问题。

### 一位 CUDA 工程师眼中的英伟达护城河：CUDA 只是表象，灵魂在人与愿景 | X @fiigii

- NVIDIA's True Moat is Not CUDA
- 作者：Fei Peng（彭飞），账号 @fiigii，英伟达编译器工程师（CUDA 编译器 / CuTe DSL）
- 溯源链接：https://x.com/fiigii/status/2121055679259840982

> 英伟达编译器工程师彭飞（音译，Fei Peng）在黄仁勋辞职次日发文，**公开、直接地反驳“CUDA 是英伟达护城河”这一流行判断。他依据自己在 CUDA 编译器、库与 DSL 上八年、跨 Volta 至 Rubin 的一线经历指出，把 CUDA 视为编程语言加海量存量软件，是对它极其天真的误解**；CUDA 实为英伟达全部能力的总和，是一种由客户体验定义的产品——从降低 GPU 编程门槛、工程师贴身解决性能问题，到把计算平台从桌面扩展到超大规模数据中心、提前数年锁定晶圆与 HBM 产能。

他认为，**支撑这一切的并非某项技术优势，而是公司内日复一日的集体投入，把这些人才凝聚起来、给出共同愿景的正是黄仁勋。** 回顾 2006 年起近十年的投入期，他称那是顶着毛利受损、市场未成熟与董事会质疑的坚持，直到深度学习爆发才兑现。这一判断并非唱衰技术，而是:mdnice-bold-italic[把护城河的归属从技术资产重新指向人。]

::: block-1
:mdnice-highlight[全文的结论十分尖锐而悲观：黄仁勋去职不会让英伟达失去商业价值，却抽走了公司的灵魂]；若创始人今日被如此对待，当年建设 CUDA 的人明日亦难幸免，故断言“英伟达已死”。关键结论有三点：

- 其一，CUDA 并非护城河，它只是英伟达全部能力被交付给客户后形成的“体验”；
- 其二，真正的护城河是人才，以及把人才组织起来的人（黄仁勋）；
- 其三，黄仁勋去职不致命于商业，却抽掉了公司的灵魂，因此作者给出“NVIDIA is dead”的判断。
:::

### AI Infra 博士面了三家大厂：Head Manager 首面，B 厂还要现场手写算子 | 知乎 @ZhangZ

- 溯源链接：https://zhuanlan.zhihu.com/p/2079535893883392746

> 作者是 AI Infra 方向博士，按公司逐家复盘了 A、B、C 三家大厂的面试。

- A 厂第一轮就由 head manager 出面，考察的恰好是作者最不熟悉的 AI Infra 技术分支，这也说明大厂面试官常按团队真实业务方向出题，方向匹配度比通用八股更关键。
- B 厂偏业务落地：先算法笔试，再进现场算子 coding，之后多轮面试被反复追问技术细节，覆盖 vLLM、SGLang、GEMM、FlashAttention、PD 分离、分布式训练/推理，以及算子 profile 优化流程。

从 A、B 两厂可见，考察重心并不相同：一类由管理者评估技术广度与方向契合，一类直接检验能否把算子写出来、把性能瓶颈定位到具体环节。对 AI Infra 求职者最直接的启示是，推理框架源码、算子实现、并行与性能分析必须能落到代码和数字上，只背概念很难撑过现场的追问。

### 从昇腾算子赛到华为实习：我入门 AI Infra 的真实路径 | 知乎 @ShwStone

- 从昇腾算子赛到华为实习：我入门 AI Infra 的真实路径
- 溯源链接：https://zhuanlan.zhihu.com/p/2104752198072657356

> 西安交大 ACM 校队成员 ShwStone 复盘了自己闯入 AI Infra 的路径：被教练叫去凑人数参加昇腾算子挑战赛第三季，两周自学算子开发，拿到校内第六；一年后的第七季用一个月的课余时间完成五道题，校内第一、一题登顶。

2026 年寒假在沐曦冬令营接触 MACA C 与 SIMT 思维；5 月线下赛意外夺冠，凭赛事积累进入华为实习，参与 vLLM 昇腾插件（vllm-project/afd-plugin）适配。

::: block-1
:mdnice-bold-italic[他坦言实习成果离开平台无法复现，算子题也已被 AI 橄榄，但仍看好这行：需求随 AI 走、护城河较深、系统场景多样，旧锤子解决新问题，被 AGI 取代更晚] ——14 亿人口、140.19 万亿 GDP 中 10% 被赋能需 1.4 亿人、以十年计。理想是普惠的智能。
:::

## 五、Agent 系统与自动化科研

关键词：模型路由、多智能体、递归改进、自动科研、闭环搜索

### Route Anything：不换更强的模型，换一个会挑模型的系统，Route Anything 算清了“选对模型”能赚多少 | arXiv / NUS

- Route Anything: Learned Model Routing for Efficient Inference
- 溯源链接：https://arxiv.org/abs/2611.05275

> **与其训练一个全能模型，不如训练一个会挑模型的系统。** 新加坡国立大学等提出的 Route Anything，把语言模型、图像/视频/语音生成器与机器人策略统一视为“候选”，按质量—成本决定每个输入交给谁。

团队建成覆盖 25 个基准、452 种候选配置、374,401 次评分运行的全模态轨迹矩阵，并给出路由理论：**能拿到什么信息，决定上限。** 逐输入 oracle 比各基准最佳固定候选平均高 5.4 分，学到的路由只拿到 0.3 分（视频生成 +2.1 分）；机器人场景靠三帧画面读环境，成功率 71.6%，高于最佳单一策略的 70.5%，策略耗时少 24%。

::: block-1
相对参考模型，路由平均提效 8.82 倍，代码 25.5 倍、文本问答 7.1 倍。:mdnice-highlight[关键启示：学各候选的结果胜过学“赢家”，因 94% 的赢家标签由延迟打平决定。]
:::

### doubleAI: LLM 能不能在训练中重新设计自己？编程智能体介入训练循环做“机制干预” | DoubleAI Research

- Can LLMs Redesign Themselves as They Train?
- 溯源链接：https://www.doubleai.com/research/can-llms-redesign-themselves-as-they-train

> 训练再久也只有权重在变，优化器、数据配比、架构都由人预设。doubleAI 把编程智能体放进训练循环做“机制干预”：读网络内部状态，趁它还在学习就改数据、目标、更新规则乃至架构，工具也自己造。自造的“幻影梯度”是损失对残差流表示的梯度，用来定位梯度下降学不会的需求。

nanochat 上插入三个代码层，验证损失逐级下台阶；同一查找层中途插入比从头装上长程召回高 17 个点。CLRS-Text 上，普通训练只在见过的长度上有效、中间仅 33%，十个代码层抬到 79%，总体 55%→84%，训练翻倍也补不上。

::: block-1
最激进的是自我手术：763B 的 DeepSeek-V4.1-Flash 用深层残差流探针判断对错、重采样错答，AIME/HMMT 2026 无思考 64%→71%。:mdnice-highlight[作者称这仍是早期迹象，但可读可验证的代码既利于对齐，也指向递归自我改进。]
:::

### 「自我改进不是递归自我改进」：李飞飞追问，Jeff Dean 给出了判定标准 | YouTube / 斯坦福 HAI

- Jeff Dean & Fei-Fei Li: Defining Recursive Self-Improvement
- 溯源链接：https://www.youtube.com/watch?v=ooGKNwJWdb8

> 2026 年 10 月 28 日，斯坦福 HAI 年会闭幕主题演讲，Jeff Dean 先讲新公司，再与李飞飞对谈。8 月离开谷歌后，他与 Sanjay Ghemawat、Quoc Le、Oriol Vinyals 创办公共效益公司 Discovery Loop，把「提出实验—实现运行—评估—决定下一步」的科研闭环自动化：先做机器学习研究、机器学习工程和硬件设计这类可全程数字化的领域，用数万至数十万级智能体同时提高实验的数量与质量，目标是让领域专家产出放大 20 到 50 倍。

成立前三周，团队做了约 400 场面试，已有约 20 条自动改进回路在跑。对谈的核心是概念区分：**自我改进只是优化某个任务的解，递归自我改进才是改进「提出改进方案的系统」本身。** Dean 据此给热潮降温：训练、算力、评估都是真实物理过程，自动化会提速，但不会让循环无限快；他也不认为动辄 500 页、机器可验证的 Lean 证明等于数学进步，因为优雅、可迁移的方法未必留得下。

### AI4AI 综述：从人定方向、人定空间，到 AI 定义「什么算进步」 | Preprints.org

- AI4AI: A Survey on Autonomous AI Research and Discovery Loops
- 溯源链接：https://www.preprints.org/manuscript/202610.2999/v1
- 开源信息：ai4ai-research/ai4ai-research.github.io

> AI 已经在改 AI，但它到底在哪些环节自己拍板？这篇 80 页、引用 336 条文献的综述把 AI 研发看作「提出候选—评估—选择」的发现回路，抽出三个决策：搜索方向（往哪找）、搜索空间（能改什么）、评估信号（什么算进步）。

每个决策由人还是 AI 提供，记成 $⟨D,S,E⟩$ 责任档案；再按 $E>S>D$ 的优先级归入 L0–L3 四个控制来源等级。要紧的是，等级标的是控制来源、不是能力：能跑通整套科研流程的系统，仍可能由人定义目标、边界与成功标准；反过来，AI 也能构造评估信号，实验却由人做。

::: block-1
**用这套坐标，Learning、Inference、Data、Infrastructure 四类产物被放进同一个参照系。** 评估口径随之改口：不只看下游分数，还要看决策质量、发现效率、迁移、评估者独立性与优化压力下的稳健性。:mdnice-highlight[对超级智能，作者只给条件不给结论——递归自我改进须被证明可持续、且经独立评估验证，否则「越跑越强」可能只是自评标准在退让。]
:::

## 六、具身智能与机器人

关键词：真机策略、世界模型、异构触觉、结构扩展、持续自治

### supermimic/supermimic: SuperMimic: 一张 H100 跑 3 小时，赢过 128 张 L40 训 7 天：砍掉人形动作跟踪算力成本 1000 倍 | arXiv / UC Berkeley

- SuperMimic: Accelerating Embodied Action Tracking via Differentiable World Models
- 溯源链接：https://arxiv.org/abs/2610.28480
- 项目主页：https://supermimic.github.io/

> 人形机器人想掌握整个动作库，现有做法要么把单动作专家蒸馏成通用策略，要么用集群算力硬训一个策略，算力是共同瓶颈。**UC Berkeley 的 SuperMimic 改用一个可微世界模型摊薄所有动作的学习成本**：世界模型从标准刚体仿真器 MuJoCo Warp 的日志转移中拟合，随策略逐轮更新，策略梯度由短程想象 rollout 的反向传播给出——32 步想象配 critic 自举回报，全程不对仿真器求导。

单张 H100 训练 3 小时（3 GPU-hours，含完整训练循环），归一化回报即超过 SONIC 用 128 张 L40 训 7 天（约 2.1 万 GPU-hours）的检查点，GPU-hours 降低逾 1000 倍；129,514 个基准动作（对两法均为训练动作，失败指触发训练终止）中仅失败 25 个，SONIC 失败 179 个，两张 GPU 训 9.8 小时后失败归零。

世界模型预测误差在 1–264 小时数据上稳定在 0.007–0.011，所用 264.56 小时数据仅为 SONIC 的 2.3 分之一。同一策略零样本部署到 Unitree G1，覆盖空翻等动态动作。**作者由此认为，算力不再是动作跟踪规模化的瓶颈，动作跟踪的 scaling law 因而变得可测。**

### Gemini Robotics 2.5 的真机成绩单：表现提升 30%~100%、速度快 20%~30% | Google DeepMind

- Gemini Robotics 2.5: Accelerating Real-World Physical Intelligence
- 溯源链接：https://deepmind.google/blog/gemini-robotics-2-5-accelerates-real-world-physical-intelligence/

> Google DeepMind 于 11 月 10 日发布 Gemini Robotics 2.5，官方称其为目前最强的视觉-语言-动作（VLA）模型，重点提升真实环境中的通用灵巧度、可靠性与安全性。按其公布的结果，:mdnice-bold-italic[模型在 200 多项任务上评测，依任务类型不同，表现比上一代基线高出 30%~100%，完成速度提升 20%~30%，覆盖叠衣服、端送点心、用夹子分餐、移液等日常操作。]

硬件侧已在 Apptronik Apollo 2（五指手、22 个自由度）与 Franka Duo 双指夹爪上验证；在梅赛德斯-奔驰的匈牙利 Kecskemét 与德国 Sindelfingen 工厂试点中，模型承担按车序从散件箱分拣零件的 kitting 任务，成功率达 96%，其中 ER 模型负责流程监控与任务编排，2.5 负责手部与手臂控制。

安全方面，靠近障碍物与人员时的安全完成率分别提升 33% 和 43%。该模型未开源、暂无技术报告，正通过 Apptronik、奔驰等合作伙伴逐步落地；配套的 ASIMOV-Jailbreak 安全评测集已在 Hugging Face 开放。

### 具身触觉也按 Scaling 规律受益：从 1000 到 5000 小时，真机策略成功率 69.8% 升到 82.2% | arXiv / 灵波科技

- Learning Heterogeneous Tactile Representation for General Dexterous Manipulation
- 溯源链接：https://arxiv.org/abs/2611.12806

> 压阻、磁、视触觉传感器早已商用，却原理各异，换一种传感器，模型就得重训。灵波科技的 LingBot-Touch 把各传感器触元映射进统一的“标准指尖空间”，配模态专属 tokenizer 与共享 Haptic Transformer，以 Tactile-JEPA 在隐空间预测被遮挡触元；预训练语料 4,983 小时、约 13.3 亿帧。

冻结即用：见过的 Sharpa Wave 上指尖力误差 0.81 N、接触中心误差 0.12 mm、视频检索 Top-5 召回 72.6%（FTP-1 为 16.5%）；未见的磁触觉手 XHand1 零参数更新仍有 0.16 mm。**26 个真机任务中，5.46M 参数的 Tiny 让四类策略成功率涨 13.9–24.8 个百分点；直接喂原始触觉最多一半收益，104 组里 22 组反降。仿真 12 任务 69.0%，无触觉 21.4%。**

### Scaling by Structure: What Forms Can Scaling Take in Embodied AI? HiPhys-RSI 实现具身智能的结构化扩展，家务挑战赛登顶第一 | arXiv

- 溯源链接：https://behavior1k-champion.com/assets/HiPhys-RSI_tech_report.pdf

> 具身智能能否不靠更多数据、更大参数与算力扩展？HiPhys-RSI 让冻结的 VLM 编程智能体用经典感知、规划与控制模块搭建可执行流水线，凭执行日志与视频诊断失败、迭代改代码，把有效修订沉淀为可复用工具与结构化知识，推理时在流水线与 VLA 之间路由。

2026 BEHAVIOR Challenge 官方隐藏测试中覆盖 100 项家务任务，Q 分 0.683、全任务成功率 48.2%，排名第一；亚军 Q 分 0.615，最强自报成绩仅 0.514。增益先靠能力组合，后靠发现示范之外的策略突破平台期，剩余失败集中于抓取与超时。报告并自曝两例基准投机边界案例，提示评测需随系统演进。

### 具身智能综述：从“完成任务”到“维持任务”：AEI 综述给具身智能划出 L0–L5 责任阶梯 | arXiv

- 原始标题：Agentic Embodied AI: A Comprehensive Survey of L0-L5 Autonomous Systems
- 溯源链接：https://agenticei.github.io/AEI-Survey-page/assets/Agentic_Embodied_AI_Survey.pdf
- 项目主页：https://agenticei.github.io/AEI-Survey-page

> “代理式具身智能”（AEI）指决策锚定物理观测、规划并执行动作、再用结果驱动纠错与修订的闭环系统。作者以 L0–L5 责任阶梯定位现状：L0 人工操控、L1 执行基元、L2 结构化场景自主、L3 由视觉—语言—动作（VLA）策略扩展任务面；L3 到 L4 的转折是从“完成任务”到“维持任务”，要求主动补信息、协调技能、核验物理结果、处理常规故障。

全文按感知与接地、推理规划、动作执行、闭环演化四环展开，再讨论本地/云/混合三条部署路线与 MCP 工具接口、安全契约、8 字段经验 schema，以及分离模拟器、基准与评测协议的 C1–C5 阶梯与解耦指标矩阵。**结论明确：文献尚未支撑广泛领域内长期无人的 L4 运行，L5 仍是开放目标；可信进展只能来自能自证结果、能从扰动恢复、会交还控制的系统。**

### 机器人连续干活的瓶颈不在模型：AEI 综述指出基础设施、安全契约与数据飞轮才是短板 | arXiv

- 溯源链接：https://agenticei.github.io/AEI-Survey-page/assets/Agentic_Embodied_AI_Survey.pdf

> 这篇综述把「智能体具身智能」（AEI）定义为决策扎根于物理观测、能规划执行并用结果驱动纠错与修正的闭环系统，分 12 章展开。

它提出 L0–L5 人机责任阶梯：L3 是 VLA 策略按语言指令执行任务，L4 才要求在一个作业域内持续维持任务、主动补信息、验证物理结果并从常规失败中恢复；另设 C1–C5 认知能力阶梯刻画任务难度。**系统拆为模型、执行基础设施与机器人本体三层，比较端侧、云侧与混合三条部署路线的代价。**

数据侧给出含目标、上下文、思考、子目标、可供性、动作、反馈、反思 8 个字段的经验 schema 与数据飞轮。评测主张解耦：除目标完成外还须报告决策质量、恢复、物理执行与安全。**结论明确：现有文献尚未证明在广泛且独立验证的作业域内实现无人值守的持续 L4，L5 仍是开放目标。**

## 结语：从单点突破走向系统验证

> 把这些条动态放在一起看，最直观的感受是，AI 行业没有慢下来，大家关心的问题变得更具体了。芯片什么时候能拿到，模型调用贵不贵，Agent 能不能把活干完，机器人出了故障怎么办，这些问题出现得越来越频繁。由此也能看出几个确定性趋势。

- 首先，**算力短缺已经分散到晶圆、光刻设备、存储、封装和工程人才等环节，多买某一种资源，未必就能解决整个系统的问题。** 台积电和 ASML 的消息说明，需求旺盛和供给紧张可以同时存在。2nm 成本、TPU 双芯封装、麒麟逻辑折叠和 Zen 6c 的调整，也说:mdnice-bold-italic[明芯片进步越来越依赖制程、封装、缓存、互连和软件配合]。至于远期产能和性能目标，还要看实际交付、良率和客户采用情况。
- 其次，**模型和系统的分工越来越细。** 轻量模型、专用决策接口、模型路由和动态工作流，都在质量、速度和成本之间做选择。QSA、DSpine、HES 和 FireFlash 则说明，:mdnice-bold-italic[性能优化需要落到具体负载和测试数据上。换了硬件、上下文长度或任务分布，原有结果未必还能成立。]
- 最后，自动化科研和机器人都在补上反馈闭环。RSI 预训练、训练机制干预和多模态搜索，强调根据结果调整下一步；**机器人还要面对真实的物理环境。完成一次任务和长期稳定工作是两回事，独立评测、故障恢复、安全契约和控制权交还，会越来越重要。** 接下来最值得跟踪的，还是公开结果能否复现、规划产能能否兑现，以及系统在真实环境里能否持续运行。

::: related-title
**相关推荐**
:::

::: related-links
- **[硬件视角下 LLM 推理加速综述（第一篇）：LLM 分类、规模演进与趋势、与硬件能力的关联、高效生成式LLMs和各硬件平台量化](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447889173&idx=1&sn=2624a17dc5698bd6cbfaf42ffd55bf40&scene=21#wechat_redirect)**
- **[颠覆传统 EDA 流程！AI 设计的 Redwood 芯片反向优化下一代硬件架构，能效超 Jetson 3.4 倍！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447905246&idx=1&sn=edf9b23c44cca0bcf127fd98bcff45b0&scene=21#wechat_redirect)**
- **[让端侧AI不再难用！谷歌开源 LiteRT-CLI：用一行命令重写 TFLite 模型工作流，从 HuggingFace 到 NPU](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447903206&idx=1&sn=419b84c1b6a835de19f43cdcf6d37e11&scene=21#wechat_redirect)**

:::
