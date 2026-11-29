**投稿/寻求报道/文章纠错：公众号后台 -> 联系我们**

关键词：:mdnice-bold-italic[DeepGEMM]、**Mega MoE**、Hopper、H200、**vLLM**

> 2026 年 11 月，vLLM 的 DeepGEMM 分支连续合入两个 Hopper 补丁，这两个 PR 的作者是 simon-veitner-redhat[1]。DeepGEMM #44[2] 于 11 月 6 日合入，把 Mega MoE 移植到 SM90，首先支持 DeepSeek-V4.1-Flash 的 MXFP4 路由专家；DeepGEMM #57[3] 于 11 月 17 日合入，再加入 GLM-5.3-Flash 使用的 FP8 路由专家和 FP32 128×128 块缩放。

这组改动解决的是 MoE 推理的一整段链路。**Mega MoE 用常驻 kernel 串起专家并行分发、两层矩阵乘、SwiGLU 激活、FP8 量化和结果归并，并通过 NVLink 对称内存让通信与计算重叠**。SM90 版本保留了这套执行方式，同时针对 Hopper 的 WGMMA、寄存器和共享内存重新组织计算。

![文章插图](/articles/2026-11-25-deepgemm-mega-moe-vllm-deepseek-f4ceb4d4/images/01.jpg)

::: image-caption
图 1：Mega MoE 融合流程。一次 Mega MoE 调用覆盖从 token 分发到结果写回的完整过程。L1、L2 分别指专家网络的两层矩阵乘，中间插入 SwiGLU 激活与 FP8 量化。各阶段由常驻 kernel 内部的调度器推进，跨 GPU 数据通过 NVLink 对称内存传递，省掉逐阶段启动 kernel 的开销。
:::

- **SM90 Mega MoE: FP8 routed experts with FP32 128x128 block scales (GLM-5.3-Flash)- #57** https://github.com/vllm-project/DeepGEMM/pull/57
- **Add SM90 FP8 x FP4 Mega MoE kernel- #44**https://github.com/vllm-project/DeepGEMM/pull/44
- :mdnice-bold-italic[作者：simon-veitner-redhat，https://github.com/simon-veitner-redhat]

::: related-title
:mdnice-bold-italic[相关推荐]
:::

- :mdnice-bold-italic[[MonoMoE：权重主导融合 MegaKernel，量化 MoE 解码提速最高 1.54 倍](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447907918&idx=1&sn=8ab8e533568b30294263ada374095eb0&scene=21#wechat_redirect)]
- :mdnice-bold-italic[[基于CuTeDSL MegaMoE构建MegaFlux：流水线副本消解MoE路由偏斜，几何均速1.45倍前向提速](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906758&idx=1&sn=ebdeb1b253b4d8b44a6929370caab133&scene=21#wechat_redirect)]
- :mdnice-bold-italic[[Weave：面向计算通信重叠的 MoE MegaKernel 细粒度动态 SM 调度，较 DeepEP 1.95 倍层加速，1.12 倍端到端提速](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447906220&idx=1&sn=177db891e7fc7087f94090009ef44dc4&scene=21#wechat_redirect)]
- :mdnice-bold-italic[[10.3 倍加速！康奈尔大学 Perseus：终结多节点 MoE MegaKernel 的隐藏序列化噩梦，让代理传输反超 GPU-direct 1.2 倍！](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447901207&idx=1&sn=4e68da37ab9ecd3a8d20e16451ea6ebe&scene=21#wechat_redirect)]
- :mdnice-bold-italic[[DeepGEMM #304浅析：Mega MoE、FP4 Indexer 与全面架构升级](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447900340&idx=1&sn=aec2362e63f9118347f000b30a428114&scene=21#wechat_redirect)]

> 性能结果分成两组。

- DeepSeek-V4.1-Flash 在单节点 8×H200 上，输出吞吐比 vLLM 当时的默认 HUMMING 路径高 17%—26%，比 DeepEP v2 高 12%—19%。
- GLM-5.3-Flash 的 AgentX 编程轨迹回放中，并发 1—32 时，每 GPU 输出吞吐提高 12%—24%，单用户生成速度提高 26%—34%。更高并发下还有 KV 缓存容量增加带来的收益，需要单独拆分。

![文章插图](/articles/2026-11-25-deepgemm-mega-moe-vllm-deepseek-f4ceb4d4/images/02.jpg)

::: image-caption
图 2：核心性能结果。左图采用 1024 个输入 token、256 个输出 token 的随机请求，展示单节点 DP8+EP8 的服务端输出吞吐；右图是 AgentX 回放中相对默认后端的每 GPU 输出吞吐增幅。两组测试的模型、精度与请求形态不同，不能直接横向比较绝对速度。
:::

## 本文目录

- 一、两个补丁依次补齐 Hopper 的 FP4 与 FP8 MoE 路径
  - 1.1 Mega MoE 融合的是通信和专家计算
  - 1.2 #44 先支持 MXFP4，#57 再支持原生块 FP8
  - 1.3 vLLM 接入也已合入
- 二、SM90 版本围绕 WGMMA 重新组织数据与任务
  - 2.1 FP4 路径在寄存器中完成反量化
  - 2.2 FP8 路径保留 checkpoint 数值，改用 SS-WGMMA
  - 2.3 token 放到 M 维，任务组减少权重重复读取
  - 2.4 各 rank 统一 BLOCK_M，避免最慢 rank 拖住整步
  - 2.5 输出阶段也按 FP8 大 block 重写
- 三、DeepSeek-V4.1-Flash 的吞吐提升覆盖 decode 与 prefill
  - 3.1 kernel 时间随 token 数分档
  - 3.2 单节点输出吞吐比 HUMMING 高 17%—26%
  - 3.3 双节点与 P/D 分离也保持收益
- 四、GLM-5.3-Flash 的高并发收益包含 KV 缓存因素
  - 4.1 并发 1—32 更接近 kernel 本身的速度
  - 4.2 更大 KV 池解释了部分高并发增幅
  - 4.3 合入前复测保留了主要结论
- 结论

## 一、两个补丁依次补齐 Hopper 的 FP4 与 FP8 MoE 路径

### 1.1 Mega MoE 融合的是通信和专家计算

> MoE 层会把每个 token 路由到若干专家。开启专家并行后，不同专家分布在不同 GPU 上，一次计算通常包含 token 分发、专家第一层 GEMM、门控激活、专家第二层 GEMM，以及把多个专家结果写回原 token 的归并过程。

Mega MoE 将这些步骤放进一个常驻 kernel。所谓常驻，是 kernel 启动后持续占用 SM，由内部调度器不断领取任务，无需为每个阶段重新启动独立 kernel。各 GPU 通过 NVLink 对称内存交换 token 和中间结果，调度器让通信等待与矩阵计算交叠。**这次改动仍限定在一个 NVLink 域内，与已有 SM100 版本的范围一致。**

### 1.2 #44 先支持 MXFP4，#57 再支持原生块 FP8

两个模型使用不同的专家权重格式：

- **DeepSeek-V4.1-Flash 的路由专家采用 MXFP4**。#44 :mdnice-bold-italic[接收 FP8 激活和 MXFP4 路由权重，在 kernel 内把 FP4 反量化到 FP8，再执行 Hopper WGMMA]。可选的共享专家使用 FP8 权重。
- **GLM-5.3-Flash 的 checkpoint 使用 FP8 E4M3 权重，每 128×128 个权重共享一个 FP32 缩放系数。** #57 :mdnice-bold-italic[直接接收这些权重与缩放系数，不做 MXFP8 重量化]；同一次调用中的共享专家也使用块缩放。

#57 通过编译期开关 `kRoutedFP8` 选择新路径。开关关闭时，DeepSeek 的 FP4 功能仍走原路径。功能提交中，10 组 FP4 实例生成的 SASS 与开发分支逐字节一致；后续同步修复只增加 8 条指令并调整一次 fence 的位置。SASS 是 GPU 最终执行的机器指令，这项检查用于确认新增 FP8 支持没有悄悄改写已有 FP4 代码。

### 1.3 vLLM 接入也已合入

> DeepGEMM 只提供 kernel 还不够，模型加载、激活量化、路由和 warmup 都需要接入 vLLM。

- vLLM #64061[4] 于 11 月 12 日合入，新增 SM90 MXFP4 的 `deep_gemm_mega_moe` 后端；
- vLLM #66812[5] 于 11 月 19 日合入，增加 `MEGA_MOE_FP8_BLOCK_SM90` 权重格式，使 GLM-5.3-Flash 可以在 H200 上通过 `--moe-backend deep_gemm_mega_moe` 使用该路径。

vLLM 侧的关键实现位于 `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py`[6]，以及 `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py`[7] 和 `vllm/model_executor/layers/quantization/utils/fp8_utils.py`[8]。

## 二、SM90 版本围绕 WGMMA 重新组织数据与任务

### 2.1 FP4 路径在寄存器中完成反量化

> 这一节的主实现可对照 `deep_gemm/include/deep_gemm/impls/sm90_fp4_fp8_mega_moe.cuh`[9]，任务划分与集群协调在 `deep_gemm/include/deep_gemm/scheduler.cuh`[10]，主机侧启动逻辑在 `deep_gemm/mega_moe.cu`[11]。

Hopper 的 WGMMA 是 warpgroup 级矩阵乘指令。

- RS-WGMMA 表示一个操作数来自寄存器，另一个来自共享内存；
- SS-WGMMA 则表示两个操作数都来自共享内存。

#44 的 FP4 路由权重先由 TMA 搬入共享内存。TMA 是 Hopper 的张量搬运引擎，可以按描述符成块复制数据。计算线程再从共享内存取出打包的 FP4 编码，通过 E4M3 查找表在寄存器中展开为 FP8，随后交给 RS-WGMMA。这里交换了矩阵的 A、B 操作数，让 token 位于 WGMMA 的 N 维。

::: block-1
小批量 decode 中，一个专家收到的 token 可能远少于固定矩阵块的容量。kernel 因此选择刚好覆盖有效 token 的 WGMMA N，避免每次都用最大形状。`BLOCK_M` 不超过 64、每 rank 本地专家不超过 64 时，两个数学 warpgroup 还可以交替执行完整任务：一个处理主循环，另一个完成上一任务的输出阶段。较大的 prefill 使用 `BLOCK_M=128` 的协作路径。
:::

### 2.2 FP8 路径保留 checkpoint 数值，改用 SS-WGMMA

> #57 不再需要 FP4 的寄存器反量化。FP8 路由权重与共享专家权重一样，经 TMA 以 128B swizzle 布局进入共享内存，再执行 SS-WGMMA。swizzle 是对共享内存地址的交错排列，用于减少不同线程同时访问时的存储体冲突。

权重缩放系数保持 FP32，形状为 `[E, N/128, K/128]`。预处理函数只做三项布局工作：交错 L1 的 gate/up 块行、转换成 MN-major、补齐到 TMA 对齐要求。权重值与缩放值本身不变。对应预处理函数位于 `deep_gemm/utils/fp4_transform.py`[12]；虽然文件名沿用 FP4，这里也包含 FP8 块缩放权重的布局转换。

每 128 个 K 通道构成一个缩放点。kernel 在 FP32 promotion 阶段，把当前 K 块的权重缩放系数与 token 缩放系数相乘，再乘到累加器上。promotion 指将 Tensor Core 内部累加结果提升到 FP32 累加器的过程，Hopper FP8 WGMMA 的内部累加精度低于完整 FP32，因此 DeepGEMM 每 128 个 K 通道做一次提升。

![文章插图](/articles/2026-11-25-deepgemm-mega-moe-vllm-deepseek-f4ceb4d4/images/03.jpg)

::: image-caption
图 3：SM90 的 FP4 与 FP8 路径。两条路径共享 dispatch、激活、combine 和调度框架，差异集中在权重进入矩阵乘的方式，以及 FP8 大 block 下的任务组织。FP4 在寄存器中展开为 FP8 后使用 RS-WGMMA；FP8 权重直接进入共享内存并执行 SS-WGMMA，同时通过任务组复用显存读取。
:::

### 2.3 token 放到 M 维，任务组减少权重重复读取

> FP8 路径在 `BLOCK_M=128` 时不再交换 A、B。两个数学 warpgroup 各取 64 个 token 作为 WGMMA A，同时计算完整的 128 行权重块。每个线程只持有两个 token 的结果，对应的四个缩放乘积可以安排在 WGMMA 等待期间处理。没有有效 token 的 warpgroup 仍参与流水线同步，但不产生有效计算结果。

调度器还把同一专家的最多 24 个 M 块组成任务组，并在组内按 N 维优先领取任务。**这样，同时执行的不同 M 块会访问相同权重块，一份权重从 HBM 读出后可被组内任务复用。** HBM 是 GPU 的显存，权重重复读取会直接消耗显存带宽。

组内各组保持等大，避免最后只剩一个很小的组仍重新读取整套权重。L2 任务会等待同组全部 L1 任务，环形缓冲容量与 L1 预热任务数也相应增加，防止任务组引入依赖空洞。

::: block-1
启发式选择也随路径变化：FP8 在每个专家预期 token 数加一个标准差后超过 56 时选用 `BLOCK_M=128`，FP4 的对应阈值仍为 96。FP8 在每 rank 超过 64 个本地专家时也能使用 128，通过把数学、分发和其他线程的寄存器分配调整为 192、72、48 来容纳累加器。这些配置选择的主机侧入口是 `deep_gemm/mega_moe.py`[13]。
:::

### 2.4 各 rank 统一 BLOCK_M，避免最慢 rank 拖住整步

专家并行各 rank 的 token 数会波动。如果每个 rank 只按自己的 token 数选择 `BLOCK_M`，同一次启动可能出现不同任务划分，最慢 rank 会拖住同步点。

#44 新增可选参数 `num_tokens_for_block_m`。:mdnice-bold-italic[vLLM 把当前步骤各 EP rank 的平均 token 数传给所有 rank，让它们选择相同 `BLOCK_M`。PR 记录显示，缺少这个提示时，不均衡步骤在最慢 rank 上会多花 1.5—1.9 倍时间。]

### 2.5 输出阶段也按 FP8 大 block 重写

**FP8 的 L1 输出阶段完成 SwiGLU、每 token 最大值归约、与配对 CTA 交换最大值、FP8 转换和 TMA 写回**。这里不需要单独的 store warp，数学 warp 自己写缩放系数并发起 TMA store。

L2 输出阶段让每个 warp 负责 16 个完整 token 行，通过私有的 8×64 `stmatrix` 暂存块整理数据，再以 128 字节行写入 combine 缓冲区，省去 block 级屏障。`stmatrix` 用于把寄存器中的矩阵片段写入共享内存，这里承担转置和重排。

## 三、DeepSeek-V4.1-Flash 的吞吐提升覆盖 decode 与 prefill

### 3.1 kernel 时间随 token 数分档

> #44 在 8 个 H200 rank 上测量 DeepSeek-V4.1-Flash 形状，取最慢 rank 的三次运行中位数。下表中数据对应早期 revision；**最终版本改用 FP32 激活缩放后，在每 rank 1—512 token 时又快 0.5%—0.8%，8192 token 时快 4.1%。**

![文章插图](/articles/2026-11-25-deepgemm-mega-moe-vllm-deepseek-f4ceb4d4/images/04.jpg)

::: image-caption
表 1：DeepSeek kernel 时间。token 数是每个 rank 的输入规模，时间为最慢 rank 的 kernel 中位数。`BLOCK_M` 随负载从 16 增至 128；8192 token 时约为每 rank 675 TFLOPS。
:::

decode 调优使每 rank 1—128 token 的 kernel 时间减少 2.0%—2.7%，512 token 时减少 8.5%；prefill 规模没有因这项调优变化。

### 3.2 单节点输出吞吐比 HUMMING 高 17%—26%

> 端到端测试使用随机数据集，每个请求包含 1024 个输入 token 和 256 个输出 token。**三个方案分别为 Mega MoE、vLLM main 默认的 HUMMING 路径，以及 main 搭配 DeepEP v2**。前两者使用 allgather/reducescatter 通信，DeepEP v2 使用 all-to-all。表中每格是“输出 token/s / 平均 TPOT（毫秒）”，TPOT 指相邻输出 token 的平均时间。

![文章插图](/articles/2026-11-25-deepgemm-mega-moe-vllm-deepseek-f4ceb4d4/images/05.jpg)

::: image-caption
表 2：DeepSeek 单节点性能。单节点 DP8+EP8，除 DeepEP v2 在并发 16 只有一次运行外，每格为两个节点各跑一次后的均值。Mega MoE 相对默认路径的吞吐增幅为 17%—26%，TPOT 降幅为 15%—23%。
:::

最终 revision 与表中早期 revision 的独立对照还显示：**并发 1024 时输出吞吐再增加 1.2%；** 在 4096 输入、16 输出的 prefill 重负载、并发 256 下，**总吞吐增加 1.9%，平均首 token 时间下降 2.2%。**

### 3.3 双节点与 P/D 分离也保持收益

> 两台 8×H200 节点以两个 DP8+EP8 副本运行时，Mega MoE 相对默认路径的输出吞吐高 16%—27%，相对 DeepEP v2 高 10%—16%。测试没有覆盖跨节点组成单个 DP16+EP16 Mega MoE，因为 kernel 仍要求 EP 位于一个 NVLink 域。

在 AgentX 的 P/D 分离测试中，prefill 与 decode 各占一个节点。并发 128、256、512 时，每 GPU 吞吐只提高约 1.5%、4.3%、4.0%，但 ITL p50 下降 10%—11%，TTFT p50 下降 12%—17%。ITL 是连续输出 token 的间隔，TTFT 是请求到首个输出 token 的时间。AgentX 轨迹含有空闲间隔，服务端吞吐受到请求到达过程限制，因此延迟变化更明显。

## 四、GLM-5.3-Flash 的高并发收益包含 KV 缓存因素

### 4.1 并发 1—32 更接近 kernel 本身的速度

> #57 使用 AgentX 编程助手轨迹回放，对比 Mega MoE 与 vLLM main 默认的 FLASHINFER_CUTLASS MoE 后端。两者使用相同硬件、DP+EP 配置、前缀缓存感知路由和启动参数，关闭 MTP 与 EPLB。每个并发等级运行 900 秒。

下面两表的箭头均为“默认后端 → Mega MoE”。“每用户 tok/s”由 ITL p50 换算为 `1000 / ITL p50`，数值越高，单个用户看到的生成速度越快。

![文章插图](/articles/2026-11-25-deepgemm-mega-moe-vllm-deepseek-f4ceb4d4/images/06.jpg)

::: image-caption
表 3：GLM 4 卡 AgentX。4×H200、DP4+EP4。并发 1—32 时每 GPU 输出吞吐增加 12%—24%，每用户速度增加 26%—34%；并发 128 的每用户速度低 12%，处于该测试约 9% 的客户端噪声范围内。
:::

![文章插图](/articles/2026-11-25-deepgemm-mega-moe-vllm-deepseek-f4ceb4d4/images/07.jpg)

::: image-caption
表 4：GLM 8 卡 AgentX。8×H200、DP8+EP8。所有测量点的输出吞吐和每用户速度都高于默认后端，TTFT p50 也全部降低；TTFT p99 同样在各并发点降低。并发 256 的 109% 与 154% 增幅受高并发缓存行为影响，不宜当作纯 kernel 加速。
:::

### 4.2 更大 KV 池解释了部分高并发增幅

> 默认显存设置下，Mega MoE 的 CUDA graph 和峰值激活占用更小，4×H200 每个 engine 可保存 2,043,565 个 KV token，默认后端为 1,812,043，增加约 13%；8×H200 上增加约 23%。**更大的 KV 池提高前缀命中率，因此 4 卡并发超过 32 后，部分收益来自缓存容量。**

vLLM 配套 PR 增加了等 KV 池对照。四个后端都固定为 24 GiB KV 缓存后，AgentX 并发 16 和 64 上，Mega MoE 相对默认后端仍分别快 12.0% 和 16.3%。**同设置下，相对 FlashInfer MoE-EP 分别为 +10.5% 和 −2.1%；后一个测试点受到 24 GiB 池容量限制。**

::: block-1
这组对照改变了高并发数字的读法：:mdnice-highlight[4 卡并发 64 的 +71% 大部分来自更大的 KV 池，等容量后剩 +16.3%。并发 1—32 的提升更接近 kernel 与融合执行本身的贡献。]
:::

### 4.3 合入前复测保留了主要结论

完整并发扫描运行在较早 revision 上。作者在 #57 最终提交上复测了 4 卡并发 16 和 64：并发 16 的结果处于噪声范围；并发 64 的 ITL p50 为 68.1 毫秒，与扫描中的 67.9 毫秒接近，但输出吞吐低 9%，同时前缀命中率低约 2 个百分点，而且运行在不同节点。

因此，:mdnice-bold-italic[最终提交相对默认后端在并发 16 上仍有 +10% 每 GPU 吞吐和 +28% 每用户速度，在并发 64 上为 +56% 和 +89%。这些复测数字仍需带着缓存命中与节点差异理解，单次运行无法分离节点、路由和回归因素。]

## 结论

> 这两个补丁**让 Mega MoE 在 Hopper 上形成两条完整的低精度专家路径**：DeepSeek-V4.1-Flash 使用 FP8 激活与 MXFP4 路由权重，GLM-5.3-Flash 使用原生块 FP8 权重。**两者共享通信、调度和归并框架，差异落在 WGMMA 操作数摆放、缩放处理和任务组调度上。**

已有测试中，DeepSeek-V4.1-Flash **相对 HUMMING 的单节点吞吐提升为 17%—26%，也持续领先 DeepEP v2**。GLM-5.3-Flash 在 AgentX 中低并发段的每 GPU 吞吐提升为 12%—24%，每用户速度提升为 26%—34%。高并发的更大数字需要扣除 KV 池扩容影响；等 24 GiB KV 池时，4 卡 AgentX 相对默认后端仍有 12.0%—16.3% 提升。

::: block-1
这组工作也把融合 kernel 的工程量展示得很清楚：:mdnice-highlight[矩阵乘只是其中一部分，跨 rank 配置一致性、流水线槽位释放、异步代理 fence、权重零填充、缩放舍入和测试容差都直接影响最终可用性]。对仍使用 H200 的 MoE 服务而言，Mega MoE 已经覆盖两种重要权重格式，并给出了从单请求到高并发的完整测量结果。
:::

::: related-title
**参考资料**
:::
[1] simon-veitner-redhat: *https://github.com/simon-veitner-redhat*

[2] DeepGEMM #44: *https://github.com/vllm-project/DeepGEMM/pull/44*

[3] DeepGEMM #57: *https://github.com/vllm-project/DeepGEMM/pull/57*

[4] vLLM #64061: *https://github.com/vllm-project/vllm/pull/64061*

[5] vLLM #66812: *https://github.com/vllm-project/vllm/pull/66812*

[6] `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py`: *https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py*

[7] `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py`: *https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/mxfp4_utils.py*

[8] `vllm/model_executor/layers/quantization/utils/fp8_utils.py`: *https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/fp8_utils.py*

[9] `deep_gemm/include/deep_gemm/impls/sm90_fp4_fp8_mega_moe.cuh`: *https://github.com/vllm-project/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/impls/sm90_fp4_fp8_mega_moe.cuh*

[10] `deep_gemm/include/deep_gemm/scheduler.cuh`: *https://github.com/vllm-project/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/scheduler.cuh*

[11] `deep_gemm/mega_moe.cu`: *https://github.com/vllm-project/DeepGEMM/blob/main/deep_gemm/mega_moe.cu*

[12] E, N/128, K/128]`。预处理函数只做三项布局工作：交错 L1 的 gate/up 块行、转换成 MN-major、补齐到 TMA 对齐要求。权重值与缩放值本身不变。对应预处理函数位于 [`deep_gemm/utils/fp4_transform.py`: *https://github.com/vllm-project/DeepGEMM/blob/main/deep_gemm/utils/fp4_transform.py*

[13] `deep_gemm/mega_moe.py`: *https://github.com/vllm-project/DeepGEMM/blob/main/deep_gemm/mega_moe.py*

::: related-title
**相关推荐**
:::

::: related-links
- **[vLLM 创始团队公开 Agent V 技术实践：用共享记忆和 GPU 竞价组织推理工程，探索推理系统持续自我改进](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447908511&idx=1&sn=874267da56581f24f7a518198d81b99e&scene=21#wechat_redirect)**
- **[刺破"默认配置"：以vLLM为例，推理引擎三个开关如何左右能耗、TTFT 与模型精度](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447904082&idx=1&sn=1df2debdcc55fff019a7f376aeb1510e&scene=21#wechat_redirect)**
- **[vLLM 冷启动延迟的系统性拆解与深度优化指南](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447902194&idx=1&sn=3d17f7b85eeef0daac4735440cdebb66&scene=21#wechat_redirect)**
- **[vLLM Triton 注意力后端深度解析：跨 NVIDIA、AMD 的 GPU 架构创新优化](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447898509&idx=1&sn=341fceedfbc28e118212eb85ae5b1807&scene=21#wechat_redirect)**
- **[从Kernel生成到SGLang/vLLM部署！FlashInfer-Bench：重塑 AI 生成内核的高效落地路径](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447895801&idx=1&sn=fb695179b9930b27800a2ce00a71b25c&scene=21#wechat_redirect)**
- **[“历史性的项目，错过了遗憾终生”：清华特奖游凯超与 vLLM 的三次蜕变与技术远征](https://mp.weixin.qq.com/s?__biz=MjM5NDczOTA4NQ==&mid=2447896591&idx=1&sn=689f8a0351d8ea9ed0c2c0ebd2f89ca2&scene=21#wechat_redirect)**

:::
