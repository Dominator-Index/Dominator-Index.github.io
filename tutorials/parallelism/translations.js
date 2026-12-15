window.KV_TRANSLATIONS = {
  "先问三个问题：每张卡放什么，同一个样本由哪些卡共同计算，以及哪些张量需要跨卡传输。DP、TP、PP、EP 是这些问题的不同答案，可以组合使用。":
    "Ask three questions: what does each GPU store, which GPUs jointly process one example, and which tensors cross devices? DP, TP, PP, and EP answer these questions in different ways and can be combined.",
  "普通 DDP 在每张卡上保存完整模型，各卡处理不同样本。70B 参数的 BF16 权重约占 140 GB（十进制），训练还要存梯度、优化器状态和激活。增加 DDP 副本提高吞吐，但每个副本仍需放下模型。":
    "Ordinary DDP keeps the complete model on each GPU and processes different examples on different replicas. BF16 weights for a 70B model occupy about 140 GB (decimal), before gradients, optimizer state, and activations. More DDP replicas increase throughput, while each replica still has to fit.",
  "FSDP / ZeRO-3 会分片模型状态，使很多大模型无需 PP 也能训练。选择 PP 要比较分片参数的通信、流水线空闲、激活显存和实际网络成本。模型大小决定约束，测量决定配置。":
    "FSDP / ZeRO-3 shard model state, allowing many large models to train without PP. Choosing PP requires comparing parameter-shard communication, pipeline idle time, activation memory, and actual network costs. Model size sets constraints; measurements determine the configuration.",
  "先回答：为什么不能只用 DP？": "Start here: when is DP enough?",
  "切 batch。模型副本处理不同样本。": "Split the batch. Replicas process different examples.",
  同步对应参数的梯度: "Synchronize gradients for matching parameters",
  "在数据并行组内分片训练状态。ZeRO-3 / fully sharded FSDP 在计算前收集所需权重。":
    "Shard training state within a data-parallel group. ZeRO-3 / fully sharded FSDP gather required weights before computation.",
  "参数 all-gather 与梯度 reduce-scatter，依阶段而异": "Parameter all-gather and gradient reduce-scatter, depending on stage",
  "切一层内的矩阵或特征。多卡共同计算同一个样本的这一层。":
    "Split matrices or features within a layer. Several GPUs jointly compute that layer for the same example.",
  层内的激活集合通信: "Activation collectives within layers",
  "切模型深度。不同 stage 处理不同层组。": "Split model depth. Different stages own different groups of layers.",
  "边界激活前传、梯度回传与流水线空闲": "Boundary activations forward, gradients backward, and pipeline idle time",
  "把不同专家分配到不同设备，按 router 的选择分发 token。":
    "Place distinct experts on different devices and dispatch tokens according to the router.",
  "token dispatch / combine，常用 all-to-all": "Token dispatch / combine, commonly all-to-all",
  "CP 分摊长序列的 attention。Megatron 风格 SP 分片 TP 中部分原本重复的激活。":
    "CP distributes long-context attention. Megatron-style SP shards some activations otherwise replicated under TP.",
  "CP 交换 K/V 等张量，SP 配合 all-gather / reduce-scatter": "CP exchanges tensors such as K/V; SP uses all-gather / reduce-scatter",
  可横向滚动的比较表: "Comparison table with horizontal scrolling",
  方法: "Method",
  分工: "Work assignment",
  主要代价: "Main cost",
  "把 TP 和 FSDP 放在一起比较": "Compare TP with FSDP",
  "FSDP 的一个 rank 通常收集当前计算单元的完整权重，然后处理自己的数据。TP 的每个 rank 持有矩阵的一部分，并与其他 rank 合作完成一次矩阵乘法。二者可以组合，TP 切计算，FSDP 进一步分片 TP shard 的训练状态。":
    "An FSDP rank typically gathers the complete weights of its current computation unit, then processes its own data. Each TP rank owns part of a matrix and collaborates on a matrix multiplication. They can be combined: TP partitions computation, while FSDP further shards the training state of each TP shard.",
  连接速度只是选择的一部分: "Link speed is one part of the decision",
  "TP 的集合通信频繁，通常优先放在高速互联域内。PP 在阶段边界传输张量，常用于跨节点分工。EP 的开销还取决于路由分布、专家粒度和通信重叠。不存在对所有模型都成立的通信成本排序。":
    "TP uses frequent collectives and is often placed within a fast interconnect domain. PP transfers tensors at stage boundaries and often spans nodes. EP cost also depends on routing, expert granularity, and communication overlap. Communication costs have no universal ordering across models.",
  "每一种并行，究竟切什么？": "What does each strategy split?",
  "PP 阶段数": "PP stages",
  1: "1",
  2: "2",
  4: "4",
  "TP 分片数": "TP shards",
  高亮哪一组: "Highlight group",
  TP: "TP",
  PP: "PP",
  DP: "DP",
  "固定 16 张卡、32 层 dense 模型，令 CP=1。调节 PP 和 TP，剩余维度用于 DP。点击任意 GPU，再切换高亮组，查看它与哪些卡合作。":
    "Fix 16 GPUs, a 32-layer dense model, and CP=1. Adjust PP and TP; the remaining dimension is DP. Select any GPU and switch the highlighted group to see its collaborators.",
  "每个 DP 副本由 PP×TP 张卡共同构成。相同层、相同 TP shard 在不同 DP 副本之间同步梯度。对普通 dense 配置，N = DP × PP × TP × CP。这里展示的是逻辑分组，真实机架与 GPU 编号可以采用其他映射。":
    "Each DP replica spans PP×TP GPUs. Matching layers and matching TP shards synchronize gradients across DP replicas. For an ordinary dense configuration, N = DP × PP × TP × CP. This is a logical grouping; physical racks and GPU numbering can use other mappings.",
  "设每个 DP 副本的 microbatch 为 b 个序列，每次更新积累 m 个 microbatch，则全局 batch 为 DP × b × m。PP 和 TP 的卡共同处理这些样本，因此不会额外乘进样本数。":
    "If each DP replica processes b sequences per microbatch and accumulates m microbatches per update, the global batch is DP × b × m. PP and TP GPUs jointly process those examples, so they add no extra factor to the example count.",
  "动手分配 16 张 GPU": "Assign 16 GPUs",
  "PP 阶段数 p": "PP stages p",
  8: "8",
  "Microbatch 数 m": "Microbatches m",
  16: "16",
  查看时间槽: "Inspect time slot",
  "Stage 是模型沿计算顺序切出的一段。这里用四张 GPU 训练一个含 12 个 Transformer block 的语言模型，每张卡负责一个 stage。把 16 条序列分成四个微批次，每批四条。四张卡接力处理同一批数据。": "A stage is a consecutive part of the model. Here four GPUs split a language model with 12 Transformer blocks into four stages, one per GPU. A batch of 16 sequences splits into four microbatches of four. All four GPUs work on each microbatch in turn.",
  "先跟着第一个微批次走。F1 把激活从第一张卡传到最后一张卡，B1 沿相反方向传回损失对激活的梯度。数字 1 标记数据批次，行号标记模型阶段。": "Follow microbatch 1. F1 sends activations from the first GPU to the last. B1 sends gradients of the loss with respect to those activations in reverse. The number identifies the microbatch, the row identifies the stage.",
  "默认采用 GPipe，所有前向结束后再按微批次编号做反向。默认配置下，F1 在第 4 个时隙算完损失，B1 到第 8 个时隙才开始。各卡累积全部微批次的参数梯度，最后统一更新一次。": "The default GPipe schedule finishes all forward passes before running backward in microbatch order. At the default settings F1 computes the loss in slot 4 and B1 starts in slot 8. Each GPU accumulates parameter gradients across microbatches before one synchronized optimizer step.",
  "示例中 Embedding 和 LM Head 各有一份独立权重。如果共享权重且首尾各存一个副本，更新前要把两处的梯度贡献相加，并保持副本一致。最终归一化和 LM Head 也占用算力和显存，所以均分 block 未必能均衡负载。": "The embedding and LM head have separate weights here. If tied weights are replicated at both ends, sum their gradient contributions before the update and keep the copies synchronized. The final norm and LM head also cost compute and memory, so equal block counts can still leave the stages unbalanced.",
  "这个公式假设各 stage 用时相同，通信与调度额外成本为零。均衡的 GPipe 前向与反向各自填充、排空流水线，也得到相同的空闲比例。真实运行还会受阶段不均衡、小矩阵效率、链路竞争和调度方式影响。":
    "The formula assumes equal stage times and no extra communication or scheduling cost. Balanced GPipe fills and drains the forward and backward pipelines separately, giving the same idle fraction. Real performance also depends on stage imbalance, small-matrix efficiency, link contention, and scheduling.",
  "1F1B 在预热后交错前向与反向，减少同时保存的激活。激活显存取决于该 stage 的层数和仍等待反向的 microbatch 数，因此增加 PP 不保证激活显存按 1/PP 降低。Interleaved PP、Zero Bubble 和 DualPipe 进一步调整工作顺序。":
    "After warmup, 1F1B interleaves forward and backward work to retain fewer activations. Activation memory depends on local layers and the microbatches still awaiting backward, so increasing PP does not guarantee a 1/PP reduction. Interleaved PP, Zero Bubble, and DualPipe further change the schedule.",
  "继续阅读：PP 推导与实测 →": "Read on: PP derivation and measurements →",
  "为什么 PP 不会一直等前一张卡？": "How does a pipeline stay busy?",
  "查看一个 token 的路由": "Inspect a token route",
  "Token 1": "Token 1",
  "Token 2": "Token 2",
  "Token 3": "Token 3",
  "Token 4": "Token 4",
  "MoE 的 router 为每个 token 选出少量专家。EP 把专家参数分散到多张 GPU，token 的隐藏向量被发送到所选专家，专家输出再返回并加权合并。下面是 8 个专家、4 张 GPU、top-2 路由的教学示例，路由与权重均为预设。":
    "An MoE router selects a few experts for each token. EP distributes expert parameters over GPUs, dispatches each token’s hidden vector to its selected experts, and returns their outputs for a weighted combination. This teaching example has 8 experts, 4 GPUs, and top-2 routing with authored routes and weights.",
  "激活参数量决定单个 token 使用哪些专家的计算。总参数量决定全部专家需要多少存储。没有被当前 token 选中的专家仍需存放在某处。热门专家会造成负载不均衡，通信次数、token 打包和专家 GEMM 大小共同影响吞吐。":
    "Active parameter count determines which expert computations a token uses. Total parameter count determines storage for all experts. Experts unselected by the current token still need storage somewhere. Popular experts can create load imbalance; communication, token packing, and expert GEMM size jointly affect throughput.",
  "EP 为什么不能随手乘进 GPU 总数？": "Why does EP need its own device accounting?",
  "普通层和专家层可以在同一批 GPU 上采用不同分组。EDP 表示同一专家的不同副本，ETP 表示一个专家内部的张量切分。MiniMax-01 §3.1 用两种视角描述同一个 world size：":
    "Dense layers and expert layers can use different groups over the same GPUs. EDP denotes replicas of the same expert; ETP denotes tensor partitioning within an expert. MiniMax-01 §3.1 expresses the same world size from both views:",
  "这是 MiniMax-01 的分组定义。解读其他框架时先确认各个维度如何映射，再计算 GPU 总数。同一个专家的梯度在其 EDP 副本间同步，不同专家各自学习不同参数。":
    "These are MiniMax-01’s group definitions. For another framework, establish how its dimensions map before counting GPUs. Gradients of the same expert synchronize across its EDP replicas; distinct experts learn distinct parameters.",
  "EP：跟着 token 找专家": "EP: follow a token to its experts",
  预训练: "Pretraining",
  整段已知序列的前向与反向: "Forward and backward on known sequences",
  "模型状态、激活、吞吐": "Model state, activations, throughput",
  "SFT / DPO": "SFT / DPO",
  "参数更新，按目标函数处理训练序列": "Parameter updates on training sequences under the chosen objective",
  "模型状态与长序列激活，按需组合并行": "Model state and long-sequence activations; combine parallelism as needed",
  "RL 参数更新": "RL parameter updates",
  "根据 rollout 数据更新策略等模型": "Update the policy and other models using rollout data",
  "训练状态、多模型放置与通信": "Training state, placement of multiple models, communication",
  "RL rollout / 推理": "RL rollout / inference",
  "Prefill 后逐 token 生成": "Prefill followed by autoregressive generation",
  "权重、KV Cache、吞吐与生成延迟": "Weights, KV cache, throughput, generation latency",
  环节: "Phase",
  主要计算: "Main computation",
  关注的资源: "Resource focus",
  "常规 teacher-forced Transformer 预训练和 SFT 在一次前向中处理已知位置，通常不跨生成步保留推理式 KV Cache。它们依然需要 attention 中间张量和反向所需的激活。RL rollout 则是在生成，需要跨 decode 步复用历史 K/V。":
    "Conventional teacher-forced Transformer pretraining and SFT process known positions in a forward pass and usually do not retain an inference-style KV cache across generation steps. They still need attention intermediates and activations for backward. RL rollout performs generation and reuses historical K/V across decode steps.",
  "RL 的参数更新侧和 rollout 侧可以选择不同的并行分组，并在策略更新后同步权重。Hunyuan-TurboS 明确在 RL 训练侧结合 PP 等方法。GLM-4.5 则描述了训练与生成的同步共置和异步分离模式。报告中的训练 PP 配置，不能自动用来判断生成侧的配置。":
    "RL parameter updates and rollout can use different parallel groups and synchronize weights after policy updates. Hunyuan-TurboS explicitly combines PP with other methods on its RL training side. GLM-4.5 describes both synchronous colocated and asynchronous disaggregated training and generation. A reported training PP configuration does not establish the generation-side configuration.",
  "在按层划分的 PP 推理中，每个 stage 通常保存自己负责层的 KV。若同时使用 TP，KV 头还可能被分片或复制。研究预取时要明确：预测的是哪个 stage、哪些请求、哪些层的 KV，以及数据最迟何时必须到达。":
    "In layer-partitioned PP inference, each stage usually stores KV for its own layers. With TP, KV heads may additionally be sharded or replicated. A prefetching study should identify the target stage, requests, layers, and the deadline by which their KV must arrive.",
  "继续阅读：KV Cache Lab →": "Read on: KV Cache Lab →",
  "预训练、后训练和 KV Cache": "Pretraining, post-training, and KV cache",
  "明确：16 路 PP、64 路 EP、ZeRO-1 DP，采用 DualPipe。该配置来自训练基础设施章节。":
    "Explicit: 16-way PP, 64-way EP, ZeRO-1 DP, with DualPipe. This configuration is reported in the training infrastructure section.",
  "明确讨论 PP 和专家切分的取舍，并给出普通层与专家层的并行分组公式。":
    "Explicitly discusses PP and expert partitioning trade-offs and gives group accounting for dense and expert layers.",
  "明确：交错 PP、流水线梯度分片与激活卸载，用于基础模型训练基础设施。":
    "Explicit: interleaved PP, pipeline gradient sharding, and activation offloading in base-model training infrastructure.",
  "明确：RL 训练侧结合 TP、PP、EP、CP。文中未在此给出各维度的具体度数。":
    "Explicit: the RL training side combines TP, PP, EP, and CP. This section does not give their numerical degrees.",
  "明确按模型深度和宽度跨 GPU 切分。未披露足够细的 PP 调度与度数。":
    "Explicitly partitions the model across GPUs in depth and width. Detailed PP scheduling and degrees are not disclosed.",
  "报告省略硬件与训练方法细节，无法据此确认 PP 配置。":
    "The report omits hardware and training-method details, so it does not establish a PP configuration.",
  "查阅的官方系统卡没有披露可确认的 PP 配置。": "The reviewed official system card does not disclose a verifiable PP configuration.",
  "记录具体模型版本、阶段与原文章节。这里整理的是报告披露的配置，并非每个模型系列所有版本的配置，也没有把推测当作已公开事实。核对日期：2026-12-08。":
    "Record the exact model version, phase, and source section. These are configurations disclosed in the cited reports, not configurations for every release in a family. Inferences are kept separate from disclosures. Checked on 2026-12-08.",
  模型与章节: "Model and section",
  报告支持的结论: "What the report supports",
  从技术报告看真实配置: "Read the configurations in technical reports",
  "系列总览：显存与并行维度": "Series overview: memory and parallel dimensions",
  "DP：梯度同步与通信重叠": "DP: gradient synchronization and overlap",
  "FSDP：参数分片与按需收集": "FSDP: sharding and gathering weights",
  "TP：矩阵切分与反向传播": "TP: matrix partitioning and backward",
  "SP / CP：长序列如何分工": "SP / CP: partitioning long sequences",
  "PP：流水线空闲的推导与实验": "PP: pipeline bubbles and experiments",
  "完整章节：组合并行与专家路由": "Full chapter: hybrid parallelism and expert routing",
  "并行策略、microbatch 与流水线空闲的入门。": "An introduction to parallel strategies, microbatches, and pipeline bubbles.",
  "核对 FULL_SHARD 的参数、梯度与优化器状态分片语义。": "Check how FULL_SHARD partitions parameters, gradients, and optimizer state.",
  "专家并行、专家张量并行、token dispatcher 与负载均衡。": "Expert parallelism, expert tensor parallelism, token dispatchers, and load balancing.",
  "§3.2 的训练配置与 DualPipe。": "Training configuration and DualPipe in §3.2.",
  "§3.1 的 PP/DP/CP/TP 与 PP/EDP/ETP/EP 两套分组。": "The PP/DP/CP/TP and PP/EDP/ETP/EP group views in §3.1.",
  "§5 的 Angel-RL 训练侧并行与采样侧说明。": "Angel-RL training-side parallelism and sampling-side details in §5.",
  "RL Infrastructure 部分，区分参数更新与数据生成的资源安排。":
    "The RL Infrastructure section distinguishes resource placement for updates and generation.",
  "§2.4 的交错 PP、梯度分片、激活卸载与并行效率。": "Interleaved PP, gradient sharding, activation offloading, and parallel efficiency in §2.4.",
  "§2 按深度和宽度切分 GPT-3 的说明。": "The depth and width partitioning of GPT-3 in §2.",
  "报告对训练细节披露范围的说明。": "The report states the scope of withheld training details.",
  "系统卡侧重能力与安全评测，未给出可核实的 PP 配置。":
    "The system card focuses on capabilities and safety evaluations and does not provide a verifiable PP configuration.",
  "所有在线资料访问于 2026-12-08。交互图使用教学配置，不代表上述模型的实测性能。":
    "All online resources were accessed on 2026-12-08. Interactive diagrams use teaching configurations and do not represent measured performance of the reported models.",
  阅读路线与参考文献: "Reading path and references",
  "为什么不只用 DP": "When is DP enough?",
  每种并行切什么: "What each method splits",
  "分配 16 张 GPU": "Assign 16 GPUs",
  填满流水线: "Fill the pipeline",
  "EP 与专家路由": "EP and expert routing",
  "训练、生成与 KV": "Training, generation, KV",
  技术报告的证据: "Evidence from reports",
  阅读与参考文献: "Reading and references",
  跳到正文: "Skip to content",
  教程目录: "Tutorials",
  深色模式: "Dark mode",
  "打印 / PDF": "Print / PDF",
  教程目录: "Tutorial contents",
  学习路线: "Learning path",
  阅读位置: "Reading position",
  "从一张卡上的张量，到多张卡上的分工。": "From tensors on one GPU to work across many.",
  "把 DP、TP、PP、EP 放在一起看。": "See DP, TP, PP, and EP work together.",
  "先看谁保存参数，再看谁计算样本。用 GPU 分组、流水线时间图和专家路由，理解大模型如何组合并行。":
    "Start with who stores the parameters and who computes each example. Explore GPU groups, pipeline timelines, and expert routing to understand hybrid parallelism.",
  "开始分配 GPU →": "Start assigning GPUs →",
  "查看技术报告 →": "Read the report evidence →",
  "正文和参考文献可以直接阅读，交互图与语言切换需要 JavaScript。":
    "The narrative and references are readable without JavaScript; diagrams and language switching require it.",
};

Object.assign(window.KV_TRANSLATIONS, {
  "论文目录": "Paper library",
  "异步流水线并行": "Asynchronous pipeline parallelism",
  "在第 03 节的 GPipe 示例中，所有微批次完成反向传播后才更新参数。如果允许提前更新，梯度返回时，参数可能已经变了。Fresco 保护在途微批次的前向输出，Basis Rotation 则调整优化器的坐标系。": "In the GPipe example in Section 03, weights change only after all microbatches finish backward. With earlier updates, a gradient can arrive after the weights have changed. Fresco protects forward outputs for in-flight microbatches. Basis Rotation changes the optimizer’s coordinate system.",
  "更新参数时，怎样避免干扰还在等待反向传播的微批次？Fresco 估计这些微批次的激活子空间，投影掉会改变受保护方向上前向输出的更新分量。": "How can an update avoid disturbing microbatches waiting for backward? Fresco estimates their activation subspace and projects out update components that would alter forward outputs along protected directions.",
  "为什么延迟越长，自适应优化器的更新越容易偏离当前方向？作者将优化器的坐标系旋转到近似的 Hessian 特征基，减轻逐坐标缩放带来的振荡。": "Why do delayed updates drift away from current ones? The authors rotate the optimizer’s coordinates toward an estimated Hessian eigenbasis to reduce oscillations from coordinate-wise scaling."
});

window.KV_TRANSLATIONS["阅读图解 →"] = "Read the illustrated guide →";

Object.assign(window.KV_TRANSLATIONS, {
  "同步流水线并行 · GPipe 与 1F1B": "Synchronous PP · GPipe and 1F1B",
  "异步流水线并行 · 什么时候更新权重？": "Asynchronous PP · When do weights change?",
  "看同一张卡上的两个微批次。F 是前向，B 是反向，U 是优化器更新，括号里是参数版本。这里只画本地事件顺序，省略等待。沿着第 2 批的 F2 和 B2 比较两行。": "Follow two microbatches on one GPU. F means forward, B means backward and U is an optimizer step. Parentheses show the weight version. These local traces omit waiting. Compare F2 and B2 across the two rows.",
  "同步更新": "Synchronous update",
  "异步更新 · 直接读取当前权重": "Asynchronous updates using current weights",
  "同步 1F1B 可以交替做前向和反向，只要同一步内使用一致的权重版本。判断是否异步，要看更新能否越过仍在等待反向的微批次。下排中，第 1 批先触发更新，第 2 批返回的梯度却对应旧输出。": "Synchronous 1F1B can alternate forward and backward while keeping a consistent weight version within a step. The key question is whether updates can overtake pending microbatches. In the second row, batch 1 triggers an update while the signal coming back for batch 2 still refers to its old output.",
  "如果 B2 改用保存的 v0，就能恢复这段前向对应的导数链，但算出的梯度仍要应用到 v1。前一种问题是前后向不一致，后一种是梯度过期。": "If B2 uses a saved copy of v0, its local derivative chain matches forward again. The resulting gradient must still be applied to v1. The first problem is forward/backward inconsistency. The second is gradient staleness.",
  "Fresco · 更新时如何保护在途激活 →": "Fresco · Protecting in-flight activations →",
  "Basis Rotation · 为什么旧梯度会引起振荡 →": "Basis Rotation · Why stale gradients can cause oscillation →"
});

window.KV_TRANSLATIONS["调度方式"] = "Schedule";

Object.assign(window.KV_TRANSLATIONS, {
  "One-Step Gradient Delay · 同样晚一步，为什么 Muon 更稳？ →": "One-Step Gradient Delay · Why does Muon handle delay better? →",
  "同样晚一次更新，为什么 Muon 和 AdamW 的损失增量相差这么大？切换模型规模，比较十种优化器，再看看误差反馈何时有效。": "Why does a one-step delay cost AdamW more than Muon? Compare ten optimizers at two model sizes and see when error feedback helps."
});
