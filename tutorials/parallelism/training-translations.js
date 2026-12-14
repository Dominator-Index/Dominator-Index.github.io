window.KV_TRANSLATIONS = {
  "Stage 是模型中连续的一段。前向时，各段把激活传给下一段。反向时，最后一段从损失开始求导，各段累积本地参数梯度，把输入梯度传回上一段。": "A stage is a contiguous part of the model. Forward sends activations to the next stage. Backward starts at the loss. Each stage accumulates its own parameter gradients and sends input gradients to the previous stage.",
  "逐步播放 12 层模型的前向与反向 →": "Step through forward and backward in a 12-block model →",
  跳到正文: "Skip to content",
  教程目录: "Tutorials",
  深色模式: "Dark mode",
  "打印 / PDF": "Print / PDF",
  教程目录: "Contents",
  学习路线: "Chapters",
  阅读位置: "Progress",
  "完整章节（英文） →": "Full chapter →",
  "参数量（十亿）": "Parameters (billions)",
  数据并行度: "Data parallel size",
  权重: "Weights",
  梯度: "Gradients",
  优化器与主权重: "Optimizer and master weights",
  微批次数: "Microbatches",
  前向: "Forward",
  反向: "Backward",
  空闲: "Idle",
  显存预算: "Memory budget",
  环形通信: "Ring traffic",
  梯度同步: "Gradient sync",
  状态分片: "State sharding",
  峰值显存: "Peak memory",
  矩阵切分: "Tensor parallelism",
  长序列: "Long contexts",
  流水线气泡: "Pipeline bubbles",
  更新精度: "Update precision",
  组合并行: "GPU groups",
  "八张卡，怎么训练一个 70B 模型？": "Can eight GPUs train a 70B model?",
  "假设每张卡有 80 GB。先算一遍参数、梯度和优化器状态占多少空间，再看每次更新要传多少数据，最后用实测时间选微批次。":
    "Start with eight 80 GB GPUs. Budget memory for weights, gradients and optimizer state, count the bytes exchanged per update, then choose a microbatch count using measured step times.",
  "算显存 →": "Budget memory →",
  "看四卡实验 →": "Explore the four-GPU run →",
  先算每个参数的成本: "Count bytes per parameter",
  "用一组常见的混合精度 Adam 配置估算。BF16 权重和梯度各占 2 字节，FP32 主权重、一阶矩和二阶矩各占 4 字节。合计 16 字节。实际配置如果用 FP32 梯度，记得再加 2 字节。":
    "Consider mixed-precision Adam with BF16 weights and gradients at 2 bytes each. The FP32 master weight and two moments cost 4 bytes each. That totals 16 bytes per parameter. Add 2 bytes if you keep FP32 gradients.",
  "70B × 16 字节 = 1120 GB。八张卡合计只有 640 GB。即使把全部状态均分，每卡也要 140 GB。要在这台机器上全量训练，可以把部分状态卸载到 CPU，代价是额外传输。试着把模型换成 32B，看看还剩多少空间给激活。":
    "70B × 16 bytes gives 1,120 GB across a machine with only 640 GB. Even perfect sharding needs 140 GB per GPU. Offloading some state to the CPU can help full training at the cost of extra transfers. Try 32B and check the room left for activations.",
  "一个梯度桶要传几次？": "How far does a gradient bucket travel?",
  "设八张卡各有一个 80 MB 的梯度桶。环形 All-Reduce 把桶切成八块。Reduce-Scatter 每轮向邻居发送一块并累加收到的部分和。七轮后，每张卡拥有一块完整的和。All-Gather 再用七轮把八块拼回去。":
    "Each of eight GPUs starts with an 80 MB gradient bucket. Ring all-reduce splits it eight ways. In reduce-scatter each rank sends a chunk to its neighbor and accumulates incoming partial sums. After seven rounds each rank owns one reduced chunk. Seven all-gather rounds restore the full result.",
  "这是每卡发送量，接收量相同。时间还取决于链路带宽、每轮启动延迟，以及通信能否藏在计算里。":
    "Each GPU sends 140 MB and receives as much. Runtime depends on bandwidth, round latency and overlap with computation.",
  让通信赶在反向结束前完成: "Start communicating during backward",
  "每卡处理等量样本并计算平均损失时，各卡梯度的平均值就是全局平均梯度。若各卡有效 token 数不同，先按有效数量加权，否则短序列可能占过大比重。":
    "With equal local batch sizes and mean losses, averaging local gradients gives the global mean gradient. For unequal valid token counts, weight each local mean by its count so short sequences do not get excess weight.",
  "DDP 把梯度装进桶。最后几层的梯度先就绪，可以边做归约边算前面的层。桶太小会频繁启动通信，太大又要等更多层。看时间线时，先量反向结束后还剩多长的通信尾巴，再调桶大小。":
    "DDP groups gradients into buckets. Gradients near the output arrive early, so reduction can overlap backward in earlier layers. Tiny buckets incur launch costs. Large ones wait for more layers. Measure the communication tail after backward before tuning bucket size.",
  "分片后谁负责更新？": "Who owns each update?",
  "回到第一张图。ZeRO-1 均分主权重和优化器状态，ZeRO-2 再分梯度，ZeRO-3 连低精度参数也分。按上面的假设，每个参数在每卡上的平均字节数依次为 $4+\\frac{12}{N}$、$2+\\frac{14}{N}$、$\\frac{16}{N}$。":
    "Return to the first chart. ZeRO-1 partitions master weights and optimizer state. ZeRO-2 also partitions gradients. ZeRO-3 adds low-precision weights. Under our assumptions the average bytes per parameter per GPU are $4+\\frac{12}{N}$, $2+\\frac{14}{N}$ and $\\frac{16}{N}$ respectively.",
  "以 ZeRO-2 为例，Reduce-Scatter 把求和后的梯度送到负责该分片的卡。各卡独立更新，再用 All-Gather 交换新权重。这样每张卡只维护自己负责的动量。":
    "With ZeRO-2, reduce-scatter delivers each reduced gradient shard to its owner. Ranks update locally and all-gather the new weights. Each rank keeps moments only for its own shard.",
  "账面装得下，为什么还会溢出？": "Why can a model that fits still run out of memory?",
  "以逐块分片、前向后重新分片的 FSDP 为例。计算一个块之前先收集完整参数，算完释放，反向时再收集。预取下一块能隐藏等待，也可能让两块完整参数同时驻留。":
    "Consider FSDP with block-level wrapping and resharding after forward. Gather full parameters before a block, release them afterwards and gather again for backward. Prefetching the next block hides latency but may keep two full blocks resident.",
  "如果 32B 模型均分到八张卡，持久状态每卡 64 GB。剩下 16 GB 要容纳激活、临时参数和工作区。先定位峰值出现在参数收集还是反向，再决定缩小分片单元还是重算激活。":
    "Sharding 32B over eight GPUs leaves 16 GB per GPU after 64 GB of persistent state. Activations, temporary weights and workspaces share that space. Locate the peak during gathering or backward before choosing smaller wrapping units or activation recomputation.",
  "两次矩阵乘法，只在末尾求和": "Two matrix products, one final sum",
  "对一个 MLP，沿列切第一层权重，每张卡得到一部分隐藏特征。GeLU 可以本地计算。沿行切第二层权重，让每张卡恰好消费自己的特征，再把输出相加。":
    "Split the first MLP weight by columns. Each rank computes its own hidden features and applies GeLU locally. Split the second weight by rows to consume those same features, then sum the partial outputs.",
  "这样前向无需收集膨胀后的隐藏层。反向计算输入梯度时还要合并各卡贡献，因此 TP 对组内带宽很敏感。":
    "This skips gathering the expanded hidden layer in forward. Backward still combines contributions to the input gradient, so TP benefits from fast links within the group.",
  "长序列占用哪部分显存？": "Where does a long sequence consume memory?",
  "假设序列有 8192 个 token。四路 Megatron-SP 让每张卡只为其中 2048 个 token 做 LayerNorm 等逐 token 运算。进入需要完整序列的列并行线性层前再收集，行并行输出用 Reduce-Scatter 分回去。":
    "For 8,192 tokens, four-way Megatron sequence parallelism assigns 2,048 tokens per rank for operations such as LayerNorm. Gather before a column-parallel projection that needs the whole sequence, then reduce-scatter the row-parallel result.",
  "如果注意力本身装不下，可以用上下文并行。每张卡保留本地查询，轮流接收其他卡的 K、V 块。合并局部注意力时要用共同的 softmax 归一化因子，直接平均各块输出会改变结果。":
    "If attention itself is too large, context parallelism can keep queries local and circulate key and value blocks. Combine partial results with a shared softmax normalizer. Averaging block outputs directly changes the answer.",
  "气泡缩小，单步却变慢了": "Smaller bubbles can mean slower steps",
  "下面复现完整章节中的四卡 GPipe 实验。总批量固定为 8192 行，每个阶段有六层宽度为 4096 的 Linear + GeLU。拖动滑块，比较理想调度和实测耗时。":
    "Explore the original four-GPU GPipe measurements. The batch stays at 8,192 rows, with six Linear + GeLU layers of width 4,096 per stage. Move the slider to compare the ideal schedule with measured time.",
  "每行代表一个阶段。假设时隙等长且传输免费，前向和反向各用 $m+3$ 个时隙，其中各有 3 个空闲。气泡占比为 $\\frac{3}{m+3}$。同步 1F1B 让反向更早开始，可以提前释放激活，在这个模型下气泡占比相同。":
    "Each row represents one stage. With equal slots and free transfers, forward and backward each take $m+3$ slots, three idle per stage. The bubble fraction is $\\frac{3}{m+3}$. Synchronous 1F1B starts backward earlier to release activations sooner, with the same ideal bubble fraction.",
  "从 8 切到 32，单个微批次从 1024 行缩到 256 行。更小的矩阵乘法和更多次通信启动抵消了收益。这组测量中 8 最快，换模型或机器后需要重新测量。":
    "Going from 8 to 32 microbatches cuts each from 1,024 rows to 256. Smaller matrix products and extra transfer launches outweigh the savings. Eight wins in this sweep. Repeat the sweep for your model and hardware.",
  "权重为什么没有变化？": "Why did the weight stay put?",
  "BF16 在 1 上方的下一个数是 1.0078125。把 0.001 加到 1 上再舍入到最近的 BF16，结果仍是 1。每次都这样写回，小更新就会反复丢失。":
    "The next BF16 value above 1 is 1.0078125. Add 0.001 to 1 and round to the nearest BF16 value and you get 1 again. Repeating that write loses every small increment.",
  "用 FP32 主权重累积四次，得到约 1.004，再转成 BF16 就变成 1.0078125。这解释了开头每个参数多留 4 字节的用途。":
    "Accumulate four increments in an FP32 master weight to reach about 1.004. Casting to BF16 now yields 1.0078125. That is what the extra four bytes in the first chart buy.",
  "在 Distributed Systems 中验证分组 →": "Check the groups in Distributed Systems →",
  "十六张卡能处理几份数据？": "How many replicas fit on 16 GPUs?",
  "设 TP = 2，PP = 4。一个模型副本占八张卡，十六张卡只能组成两个数据并行副本。若每个副本每次更新处理八个微批次，每个微批次四条序列，全局批量就是 2 × 8 × 4 = 64 条序列。":
    "With TP = 2 and PP = 4, one replica uses eight GPUs. Sixteen GPUs give two data replicas. With eight microbatches per update and four sequences per microbatch per replica, the global batch is 2 × 8 × 4 = 64 sequences.",
  "试着把 TP 翻倍，保持卡数和 PP 不变。此时只剩一个副本，需要把微批次数翻倍才能保持全局批量。回到流水线图，想想这会怎样改变每步时间。":
    "Double TP while keeping PP and GPU count fixed. One replica remains, so double the microbatch count to preserve the global batch. Revisit the pipeline chart and consider how that might change step time.",
};
