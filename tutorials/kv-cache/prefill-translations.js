// Authored translations for the standalone prefill chapter.
Object.assign(window.KV_TRANSLATIONS, {
  "中文 / English": "Chinese / English",
  "从输入到首个 token": "From prompt to the first token",
  "Prefill 怎样计算": "How prefill computes",
  "Prefill 与 Decode": "Prefill and decode",
  时间与显存: "Time and memory",
  分块与前缀复用: "Chunks and prefix reuse",
  参考文献: "References",
  "Prefill：从输入到第一个 token": "Prefill: from prompt to the first token",
  "Prefill（预填充）处理输入 prompt，为每一层建立 KV Cache，并计算用于选择第一个输出 token 的分数。下面从一次请求的时间顺序，把这个过程展开。":
    "Prefill processes the input prompt, builds a KV cache for every layer, and computes the scores used to select the first output token. Follow one request to see how this works.",
  "专题 02A · 更新于 2026.12.07": "Deep dive 02A · Updated 2026.12.07",
  运行分步演示: "Run the walkthrough",
  "返回 KV Cache 主教程": "Back to the KV Cache tutorial",
  "假设 prompt 已被分成 P 个 token，记作 x₁…xₚ。模型先处理这些已知输入，再根据最后一个位置的输出，选择第一个新 token y₁。这里讨论采用标准因果注意力的自回归 decoder。":
    "Suppose the prompt contains P tokens, written x₁…xₚ. The model processes these known inputs and uses the final position’s output to select the first new token y₁. We consider an autoregressive decoder with standard causal attention.",
  输入准备: "Input preparation",
  "套用对话模板，完成分词，得到 token IDs、位置和 attention mask。system message、历史对话和本轮问题都可能包含在 prompt 中。":
    "Apply the chat template and tokenize the input to obtain token IDs, positions, and an attention mask. The prompt can include a system message, conversation history, and the current question.",
  "将 prompt 送入模型。经过每个 Transformer 层时，计算各位置的 Q/K/V，执行因果 attention 和 FFN，并保存该层的 K/V。":
    "Pass the prompt through the model. In each Transformer layer, compute Q/K/V for its positions, apply causal attention and the FFN, and retain that layer’s K/V.",
  "选择 y₁": "Select y₁",
  "最后一个 prompt 位置的最终隐藏状态经过输出层，得到词表上的 logits。通过采样或 argmax 选出 y₁，并将它作为第一个输出 token 返回。":
    "The final prompt position’s last-layer hidden state passes through the output head to produce logits over the vocabulary. Sampling or argmax selects y₁, which is returned as the first output token.",
  "将刚选出的 y₁ 输入模型，计算它的各层 K/V 并追加到缓存。该步的输出用于选择 y₂，之后重复这个过程。":
    "Feed the selected y₁ into the model, compute its K/V in every layer, and append them to the cache. This step’s output is used to select y₂, and the process repeats.",
  "看见输入、输出与缓存的变化": "Watch the input, output, and cache",
  "符号 token · 单层缓存示意": "Symbolic tokens · One layer shown",
  "Prompt 长度 P": "Prompt length P",
  上一步: "Previous",
  下一步: "Next",
  重置: "Reset",
  请求处理阶段: "Request processing stages",
  "输入 prompt": "Input prompt",
  "已输出的 token": "Tokens returned to the user",
  "最近一次 forward 的 attention": "Attention in the most recent forward",
  "每一层保存的缓存（此处显示一层）": "Cache retained in each layer (one layer shown)",
  本阶段新处理的位置数: "Positions processed in this stage",
  已缓存的位置数: "Cached positions",
  "已输出的 token 数": "Tokens returned",
  "Prompt 的所有 token 在计算开始前就已确定。对于某一层，所有位置的输入表示来自上一层，因此可以一起做矩阵乘法，计算 Q、K、V。因果 mask 让位置 i 只读取 1…i 的 Key/Value，各行可以在同一次批量计算中求值。":
    "All prompt tokens are known before computation begins. Within a layer, the input representations at every position come from the previous layer, so matrix multiplications can compute their Q, K, and V together. The causal mask restricts position i to Keys and Values at positions 1…i, while rows can be evaluated in the same batched computation.",
  "并行发生在同一层内的多个位置及 attention 头上。层与层之间按网络顺序推进。Prefill 完成时，每一层都留下自己计算的 K/V，供之后的 decode 使用。":
    "Parallel work spans positions and attention heads within a layer. Layers proceed in network order. Once prefill finishes, every layer retains its own computed K/V for subsequent decoding.",
  "对一个 attention 头，逻辑上的注意力矩阵有 P × P 个位置，其中 P(P+1)/2 个位置通过因果 mask。实际内核可以分块计算并融合 softmax。FlashAttention 使用这种方式降低中间结果的显存读写。":
    "For one attention head, the logical attention matrix has P × P positions, of which P(P+1)/2 are allowed by the causal mask. Kernels can tile this computation and fuse softmax. FlashAttention uses this approach to reduce memory traffic for intermediate results.",
  对象: "Object",
  常见逻辑形状: "Common logical shape",
  含义: "Meaning",
  "每个输入位置都有 Query": "A Query for every input position",
  "每层保存 P 个位置的状态": "P positions of retained state in each layer",
  "按位置限制可见范围，可按需生成": "Restricts visible positions and can be generated as needed",
  "B 为 batch，Hq/Hkv 为 Query/KV 头数，dh 为每头维度。GQA 通过分组让多个 Query 头共享同一个 KV 头。":
    "B is the batch size, Hq/Hkv are the Query/KV head counts, and dh is the head dimension. GQA groups multiple Query heads around a shared KV head.",
  "一次模型 forward": "One model forward",
  输入位置: "Input positions",
  "已知 prompt 的 P 个位置": "P known prompt positions",
  "刚选出的一个新 token": "One newly selected token",
  "新计算的 Q/K/V": "New Q/K/V",
  "P 个位置": "P positions",
  "1 个位置": "1 position",
  读取的历史状态: "States attended to",
  每个位置读取其因果前缀: "Each position attends to its causal prefix",
  "当前 Query 读取历史缓存及自身 K/V": "The current Query attends to historical K/V and its own",
  追加的缓存位置: "Positions added to the cache",
  P: "P",
  1: "1",
  用于预测: "Predicts",
  "第一个输出 token y₁": "The first output token y₁",
  "后续输出 token，如 y₂": "A subsequent token, such as y₂",
  "这个表采用空缓存、完整 prompt prefill 和标准单 token decode 的设定。它也解释了两类并行性：prefill 的多个输入已知，decode 的下一个输入取决于当前步骤选出的 token。":
    "This table assumes an empty cache, full-prompt prefill, and standard single-token decoding. It also explains the available parallelism: prefill inputs are already known, while the next decode input depends on the token selected in the current step.",
  把状态流写成伪代码: "The state flow in pseudocode",
  "下面用抽象函数表示数据依赖，展示 cache、logits 和下一个输入如何传递。":
    "These abstract functions show the data dependencies between the cache, logits, and the next input.",
  "例如 P=4，prefill 后缓存长度为 4。选出并返回 y₁ 时，缓存长度仍为 4。处理 y₁ 的下一次 forward 将缓存扩展到 5，并产生用于选择 y₂ 的分数。":
    "For P=4, prefill leaves a cache of length 4. Selecting and returning y₁ leaves that length at 4. The next forward processes y₁, extends the cache to length 5, and produces scores for selecting y₂.",
  "Prefill 影响首 token 延迟": "Prefill contributes to time to first token",
  "TTFT（Time to First Token）从指定的请求起点计时，到第一个输出 token 可用为止。测量时应明确采用客户端还是服务端时间戳。对一条串行处理路径，可以把它近似拆成下面几部分。":
    "Time to first token (TTFT) measures the interval from a specified request start to availability of the first output token. State whether timestamps are measured at the client or server. For a serial processing path, it can be approximated by the components below.",
  排队: "Queue",
  "Prefill 计算": "Prefill computation",
  "输出层与 token 选择": "Output head and token selection",
  "返回首 token": "First-token delivery",
  "较长 prompt 带来更多投影、FFN 和 attention 工作。大矩阵乘法也提供了较多并行任务。标准 dense attention 每头有 P(P+1)/2 个有效配对，K/V 缓存则随 P 线性增长。实际延迟还取决于 batch、硬件、内核和调度。":
    "A longer prompt requires more projection, FFN, and attention work, while larger matrix multiplications also expose more parallelism. Standard dense attention has P(P+1)/2 valid pairs per head, and K/V storage grows linearly with P. Actual latency also depends on the batch, hardware, kernels, and scheduler.",
  "Decode 每步只有一个新位置。小 batch 下，模型权重和历史 K/V 的读取常成为重要成本。Prefill 与 decode 因而适合不同的并行组织方式，Flash-Decoding 进一步利用历史 Key/Value 长度方向的并行性。":
    "Each decode step processes one new position. At small batch sizes, reading model weights and historical K/V often becomes a major cost. Prefill and decode therefore favor different parallel organizations. Flash-Decoding additionally parallelizes over the historical Key/Value length.",
  "Prefill 后缓存有多大？": "How much cache does prefill leave?",
  "以 B=1、L=32、P=4096、Hkv=8、dh=128、FP16 为例，K/V 载荷是 0.5 GiB。P 增加到 8192 时是 1 GiB。完整显存规划还需计入权重、激活、工作区和分配器开销。":
    "For B=1, L=32, P=4096, Hkv=8, dh=128, and FP16, the K/V payload is 0.5 GiB. At P=8192 it becomes 1 GiB. Full memory planning also includes weights, activations, workspaces, and allocator overhead.",
  "打开完整显存计算器 →": "Open the full memory calculator →",
  "Chunked prefill 将长 prompt 划成多个块。每一块读取已完成块的 K/V，在当前块内应用带位置偏移的因果 mask，再把新 K/V 追加到缓存。处理到 prompt 的最后一个位置后，就可以计算用于选择 y₁ 的 logits。":
    "Chunked prefill divides a long prompt into blocks. Each block attends to K/V from completed blocks, applies a causal mask with the appropriate position offset within the current block, and appends its new K/V. Processing the prompt’s final position makes the logits for selecting y₁ available.",
  "服务端可以在块之间安排其他请求的 decode。块大小和每轮 token 预算影响首 token 延迟、输出 token 间隔以及吞吐量，需要结合工作负载调节。":
    "A serving system can schedule other requests’ decode work between chunks. Chunk size and the token budget per scheduling round affect TTFT, inter-token latency, and throughput, and should be tuned for the workload.",
  "把 12 个 prompt token 分块处理": "Process 12 prompt tokens in chunks",
  "同一请求 · 每层缓存逐块增长": "One request · Per-layer cache growth",
  "每块 token 数": "Tokens per chunk",
  处理下一块: "Process next chunk",
  已处理的块: "Chunks processed",
  已缓存的位置: "Cached positions",
  "y₁ 的分数": "Scores for y₁",
  "已有前缀缓存时会怎样？": "What changes with a cached prefix?",
  "如果请求命中兼容的前缀缓存，服务端可以复用该前缀的 K/V，并为剩余后缀执行 prefill。匹配条件包括 token IDs、模型版本、adapter、位置和 mask 等。生成首 token 还需要末端位置的 logits，完整前缀命中时由具体引擎处理这部分计算。":
    "When a request matches a compatible cached prefix, the server can reuse its K/V and prefill the remaining suffix. Matching conditions include token IDs, model version, adapter, positions, and masks. Producing the first token also requires logits at the end of the prompt. The engine handles that final computation when the entire prefix is cached.",
  "检查理解：P=8，刚返回 y₁，缓存长度是多少？": "Check your understanding: P=8 and y₁ has just been returned. How long is the cache?",
  "在上面的标准流程中，缓存长度为 8。下一次 forward 将 y₁ 作为输入，缓存增长到 9。可以回到第一个实验，逐步观察这两个时刻。":
    "In the standard flow above, the cache length is 8. The next forward takes y₁ as input and extends the cache to 9. Revisit the walkthrough to inspect both moments.",
  "P/W 编号沿用主教程。D01 是本页补充的分块 prefill 文档。原始论文、工程文档和教学演示分别对应架构、实现细节和概念理解。":
    "P/W identifiers match the main tutorial. D01 is the additional chunked-prefill documentation used here. The papers, engineering documentation, and teaching demonstrations support the architecture, implementation details, and conceptual explanation respectively.",
  "下载主教程 P/W 文献的 BibTeX": "Download BibTeX for the main P/W reference library",
  "Prefill 中英文专题：从 prompt、因果注意力和 KV Cache 到第一个输出 token，含分步演示、分块 prefill 与参考文献。":
    "A bilingual deep dive into prefill: prompts, causal attention, KV caches, and the first output token, with step-by-step and chunked-prefill demonstrations.",
  "先看一次请求的顺序，再看张量和系统开销。": "Follow one request, then inspect its tensors and system costs.",
});
