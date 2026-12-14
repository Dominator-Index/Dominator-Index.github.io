// Authored translations for the attention-share figure and explanation.
Object.assign(window.KV_TRANSLATIONS, {
  "静态示例图（中文 PNG）": "Static example (Chinese PNG)",
  "从 token 权重到区域占比": "From token weights to region share",
  动手调整注意力分布: "Explore the attention distribution",
  "怎样读 DynamicKV 的图": "Reading the DynamicKV figure",
  参考文献: "References",
  "Attention share：一个区域分到多少注意力？": "Attention share: how much attention reaches a region?",
  "在 DynamicKV 的 Figure 1 中，Attention share 表示历史区域获得的注意力份额。先看一个 Query：它对各个 token 的注意力权重合计为 1，把同一区域的权重加起来，就得到该区域的占比。":
    "In DynamicKV Figure 1, attention share describes the attention allocated to a historical region. Start with one Query: its token attention weights sum to 1. Adding the weights within a region gives that region’s share.",
  "中文 / English": "Chinese / English",
  查看交互图: "Open the interactive figure",
  "回到 DynamicKV 主章节": "Back to the DynamicKV chapter",
  "对某一层、某一个 attention 头，当前 Query 与各个可见 Key 计算匹配分数 z。softmax 将这些分数转成权重 α，再用这些权重对 Value 求和。":
    "For one layer and one attention head, the current Query produces a matching score z for each visible Key. Softmax turns the scores into weights α, which are used to combine the Values.",
  "如果 region R₁ 包含两个 token，它们的权重分别是 0.05 和 0.10，那么 R₁ 的 attention share 就是 15%。本页先把所有可见 token 划分到互不重叠的 region，因此所有区域占比合计为 100%。":
    "If region R₁ contains two tokens with weights 0.05 and 0.10, its attention share is 15%. Here, every visible token belongs to exactly one region, so all region shares sum to 100%.",
  "在这个例子中，R₃ 获得了当前 attention 权重的 60%。Value 的数值、方向以及后续网络计算共同决定最终输出，实际任务表现还需要结合生成结果评估。":
    "In this example, R₃ receives 60% of the current attention weight. The Values’ magnitudes and directions, together with subsequent network computation, determine the final output. Task performance is evaluated from the generated results.",
  把注意力权重加起来: "Add up the attention weights",
  "教学数据 · 单层单头": "Teaching data · One layer and head",
  生成阶段: "Generation stage",
  重置数据: "Reset data",
  "下载当前图 SVG": "Download this figure as SVG",
  "展开：调整 6 个 token 的匹配分数 z": "Adjust the matching scores z of the six tokens",
  "提高一个 token 的 z，会提高它在 softmax 中的相对权重。所有 token 的权重会一起重新归一化。":
    "Increasing one token’s z increases its relative softmax weight. All token weights are normalized together.",
  同一个区域的占比会随阶段变化: "A region’s share changes across stages",
  "下面每一列是一轮 Query 的分布，每一行是一个固定 region。三个区域从 t₁ 起均已存在。点击热力图单元格，可选中阶段和区域；上图会显示该阶段的具体计算。色标固定为 0–100% 的线性刻度。":
    "Each column below is one Query’s distribution, and each row is a fixed region. All three regions exist from t₁ onward. Click a heatmap cell to select its stage and region; the figure above shows that stage’s calculation. The color scale is linear from 0 to 100%.",
  "DynamicKV 的 Figure 1 横轴是已生成的 token 数，单位 k 表示千。纵轴是 Region Index。颜色表示 Attention share (%)，橙色框标出经过低关注阶段后重新获得关注的区域。右侧小图展开选定区域的变化。":
    "In DynamicKV Figure 1, the horizontal axis is decoded token count, with k denoting thousands. The vertical axis is Region Index. Color encodes Attention share (%), and orange boxes highlight regions that regain attention after a low-demand interval. The insets expand selected regions’ traces.",
  "原图色条包含 0.1、1、10、100 等对数刻度。阅读时结合色条判断占比，再沿同一行观察一个历史区域的变化。":
    "The paper’s color bar includes logarithmic ticks such as 0.1, 1, 10, and 100. Use the color bar to interpret shares, then follow a row to trace one historical region.",
  "跨层、跨头、跨 Query 怎样统计？": "How are layers, heads, and Queries aggregated?",
  "论文 §4.2、公式 (2) 定义了下一统计区间的区域 attention mass：先对区域内 token、各层和各头求和，再对区间内 Query 数取平均。区域内部采用总和，便于评估整个区域的精度分配。":
    "Section 4.2, Equation (2), defines next-interval regional attention mass: sum over tokens in the region, layers, and heads, then average over the Queries in the interval. The regional sum supports precision allocation for an entire region.",
  "区域总和与每 token 平均值回答不同的问题。例如每个 token 的权重均为 0.1，含 2 个 token 的区域占 20%，含 4 个 token 的区域占 40%，两者的每 token 平均权重均为 0.1。":
    "Regional totals and per-token averages answer different questions. If every token has weight 0.1, a two-token region receives 20% and a four-token region receives 40%, while both have a per-token average of 0.1.",
  "把观测值连接到 DynamicKV 的预测": "Connect observations to DynamicKV predictions",
  量: "Quantity",
  含义: "Meaning",
  "已观察到的注意力权重，按选定统计口径归一化为占比。": "Observed attention weights normalized into shares under a specified aggregation.",
  "预测下一阶段区域 attention mass 超过阈值的分数。": "A score predicting whether next-interval regional attention mass exceeds a threshold.",
  "预测区域降到低精度后，损害超过阈值的分数。": "A score predicting whether demotion to low precision causes damage above a threshold.",
  "DynamicKV 根据过去已完成区间的 attention 统计等特征预测 π，再与 d 一起形成预算分配的排序依据。时间图帮助理解“某个历史区域会重新被用到”这一现象。":
    "DynamicKV predicts π from features including attention statistics in completed intervals, then combines it with d to rank regions for budget allocation. The time plot illustrates how a historical region can be used again.",
  "编号沿用主教程。P01 提供 attention 的数学定义，P11 提供 Attention share 的图示语境和区域统计公式。":
    "Identifiers match the main tutorial. P01 provides the mathematical definition of attention, and P11 provides the figure context and regional aggregation formula.",
  "Attention share 图解：从 softmax 权重到区域注意力占比，交互查看 DynamicKV 中的时间变化与统计口径。":
    "An illustrated guide to attention share: softmax weights, regional percentages, time traces, and aggregation in DynamicKV.",
  "先看每个 token 的权重，再把它们汇总到 region。": "Start with token weights, then sum them within regions.",
  "返回 KV Cache 主教程": "Back to the KV Cache tutorial",
  "什么是 Region？": "What is a region?",
  "长对话或 Agent 任务可以按语义或事件内容分成互不重叠的区域，每个区域对应一段历史 token 及其 K/V。本页用 R1 任务约束、R2 检索片段、R3 工具结果（工具返回）来理解这种分块。":
    "A long conversation or agent task can be split into non-overlapping regions by meaning or event content. Each region contains a span of historical tokens and their K/V. Here, R1 Instructions, R2 Retrieved context, and R3 Tool results illustrate these groups.",
  "为什么算 Attention share？": "Why calculate attention share?",
  "它回答：当前生成步把多少“注意力预算”分给了这段历史 KV Cache？占比高且低精度损害风险高的区域，更值得保留高精度。预计需求低、损害风险也低的区域，可优先考虑压缩以节省显存。DynamicKV 联合预测未来需求与损害风险来分配预算。":
    "It asks how much of the current generation step’s “attention budget” goes to this part of the historical KV cache. A region with high attention demand and high low-precision damage risk is a stronger candidate for high precision. Regions with low predicted demand and low damage risk can be considered for compression to save memory. DynamicKV predicts both future demand and damage risk when allocating its budget.",
  "30 秒直觉 · WHY & WHAT": "30-second intuition · WHY & WHAT",
  "00 先看懂直觉": "00 Start with intuition",
  为什么算区域占比: "Why measure region share?",
  "专题 01A · 更新于 2026.12.08": "Deep dive 01A · Updated 2026.12.08",
  "先分清 zₖ 与 αₖ": "First distinguish zₖ from αₖ",
  "zₖ 是匹配分数（attention logit）：经过缩放、尚未归一化的点积。它可以用于比较匹配程度，不能直接相加当成区域占比。αₖ 是注意力权重（attention weight，也称归一化 attention score），经 Softmax 后总和为 1，即 100%。":
    "zₖ is the matching score (attention logit): a scaled dot product before normalization. It compares matches, but summing logits does not give a region’s share. αₖ is an attention weight, also called a normalized attention score. After softmax, the weights sum to 1, or 100%.",
  "这里的“全局 Softmax”覆盖同一 Query、同一层和同一头的全部可见 Key，跨越所有 region。Region 的 Attention share 是该区域内 αₖ 的总和，而不是原始 q·k 的总和。调高任意一个 token 的 zₖ，会改变共同的 Softmax 分母，从而影响其他 token 和其他区域的占比。":
    "Here, “global softmax” covers every visible Key for the same Query, layer, and head, across all regions. A region’s attention share sums its αₖ weights, not its raw q·k products. Raising any token’s zₖ changes the shared softmax denominator, affecting the shares of other tokens and regions.",
  "补充：区域总和与每 token 平均值": "Extra: regional totals and per-token averages",
  "两者的平均权重相同，但 4-token 区域汇聚了更多注意力，总占比为 40%。按整块 KV Cache 分配精度时，需要同时考虑这份总量、区域的存储成本和低精度损害风险。每 token 均值会隐藏区域大小带来的差别。":
    "Both regions have the same average weight, while the four-token region gathers more attention, totaling 40%. Allocating precision to a whole KV-cache region requires considering this total, its storage cost, and low-precision damage risk. A per-token average hides the difference caused by region size.",
  "图中有 6 个教学 token，分为 3 个区域。短标签帮助联想各区域的内容。选择生成阶段，或拖动分数滑块，观察 token 权重、区域占比和时间轨迹如何一起变化。真实的指令、文档或工具结果通常包含多个 token。":
    "Six teaching tokens form three regions. Their short labels suggest the content of each region. Select a generation stage or drag a score slider to see token weights, region shares, and the time trace change together. Actual instructions, documents, and tool results usually contain multiple tokens.",
  "01–02 节展示的是单层、单头、单步 Query 对全部可见 Key 的一份 100% 分配。真实模型有 L 层、H 个注意力头，DynamicKV 还会在一个时间窗口内统计 Query 集合 $Q_t$。因此，需要把单次分配扩展到跨层、跨头和跨 Query 的汇总。":
    "Sections 01–02 show one layer, one head, and one Query allocating 100% across its visible Keys. A real model has L layers and H attention heads, and DynamicKV also collects a set of Queries $Q_t$ within a time window. The single distribution therefore expands into an aggregate across layers, heads, and Queries.",
  "对每个 Query，所有层和头在全部可见 Key 上的权重总量为 L×H。整个窗口累加后的总量为 $|Q_t|\\times L\\times H$，除以这个总量即可得到 0%–100% 的平均占比。公式 (2) 先对 |$Q_t$| 个 Query 取平均，因此将 A 转成占比时，只需再除以 L×H。":
    "For each Query, weights across all layers, heads, and visible Keys total L×H. Across the whole window, the total is $|Q_t|\\times L\\times H$. Dividing by this total gives an average share from 0% to 100%. Equation (2) already averages over the |$Q_t$| Queries, so converting A into a share only requires a further division by L×H.",
  "在各 region 互不重叠、完整覆盖每个 Query 的可见位置，且统计固定 L 层、H 个头时，平均占比为 $100\\%\\times A_{p,t}^{\\mathrm{next}}/(L\\times H)$。若只追踪部分历史区域，要注明分母仍是全部可见位置，还是仅在选定区域内重新归一化。":
    "When disjoint regions cover every Query’s visible positions and the aggregate uses a fixed set of L layers and H heads, the average share is $100\\%\\times A_{p,t}^{\\mathrm{next}}/(L\\times H)$. If only a subset of historical regions is tracked, state whether the denominator covers all visible positions or renormalizes within that selected subset.",
});
