window.KV_TRANSLATIONS = {
  跳到正文: "Skip to content",
  教程目录: "Tutorials",
  "打印 / PDF": "Print / PDF",
  学习路线: "Contents",
  阅读位置: "Progress",
  深色模式: "Dark mode",
  论文原文: "Original paper",
  相关讲解: "Related guide",
  "教学示例，数值由下方公式计算。": "Illustrative calculation using the equations below.",
  "一次更新，两个微批次": "One update, two microbatches",
  "先看同步流水线。四张卡各跑一段模型。第一张卡做完前向，要等最后一张卡算完损失、梯度一路传回来，才能完成这批数据的反向。同步训练把更新留到所有微批次都结束，代价是流水线排空时有卡闲着。":
    "Start with four GPUs, each running one stage. After forward, the first GPU waits for the last to compute the loss and for the gradient to travel back. A synchronous schedule updates only after all microbatches finish. Some GPUs sit idle as the pipeline drains.",
  "想象 GPU 0 已经把第 3 个微批次的激活发给 GPU 1。此时第 1 个微批次的梯度返回，优化器准备修改 GPU 0 的权重。等第 3 批的梯度回来，它还能和新权重一起使用吗？":
    "GPU 0 sends the activations for microbatch 3 to GPU 1. The gradient for microbatch 1 arrives and the optimizer updates GPU 0. When the gradient for microbatch 3 returns, can we use it with the new weights?",
  "从左到右对照同一行。左图等所有微批次完成再更新，灰格是等待。右图把更新插入流水线。沿着同一个数字看，前向和反向之间可能隔着几次更新。":
    "Compare the same row across panels. The left schedule waits for the batch before updating. Gray slots are idle. The right schedule interleaves updates. Follow a single number to see where a weight change can fall between forward and backward.",
  "保存前向时的权重可以重建当时的导数链，但算出的梯度仍要用在更新后的模型上。预测未来权重则依赖预测精度。Fresco 把干预时机提前到每次写入权重时。":
    "Stashing weights can reconstruct the original derivative chain, but the resulting gradient still applies to an older model. Predicting future weights introduces prediction error. Fresco intervenes when each update is written.",
  "梯度依赖哪个输出？": "Which output did backward see?",
  "固定本段输入 $x$ 和下游损失函数 $\\ell$。前向时输出 $h_0=f(W,x)$，下游返回 $e_0=\\nabla\\ell(h_0)$。参数更新到 $W'$ 后，同一输入的输出变为 $h_1=f(W',x)$。":
    "Keep the stage input $x$ and the downstream loss $\\ell$ fixed. The forward pass produces $h_0=f(W,x)$ and downstream returns $e_0=\\nabla\\ell(h_0)$. After the update to $W'$, the same input gives $h_1=f(W',x)$.",
  "$J_1$ 是在新参数 $W'$ 处计算的雅可比矩阵。":
    "$J_1$ is the Jacobian evaluated at the updated parameters $W'$.",
  "按链式法则，用新参数做反向时，沿用旧信号得到 $g_{\\mathrm{used}}=J_1^{\\mathsf T}e_0$。若重新计算下游信号，则得到 $g_{\\mathrm{fresh}}=J_1^{\\mathsf T}\\nabla\\ell(h_1)$。两者相减得到":
    "By the chain rule, backpropagating the old signal through the updated stage gives $g_{\\mathrm{used}}=J_1^{\\mathsf T}e_0$. Recomputing the downstream signal gives $g_{\\mathrm{fresh}}=J_1^{\\mathsf T}\\nabla\\ell(h_1)$. Subtracting gives",
  "用一个标量例子检查这个差别。取 $\\ell(h)=\\frac{(h-1)^2}{2}$。旧输出为 2 时，返回的导数为 +1。如果更新把输出移到 0.5，重新计算的导数就是 −0.5。这时旧信号连方向都错了。":
    "Check the sign with a scalar loss $\\ell(h)=\\frac{(h-1)^2}{2}$. At the old output 2 the returned derivative is +1. If an update moves the output to 0.5, recomputing gives −0.5. The old signal now points the wrong way.",
  "只要 $h_1=h_0$，括号就为零。参数可以变化，只需对这批输入保持输出一致。这是局部充分条件。若下游参数也发生变化，仅凭这个等式无法保证整个模型的梯度和重新计算完全相同。":
    "If $h_1=h_0$, the bracket vanishes. Different parameters can produce the same output for these inputs. This is a local sufficient condition. If downstream parameters also move, this identity alone cannot guarantee agreement with full-model recomputation.",
  动手投影一次更新: "Project an update",
  "怎样改了权重却不改输出？令 $y=w_1x_1+w_2x_2$。假设等待反向的输入是 (1, 0)，输出只由 $w_1$ 决定。此时完全可以更新 $w_2$。把坐标轴换到输入方向上，这个观察就适用于任意非零输入。":
    "How can weights change without changing an output? Take $y=w_1x_1+w_2x_2$. For a pending input (1, 0), only $w_1$ determines the output. We can freely update $w_2$. Orient the axes along the input and this observation extends to any nonzero input.",
  "取线性层的一行权重。绿色箭头是优化器提出的单位更新，虚线是要保护的输入方向 q，紫色箭头是实际写入的更新。拖动夹角，看看保住输出需要放弃多少更新。":
    "Consider one row of a linear layer. Green shows a proposed unit update, the dashed line marks the protected input direction q, and purple shows the applied update. Vary the angle to see how much of the update survives.",
  更新与输入的夹角: "Angle between update and input",
  "令 X 的列为在途输入，Q 是其列空间的一组正交归一基。要求 $\\Delta' X=0$ 等价于要求 $\\Delta' Q=0$。每行更新都能拆成平行和垂直于该空间的两部分。只删掉平行分量，就在满足约束的所有更新中最小化了与原更新的 Frobenius 距离。":
    "Let X contain in-flight inputs as columns and Q be an orthonormal basis for their span. Requiring $\\Delta' X=0$ is equivalent to $\\Delta' Q=0$. Split each update row into components parallel and perpendicular to the span. Removing only the parallel part minimizes Frobenius distance to the proposal among feasible updates.",
  "在 30° 时，原更新沿 q 的分量约为 0.866，投影后长度只剩 0.5。转到 90° 时，原更新本来就不影响该输入，全部保留。":
    "At 30° the component along q is about 0.866 and the projected length is only 0.5. At 90° the update already leaves that input unchanged and survives intact.",
  "保护多少方向？": "How many directions to protect?",
  "再来一个输入 (0, 1)，两个权重都不能动了。深流水线里等待反向的输入越多，这种冲突越可能发生。论文把严格约束放宽到最重要的 k 个方向。每批前向时提取少量主方向，反向完成后移除。每次更新前合并队列中的基，再计算 $\\Delta-(\\Delta Q)Q^{\\mathsf T}$，避免显式构造大投影矩阵。":
    "Add a second pending input (0, 1) and both weights are locked. More microbatches in flight make this conflict more likely. Fresco relaxes protection to k leading directions. A forward pass enqueues a small basis and backward retires it. Before each update the stage merges active bases and computes $\\Delta-(\\Delta Q)Q^{\\mathsf T}$ without building a large projector.",
  "关键假设是许多 token 的激活集中在相近方向。这样少量方向就能覆盖大部分激活能量。未覆盖的方向仍会漂移。第 6 节指出，增加 k 也会删除更多本来有用的更新，因此保护越强，训练未必越快。":
    "The bet is that many tokens concentrate their activation energy in similar directions. A small basis can then protect much of that energy. Uncovered directions still drift. Section 6 points out that increasing k also removes useful updates, so stronger protection may slow learning.",
  怎样读实验结果: "Reading the results",
  "先看左上角 (a) 的流水线深度，再看 (b) 中同一损失水平对应的横坐标。其余六幅图分别固定算法改变深度。曲线越集中，算法对深度越不敏感。":
    "Start with pipeline depth in (a). In (b), compare horizontal positions at equal loss. Each remaining panel varies depth for one method. Tighter curves indicate less sensitivity to depth.",
  "在 95M 模型、32 个流水线阶段下，Fresco 达到相同训练损失比 LWP 少用 43.2% 的迭代。投影需要额外计算，所以还要看图 5 的实际时间。作者报告到达目标损失的时间约缩短 30%。":
    "At 32 stages on the 95M model, Fresco used 43.2% fewer iterations than LWP to reach the same training loss. Projection costs time, so Figure 5 checks elapsed time too. The authors report about 30% less time to target.",
  "回到 GPU 0 的选择。保留历史权重的方案为旧版本付出约 2.67 GB，Fresco 保存激活子空间摘要约需 3 MB。这里比较的是额外状态。节省的代价是主动放弃部分更新方向。如果这些方向恰好对学习很重要，下一篇 Basis Rotation 给出了另一种思路。":
    "Return to GPU 0. Stashing old weights required about 2.67 GB of extra state in this experiment. Fresco stored roughly 3 MB of activation summaries. That saving comes with a trade-off in update freedom. If the discarded directions matter for learning, Basis Rotation suggests another approach.",
  "同样晚一步，后果有多大？": "What makes a late gradient harmful?",
  "仍看四张卡。GPU 0 把激活交给 GPU 1 后，梯度还得等后面三段完成前向和反向。即使保存旧权重，让这次求导完全正确，它描述的也是几次更新之前的模型。能否让这条迟到的梯度仍然有用？":
    "Back to four GPUs. After GPU 0 sends activations to GPU 1, it waits for forward and backward through three downstream stages. Even if stashed weights make the derivative exact, it describes an older model. Can we keep that late gradient useful?",
  "考虑一段狭长的损失谷。沿谷底走时，晚一步收到的梯度可能仍然指向正确方向。横跨谷底时，旧梯度却可能把你推得更远。异步流水线前段等待反向的时间更长，期间还在连续更新，这种差别会被放大。":
    "Imagine a narrow valley in the loss surface. Along the valley a gradient from one step ago can still point the right way. After crossing the valley floor, the same delay can push you farther away. Early pipeline stages keep updating while waiting longer for backward, magnifying the difference.",
  "对同一个损失在旧位置做一阶展开。$\\tau$ 是延迟的更新次数，H 是 Hessian。两次更新即使移动相同距离，在高曲率方向上的梯度也会变化得更快。这个局部近似隔离了参数漂移，实际训练还有采样噪声。":
    "Expand the gradient of one loss around the old point. The delay $\\tau$ counts updates and H is the Hessian. Equal displacement changes the gradient more along a high-curvature direction. This local approximation isolates parameter drift. Training also introduces sampling noise.",
  "为什么坐标轴会影响 Adam？": "Why axes matter for Adam",
  "先排除一种直觉解释。如果问题只由延迟步数决定，把同一条狭长的损失谷旋转一下，保持延迟不变，训练就不应该明显变差。作者在图 3 做了这个对照。":
    "If delay length alone determined the slowdown, rotating the same narrow loss valley while keeping delay fixed should barely matter. Figure 3 tests that prediction.",
  "上排展示优化轨迹，下排追踪 Adam 沿主曲率方向的更新。左列中坐标轴和曲率方向对齐。右列中它们错开，更新在谷底两侧反复换向。把这种周期性和延迟叠加，旧方向就更容易在错误的时刻生效。":
    "The top panels show optimizer paths. The bottom panels track Adam updates along the dominant curvature direction. Axes align on the left. On the right they are misaligned and the update repeatedly changes sign. Delayed application can put an old direction into the wrong phase of this oscillation.",
  "普通梯度下降在正交旋转后再旋回，更新不变。Adam 会对每个坐标分别累计平方梯度并缩放。如果两个坐标都混入陡峭方向的信号，缩放就难以区分沿谷底前进和横穿谷底的运动。":
    "Ordinary gradient descent gives the same update after rotating and rotating back. Adam accumulates squared gradients separately for each coordinate. If both coordinates mix in the steep direction, their scales cannot cleanly separate motion along the valley from motion across it.",
  旋转一个二维损失面: "Rotate a quadratic loss",
  "椭圆是一条等损失线。两条虚线是优化器的坐标轴。拖动夹角，观察同一个二次函数在不同基底下的 Hessian。特征值固定为 9 和 1，颜色较深的数字表示较大的矩阵元素。":
    "The ellipse is a loss contour. Dashed lines mark the optimizer axes. Change the angle to inspect the same quadratic in different bases. Eigenvalues stay at 9 and 1. Darker cells mark larger matrix entries.",
  曲率轴与坐标轴的夹角: "Angle between curvature and coordinate axes",
  "这里 R 是旋转矩阵。45° 时两个对角元都是 5，非对角元是 4。只看对角线，两轴看起来同样陡。转回 0° 后非对角元消失，9 和 1 的差别显露出来。90° 仅仅交换两轴，也完全对齐。":
    "R is a rotation matrix. At 45° both diagonal entries equal 5 and the off-diagonal entries are 4. The diagonal alone suggests equal steepness. At 0° the cross terms vanish and the contrast between 9 and 1 appears. A 90° turn simply swaps the axes and also aligns them.",
  "这个实验展示了坐标混合。Adam 实际使用梯度二阶矩，不能把图中的 Hessian 对角元直接当作 Adam 的分母。":
    "This experiment illustrates coordinate mixing. Adam uses gradient second moments. The Hessian diagonal shown here is not its denominator.",
  "旋转前后，损失面的陡峭程度并没有改变。变化的是优化器能否把陡峭方向单独识别出来。这就给出一种不必改动流水线调度的办法，先把梯度表示在更合适的坐标系里，再运行自适应缩放。":
    "Rotation leaves the steepness of the landscape unchanged. What changes is whether an optimizer can isolate the steep direction. This suggests a fix that leaves scheduling alone. Express the gradient in a better basis before applying adaptive scaling.",
  "如何给权重矩阵换基？": "Changing basis for a weight matrix",
  "把整个网络的 Hessian 存下来代价太大。论文算法 1 和 2 按权重矩阵处理。设 G 是收到的矩阵梯度，M 是在原坐标中维护的一阶动量，U 和 V 分别表示行、列空间的正交基。":
    "Storing a network-wide Hessian is prohibitively expensive. Algorithms 1 and 2 work per weight matrix. Let G be the arriving gradient, M the first moment kept in the original coordinates, and U and V the orthogonal bases on the two sides.",
  "先旋转梯度和动量。在新坐标里用平方梯度的指数滑动平均 S 做逐元素缩放，再映射回原空间。下面省去偏差校正和权重衰减，$\\eta$ 为学习率。":
    "Rotate both gradient and momentum. Scale elementwise in this basis using S, the exponential average of squared rotated gradients, then map back. Here $\\eta$ is the learning rate. Bias correction and weight decay are omitted.",
  "若去掉逐元素缩放，正交变换就会相消。真正改变更新的是在哪个坐标系里做缩放。二阶方案用 $GG^{\\mathsf T}$ 和 $G^{\\mathsf T}G$ 的滑动平均估计基，一阶方案改用 $MM^{\\mathsf T}$ 和 $M^{\\mathsf T}M$。只旋转一侧时，令 V 为单位矩阵即可。":
    "Without elementwise scaling the orthogonal transforms cancel. The choice of basis matters because scaling happens between them. The second-moment variant estimates bases from averages of $GG^{\\mathsf T}$ and $G^{\\mathsf T}G$. The momentum variant uses $MM^{\\mathsf T}$ and $M^{\\mathsf T}M$. Set V to the identity for a one-sided rotation.",
  "定理 3.1 依赖 Hessian 可用 Kronecker 分解的经验 Fisher 表示这一假设。在该条件下双侧旋转最小化逐元素绝对值之和。实际训练用近似基，并需付出刷新和旋转开销。":
    "Theorem 3.1 assumes a Kronecker-factored empirical Fisher representation of the Hessian. Under that condition bilateral rotation minimizes the sum of absolute matrix entries. Training uses estimated bases and pays for refreshing and applying them.",
  "两个比值，两个问题": "Two ratios answer different questions",
  "固定 95M 模型。图 5b 固定 $P=32$，比较达到同一训练损失的步数，作者报告比该图最强基线少 71.6%。图 5c–e 改问同一种方法从 1 段扩到 32 段会慢多少。按正文图中标注，PipeDream-LR、Nesterov 和 Basis Rotation 的步数比分别为 4.24、5.43 和 1.27。":
    "Hold the 95M model fixed. Figure 5b compares iterations to equal training loss at $P=32$. The authors report 71.6% fewer steps than the strongest baseline in that panel. Panels 5c–e ask how much each method slows down going from 1 to 32 stages. The figure labels give step ratios of 4.24 for PipeDream-LR, 5.43 for Nesterov and 1.27 for Basis Rotation.",
  "举个换算例子。如果某种方法单段需要 1000 步，步数比 1.27 就意味着 32 段需要 1270 步。这个比值衡量算法对延迟的敏感度。它没有告诉我们每步要花几秒，也不能拿它和 Fresco 报告的耗时降幅直接比较。":
    "For example, a method taking 1,000 steps at one stage would need 1,270 at 32 stages with a ratio of 1.27. The ratio measures sensitivity to delay. It says nothing about seconds per step, so it cannot be compared directly with the elapsed-time saving in Fresco.",
  "回到同一个微批次。Fresco 在梯度回来前限制写入，尽量让已经发出的激活保持有效。Basis Rotation 改变写入的方向和尺度，尽量让优化轨迹少来回振荡。前者关注导数链能否接上，后者关注旧方向到现在还有没有用。":
    "Return to the same microbatch. Fresco constrains intervening updates to preserve the activations already sent. Basis Rotation changes the direction and scale of updates to reduce oscillations. The first asks whether the derivative chain still fits together. The second asks whether an old direction is still useful.",
  "复现时可以同时记录延迟梯度与当前梯度的夹角，以及每步耗时。前者检验方向是否更可靠，后者判断额外的旋转成本有没有抵消步数收益。":
    "For replication, log both the angle between delayed and fresh gradients and the time per step. The first tests directional reliability. The second reveals whether rotation overhead cancels the savings in steps.",
};

Object.assign(window.KV_TRANSLATIONS, {
  "相关教程": "Tutorial",
  "异步流水线并行 · 为什么梯度回来时权重已经变了？": "Asynchronous pipeline parallelism · Why can weights change before backward?",
  "同步流水线动画 · 跟随同一个微批次完成前向和反向": "Synchronous pipeline animation · Follow one microbatch through both passes",
  "第 05 章 §3 · 线性层如何计算输入梯度和权重梯度": "Chapter 05 §3 · Input and weight gradients in a linear layer",
  "四卡 GPipe 实验 · 对照理想气泡与单步实测耗时": "Four-GPU GPipe experiment · Compare ideal bubbles with measured step time",
  "第 08 章 §3 · 一次训练更新中保存的 Adam 状态": "Chapter 08 §3 · Adam state across a training step",
  "第 09 章 §2 · 矩阵分片后，优化器需要哪些数据？": "Chapter 09 §2 · Which matrix entries does a sharded optimizer need?"
});

Object.assign(window.KV_TRANSLATIONS, {
  "一步究竟有多长？": "What counts as one step?",
  "哪种优化器受影响最小？": "Which optimizers tolerate delay?",
  "怎样补上少走的一步？": "How does feedback work?",
  "增加流水线深度会怎样？": "What changes with depth?",
  "如果梯度只晚一次更新，代价有多大？在同一个 360M 模型上，AdamW 的验证损失增加了 0.278，Muon 只增加了 0.012。要读懂这个差距，先看作者怎样让所有阶段都只晚一步。": "What does one late update cost? On the same 360M model, validation loss rose by 0.278 for AdamW and just 0.012 for Muon. To interpret that gap, first see how the authors keep the delay to one update at every stage.",
  "想象四张 GPU 各负责一段模型，每个小批次拆成四个微批次。同步训练会等 A 的反向全部结束、更新权重后再启动 B。PipeDream-2BW 让 B 提前进入流水线，保存两版权重，供每个批次的前向和反向读取同一版本。": "Imagine four GPUs, one stage each, and four microbatches per minibatch. Synchronous training finishes all of A’s backward passes and updates the weights before starting B. PipeDream-2BW starts B earlier and keeps two weight versions so each minibatch can use the same version for forward and backward.",
  "B 开始前向": "B starts forward",
  "A 触发更新": "A triggers an update",
  "B 用旧版求梯度": "B uses saved weights",
  "B 更新当前权重": "B updates live weights",
  "沿同一阶段追踪相邻两个小批次。每格是一个事件，格宽不代表耗时。": "Two consecutive minibatches at one stage. Each cell is an event. Width does not encode time.",
  "B 求导时使用 $W_0$，写入时已经是 $W_1$。两者相差一次优化器更新。论文使用的调度在每批微批次数 $M$ 满足 $M\\ge P-1$ 时，把 $P$ 个阶段的延迟都固定为一步。原始 PipeDream 每个微批次反向后就更新，前段可能跨过多次更新。": "B differentiates at $W_0$ and applies its update to $W_1$. One optimizer step separates them. With $M\\ge P-1$ microbatches per minibatch, the schedule studied here keeps that delay at one step across all $P$ stages. Original PipeDream updates after each microbatch backward pass, so early stages can cross several updates.",
  "每个优化器都和自己的同步结果相比。条越短，延迟造成的损失增量越小。切换模型规模，再选择只看小差距，比较 Muon、SOAP 和 NAdam。": "Each optimizer has its own synchronous baseline. Shorter bars mean a smaller delay penalty. Switch model sizes and zoom in on small gaps to compare Muon, SOAP and NAdam.",
  "模型": "Model",
  "只看增量小于 0.05 的方法": "Only gaps below 0.05",
  "SmolLM 最终验证损失。每行依次为同步值、异步值和差值。": "Final SmolLM validation loss. Each row shows sync → async and the difference.",
  "以 360M 为例，Adan 的增量最小（0.010），但它的异步损失为 2.651，高于 Muon 的 2.590。只看增量会漏掉同步起点。SOAP 在旋转后的基上做逐坐标更新，表中没有单独测试原版 Shampoo。": "On 360M, Adan has the smallest gap (0.010), yet its asynchronous loss of 2.651 exceeds Muon’s 2.590. The gap alone hides where each optimizer started. SOAP applies coordinate-wise updates in a rotated basis. The table has no standalone Shampoo run.",
  "作者还扫描了动量系数。较大的动量通常能缩小差距。一种解释是，相邻更新共享更多历史信息，晚一步拿到的方向也就更接近当前方向。图 4 排除了同步训练本身已发散的部分高动量设置。": "The authors also swept momentum. Higher momentum generally narrowed the gap. One explanation is that consecutive updates share more history, so yesterday’s direction better predicts the next one. Figure 4 excludes some high-momentum settings where synchronous training itself diverged.",
  "把优化器给出的、准备从权重中减去的更新记为 $u_t$。第 $t$ 步只能拿到 $u_{t-1}$。这时也知道了上一步原本想用的更新，与当时可用的 $u_{t-2}$ 相差多少。误差反馈（EF）把这个差补到当前更新里。": "Let $u_t$ be the optimizer update to subtract from the weights. At step $t$, only $u_{t-1}$ has arrived. We can now compare what we wanted one step ago with the $u_{t-2}$ available then. Error feedback (EF) adds that difference to the current delayed update.",
  "如果相邻更新相同，补偿为零。如果某个坐标的更新连续从 2 变到 3，EF 会沿趋势外推到 4。若下一步恰好反向，外推就可能加重误差。这个例子只解释公式，下面是论文实测结果。": "Equal updates give zero correction. If one coordinate goes from 2 to 3, EF extrapolates to 4. A sudden reversal could make that prediction worse. This example illustrates the rule. The results below are measured values.",
  "选择优化器": "Optimizer",
  "固定为 360M。差值用表中显示的三位小数计算。": "360M only. Differences use the three decimals printed in the table.",
  "Muon 加反馈后从 2.590 降到 2.583，NAdam 却从 2.694 升到 2.703。作者随后用 Muon 在 200B 个 token 上训练 10B MoE。表 3 中同步为 1.906，异步为 1.911，异步加反馈为 1.906，按报告精度与同步持平。": "EF takes Muon from 2.590 to 2.583 but raises NAdam from 2.694 to 2.703. The authors then trained a 10B MoE with Muon on 200B tokens. Table 3 reports 1.906 for sync, 1.911 for async and 1.906 for async with EF, matching sync at the reported precision.",
  "图 6 换回原始 PipeDream，测试 4、8、16 个阶段。Muon 和 SOAP 通常比 NAdam 更稳健，但更深的流水线仍然存在退化。这里每次更新的有效批量也缩小到同步批量的 $1/P$，不能把所有变化都归因于延迟。": "Figure 6 returns to original PipeDream with 4, 8 and 16 stages. Muon and SOAP generally tolerate delay better than NAdam, but deeper pipelines still degrade. The effective batch per update also drops to $1/P$ of the synchronous batch, so delay alone cannot explain every change.",
  "读这三篇论文时，先判断问题出现在哪一步。前向和反向读到了不同权重，先看 Fresco 如何保护在途激活。版本一致但梯度已经过期，再看 Basis Rotation 如何缓解振荡，以及本文怎样用优化器和误差反馈减少一步延迟的影响。": "First locate the problem. If forward and backward read different weights, see how Fresco protects in-flight activations. If the versions match but the gradient arrives late, compare Basis Rotation’s approach to oscillations with this paper’s optimizer choices and feedback rule."
});
