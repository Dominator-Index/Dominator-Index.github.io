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
  "想象 GPU 0 已经把第 3 个微批次的激活发给 GPU 1。此时第 1 个微批次的梯度返回，优化器准备修改 GPU 0 的权重。等第 3 批的梯度回来，它还能和新权重一起使用吗？":
    "GPU 0 sends the activations for microbatch 3 to GPU 1. The gradient for microbatch 1 arrives and the optimizer updates GPU 0. When the gradient for microbatch 3 returns, can we use it with the new weights?",
  "从左到右对照同一行。左图等所有微批次完成再更新，灰格是等待。右图把更新插入流水线。沿着同一个数字看，前向和反向之间可能隔着几次更新。":
    "Compare the same row across panels. The left schedule waits for the batch before updating. Gray slots are idle. The right schedule interleaves updates. Follow a single number to see where a weight change can fall between forward and backward.",
  "保存前向时的权重可以重建当时的导数链，但算出的梯度仍要用在更新后的模型上。预测未来权重则依赖预测精度。Fresco 把干预时机提前到每次写入权重时。":
    "Stashing weights can reconstruct the original derivative chain, but the resulting gradient still applies to an older model. Predicting future weights introduces prediction error. Fresco intervenes when each update is written.",
  "梯度依赖哪个输出？": "Which output did backward see?",
  "固定本段输入 x 和下游损失函数 ℓ。前向输出 h₀ = f(W,x)，下游返回 e₀ = ∇ℓ(h₀)。更新后令 h₁ = f(W′,x)，J₁ 是新参数处输出对参数的雅可比矩阵。":
    "Hold the stage input x and downstream loss ℓ fixed. Forward produces h₀ = f(W,x) and downstream returns e₀ = ∇ℓ(h₀). After an update let h₁ = f(W′,x) and let J₁ be the output Jacobian with respect to the new parameters.",
  "只要 h₁ = h₀，括号就为零。参数可以变化，只需对这批输入保持输出一致。这是局部充分条件。若下游参数也发生变化，仅凭这个等式无法保证整个模型的梯度和重新计算完全相同。":
    "If h₁ = h₀, the bracket vanishes. Different parameters can produce the same output for these inputs. This is a local sufficient condition. If downstream parameters also move, this identity alone cannot guarantee agreement with full-model recomputation.",
  动手投影一次更新: "Project an update",
  "取线性层的一行权重。绿色箭头是优化器提出的单位更新，虚线是要保护的输入方向 q，紫色箭头是实际写入的更新。拖动夹角，看看保住输出需要放弃多少更新。":
    "Consider one row of a linear layer. Green shows a proposed unit update, the dashed line marks the protected input direction q, and purple shows the applied update. Vary the angle to see how much of the update survives.",
  更新与输入的夹角: "Angle between update and input",
  "令 X 的列为在途输入，Q 是其列空间的一组正交归一基。要求 Δ′X = 0 等价于要求 Δ′Q = 0。每行更新都能拆成平行和垂直于该空间的两部分。只删掉平行分量，就在满足约束的所有更新中最小化了与原更新的 Frobenius 距离。":
    "Let X contain in-flight inputs as columns and Q be an orthonormal basis for their span. Requiring Δ′X = 0 is equivalent to Δ′Q = 0. Split each update row into components parallel and perpendicular to the span. Removing only the parallel part minimizes Frobenius distance to the proposal among feasible updates.",
  "在 30° 时，原更新沿 q 的分量约为 0.866，投影后长度只剩 0.5。转到 90° 时，原更新本来就不影响该输入，全部保留。":
    "At 30° the component along q is about 0.866 and the projected length is only 0.5. At 90° the update already leaves that input unchanged and survives intact.",
  "保护多少方向？": "How many directions to protect?",
  "如果输入张成整个空间，严格投影会让更新归零。实现中每个微批次只保留少量主方向，前向时入队，反向完成后移除。更新前合并仍在途的基，必要时压回秩 k，再用两次矩阵乘法做投影。偏置可通过在输入末尾补 1 一起处理。":
    "If the inputs span the whole space, exact projection kills the update. The implementation queues a few leading directions at forward and removes them after backward. Before updating, it merges active bases, truncates to rank k if necessary, and projects with two matrix products. Appending a constant 1 to inputs includes the bias.",
  "低秩保护允许未保留方向上的输出漂移。附录 B 分析的是软投影，在平滑性、延迟有界和保留足够下降方向等假设下得到收敛界。实际算法的硬投影不直接继承这个保证。":
    "Low-rank protection allows drift outside the retained span. Appendix B bounds a soft projection under assumptions including smoothness, bounded delay and sufficient descent after projection. That guarantee does not directly cover the implemented hard projection.",
  怎样读实验结果: "Reading the results",
  "先看左上角 (a) 的流水线深度，再看 (b) 中同一损失水平对应的横坐标。其余六幅图分别固定算法改变深度。曲线越集中，算法对深度越不敏感。":
    "Start with pipeline depth in (a). In (b), compare horizontal positions at equal loss. Each remaining panel varies depth for one method. Tighter curves indicate less sensitivity to depth.",
  "95M 模型在 32 个逻辑阶段下达到同一训练损失，相比 LWP 少用 43.2% 的迭代。图 5 报告实际耗时约少 30%。两者的差距来自每步额外工作，且墙钟实验单独选择了保护预算。实验用 8 张实体卡承载虚拟阶段。":
    "At 32 logical stages the 95M model took 43.2% fewer iterations than LWP to reach the same training loss. Figure 5 reports about 30% less elapsed time. Projection adds work per step and the timing experiment tunes its rank budget separately. Eight physical GPUs hosted the virtual stages.",
  "附录 C 和 D 中，按验证损失选出的比例是 96/384，按固定时间预算选出的是 48/384。复现时应同时报告吞吐和目标损失耗时。这个单种子实验无法给出跨模型的最佳秩。":
    "Appendices C and D select 96/384 by evaluation loss and 48/384 under a fixed time budget. Report both throughput and time to target loss. A single-seed study cannot determine the best rank across architectures.",
  "同样晚一步，后果有多大？": "What makes a late gradient harmful?",
  "考虑一段狭长的损失谷。沿谷底走时，晚一步收到的梯度可能仍然指向正确方向。横跨谷底时，旧梯度却可能把你推得更远。异步流水线前段等待反向的时间更长，期间还在连续更新，这种差别会被放大。":
    "Imagine a narrow valley in the loss surface. Along the valley a gradient from one step ago can still point the right way. After crossing the valley floor, the same delay can push you farther away. Early pipeline stages keep updating while waiting longer for backward, magnifying the difference.",
  "对同一个损失在旧位置做一阶展开。τ 是延迟的更新次数，H 是 Hessian。两次更新即使移动相同距离，在高曲率方向上的梯度也会变化得更快。这个局部近似隔离了参数漂移，实际训练还有采样噪声。":
    "Expand the gradient of one loss around the old point. The delay τ counts updates and H is the Hessian. Equal displacement changes the gradient more along a high-curvature direction. This local approximation isolates parameter drift. Training also introduces sampling noise.",
  "为什么坐标轴会影响 Adam？": "Why axes matter for Adam",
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
  "如何给权重矩阵换基？": "Changing basis for a weight matrix",
  "把整个网络的 Hessian 存下来代价太大。论文算法 1 和 2 按权重矩阵处理。设 G 是收到的矩阵梯度，M 是在原坐标中维护的一阶动量，U 和 V 分别表示行、列空间的正交基。":
    "Storing a network-wide Hessian is prohibitively expensive. Algorithms 1 and 2 work per weight matrix. Let G be the arriving gradient, M the first moment kept in the original coordinates, and U and V the orthogonal bases on the two sides.",
  "先旋转梯度和动量。在新坐标里用平方梯度的指数滑动平均 S 做逐元素缩放，再映射回原空间。下面省去偏差校正和权重衰减，η 为学习率。":
    "Rotate both gradient and momentum. Scale elementwise in this basis using S, the exponential average of squared rotated gradients, then map back. Here η is the learning rate. Bias correction and weight decay are omitted.",
  "若去掉逐元素缩放，正交变换就会相消。真正改变更新的是在哪个坐标系里做缩放。二阶方案用 GGᵀ 和 GᵀG 的滑动平均估计基，一阶方案改用 MMᵀ 和 MᵀM。只旋转一侧时，令 V 为单位矩阵即可。":
    "Without elementwise scaling the orthogonal transforms cancel. The choice of basis matters because scaling happens between them. The second-moment variant estimates bases from averages of GGᵀ and GᵀG. The momentum variant uses MMᵀ and MᵀM. Set V to the identity for a one-sided rotation.",
  "定理 3.1 依赖 Hessian 可用 Kronecker 分解的经验 Fisher 表示这一假设。在该条件下双侧旋转最小化逐元素绝对值之和。实际训练用近似基，并需付出刷新和旋转开销。":
    "Theorem 3.1 assumes a Kronecker-factored empirical Fisher representation of the Hessian. Under that condition bilateral rotation minimizes the sum of absolute matrix entries. Training uses estimated bases and pays for refreshing and applying them.",
  "两个比值，两个问题": "Two ratios answer different questions",
  "固定 95M 模型。图 (b) 固定 P = 32，对比达到相同训练损失的步数，作者报告比最好的对照少 71.6%。图 (c–e) 固定算法，比较 P = 32 和 P = 1。Basis Rotation 的步数比为 1.27。图 5 和表 3 对 PipeDream-LR、Nesterov 的 4.24 和 5.43 标注顺序相反，但两处都显示这两种基线至少需要原来 4.24 倍的步数。":
    "The model stays at 95M parameters. Panel (b) holds P = 32 fixed and compares steps to equal training loss. The authors report 71.6% fewer steps than the strongest baseline in that comparison. Panels (c–e) hold the method fixed and compare P = 32 with P = 1. Basis Rotation takes 1.27 times as many steps. Figure 5 and Table 3 reverse the assignment of 4.24 and 5.43 to PipeDream-LR and Nesterov. Both show that each baseline needs at least 4.24 times as many steps.",
  "附录的更多优化器对照中，SOAP 的比值为 1.34，和 1.27 接近。图 20 的 81.7% 来自另外的 3B 模型部分训练曲线。不能把它当成墙钟加速比例，也不能拿它与 Fresco 的百分比直接排名。":
    "The appendix reports a nearby ratio of 1.34 for SOAP. The 81.7% figure in Figure 20 comes from partial training curves for a separate 3B model. It does not measure wall-clock speedup or support a direct ranking against Fresco.",
  "复现时可以同时记录延迟梯度与当前梯度的夹角，以及每步耗时。前者检验方向是否更可靠，后者判断额外的旋转成本有没有抵消步数收益。":
    "For replication, log both the angle between delayed and fresh gradients and the time per step. The first tests directional reliability. The second reveals whether rotation overhead cancels the savings in steps.",
};
