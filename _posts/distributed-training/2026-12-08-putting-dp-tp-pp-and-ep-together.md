---
layout: post
title: "Putting DP, TP, PP, and EP Together"
date: 2026-12-08 00:00:00
description: "How GPU groups fit together, when sharded DP is enough, how MoE expert routing works, and what technical reports disclose about pretraining and RL. Includes a bilingual interactive companion."
tags: distributed-training deep-learning mixture-of-experts
categories: distributed-training
toc:
  sidebar: left
related_posts: false
---

> Start with three questions: what does each GPU store, which GPUs jointly process one example, and which tensors cross devices? This companion to the distributed-training series connects the individual techniques to complete training systems. Its diagrams are teaching examples, while the model configurations below come from named technical reports.

**[Open Distributed Systems: 中文 / English]({{ '/tutorials/parallelism/' | relative_url }})**

The interactive companion contains three experiments: assign 16 GPUs to DP/PP/TP groups, inspect a pipeline one time slot at a time, and follow top-2 MoE routes to their experts. It supports light and dark themes and printing to PDF.

## 1. A large model can use several kinds of parallelism

Ordinary DDP replicates the model and splits the batch. A 70B model already needs about 140 GB for BF16 weights, before training state and activations. Adding DDP replicas improves throughput but leaves this per-replica storage requirement intact.

FSDP and ZeRO-3 change that requirement by sharding model state. A rank gathers the weights needed by its current computation unit, computes on its own data, and can release the gathered weights afterward. Many models can therefore train without PP. The choice depends on memory, communication, topology, and schedule efficiency. [1, 2]

| Strategy    | Work assignment                                      | Typical communication                               |
| ----------- | ---------------------------------------------------- | --------------------------------------------------- |
| DP / DDP    | Replicas process different examples                  | Gradient synchronization                            |
| ZeRO / FSDP | Shard training state within a DP group               | Stage-dependent parameter and gradient collectives  |
| TP          | Several GPUs compute matrix shards within a layer    | Activation collectives                              |
| PP          | Stages own different groups of layers                | Boundary activations forward and gradients backward |
| EP          | GPUs own different experts and receive routed tokens | Token dispatch and output combine                   |
| CP          | GPUs jointly process a long sequence                 | Attention-related exchanges, such as K/V            |

For TP, see [the matrix derivation]({% post_url distributed-training/2026-07-10-one-matrix-two-cuts %}). For PP, see [the schedule derivation and measurements]({% post_url distributed-training/2026-07-12-the-geometry-of-pipeline-bubbles %}). Megatron-style SP complements TP by sharding some otherwise replicated activations, as explained in [the sequence-parallelism post]({% post_url distributed-training/2026-07-11-splitting-the-sequence %}).

## 2. Count model replicas before counting examples

Consider 16 GPUs with **PP=4, TP=2, DP=2**, and CP=1. Each model replica spans eight GPUs. Its four pipeline stages each use two GPUs for tensor-parallel computation. The second replica processes different examples and synchronizes gradients with the matching parameter shards in the first.

For this dense configuration:

$$
N = DP \times PP \times TP \times CP = 2 \times 4 \times 2 \times 1 = 16.
$$

If each DP replica processes $b$ sequences per microbatch and accumulates $m$ microbatches per optimizer update:

$$
B_{\mathrm{global}} = DP \times b \times m.
$$

PP and TP GPUs cooperate on those examples. They do not multiply the number of examples in the batch. At fixed GPU count, increasing model parallelism reduces the available DP degree. Holding the global batch constant then requires adjusting microbatch size or accumulation.

**[Inspect the GPU groups interactively →]({{ '/tutorials/parallelism/#mesh' | relative_url }})** Select a GPU and switch between its TP, PP, and DP groups. The numbering illustrates a logical layout, not a prescribed physical placement.

## 3. PP makes room for layers and needs work to fill the pipeline

After a microbatch leaves the first stage, that stage can begin the next microbatch. With $p$ equal-time stages and $m$ microbatches, the idealized forward span is $(m+p-1)\tau$, giving an idle fraction of $(p-1)/(m+p-1)$. Balanced GPipe has the same fraction when its forward and backward pipelines are both included. [1]

The trade-off involves more than fitting parameters. Small microbatches may produce inefficient GEMMs, pipeline boundaries communicate activations, and stages may have unequal execution times. For a Transformer boundary, the logical activation has shape $[b_{mb},s,h]$ before additional sharding. PP partitions local layers, but peak activation memory also depends on how many microbatches await backward. It does not generally shrink as $1/PP$.

A practical choice is to measure the smallest workable combination of TP, PP, state sharding, and context parallelism, then compare configurations at the same workload and training objective. Fast links often favor TP within a node. PP can span nodes, provided boundary communication and pipeline idle time remain manageable.

**[Change the microbatch count and inspect the pipeline →]({{ '/tutorials/parallelism/#pipeline' | relative_url }})** The diagram illustrates dependencies, not measured GPU timing.

## 4. EP follows the router

An MoE layer contains multiple expert networks. A router selects a few experts for each token, dispatches its hidden vector, and combines the returned expert outputs with routing weights. EP places different experts on different devices. For the normalized top-2 teaching example:

$$
y = 0.7 E_1(x) + 0.3 E_6(x).
$$

If E1 is local and E6 is remote, only the remote branch needs a cross-device dispatch. Implementations pack many routed tokens into larger transfers. The number of selected experts therefore differs from the number of network messages. Throughput depends on routing balance, transfer costs, expert GEMM sizes, and computation–communication overlap. [3]

Active parameters describe the expert computation used by a token. Total parameters determine storage for the full expert population. Unselected experts still need storage somewhere, and can be busy with other tokens.

Expert parallelism has its own group accounting. Dense and expert modules can reuse the same GPUs with different groups. In **MiniMax-01's definitions**, the same world size satisfies: [5]

$$
N = PP \times DP \times CP \times TP
  = PP \times EDP \times ETP \times EP.
$$

Here **EDP** identifies replicas of the same expert, and **ETP** partitions computation within an expert. Adding EP as an independent multiplier to an already complete dense-device mesh can double-count devices. Establish the framework's group definitions first. Gradient synchronization connects replicas of the same expert, while different experts learn different parameters.

**[Follow four example routes →]({{ '/tutorials/parallelism/#experts' | relative_url }})** The routes and weights are authored examples, not outputs from a trained model.

## 5. What public reports establish

Configurations belong to particular model versions and training phases. These entries were checked on 2026-12-08.

| Report                            | Disclosed evidence                                                                                                                     |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **DeepSeek-V3 §3.2** [4]          | 16-way PP, 64-way EP, and ZeRO-1 DP, using DualPipe. The report describes training without TP.                                         |
| **MiniMax-01 §3.1** [5]           | PP/expert-partitioning trade-offs and separate dense/expert parallel-group definitions.                                                |
| **GLM-5 §2.4** [6]                | Interleaved PP, gradient sharding, activation offloading, and pipeline efficiency optimizations in base-model training infrastructure. |
| **Hunyuan-TurboS §5** [7]         | Its RL training side combines TP, PP, EP, and CP. Numerical degrees are not given there.                                               |
| **GPT-3 §2** [8]                  | Partitioning across depth and width. The description does not establish a detailed PP schedule or degree.                              |
| **GPT-4** [9]                     | The report withholds architecture, hardware, and training-method details needed to confirm a configuration.                            |
| **Claude Opus 4 / Sonnet 4** [10] | The reviewed official system card does not disclose a verifiable PP configuration.                                                     |

Framework support and public example scripts establish available capabilities. They do not by themselves establish the configuration of a particular production training run.

## 6. Post-training has both updates and generation

SFT, DPO, and RL policy updates perform training computations. Full-parameter updates can still require substantial model-state and activation memory, so PP remains an option. Hunyuan-TurboS supplies a direct reported example of PP on the RL training side. [7]

RL also generates responses or agent trajectories. That rollout work can use different parallel groups and resources from the update side. GLM-4.5 describes both synchronous colocated operation and asynchronous disaggregated operation. A training-side configuration should therefore not be assumed to describe rollout. [11]

Conventional teacher-forced Transformer pretraining and SFT usually process known sequence positions together, retaining intermediates needed for backward. Autoregressive rollout instead reuses historical K/V across decoding steps. In layer-partitioned PP inference, each stage usually owns the KV for its local layers. TP can additionally shard or replicate KV heads, depending on the attention layout.

For KV prefetching research, specify **which stage needs which requests' and layers' KV, and when it must arrive**. That connects the parallelism layout to a concrete deadline and communication path. Continue with the [KV Cache Lab]({{ '/tutorials/kv-cache/' | relative_url }}).

## 7. References

1. OpenAI. [Techniques for training large neural networks](https://openai.com/index/techniques-for-training-large-neural-networks/). 2021.
2. PyTorch contributors. [FullyShardedDataParallel documentation](https://docs.pytorch.org/docs/2.9/fsdp.html). PyTorch 2.9 documentation, accessed 2026-12-08.
3. NVIDIA Megatron Core contributors. [Mixture of Experts documentation](https://docs.nvidia.com/megatron/moe). Living documentation, accessed 2026-12-08.
4. DeepSeek-AI. [DeepSeek-V3 Technical Report, §3.2](https://arxiv.org/html/2412.19437v2#S3.SS2). arXiv:2412.19437v2.
5. MiniMax. [MiniMax-01, §3.1](https://arxiv.org/html/2501.08313v1#S3.SS1). arXiv:2501.08313v1.
6. GLM-5 Team. [GLM-5: from Vibe Coding to Agentic Engineering, §2.4](https://arxiv.org/html/2602.15763v1#S2.SS4). arXiv:2602.15763v1.
7. Tencent Hunyuan. [Hunyuan-TurboS, §5](https://arxiv.org/html/2505.15431v1#S5). arXiv:2505.15431v1.
8. Brown et al. [Language Models are Few-Shot Learners, §2](https://arxiv.org/html/2005.14165v4#S2). NeurIPS 2020.
9. OpenAI. [GPT-4 Technical Report](https://cdn.openai.com/papers/gpt-4.pdf). 2023.
10. Anthropic. [System Card: Claude Opus 4 & Claude Sonnet 4](https://assets.claude.com/6d8a8055020700718b0c49369f60816ba2a7c285.pdf). 2025.
11. GLM-4.5 Team. [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models](https://arxiv.org/html/2508.06471v1). RL Infrastructure section, 2025.

The [interactive source](https://github.com/Dominator-Index/Dominator-Index.github.io/tree/main/tutorials/parallelism) contains the device-group and schedule calculations. Existing benchmark measurements remain in their original posts and scripts.
