---
layout: training
chapter: 0
short_title: "Memory and the five parallel dimensions"
overview: memory
permalink: /tutorials/distributed-training/why-a-single-gpu-is-never-enough/
title: "Why A Single GPU Is Never Enough: A Map Of 5D Parallelism"
date: 2026-07-05 10:00:00
description: "Why one GPU is not enough: the 16Ψ memory ledger, the memory and time limits, and the five dimensions of parallelism covered in this series."
thumbnail: assets/img/blog/distributed/00/fig-2-5d-map.png
toc:
  sidebar: left
---

> A single GPU usually lacks both the memory and the compute needed to train a large model. This post explains those two limits through the 16Ψ memory ledger, then shows what each of the five parallelism dimensions splits. The rest of the series covers DP/DDP, ZeRO, FSDP, TP, SP/CP and PP one by one, with derivations, source-code references and experiments on an 8-GPU machine.

**Series tutorial:** [Distributed training on eight GPUs](/tutorials/parallelism/training.html)

**Interactive companion:** [Distributed Systems · 中文 / English](/tutorials/parallelism/) connects this map to GPU groups, pipeline schedules, MoE routing, and configurations disclosed in technical reports. [The synthesis post](/tutorials/distributed-training/putting-dp-tp-pp-and-ep-together/) adds expert parallelism and the distinction between RL updates and rollout.

## 1. The two walls

Training a large model on one GPU runs into two limits: memory and time.

**The memory limit.** During training, each parameter is stored in several forms at the same time. Let $\Psi$ denote the *number* of parameters, so $\Psi = 7\times 10^9$ for a 7B model. For an illustrative mixed-precision Adam setup with BF16 parameters and gradients, FP32 master weights, and FP32 moments, the memory ledger is:

{% include figure.liquid loading="eager" path="assets/img/blog/distributed/00/fig-1-memory-ledger.svg" class="img-fluid rounded" zoomable=true %}

$$
\underbrace{2\Psi}_{\text{bf16 params}} + \underbrace{2\Psi}_{\text{bf16 grads}} + \underbrace{4\Psi}_{\text{fp32 master params}} + \underbrace{4\Psi + 4\Psi}_{\text{Adam } m,\ v} = \boxed{16\Psi \text{ bytes}}
$$

Under these assumptions, **model-state memory is eight times the BF16 weight size**. Actual implementations vary in gradient dtype, master-weight storage, optimizer states, and sharding. Three quarters of that total comes from fp32 master parameters and Adam states. chapter #8 explains why model parameters can use bf16 while optimizer states remain in fp32, and chapter #3 shows how ZeRO shards this 12Ψ of replicated state. A 7B model needs 14 GB for its bf16 parameters but **112 GB** for the full training state, which already exceeds our 96 GB GPUs. Activations require additional memory that grows with batch size and sequence length.

**The time limit.** Even if the model fits in memory, training requires roughly $6\Psi D$ FLOPs, where $D$ is the number of training tokens. The forward pass accounts for about $2\Psi D$ FLOPs and the backward pass for about $4\Psi D$. Training a 7B model on 1T tokens therefore requires $4.2\times 10^{22}$ FLOPs, or more than six years on one GPU at a realistic throughput of about 200 TFLOPS.

We therefore need multiple GPUs. Every multi-GPU training method must answer three questions:

> **What is split, which GPUs hold the resulting shards, and which collective operation combines them when needed?**

## 2. Five dimensions, one map

{% include figure.liquid loading="eager" path="assets/img/blog/distributed/00/fig-2-5d-map.svg" class="img-fluid rounded" zoomable=true %}

| Dimension | What it splits | Main limit addressed | Communication | Post |
|-----------|------|--------------------|------------|------|
| **DP** (data parallelism) | the batch (model replicated) | time (throughput) | all-reduce on gradients | #2 |
| **TP** (tensor parallelism) | each weight matrix, row/col-wise | memory (one layer too big) | all-reduce on activations | #5 |
| **PP** (pipeline parallelism) | the layer stack, into stages | memory (too many layers) | p2p send/recv | #7 |
| **CP** (context parallelism) | the sequence dimension | activation memory (long context) | ring KV exchange | #6 |
| **EP** (expert parallelism) | MoE experts | MoE parameter count | token dispatch / combine | [#10](/tutorials/distributed-training/putting-dp-tp-pp-and-ep-together/#4-ep-follows-the-router) |

Three related techniques do not define separate parallelism dimensions, but they are equally important:

- **ZeRO / FSDP** (chapters #3 and #4) extend DP with state sharding. ZeRO-1 shards optimizer states, ZeRO-2 also shards gradients, and ZeRO-3 / fully sharded FSDP also shard parameters. In isolation, these methods retain the full layer computation on each rank's data. TP can be added to partition that computation.
- **SP**, sequence parallelism (chapter #6), is a companion to TP that shards the activations TP cannot reach (LayerNorm, dropout) along the sequence dimension.
- **Mixed precision** (chapter #8) explains why the ledger above uses both bf16 and fp32.

Large-scale training combines these methods. For a dense-model mesh, `N = PP × DP × CP × TP`. Expert modules can regroup the same GPUs, so EP is not automatically an additional independent factor. [MiniMax-01 §3.1](https://arxiv.org/html/2501.08313v1#S3.SS1), for example, describes the same world size as `PP × EDP × ETP × EP`, where EDP replicates experts and ETP partitions each expert.

The layout should follow measured communication patterns. Frequent, latency-sensitive TP collectives often favor fast intra-node links, while PP can span nodes through stage-boundary transfers. CP, state sharding, and EP depend on sequence length, message sizes, routing, and overlap. Their communication costs have no universal ordering.

## 3. The common substrate: six collective primitives

Every entry in the table's communication column uses the same six collective primitives: broadcast, scatter, gather, all-gather, reduce-scatter and all-reduce. These primitives provide a common unit for comparing methods throughout the series. DDP uses all-reduce for gradient synchronization, ZeRO uses reduce-scatter followed by all-gather, and FSDP prefetches parameters with pipelined all-gathers. To verify that one method communicates less than another, we first need to know the byte and time cost of each primitive.

Chapter #1 therefore begins with these primitives. It defines each operation, derives the $2\frac{N-1}{N}S$ communication volume of ring all-reduce, and measures bandwidth and latency on our 8-GPU machine. Normalizing the measurements by the derived traffic factors explains why different collectives produce different raw bandwidth curves.

## 4. Series roadmap

1. **[Collective communication primitives](/tutorials/distributed-training/the-price-of-all-reduce/)**: how the all-reduce bill is computed
2. **[Data parallelism, part 1](/tutorials/distributed-training/from-dp-to-ddp/)**: from DP to DDP, with bucketing and compute/comm overlap
3. **[Data parallelism, part 2](/tutorials/distributed-training/zero-three-ledgers/)**: ZeRO's three-stage ledger of zero redundancy
4. **[FSDP](/tutorials/distributed-training/fsdp-under-the-hood/)**: how PyTorch implements ZeRO-3 (FSDP1 vs FSDP2)
5. **[Tensor parallelism](/tutorials/distributed-training/one-matrix-two-cuts/)**: Megatron's two cuts
6. **[Sequence & context parallelism](/tutorials/distributed-training/splitting-the-sequence/)**: two ways to cut the sequence
7. **[Pipeline parallelism](/tutorials/distributed-training/the-geometry-of-pipeline-bubbles/)**: the geometry of bubbles
8. **[Mixed precision](/tutorials/distributed-training/the-bf16-bargain/)**: the numerics ledger of the bf16 era
9. **[Optimizers in a sharded world](/tutorials/distributed-training/optimizers-in-a-sharded-world/)**: why row-local operators work well with distributed sharding
10. **[Putting DP, TP, PP, and EP together](/tutorials/distributed-training/putting-dp-tp-pp-and-ep-together/)**: device groups, expert routing, and evidence from training reports

All experiments run on one machine with 8× RTX PRO 6000 Blackwell GPUs (96 GB), PCIe without NVLink, PyTorch 2.9.1 and NCCL 2.27.5. Because the machine has no NVLink, communication bottlenecks are easier to observe.

---

*References: the HuggingFace [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), the nanotron, Megatron-LM and DeepSpeed source trees, and the 图解大模型训练 series by 猛猿. All schematics and plots in this series are original, generated by code published alongside each chapter.*

*Schematic-generation code for this chapter lives in [assets/blog/code/00-series-overview](https://github.com/Dominator-Index/Dominator-Index.github.io/tree/main/assets/blog/code/00-series-overview).*
