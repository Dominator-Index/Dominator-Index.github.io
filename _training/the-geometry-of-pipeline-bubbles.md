---
layout: training
chapter: 7
short_title: "GPipe, 1F1B and pipeline bubbles"
lead: "Four GPUs share a model. Follow one microbatch from token IDs to loss and back, then see what changes when a stage updates its weights early."
permalink: /tutorials/distributed-training/the-geometry-of-pipeline-bubbles/
title: "Pipeline Parallelism"
date: 2026-07-12 10:00:00
description: "A derivation of the (p−1)/(m+p−1) pipeline-bubble fraction, how 1F1B reduces activation memory without changing that fraction, and measurements showing the per-microbatch costs omitted by the formula."
thumbnail: assets/img/blog/distributed/07/fig-1-schedules.png
toc:
  sidebar: left
---

## 1. Pipeline stages perform different parts of the model

A **stage** is a consecutive part of the model. Split a 12-block Transformer across four GPUs and a batch of 16 sequences into four **microbatches** of four sequences each. Every microbatch visits every GPU.

| GPU | Stage | Forward computation |
|---|---|---|
| 0 | 1 | Token embedding and blocks 1–3 |
| 1 | 2 | Blocks 4–6 |
| 2 | 3 | Blocks 7–9 |
| 3 | 4 | Blocks 10–12, final normalization, LM head and cross-entropy |

GPU 0 sends the first microbatch’s activations to GPU 1 and starts the second microbatch. GPU 3 computes the loss and starts backward. Each stage accumulates its own parameter gradients and sends the gradient of its input to the previous stage. With tied embeddings replicated at the two ends, combine both contributions to the shared weight before updating.

For a Transformer boundary, each microbatch typically sends an activation of logical shape $[b_{mb},s,h]$ forward and its gradient backward, before any additional tensor or sequence sharding. Here $b_{mb}$ counts sequences, $s$ is sequence length, and $h$ is hidden width. The experiment below flattens examples into rows, giving its simpler $[b_{rows},h]$ shape. Boundary communication follows activation size rather than the full model's parameter count. Its point-to-point pattern often makes PP attractive across nodes, while long sequences and network contention can still make transfers expensive.

A stage waiting for input or gradients leaves an empty slot in the schedule. These slots form the **pipeline bubble**.

## 2. Counting pipeline bubbles
{: #2-bubble-geometry-a-derivation-by-counting-grid-cells }

In synchronous GPipe, all $m$ microbatches finish forward before backward starts. All stages use one consistent set of weights for the step. The optimizer updates after all gradients have accumulated.

**Press Play and follow F1 down the grid, then B1 back up.** The number identifies a microbatch. Each row is a GPU. Each column represents one equal-duration slot. Dots are idle. This model ignores communication and optimizer time.

{% include pipeline-schedule.html %}

With four stages and four microbatches, the first output takes four slots. The remaining three arrive one per slot. Backward takes another seven slots. Each GPU works for eight of those fourteen slots, leaving six idle. Across four GPUs that gives 24 empty cells out of 56, or **42.9%**.

For $p$ stages, each pass takes $p+m-1$ slots. Each stage does $2m$ units of work, so its idle fraction is

$$
\frac{2(m+p-1)-2m}{2(m+p-1)}=\frac{p-1}{m+p-1}.
$$

The formula gives three direct conclusions:

1. **$m{=}1$ reduces to naive model parallelism**. The bubble fraction is $(p-1)/p$, which means 75% idle time on 4 stages and 87.5% on 8 stages.
2. **Increasing $m$ amortizes pipeline fill and drain.** Setting $m=4p$ gives a bubble near 19%, while $m=8p$ gives about 10%. Gradient accumulation already divides an optimizer step into multiple microbatches, so it naturally supplies the required $m$.
3. **The idealized bubble fraction depends on schedule shape rather than kernel or link speed.** Faster operations shorten every slot but do not change the fraction of empty slots. Changing that fraction requires a different schedule.

## 3. 1F1B: the same bubble with lower activation memory

Backward needs intermediates from forward. With GPipe, stage 1 has to keep all $m$ sets of activations until the first backward pass reaches it.

**Set the grid to four stages and eight microbatches.** Switch from GPipe to 1F1B. Both take 22 slots. Stage 1 now stores at most four sets of activations instead of eight. Later stages can release theirs even earlier.

After warmup, **one forward, one backward (1F1B)** alternates a new forward pass with the oldest ready backward pass. For stage $s$ numbered from 1, this schedule holds at most $\min(m,p-s+1)$ microbatches at once. It still waits for every backward pass before updating weights.

The activation bytes also depend on how many layers each stage owns. Fewer local layers and more in-flight microbatches can offset one another, so increasing PP does not guarantee a $1/PP$ reduction in peak activation memory.

> More advanced schedules modify the same dependency grid. Interleaved 1F1B assigns multiple non-adjacent model chunks to each GPU and reduces the bubble by the number of virtual stages. Zero-bubble schedules such as ZB-H1 separate input-gradient and weight-gradient computation to fill idle slots. DualPipe, used by DeepSeek-V3, runs pipelines in both directions.

## 4. Experiment: measuring GPipe across microbatch counts

The included GPipe implementation uses 4 stages, each with 6 Linear+GeLU layers of width 4096. The total batch remains fixed at 8192 rows while $m$ varies from 1 to 32. `isend/recv` connects adjacent stages, and backward sends `ins[i].grad` to the previous stage.

{% include figure.liquid loading="eager" path="assets/img/blog/distributed/07/fig-2-bubble-measured.svg" class="img-fluid rounded" zoomable=true %}

| m | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| step (ms) | 91.2 | 61.9 | 52.0 | **48.6** | 58.8 | 86.2 |
| bubble, theory | 75% | 60% | 43% | 27% | 16% | 9% |
| idle, measured | 75.9% | 71% | 53% | 53% | 54% | 61% |

The measurements show three effects:

1. **At $m{=}1$, measured idle time is 75.9% compared with the theoretical 75%.** The difference is 0.9 percentage points.
2. **As $m$ grows, measured idle time stops improving near 53% and then increases.** The geometric formula assumes fixed-cost slots, but every microbatch adds point-to-point latency and kernel-launch overhead. Smaller matrix multiplications are also less efficient. Reducing each microbatch from 8192 to 256 rows keeps total FLOPs constant but raises $m \cdot t_{\text{slot}}$ from 21.9 to 33.6 ms, a roughly 35% loss in execution efficiency.
3. **Bubble reduction favors a large $m$, while per-microbatch efficiency favors a smaller $m$.** Their balance produces the best result at $m{=}8$ in this experiment. Production systems increase $m$ while also using interleaved or zero-bubble schedules, rather than relying only on ever smaller microbatches.

> **Boundary of the experiment.** The implementation uses GPipe with equal slot times and no overlap between communication and computation. Production systems overlap sends and receives with compute, backward often takes about twice as long as forward, and stages may be imbalanced, especially around embeddings and the language-model head. These factors change the optimal $m$ but not the trade-off between pipeline bubbles and per-microbatch overhead.

## 5. Asynchronous PP and stale gradients
{: #async-pipeline }

Interleaving forward and backward does not by itself make training asynchronous. **Watch where the optimizer step lands.** In the following two traces, GPU 0 has already sent the activations of microbatch 2 when the gradient for microbatch 1 returns. A version number identifies the weights used by a pass. Waiting slots are omitted.

**Synchronous PP** · Both microbatches see the same weights throughout the step.

<div class="versions"><span>F1 · v0</span> → <b class="forward">F2 · v0</b> → <span>B1 · v0</span> → <b class="backward">B2 · v0</b> → <span>Update → v1</span></div>

**Asynchronous PP** · Here the stage updates immediately and backward reads the latest weights.

<div class="versions"><span>F1 · v0</span> → <b class="forward">F2 · v0</b> → <span>B1 · v0</span> → <span>Update → v1</span> → <b class="backward">B2 · v1</b> → <span>Update → v2</span></div>

The second trace exposes two separate problems.

1. **Inconsistent backward.** The downstream gradient for microbatch 2 refers to its activation under v0. Combining it with the local derivative under v1 can produce a gradient that does not match either computation. [Fresco](/tutorials/parallelism/fresco.html) constrains intervening updates to preserve the relevant activations.
2. **Staleness.** Saving v0 for backward restores the original local derivative, but the update still lands on v1. If the optimizer has crossed a narrow loss valley, the old gradient can point the wrong way. [Basis Rotation](/tutorials/parallelism/basis-rotation.html) changes the coordinates used for adaptive scaling to reduce these oscillations.

Avoiding a flush can improve utilization. Whether it helps training depends on both time per step and the number of steps to reach the same loss. The four-GPU measurements above cover synchronous GPipe only.

## 6. Scheduling in code
{: #5-reading-along-in-real-source }

**PyTorch** provides `ScheduleGPipe` and `Schedule1F1B` in `torch.distributed.pipelining`. The two modes in the interactive grid illustrate their ordering with idealized equal-duration slots.

**nanotron**: `AllForwardAllBackwardPipelineEngine` (= GPipe) and `OneForwardOneBackwardPipelineEngine` (= 1F1B) in `src/nanotron/parallel/pipeline_parallel/engine.py`, with p2p in `p2p.py`.

**Megatron-LM** keeps the schedules in `megatron/core/pipeline_parallel/schedules.py`, including interleaved 1F1B.

**DeepSpeed** compiles schedules into instruction streams such as `LoadMicroBatch`, `ForwardPass` and `SendActivation` in `deepspeed/runtime/pipe/schedule.py`.

## 7. Where production reports use PP
{: #6-where-production-reports-use-pp }

[DeepSeek-V3 §3.2](https://arxiv.org/html/2412.19437v2#S3.SS2) reports 16-way PP, 64-way EP, and ZeRO-1 DP, with DualPipe to overlap computation and communication. [GLM-5 §2.4](https://arxiv.org/html/2602.15763v1#S2.SS4) describes interleaved PP together with gradient sharding and activation offloading. For post-training, [Hunyuan-TurboS §5](https://arxiv.org/html/2505.15431v1#S5) explicitly includes PP on the RL training side.

These are version- and phase-specific disclosures. RL rollout can use a different layout from parameter updates. In PP inference, each stage usually retains KV for its local layers.

**Choosing a schedule.** If activation memory limits your batch, compare GPipe and synchronous 1F1B first. If stalls dominate, sweep the microbatch count at a fixed global batch. For asynchronous updates, also measure steps to target loss.

---

*Environment: 8× RTX PRO 6000 Blackwell (4 used), PyTorch 2.9.1, NCCL 2.27.5. Reproduce: `torchrun --standalone --nproc_per_node=4 bench_gpipe.py`. Plotting and schematic code accompanies the series, and the 1F1B slots are derived from dependency constraints, so verify them.*

*All benchmark scripts, schematic generators, plotting code and raw result CSVs for this chapter live in [assets/blog/code/07-pipeline-parallel](https://github.com/Dominator-Index/Dominator-Index.github.io/tree/main/assets/blog/code/07-pipeline-parallel).*

---

## Appendix: The Code That Ran

Every number in this chapter comes from the scripts below, embedded verbatim. Plotting and schematic code plus the raw result CSVs live in the folder linked above.

<details markdown="1">
<summary><code>bench_gpipe.py</code></summary>

```python
"""
Hand-written GPipe (part 07 of the Illustrated Distributed Training series): measure
the bubble fraction vs microbatch count.

p stages (one per GPU), total batch fixed, sweep microbatch count m from 1 to 32:
  theory: T(m) = (m + p - 1) * t_slot   (t_slot = single-stage time for one microbatch)
  bubble fraction = (p-1) / (m + p - 1)
m=1 is naive model parallelism (only 1 GPU working at a time). Larger m thins the bubble.

Usage:
  torchrun --standalone --nproc_per_node=4 bench_gpipe.py --out ../results/gpipe.csv
"""

import argparse
import csv
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn

D = 4096                # hidden width
LAYERS_PER_STAGE = 6    # layers per stage
TOTAL_ROWS = 8192       # total batch (rows), fixed
M_LIST = [1, 2, 4, 8, 16, 32]
WARMUP, STEPS = 3, 10


class Stage(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(*[
            nn.Sequential(nn.Linear(D, D, bias=False), nn.GELU())
            for _ in range(LAYERS_PER_STAGE)])

    def forward(self, x):
        return self.layers(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results/gpipe.csv")
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])       # = p
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    p = world

    torch.manual_seed(1337 + rank)
    stage = Stage().to(device).bfloat16()
    opt = torch.optim.SGD(stage.parameters(), lr=1e-4)  # cheap step: we only measure schedule geometry

    def gpipe_step(m):
        rows = TOTAL_ROWS // m
        ins, outs, reqs = [], [], []
        # ---- forward: m microbatches flow through one after another ----
        for i in range(m):
            if rank == 0:
                x = torch.randn(rows, D, device=device, dtype=torch.bfloat16)
                x.requires_grad_(True)
            else:
                x = torch.empty(rows, D, device=device, dtype=torch.bfloat16)
                dist.recv(x, src=rank - 1)
                x.requires_grad_(True)
            out = stage(x)
            if rank < p - 1:
                reqs.append(dist.isend(out.detach(), dst=rank + 1))
            ins.append(x)
            outs.append(out)
        for r_ in reqs:
            r_.wait()
        # ---- backward: reverse order ----
        for i in reversed(range(m)):
            if rank == p - 1:
                loss = outs[i].float().square().mean() / m
                loss.backward()
            else:
                g = torch.empty_like(outs[i])
                dist.recv(g, src=rank + 1)
                outs[i].backward(g)
            if rank > 0:
                dist.send(ins[i].grad, dst=rank - 1)
        opt.step()
        opt.zero_grad(set_to_none=True)

    # ---- t_slot: fwd+bwd time of one microbatch on this stage (no communication) ----
    def slot_time(m):
        rows = TOTAL_ROWS // m
        x = torch.randn(rows, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(STEPS):
            out = stage(x)
            out.float().square().mean().backward()
            x.grad = None
            stage.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / STEPS * 1e3

    rows_out = []
    for m in M_LIST:
        for _ in range(WARMUP):
            gpipe_step(m)
        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(STEPS):
            gpipe_step(m)
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t0) / STEPS * 1e3
        t_slot = slot_time(m)
        if rank == 0:
            bubble_theory = (p - 1) / (m + p - 1)
            t_ideal = m * t_slot          # ideal time with no bubble and no communication
            bubble_meas = 1 - t_ideal / step_ms
            rows_out.append([p, m, round(t_slot, 2), round(step_ms, 1),
                             round(bubble_theory, 3), round(bubble_meas, 3)])
            print("ROW:", rows_out[-1], flush=True)

    if rank == 0:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["p", "m", "slot_ms", "step_ms", "bubble_theory", "bubble_measured"])
            w.writerows(rows_out)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

</details>

