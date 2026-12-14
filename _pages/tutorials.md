---
layout: page
title: Tutorials
permalink: /tutorials/
nav: true
nav_order: 6
description: Interactive notes connecting machine learning concepts with systems.
---

## 01 · KV Cache Lab

[**Open the interactive KV Cache tutorial**]({{ '/tutorials/kv-cache/' | relative_url }})

A Chinese/English guide from causal attention to DynamicKV, with a language switch, six interactive experiments, a memory calculator, and a categorized reading library of 22 papers and 11 web resources. Topics include incremental decoding, MHA/MQA/GQA, PagedAttention, quantization, eviction, and prefix reuse. Numbered references include author and publication details, original links, and a BibTeX download.

**中文 / English · 9 chapters · 6 experiments · 33 references**

[中文]({{ '/tutorials/kv-cache/?lang=zh' | relative_url }}) · [English]({{ '/tutorials/kv-cache/?lang=en' | relative_url }})

[Paper archive and reading notes](https://github.com/Dominator-Index/MLSystem/tree/main/KV-Cache/Tutorial)

### 01A · Attention share: from token weights to regions

[**Open the attention-share figure**]({{ '/tutorials/kv-cache/attention-share.html' | relative_url }})

Adjust token scores to see softmax weights and regional percentages change. A linked heatmap and time trace explain the attention dynamics in DynamicKV Figure 1. Includes bilingual explanations, source references, and SVG export.

### 02A · Prefill: from prompt to the first token

[**Open the prefill deep dive**]({{ '/tutorials/kv-cache/prefill.html' | relative_url }})

Follow a request through prompt processing, KV cache construction, first-token selection, and decoding. Two interactive walkthroughs show the cache state at each step and how chunked prefill works. Available in Chinese and English, with numbered references.

## 02 · Parallelism Lab

[**Open the interactive guide to DP, TP, PP, and EP**]({{ '/tutorials/parallelism/' | relative_url }})

Assign 16 GPUs to parallel groups, inspect a pipeline one time slot at a time, and follow tokens through MoE expert routing. The guide connects the distributed-training blog series to pretraining, RL updates, rollout, and KV-cache placement, with version-specific evidence from technical reports.

**中文 / English · 8 sections · 3 experiments · 11 references**

[中文]({{ '/tutorials/parallelism/?lang=zh' | relative_url }}) · [English]({{ '/tutorials/parallelism/?lang=en' | relative_url }}) · [Companion blog]({{ '/blog/2026/putting-dp-tp-pp-and-ep-together/' | relative_url }})

### 02B · Distributed training on eight GPUs

[**分布式训练教程**]({{ '/tutorials/parallelism/training.html?lang=zh' | relative_url }}) · [**Distributed training tutorial**]({{ '/tutorials/parallelism/training.html?lang=en' | relative_url }})

Can eight 80 GB GPUs train a 70B model? Compare DDP and ZeRO memory budgets, follow gradients through a ring, and explore why smaller pipeline bubbles can mean slower steps. Ten bilingual chapters link back to the original experiments.
