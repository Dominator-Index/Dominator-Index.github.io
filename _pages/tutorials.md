---
layout: page
title: Tutorials
permalink: /tutorials/
nav: true
nav_order: 6
---
<style>
.tutorial-index {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:2rem}
.tutorial-index h2 {font-size:1.4rem;margin-bottom:1rem}
.tutorial-index a {display:flex;align-items:baseline;gap:.9rem;padding:.58rem 0;border-bottom:1px solid var(--global-divider-color);font-size:.96rem}
.tutorial-index small {font-variant-numeric:tabular-nums;color:var(--global-text-color-light);min-width:1.5rem}
.tutorial-index .sub {padding-left:1.4rem;font-size:.9rem}
.tutorial-index h3 {font-size:1rem;margin:1.4rem 0 .35rem}
.tutorial-index h4 {font-size:.9rem;margin:1.15rem 0 .2rem;color:var(--global-text-color-light)}
</style>
<div class="text-right mb-3"><button type="button" class="btn btn-sm btn-outline-primary rounded-pill" id="catalog-lang">中文</button></div>
<nav class="tutorial-index" aria-label="Tutorials">
<section><h2>01 · KV Cache Lab</h2>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#foundations"><small>01</small><span data-zh="因果注意力与 KV 缓存">Causal attention and KV caching</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#decoding"><small>02</small><span data-zh="逐步解码">Step-by-step decoding</span></a>
<a class="sub" href="{{ '/tutorials/kv-cache/' | relative_url }}#prefill"><small>↳</small><span data-zh="Prefill 与首个 token">Prefill and the first token</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#memory"><small>03</small><span data-zh="KV 显存计算器">KV memory calculator</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#systems"><small>04</small><span data-zh="分页与批处理">Paging and batching</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#quantization"><small>05</small><span data-zh="KV 量化">KV quantization</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#dynamickv"><small>06</small><span data-zh="DynamicKV">DynamicKV</span></a>
<a class="sub" href="{{ '/tutorials/kv-cache/' | relative_url }}#attention-share"><small>↳</small><span data-zh="Attention Share 与区域占比">Attention share by region</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#reuse"><small>07</small><span data-zh="前缀复用">Prefix reuse</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#library"><small>08</small><span data-zh="论文与教程">Papers and tutorials</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#practice"><small>09</small><span data-zh="动手验证">Hands-on checks</span></a>
<a href="https://github.com/Dominator-Index/MLSystem/tree/main/KV-Cache/Tutorial"><small>↗</small><span data-zh="论文归档与笔记">Paper archive and notes</span></a>
</section>
<section><h2>02 · Distributed Systems</h2>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#intuition"><small>00</small><span data-zh="数据并行的局限">Limits of data parallelism</span></a>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#map"><small>01</small><span data-zh="DP、TP、PP 与 EP">DP, TP, PP and EP</span></a>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#mesh"><small>02</small><span data-zh="给 16 张 GPU 分组">Group 16 GPUs</span></a>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#pipeline"><small>03</small><span data-zh="流水线前向与反向">Pipeline forward and backward</span></a>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#experts"><small>04</small><span data-zh="MoE 专家路由">MoE expert routing</span></a>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#phases"><small>05</small><span data-zh="预训练、强化学习与生成">Pretraining, RL and generation</span></a>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#reports"><small>06</small><span data-zh="模型配置实例">Model configurations</span></a>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#sources"><small>07</small><span data-zh="参考文献">References</span></a>
<h3 id="training" data-zh="分布式训练 · 完整教程">Distributed training · Full chapters</h3>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}"><small>↗</small><span data-zh="双语速览与交互实验">Bilingual overview and experiments</span></a>
<h4 data-zh="基础与通信">Foundations and communication</h4>
<a href="{{ '/tutorials/distributed-training/why-a-single-gpu-is-never-enough/' | relative_url }}"><small>00</small><span data-zh="显存预算与五种并行维度">Memory and the five parallel dimensions</span></a>
<a href="{{ '/tutorials/distributed-training/the-price-of-all-reduce/' | relative_url }}"><small>01</small><span data-zh="环形 All-Reduce 与带宽">Ring All-Reduce and bandwidth</span></a>
<h4 data-zh="数据并行与分片">Data parallelism and sharding</h4>
<a href="{{ '/tutorials/distributed-training/from-dp-to-ddp/' | relative_url }}"><small>02</small><span data-zh="DDP 分桶与通信重叠">DDP buckets and overlap</span></a>
<a href="{{ '/tutorials/distributed-training/zero-three-ledgers/' | relative_url }}"><small>03</small><span data-zh="ZeRO 显存分析">ZeRO memory accounting</span></a>
<a href="{{ '/tutorials/distributed-training/fsdp-under-the-hood/' | relative_url }}"><small>04</small><span data-zh="FSDP 参数生命周期">FSDP parameter lifetimes</span></a>
<h4 data-zh="模型并行">Model parallelism</h4>
<a href="{{ '/tutorials/distributed-training/one-matrix-two-cuts/' | relative_url }}"><small>05</small><span data-zh="张量并行">Tensor parallelism</span></a>
<a href="{{ '/tutorials/distributed-training/splitting-the-sequence/' | relative_url }}"><small>06</small><span data-zh="序列并行与上下文并行">Sequence and context parallelism</span></a>
<a href="{{ '/tutorials/distributed-training/the-geometry-of-pipeline-bubbles/' | relative_url }}"><small>07</small><span data-zh="GPipe、1F1B 与流水线气泡">GPipe, 1F1B and pipeline bubbles</span></a>
<h4 data-zh="精度与优化器">Precision and optimizers</h4>
<a href="{{ '/tutorials/distributed-training/the-bf16-bargain/' | relative_url }}"><small>08</small><span data-zh="BF16 与混合精度">BF16 and mixed precision</span></a>
<a href="{{ '/tutorials/distributed-training/optimizers-in-a-sharded-world/' | relative_url }}"><small>09</small><span data-zh="分片优化器 · Muon 与 RMNP">Sharded optimizers · Muon and RMNP</span></a>
<h4 data-zh="组合并行">Hybrid parallelism</h4>
<a href="{{ '/tutorials/distributed-training/putting-dp-tp-pp-and-ep-together/' | relative_url }}"><small>10</small><span data-zh="组合 DP、TP、PP 和 EP">Combining DP, TP, PP and EP</span></a>
<h3><a href="{{ '/tutorials/parallelism/' | relative_url }}#papers" data-zh="论文目录">Paper library</a></h3>
<div data-zh="异步流水线并行">Asynchronous pipeline parallelism</div>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#paper-fresco"><small>↳</small>Fresco · NeurIPS 2026</a>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#paper-basis-rotation"><small>↳</small>Basis Rotation · ICML 2026</a>
</section>
</nav>
<script>
(function () {
  var nav = document.querySelector(".tutorial-index");
  var toggle = document.getElementById("catalog-lang");
  var labels = nav.querySelectorAll("[data-zh]");
  labels.forEach(function (el) { el.dataset.en = el.textContent; });
  function show(lang) {
    nav.lang = lang;
    toggle.textContent = lang === "en" ? "中文" : "English";
    labels.forEach(function (el) { el.textContent = el.dataset[lang]; });
    try { localStorage.setItem("kv-lab-language", lang); } catch (error) {}
  }
  toggle.onclick = function () { show(nav.lang === "en" ? "zh" : "en"); };
  var lang = "en";
  try { lang = localStorage.getItem("kv-lab-language") || lang; } catch (error) {}
  show(lang === "zh" ? "zh" : "en");
})();
</script>
