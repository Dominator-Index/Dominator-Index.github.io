---
layout: page
title: Tutorials
permalink: /tutorials/
nav: true
nav_order: 6
---
<style>
.tutorial-index {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:2rem}
.tutorial-index a {display:flex;align-items:baseline;gap:.9rem;padding:.58rem 0;border-bottom:1px solid var(--global-divider-color);font-size:.96rem}
.tutorial-index small {font-variant-numeric:tabular-nums;color:var(--global-text-color-light);min-width:1.5rem}
.tutorial-index .sub {padding-left:1.4rem;font-size:.9rem}
.tutorial-index details {min-width:0;scroll-margin-top:6rem}
.tutorial-index summary {display:flex;align-items:center;justify-content:space-between;gap:1rem;cursor:pointer;padding:.85rem 0;font-weight:500;border-bottom:1px solid var(--global-divider-color)}
.tutorial-index summary::-webkit-details-marker {display:none}
.tutorial-index summary::after {content:"";width:.48rem;height:.48rem;border:solid currentColor;border-width:0 1.5px 1.5px 0;transform:rotate(-45deg);margin-right:.4rem;flex:none}
.tutorial-index details[open]>summary::after {transform:rotate(45deg)}
.tutorial-index>details>summary {font-size:1.3rem;font-weight:600}
.tutorial-index summary:hover {color:var(--global-theme-color)}
.tutorial-index details details {margin-left:.9rem}
.tutorial-index details details details summary {font-size:.94rem}
</style>
<div class="text-right mb-3"><button type="button" class="btn btn-sm btn-outline-primary rounded-pill" id="catalog-lang">中文</button></div>
<nav class="tutorial-index" aria-label="Tutorials">
<details id="kv-cache" open><summary data-zh="01 · KV 缓存">01 · KV Cache Lab</summary>
<details id="kv-start"><summary data-zh="注意力与解码">Attention and decoding</summary>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#foundations"><small>01</small><span data-zh="因果注意力与 KV 缓存">Causal attention and KV caching</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#decoding"><small>02</small><span data-zh="逐步解码">Step-by-step decoding</span></a>
<a class="sub" href="{{ '/tutorials/kv-cache/' | relative_url }}#prefill"><small>↳</small><span data-zh="Prefill 与首个 token">Prefill and the first token</span></a>
</details>
<details id="kv-memory"><summary data-zh="显存与推理">Memory and inference</summary>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#memory"><small>03</small><span data-zh="KV 显存计算器">KV memory calculator</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#systems"><small>04</small><span data-zh="分页与批处理">Paging and batching</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#quantization"><small>05</small><span data-zh="KV 量化">KV quantization</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#dynamickv"><small>06</small><span data-zh="DynamicKV">DynamicKV</span></a>
<a class="sub" href="{{ '/tutorials/kv-cache/' | relative_url }}#attention-share"><small>↳</small><span data-zh="Attention Share 与区域占比">Attention share by region</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#reuse"><small>07</small><span data-zh="前缀复用">Prefix reuse</span></a>
</details>
<details id="kv-reading"><summary data-zh="阅读与实践">Reading and practice</summary>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#library"><small>08</small><span data-zh="论文与教程">Papers and tutorials</span></a>
<a href="{{ '/tutorials/kv-cache/' | relative_url }}#practice"><small>09</small><span data-zh="动手验证">Hands-on checks</span></a>
<a href="https://github.com/Dominator-Index/MLSystem/tree/main/KV-Cache/Tutorial"><small>↗</small><span data-zh="论文归档与笔记">Paper archive and notes</span></a>
</details>
</details>
<details id="distributed" open><summary data-zh="02 · 分布式系统">02 · Distributed Systems</summary>
<details id="foundations"><summary data-zh="基础与通信">Foundations and communication</summary>
<a href="{{ '/tutorials/distributed-training/why-a-single-gpu-is-never-enough/' | relative_url }}"><small>00</small><span data-zh="显存预算与五种并行维度">Memory and the five parallel dimensions</span></a>
<a href="{{ '/tutorials/distributed-training/the-price-of-all-reduce/' | relative_url }}"><small>01</small><span data-zh="环形 All-Reduce 与带宽">Ring All-Reduce and bandwidth</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/' | relative_url }}#intuition"><small>↳</small><span data-zh="数据并行的局限">Limits of data parallelism</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/' | relative_url }}#map"><small>↳</small><span data-zh="DP、TP、PP 与 EP">DP, TP, PP and EP</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/training.html' | relative_url }}#memory"><small>↗</small><span data-zh="GPU 显存计算器">GPU memory calculator</span></a>
</details>
<details id="sharding"><summary data-zh="数据并行与分片">Data parallelism and sharding</summary>
<a href="{{ '/tutorials/distributed-training/from-dp-to-ddp/' | relative_url }}"><small>02</small><span data-zh="DDP 分桶与通信重叠">DDP buckets and overlap</span></a>
<a href="{{ '/tutorials/distributed-training/zero-three-ledgers/' | relative_url }}"><small>03</small><span data-zh="ZeRO 显存分析">ZeRO memory accounting</span></a>
<a href="{{ '/tutorials/distributed-training/fsdp-under-the-hood/' | relative_url }}"><small>04</small><span data-zh="FSDP 参数生命周期">FSDP parameter lifetimes</span></a>
</details>
<details id="model"><summary data-zh="张量、序列与上下文并行 (TP / SP / CP)">Tensor, sequence and context parallelism (TP / SP / CP)</summary>
<a href="{{ '/tutorials/distributed-training/one-matrix-two-cuts/' | relative_url }}"><small>05</small><span data-zh="张量并行">Tensor parallelism</span></a>
<a href="{{ '/tutorials/distributed-training/splitting-the-sequence/' | relative_url }}"><small>06</small><span data-zh="序列并行与上下文并行">Sequence and context parallelism</span></a>
</details>
<details id="pp" open><summary data-zh="流水线并行 (PP)">Pipeline Parallelism (PP)</summary>
<details id="sync" open><summary data-zh="同步流水线并行">Synchronous PP</summary>
<a href="{{ '/tutorials/distributed-training/the-geometry-of-pipeline-bubbles/' | relative_url }}"><small>07</small><span data-zh="GPipe、1F1B 与流水线气泡">GPipe, 1F1B and pipeline bubbles</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/' | relative_url }}#pipeline"><small>↳</small><span data-zh="动画 · 流水线前向与反向">Animation · Forward and backward</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/training.html' | relative_url }}#pipe"><small>↳</small><span data-zh="四卡 GPipe 实测">GPipe timings on four GPUs</span></a>
</details>
<details id="async" open><summary data-zh="异步流水线并行">Asynchronous PP</summary>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#async-pipeline"><small>↳</small><span data-zh="参数版本与梯度延迟">Weight versions and stale gradients</span></a>
<a href="{{ '/tutorials/parallelism/fresco.html' | relative_url }}"><small>↳</small>Fresco · NeurIPS 2026</a>
<a href="{{ '/tutorials/parallelism/basis-rotation.html' | relative_url }}"><small>↳</small>Basis Rotation · ICML 2026</a>
</details>
</details>
<details id="precision"><summary data-zh="精度与优化器">Precision and optimizers</summary>
<a href="{{ '/tutorials/distributed-training/the-bf16-bargain/' | relative_url }}"><small>08</small><span data-zh="BF16 与混合精度">BF16 and mixed precision</span></a>
<a href="{{ '/tutorials/distributed-training/optimizers-in-a-sharded-world/' | relative_url }}"><small>09</small><span data-zh="分片优化器 · Muon 与 RMNP">Sharded optimizers · Muon and RMNP</span></a>
</details>
<details id="hybrid"><summary data-zh="组合并行">Hybrid parallelism</summary>
<a href="{{ '/tutorials/distributed-training/putting-dp-tp-pp-and-ep-together/' | relative_url }}"><small>10</small><span data-zh="组合 DP、TP、PP 和 EP">Combining DP, TP, PP and EP</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/' | relative_url }}#mesh"><small>↳</small><span data-zh="给 16 张 GPU 分组">Group 16 GPUs</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/' | relative_url }}#experts"><small>↳</small><span data-zh="MoE 专家路由">MoE expert routing</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/' | relative_url }}#phases"><small>↳</small><span data-zh="预训练、强化学习与生成">Pretraining, RL and generation</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/' | relative_url }}#reports"><small>↳</small><span data-zh="模型配置实例">Model configurations</span></a>
</details>
<details id="papers"><summary data-zh="论文目录">Paper library</summary>
<a href="{{ '/tutorials/parallelism/' | relative_url }}#papers"><small>↗</small><span data-zh="论文导读">Reading guide</span></a>
<a class="sub" href="{{ '/tutorials/parallelism/' | relative_url }}#sources"><small>↳</small><span data-zh="参考文献">References</span></a>
<details id="async-pp"><summary data-zh="异步流水线并行">Asynchronous pipeline parallelism</summary>
<a href="{{ '/tutorials/parallelism/fresco.html' | relative_url }}"><small>↳</small>Fresco · NeurIPS 2026</a>
<a href="{{ '/tutorials/parallelism/basis-rotation.html' | relative_url }}"><small>↳</small>Basis Rotation · ICML 2026</a>
</details>
</details>
</details>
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
    try { sessionStorage.setItem("tutorial-language", lang); } catch (error) {}
  }
  toggle.onclick = function () { show(nav.lang === "en" ? "zh" : "en"); };
  var lang = "en";
  try { lang = sessionStorage.getItem("tutorial-language") || lang; } catch (error) {}
  var requested = new URLSearchParams(location.search).get("lang");
  if (requested === "zh" || requested === "en") lang = requested;
  function revealGroup() {
    var group = document.getElementById(location.hash === "#training" ? "distributed" : location.hash.slice(1));
    if (!group || !nav.contains(group)) return;
    var node = group;
    while (node && node !== nav) {
      if (node.tagName === "DETAILS") node.open = true;
      node = node.parentElement;
    }
    group.scrollIntoView();
  }
  nav.addEventListener("click", function (event) {
    var link = event.target.closest('a[href^="#"]');
    if (link && link.hash === location.hash) revealGroup();
  });
  window.addEventListener("hashchange", revealGroup);
  revealGroup();
  show(lang === "zh" ? "zh" : "en");
})();
</script>
