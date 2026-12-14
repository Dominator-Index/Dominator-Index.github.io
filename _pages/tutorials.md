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
<h3 data-zh="分布式训练">Distributed training</h3>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#memory"><small>00</small><span data-zh="模型显存预算">Model memory budget</span></a>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#ring"><small>01</small><span data-zh="环形 All-Reduce">Ring All-Reduce</span></a>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#ddp"><small>02</small><span data-zh="DDP 梯度同步">DDP gradient synchronization</span></a>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#zero"><small>03</small><span data-zh="ZeRO 状态分片">ZeRO state sharding</span></a>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#fsdp"><small>04</small><span data-zh="FSDP 峰值显存">FSDP peak memory</span></a>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#tp"><small>05</small><span data-zh="张量并行">Tensor parallelism</span></a>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#context"><small>06</small><span data-zh="长序列训练">Long-context training</span></a>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#pipe"><small>07</small><span data-zh="流水线气泡与实测">Pipeline bubbles and timings</span></a>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#precision"><small>08</small><span data-zh="混合精度">Mixed precision</span></a>
<a href="{{ '/tutorials/parallelism/training.html' | relative_url }}#mesh"><small>09</small><span data-zh="组合并行">Combining parallel strategies</span></a>
<a href="{{ '/blog/2026/putting-dp-tp-pp-and-ep-together/' | relative_url }}"><small>↗</small><span data-zh="配套博客">Companion blog</span></a>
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
