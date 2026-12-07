(function () {
  "use strict";
  const $ = (id) => document.getElementById(id),
    K = window.KVLab;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const num = (n) => n.toLocaleString("en-US");
  const pct = (n) => (n * 100).toFixed(1) + "%";
  const getSaved = (key, fallback) => {
    try {
      return JSON.parse(localStorage.getItem(key)) ?? fallback;
    } catch {
      return fallback;
    }
  };
  const save = (key, value) => {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      /* Reading works with storage disabled. */
    }
  };
  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("theme-button").textContent = theme === "dark" ? "浅色模式" : "深色模式";
  }
  setTheme(getSaved("kv-lab-theme", matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  $("theme-button").addEventListener("click", () => {
    const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    setTheme(theme);
    save("kv-lab-theme", theme);
  });
  $("print-button").addEventListener("click", () => {
    renderLibrary(true);
    window.print();
    renderLibrary();
  });
  // A: causal attention and incremental decoding.
  const tokens = ["Explain", "KV", "cache", "simply", ".", "Reuse", "past", "keys", "and", "values", "each", "step"];
  let timer = null;
  function stopDecode() {
    clearInterval(timer);
    timer = null;
    $("decode-play").textContent = "自动播放";
    $("decode-play").setAttribute("aria-pressed", "false");
  }
  function renderDecode() {
    const step = Number($("decode-step").value),
      cached = $("decode-cache").checked,
      s = K.decodeStats(step, cached);
    $("decode-step-label").textContent = step === 0 ? "Prefill · 4 个 prompt tokens" : "Decode " + step + " · 当前长度 " + s.length;
    $("token-stream").innerHTML = tokens
      .map(
        (token, i) =>
          `<span class="token ${i >= s.length ? "future" : i === s.length - 1 || step === 0 || !cached ? "fresh" : "cached"}" title="位置 ${
            i + 1
          }">${esc(token)}</span>`
      )
      .join("");
    const projection = $("projection-grid");
    projection.style.gridTemplateColumns = "22px repeat(" + s.length + ", minmax(0,1fr))";
    projection.innerHTML = ["Q", "K", "V"]
      .map(
        (kind) =>
          `<span class="projection-cell row-label">${kind}</span>` +
          Array.from({ length: s.length }, (_, i) => {
            const fresh = !cached || step === 0 || i === s.length - 1;
            const cls = fresh ? "fresh" : kind === "Q" ? "" : "cached";
            const label = fresh ? "算" : kind === "Q" ? "·" : "存";
            return `<span class="projection-cell ${cls}" title="${kind} ${i + 1}：${
              fresh ? "本步计算" : kind === "Q" ? "旧 Query 不需要重算" : "复用缓存"
            }">${label}</span>`;
          }).join("")
      )
      .join("");
    const grid = $("attention-grid");
    grid.style.gridTemplateColumns = "repeat(" + s.length + ",1fr)";
    grid.innerHTML = Array.from({ length: s.length }, (_, r) =>
      Array.from(
        { length: s.length },
        (_, c) =>
          `<span class="attention-cell ${
            c > r ? "" : !cached || step === 0 ? "recomputed" : r === s.length - 1 ? "visible" : "inactive"
          }" title="Query ${r + 1} / Key ${c + 1}${c > r ? "：因果 mask 屏蔽" : ""}"></span>`
      ).join("")
    ).join("");
    grid.setAttribute("aria-label", `${s.length} 乘 ${s.length} 的因果矩阵，本步 ${s.pairs} 个有效配对`);
    $("attention-caption").textContent =
      cached && step > 0
        ? "只有最后一行参与本步计算。旧行不重算，上三角被因果 mask 屏蔽。"
        : "处理全部已有位置的因果 attention。每行只能看见自身及之前的位置。";
    $("decode-new").textContent = s.positions;
    $("decode-stored").textContent = s.vectors;
    $("decode-pairs").textContent = s.pairs;
    $("decode-explanation").textContent =
      step === 0
        ? "图中展示一层的一个头。Prefill 建立 4 个位置的状态。最后一个位置的输出预测下一个 token，该 token 的 K/V 将在下一次 forward 中写入。"
        : cached
          ? `当前输入第 ${s.length} 个 token，只计算该位置各层的 Q/K/V。历史 ${s.length - 1} 个位置的 K/V 直接复用，用当前 Query 读取全部 ${
              s.length
            } 个位置。`
          : `关闭缓存后，对 ${s.length} 个位置重新计算。本步仍有临时 K/V，但不跨步保存，所以“持久保存”计数为 0。`;
    $("decode-prev").disabled = step === 0;
    $("decode-next").disabled = step === 8;
  }
  $("decode-prev").addEventListener("click", () => {
    stopDecode();
    $("decode-step").value = Math.max(0, Number($("decode-step").value) - 1);
    renderDecode();
  });
  $("decode-next").addEventListener("click", () => {
    $("decode-step").value = Math.min(8, Number($("decode-step").value) + 1);
    renderDecode();
  });
  $("decode-reset").addEventListener("click", () => {
    stopDecode();
    $("decode-step").value = 0;
    renderDecode();
  });
  $("decode-step").addEventListener("input", () => {
    stopDecode();
    renderDecode();
  });
  $("decode-cache").addEventListener("change", renderDecode);
  $("decode-play").addEventListener("click", () => {
    if (timer) {
      stopDecode();
      return;
    }
    if (Number($("decode-step").value) === 8) $("decode-step").value = 0;
    $("decode-play").textContent = "暂停";
    $("decode-play").setAttribute("aria-pressed", "true");
    renderDecode();
    timer = setInterval(() => {
      $("decode-step").value = Number($("decode-step").value) + 1;
      renderDecode();
      if (Number($("decode-step").value) === 8) stopDecode();
    }, 1100);
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopDecode();
  });
  renderDecode();
  // B: total KV payload, not total accelerator memory.
  const memIds = ["batch", "layers", "heads", "dim", "bits", "overhead", "length"];
  function renderMemory() {
    const p = Object.fromEntries(memIds.map((key) => [key, Number($("mem-" + key).value)]));
    $("mem-length-label").textContent = num(p.length);
    if (memIds.some((key) => $("mem-" + key).value === "" || !$("mem-" + key).checkValidity())) {
      $("mem-total").textContent = "参数待补全";
      $("memory-chart").innerHTML = "";
      return;
    }
    const result = K.kvBytes(p),
      gib = result.total / 2 ** 30;
    $("mem-total").innerHTML = `${gib.toFixed(gib < 1 ? 3 : 2)} <small>GiB</small>`;
    $("mem-breakdown").textContent = `纯 K/V 载荷 ${(result.payload / 2 ** 30).toFixed(3)} GiB，附加 ${p.overhead}% 假设开销。`;
    $("mem-per-token").textContent = `每新增一个 token 位置（全 batch）：${num(Math.round(result.perToken))} bytes。`;
    document.querySelectorAll("[data-heads]").forEach((button) => {
      const active = Number(button.dataset.heads) === p.heads;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    const maxLength = Math.max(16384, p.length),
      maxGiB = K.kvBytes({ ...p, length: maxLength }).total / 2 ** 30;
    const width = 650,
      height = 180,
      left = 50,
      right = 22,
      top = 18,
      bottom = 31,
      plotW = width - left - right,
      plotH = height - top - bottom;
    const x = (t) => left + (t / maxLength) * plotW,
      y = (m) => height - bottom - (m / maxGiB) * plotH;
    let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="长度 ${num(p.length)} 时占用 ${gib.toFixed(
      3
    )} GiB，容量随长度线性增长"><title>KV 缓存容量随长度增长</title>`;
    for (let i = 0; i <= 4; i++) {
      const value = (maxGiB * i) / 4,
        yy = y(value);
      svg += `<line x1="${left}" y1="${yy}" x2="${width - right}" y2="${yy}" stroke="var(--line)"/><text x="${left - 7}" y="${
        yy + 4
      }" text-anchor="end">${value.toFixed(1)}</text>`;
    }
    [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
      svg += `<text x="${x(maxLength * f)}" y="${height - 9}" text-anchor="middle">${Math.round((maxLength * f) / 1024)}K</text>`;
    });
    svg += `<text x="${left}" y="11">GiB</text><path d="M${x(0)},${y(0)} L${x(maxLength)},${y(maxGiB)} L${x(maxLength)},${y(
      0
    )} Z" fill="var(--accent-soft)"/><line x1="${x(0)}" y1="${y(0)}" x2="${x(maxLength)}" y2="${y(
      maxGiB
    )}" stroke="var(--accent)" stroke-width="2.5"/><line x1="${x(p.length)}" y1="${y(0)}" x2="${x(p.length)}" y2="${y(
      gib
    )}" stroke="var(--accent)" stroke-dasharray="4 4"/><circle cx="${x(p.length)}" cy="${y(
      gib
    )}" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/></svg>`;
    $("memory-chart").innerHTML = svg;
  }
  memIds.forEach((key) => $("mem-" + key).addEventListener("input", renderMemory));
  document.querySelectorAll("[data-heads]").forEach((button) =>
    button.addEventListener("click", () => {
      $("mem-heads").value = button.dataset.heads;
      renderMemory();
    })
  );
  renderMemory();
  // C: block-tail fragmentation; no claim to be a complete serving allocator.
  let lengths = [7, 13, 5, 18],
    released = false,
    heldB = 13;
  function renderPages() {
    const block = Number($("page-size").value),
      stats = K.pageStats(lengths, block);
    function layout(paged) {
      return lengths
        .map((n, i) => {
          const slots = n === 0 ? 0 : paged ? Math.ceil(n / block) * block : 24;
          return `<div><div class="allocation-label">请求 ${"ABCD"[i]} · ${
            n === 0 ? "已释放" : n + " tokens"
          }</div><div class="allocation-request request-${i}">${Array.from(
            { length: slots },
            (_, j) =>
              `<span class="${j < n ? "used" : ""} ${paged && (j + 1) % block === 0 ? "block-end" : ""}" title="${"ABCD"[i]} 位置 ${j + 1}：${
                j < n ? "有效 KV" : "已分配但空闲"
              }"></span>`
          ).join("")}</div></div>`;
        })
        .join("");
    }
    $("contiguous-view").innerHTML = layout(false);
    $("paged-view").innerHTML = layout(true);
    $("page-used").textContent = stats.used;
    $("page-contiguous-waste").textContent = stats.contiguousWaste;
    $("page-waste").textContent = stats.pagedWaste;
    $("page-grow").disabled = lengths.filter((n) => n > 0).every((n) => n === 24);
    $("page-release").textContent = released ? "恢复请求 B" : "释放请求 B";
    $("page-release").setAttribute("aria-pressed", String(released));
  }
  $("page-size").addEventListener("change", renderPages);
  $("page-grow").addEventListener("click", () => {
    lengths = lengths.map((n) => (n > 0 ? Math.min(24, n + 1) : 0));
    renderPages();
  });
  $("page-release").addEventListener("click", () => {
    if (released) {
      lengths[1] = heldB;
    } else {
      heldB = lengths[1];
      lengths[1] = 0;
    }
    released = !released;
    renderPages();
  });
  $("page-reset").addEventListener("click", () => {
    lengths = [7, 13, 5, 18];
    released = false;
    heldB = 13;
    renderPages();
  });
  renderPages();
  // D: uniform affine quantization, shared color scale and actual toy attention error.
  function renderQuant() {
    const bits = Number($("quant-bits").value),
      axis = $("quant-axis").value,
      original = K.toyKeys($("quant-outlier").checked),
      result = K.quantize(original, bits, axis);
    const lo = Math.min(...original.flat()),
      hi = Math.max(...original.flat());
    const cells = (matrix) =>
      matrix
        .map((row, r) =>
          row
            .map((x, c) => {
              const a = (x - lo) / (hi - lo),
                light = 96 - a * 64;
              return `<span class="heat-cell" tabindex="0" style="background:hsl(169 44% ${light}%);color:${
                a > 0.61 ? "#fff" : "#132f2c"
              }" title="Token ${r + 1}, channel ${c + 1}：${x.toFixed(5)}，误差 ${(x - original[r][c]).toFixed(5)}" aria-label="Token ${
                r + 1
              }, channel ${c + 1}，值 ${x.toFixed(3)}，误差 ${(x - original[r][c]).toFixed(3)}">${x.toFixed(1)}</span>`;
            })
            .join("")
        )
        .join("");
    $("quant-original").innerHTML = cells(original);
    $("quant-reconstructed").innerHTML = cells(result.matrix);
    $("quant-mse").textContent = result.mse.toFixed(4);
    $("quant-attn-error").textContent = pct(K.attentionError(original, result.matrix));
    $("quant-ratio").textContent = pct(bits / 16);
  }
  ["quant-bits", "quant-axis", "quant-outlier"].forEach((id) => $(id).addEventListener("change", renderQuant));
  renderQuant();
  // E: synthetic predictions and equal-sized regions, not a paper benchmark.
  function renderDynamic() {
    const phase = Number($("dynamic-step").value),
      budget = Number($("dynamic-budget").value),
      policy = $("dynamic-policy").value;
    const result = K.allocation(phase, budget, policy),
      previous = phase ? K.allocation(phase - 1, budget, policy).selected : [];
    $("dynamic-phase").textContent = phase + 1 + " / 5 · " + K.phases[phase];
    $("dynamic-regions").innerHTML = result.regions
      .map(
        (r) =>
          `<div class="region ${r.hot ? "hot" : ""}"><div class="region-header"><span>R${r.id + 1} ${r.name}</span><small>${
            r.hot ? "8-bit 近似" : "4-bit 基础"
          }</small></div><div class="signal-row"><span>π</span><div class="signal-track"><span style="width:${
            r.pi * 100
          }%"></span></div><span>${r.pi.toFixed(
            2
          )}</span></div><div class="signal-row risk"><span>d</span><div class="signal-track"><span style="width:${
            r.risk * 100
          }%"></span></div><span>${r.risk.toFixed(2)}</span></div><div class="region-score">排序分数 ${r.score.toFixed(3)}</div></div>`
      )
      .join("");
    $("dynamic-gpu").innerHTML = result.regions
      .map((r) => `<span class="storage-slot ${r.hot ? "hot" : ""}">R${r.id + 1} · ${r.hot ? "4+4" : "4"}</span>`)
      .join("");
    $("dynamic-host").innerHTML = result.regions.map((r) => `<span class="storage-slot residual">R${r.id + 1} · +4</span>`).join("");
    $("dynamic-memory").textContent = pct(result.gpuRatio);
    $("dynamic-host-memory").textContent = pct(result.hostRatio);
    const added = result.selected.filter((id) => !previous.includes(id)),
      removed = previous.filter((id) => !result.selected.includes(id));
    $("dynamic-transfers").textContent = added.length + " / " + removed.length;
    $("dynamic-explanation").textContent = `当前升级：${result.selected.map((id) => "R" + (id + 1)).join("、")}。${
      phase === 0
        ? "第一阶段从仅有基础表示开始。"
        : "相对前一教学阶段，" + (added.length ? "需加载 " + added.map((id) => "R" + (id + 1)).join("、") + " 的残差。" : "无需新加载残差。")
    }${
      removed.length ? " " + removed.map((id) => "R" + (id + 1)).join("、") + " 释放 GPU 残差，主机仍保留恢复信息。" : ""
    } 改变排序信号，可以比较“经常被关注”和“对精度敏感”是否选出同一区域。`;
    $("dynamic-next").textContent = phase === 4 ? "回到第一阶段" : "进入下一阶段";
  }
  ["dynamic-step", "dynamic-budget", "dynamic-policy"].forEach((id) => $(id).addEventListener("input", renderDynamic));
  $("dynamic-next").addEventListener("click", () => {
    $("dynamic-step").value = (Number($("dynamic-step").value) + 1) % 5;
    renderDynamic();
  });
  renderDynamic();
  // F: token IDs are represented by whitespace-delimited words for transparency.
  function renderPrefix() {
    const result = K.commonPrefix($("prefix-a").value, $("prefix-b").value);
    $("prefix-view").innerHTML = [result.left, result.right]
      .map(
        (tokens, i) =>
          `<div class="prefix-line"><span>${"AB"[i]}</span>${tokens
            .map((t, j) => `<span class="token ${j < result.count ? "cached" : "fresh"}">${esc(t)}</span>`)
            .join("")}</div>`
      )
      .join("");
    $("prefix-result").textContent = `最长公共前缀：${result.count} 个示意 token。请求 B 后续的 ${
      result.right.length - result.count
    } 个 token 需要继续计算，即使其中部分文字也出现在 A 中。这里假设模型、adapter、位置和 mask 等缓存身份条件一致。`;
  }
  ["prefix-a", "prefix-b"].forEach((id) => $(id).addEventListener("input", renderPrefix));
  renderPrefix();
  // Reading list: persistent local read markers, filters, and resilient citation jumps.
  const resources = window.KV_RESOURCES || [],
    categories = [
      ["all", "全部方向"],
      ["foundations", "基础原理"],
      ["systems", "推理系统"],
      ["quantization", "量化"],
      ["eviction", "淘汰与压缩"],
      ["reuse", "缓存复用"],
    ];
  let category = "all";
  const savedRead = getSaved("kv-lab-read", []);
  const read = new Set(Array.isArray(savedRead) ? savedRead : []);
  $("library-filters").innerHTML = categories
    .map(
      ([id, label]) => `<button class="chip ${id === "all" ? "active" : ""}" data-category="${id}" aria-pressed="${id === "all"}">${label}</button>`
    )
    .join("");
  function renderLibrary(printAll = false) {
    const search = $("library-search").value.trim().toLowerCase(),
      kind = $("library-kind").value,
      cited = $("library-cited").checked;
    const filtered = resources.filter(
      (r) =>
        printAll ||
        ((category === "all" || r.category === category) &&
          (kind === "all" || r.kind === kind) &&
          (!cited || r.dynamicRef) &&
          (!search || [r.id, r.title, r.shortName, r.year, r.why, r.question, r.venue].join(" ").toLowerCase().includes(search)))
    );
    $("library-count").textContent = filtered.length + " / " + resources.length + " 条资料";
    $("read-count").textContent = "已读 " + resources.filter((r) => read.has(r.id)).length + " 条";
    $("resource-list").innerHTML = filtered.length
      ? filtered
          .map(
            (r) =>
              `<article id="ref-${r.id}" class="resource-card"><div class="resource-meta"><span class="resource-id">${r.id}</span><span>${esc(
                r.venue
              )}${r.year ? " · " + r.year : ""}</span>${r.dynamicRef ? '<span class="cited-badge">DynamicKV 引用</span>' : ""}</div><h3>${esc(
                r.title
              )}</h3><p>${esc(r.why)}</p>${
                r.question ? '<div class="resource-question">' + esc(r.question) + "</div>" : ""
              }<div class="resource-links"><a href="${esc(r.url)}" target="_blank" rel="noopener">${r.kind === "paper" ? "原文 PDF" : "原网页"}</a>${
                r.archive ? '<a href="' + esc(r.archive) + '" target="_blank" rel="noopener">归档与导读</a>' : ""
              }<label><input type="checkbox" data-read="${r.id}" ${read.has(r.id) ? "checked" : ""} aria-label="将 ${
                r.id
              } 标记为已读">已读</label></div></article>`
          )
          .join("")
      : '<p class="micro">没有匹配资料，试试清空搜索或切换分类。</p>';
    $("resource-list")
      .querySelectorAll("[data-read]")
      .forEach((input) =>
        input.addEventListener("change", () => {
          if (input.checked) read.add(input.dataset.read);
          else read.delete(input.dataset.read);
          save("kv-lab-read", [...read]);
          $("read-count").textContent = "已读 " + resources.filter((r) => read.has(r.id)).length + " 条";
        })
      );
  }
  document.querySelectorAll("[data-category]").forEach((button) =>
    button.addEventListener("click", () => {
      category = button.dataset.category;
      document.querySelectorAll("[data-category]").forEach((b) => {
        const active = b === button;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      renderLibrary();
    })
  );
  ["library-search", "library-kind", "library-cited"].forEach((id) => $(id).addEventListener("input", () => renderLibrary()));
  renderLibrary();
  function revealReference(hash) {
    if (!/^#ref-[PW]\d{2}$/.test(hash)) return;
    category = "all";
    $("library-search").value = "";
    $("library-kind").value = "all";
    $("library-cited").checked = false;
    document.querySelectorAll("[data-category]").forEach((b) => {
      b.classList.toggle("active", b.dataset.category === "all");
      b.setAttribute("aria-pressed", String(b.dataset.category === "all"));
    });
    renderLibrary();
    requestAnimationFrame(() => document.querySelector(hash)?.scrollIntoView({ block: "start" }));
  }
  document.addEventListener("click", (event) => {
    const link = event.target.closest('a[href^="#ref-"]');
    if (link) revealReference(link.getAttribute("href"));
  });
  addEventListener("hashchange", () => revealReference(location.hash));
  if (location.hash.startsWith("#ref-")) revealReference(location.hash);
  const chapters = [...document.querySelectorAll(".chapter")],
    navLinks = [...document.querySelectorAll("#chapter-nav a")];
  let scrollPending = false;
  function updateProgress() {
    const max = document.documentElement.scrollHeight - innerHeight,
      progress = max > 0 ? Math.min(100, Math.max(0, (scrollY / max) * 100)) : 0;
    $("progress-value").textContent = Math.round(progress) + "%";
    $("progress-bar").style.width = progress + "%";
    let active = chapters[0].id;
    chapters.forEach((section) => {
      if (section.getBoundingClientRect().top < 180) active = section.id;
    });
    navLinks.forEach((link) => {
      const isActive = link.hash === "#" + active;
      link.classList.toggle("active", isActive);
      if (isActive) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
    scrollPending = false;
  }
  addEventListener(
    "scroll",
    () => {
      if (!scrollPending) {
        scrollPending = true;
        requestAnimationFrame(updateProgress);
      }
    },
    { passive: true }
  );
  updateProgress();
  addEventListener("beforeprint", () => {
    document.querySelectorAll("details").forEach((d) => {
      d.dataset.wasOpen = String(d.open);
      d.open = true;
    });
    renderLibrary(true);
  });
  addEventListener("afterprint", () => {
    document.querySelectorAll("details").forEach((d) => {
      d.open = d.dataset.wasOpen === "true";
    });
    renderLibrary();
  });
})();
