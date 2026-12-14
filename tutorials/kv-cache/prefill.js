(function () {
  "use strict";
  const $ = (id) => document.getElementById(id),
    t = window.KVI18n.t;
  const esc = (value) => String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  let stage = 0,
    chunksDone = 0;
  const stageNames = [
    ["输入就绪", "Input ready"],
    ["Prefill", "Prefill"],
    ["选出 y₁", "Select y₁"],
    ["Decode 1", "Decode 1"],
    ["选出 y₂", "Select y₂"],
  ];
  function stats(p, s) {
    return { processed: [0, p, 0, 1, 0][s], cached: [0, p, p, p + 1, p + 1][s], emitted: [0, 0, 1, 1, 2][s] };
  }
  function renderFlow() {
    const p = Number($("pf-length").value),
      state = stats(p, stage);
    $("pf-stages").innerHTML = stageNames
      .map(
        ([zh, en], i) =>
          `<button class="pf-stage ${i === stage ? "active" : ""}" data-stage="${i}" aria-pressed="${i === stage}"><span>${i + 1}</span>${t(
            zh,
            en
          )}</button>`
      )
      .join("");
    $("pf-prompt").innerHTML = Array.from({ length: p }, (_, i) => `<span class="token ${stage > 0 ? "cached" : "fresh"}">x${i + 1}</span>`).join("");
    $("pf-output").innerHTML = state.emitted
      ? Array.from({ length: state.emitted }, (_, i) => `<span class="token fresh">y${i + 1}</span>`).join("")
      : `<span class="micro">${t("等待选择输出 token", "Waiting to select an output token")}</span>`;
    const logits = [
      ["输入已确定，下一步处理整个 prompt。", "The input is known. Next, process the prompt."],
      [`h${p} → 词表 logits`, `h${p} → vocabulary logits`],
      ["从末位置的 logits 选择 y₁ → 返回 y₁", "Choose y₁ from the final-position logits → return y₁"],
      ["输入 y₁ → 新的最终隐藏状态 → 词表 logits", "Input y₁ → new final hidden state → vocabulary logits"],
      ["从新 logits 选择 y₂ → 返回 y₂", "Choose y₂ from the new logits → return y₂"],
    ];
    $("pf-logits").textContent = t(...logits[stage]);
    const size = stage >= 3 ? p + 1 : p;
    const grid = $("pf-attention");
    window.KVAttentionMatrix.render(grid, {
      size,
      stageKey: `${p}:${stage}`,
      rowState: (row) => (stage === 0 ? "pending" : stage < 3 || row === size - 1 ? "visible" : "inactive"),
    });
    const pairs = stage === 0 ? 0 : stage < 3 ? (p * (p + 1)) / 2 : p + 1;
    const description = t(
      `行是 Query，列是 Key。最近一次 forward 有 ${pairs} 个有效配对。彩色格子表示该次计算的位置。每格对应 qₜ 与 kⱼ 的配对，可切换查看 score 和 α。`,
      `Rows are Queries, columns are Keys. The most recent forward has ${pairs} valid pairs. Colored cells mark positions computed in that forward. Each cell pairs qₜ with kⱼ; switch between score and α labels.`
    );
    grid.setAttribute("aria-label", description);
    $("pf-attention-note").textContent = description;
    $("pf-cache").style.setProperty("--cache-columns", p + 1);
    $("pf-cache").innerHTML = ["K", "V"]
      .map(
        (kind) =>
          `<div class="pf-cache-row"><b>${kind}</b>${Array.from(
            { length: p + 1 },
            (_, i) =>
              `<span class="pf-cache-cell ${i < state.cached ? "filled" : ""}" title="${kind} · ${i < p ? `x${i + 1}` : "y1"}">${
                i < state.cached ? (i < p ? `x${i + 1}` : "y1") : "·"
              }</span>`
          ).join("")}</div>`
      )
      .join("");
    $("pf-processed").textContent = state.processed;
    $("pf-cached").textContent = state.cached;
    $("pf-emitted").textContent = state.emitted;
    const notes = [
      [`${p} 个 prompt token 已就绪。每层缓存从空状态开始。`, `${p} prompt tokens are ready. Each layer starts with an empty cache.`],
      [
        `Prefill 处理 ${p} 个位置，每层保存 ${p} 对 K/V。最后位置的隐藏状态产生用于选择 y₁ 的 logits。`,
        `Prefill processes ${p} positions and stores ${p} K/V pairs per layer. The last position's hidden state produces logits for selecting y₁.`,
      ],
      [
        `y₁ 已被选出并返回。缓存中有 ${p} 个 prompt 位置。y₁ 将在下一次 forward 中作为输入，计算并写入它的 K/V。`,
        `y₁ has been selected and returned. The cache contains ${p} prompt positions. The next forward will take y₁ as input, compute its K/V, and store them.`,
      ],
      [
        `Decode 1 输入 y₁，为它计算各层 Q/K/V。当前 Query 读取 ${p + 1} 个位置，缓存增长到 ${p + 1}。输出 logits 用于选择 y₂。`,
        `Decode 1 takes y₁ as input and computes its Q/K/V in every layer. The current Query attends to ${p + 1} positions, and the cache grows to ${
          p + 1
        }. Output logits are used to select y₂.`,
      ],
      [
        `现在已经返回 y₁、y₂。缓存包含 ${p} 个 prompt 位置和 y₁，共 ${p + 1} 个位置。后续 Decode 2 将处理 y₂。`,
        `y₁ and y₂ have now been returned. The cache contains ${p} prompt positions plus y₁, totaling ${p + 1}. Decode 2 will process y₂ next.`,
      ],
    ];
    $("pf-explanation").textContent = t(...notes[stage]);
    $("pf-prev").disabled = stage === 0;
    $("pf-next").disabled = stage === 4;
  }
  $("pf-stages").addEventListener("click", (event) => {
    const button = event.target.closest("[data-stage]");
    if (button) {
      stage = Number(button.dataset.stage);
      renderFlow();
    }
  });
  $("pf-length").addEventListener("change", () => {
    stage = 0;
    renderFlow();
  });
  $("pf-prev").addEventListener("click", () => {
    stage = Math.max(0, stage - 1);
    renderFlow();
  });
  $("pf-next").addEventListener("click", () => {
    stage = Math.min(4, stage + 1);
    renderFlow();
  });
  $("pf-reset").addEventListener("click", () => {
    stage = 0;
    renderFlow();
  });
  function renderChunks() {
    const size = Number($("chunk-size").value),
      total = Math.ceil(12 / size),
      processed = Math.min(12, chunksDone * size);
    $("chunk-view").innerHTML = Array.from(
      { length: total },
      (_, i) =>
        `<div class="pf-chunk ${i < chunksDone ? "complete" : ""}"><b>${t("块", "Chunk")} ${i + 1}</b><div>${Array.from(
          { length: Math.min(size, 12 - i * size) },
          (_, j) => `<span>x${i * size + j + 1}</span>`
        ).join("")}</div></div>`
    ).join("");
    $("chunk-count").textContent = `${chunksDone} / ${total}`;
    $("chunk-cache").textContent = `${processed} / 12`;
    $("chunk-ready").textContent = processed === 12 ? t("已就绪", "Ready") : t("等待末块", "Await final chunk");
    $("chunk-next").disabled = chunksDone === total;
    $("chunk-explanation").textContent =
      processed === 0
        ? t(
            `12 个 prompt token 分成 ${total} 块，每块 ${size} 个位置。点击按钮处理一块。`,
            `The 12 prompt tokens form ${total} chunks of ${size} positions. Click to process one chunk.`
          )
        : processed === 12
          ? t(
              "末块已经处理完成，每层缓存包含 12 个位置。最后位置的 logits 已就绪，可以选择并返回 y₁。",
              "The final chunk is complete. Every layer caches 12 positions. Logits at the last position are ready to select and return y₁."
            )
          : t(
              `刚完成第 ${chunksDone} 块，缓存有 ${processed} 个位置。下一块的 ${size} 个 Query 将读取已有前缀，以及当前块内各自可见的位置。`,
              `Chunk ${chunksDone} is complete, with ${processed} cached positions. The next chunk's ${size} Queries attend to the cached prefix and their allowed positions within the current chunk.`
            );
  }
  $("chunk-size").addEventListener("change", () => {
    chunksDone = 0;
    renderChunks();
  });
  $("chunk-next").addEventListener("click", () => {
    chunksDone = Math.min(chunksDone + 1, Math.ceil(12 / Number($("chunk-size").value)));
    renderChunks();
  });
  $("chunk-reset").addEventListener("click", () => {
    chunksDone = 0;
    renderChunks();
  });
  const ids = ["P01", "P02", "P04", "P05", "W01", "W07", "W08"];
  function renderReferences() {
    const resources = ids.map((id) => window.KV_RESOURCES.find((r) => r.id === id));
    resources.push({
      id: "D01",
      title: "Optimization and Tuning — Chunked Prefill",
      authors: "vLLM contributors",
      venue: "vLLM Docs",
      sourceUrl: "https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill",
      year: "n.d.",
      note: "vLLM latest 动态文档。关注分块、调度与 token 预算。访问日期：2026-12-07。",
      noteEn: "Living documentation for vLLM latest. Covers chunking, scheduling, and token budgets. Accessed 2026-12-07.",
    });
    $("prefill-references").innerHTML = resources
      .map(
        (r) =>
          `<article id="ref-${r.id}" class="resource-card"><div class="resource-meta"><span class="resource-id">${r.id}</span><span>${esc(
            r.venue
          )} · ${r.published || r.year || "n.d."}</span></div><h3><a href="${esc(r.sourceUrl)}" target="_blank" rel="noopener">${esc(
            r.title
          )}</a></h3><p class="reference-authors">${esc(r.authors)}</p><p>${esc(t(r.note, r.noteEn))}${
            r.kind === "web" ? ` · ${t("访问日期", "Accessed")} ${r.accessed}` : ""
          }</p>${
            r.id !== "D01" ? `<a href="index.html#ref-${r.id}">${t("主教程中的导读", "Reading guide in the main tutorial")} →</a>` : ""
          }</article>`
      )
      .join("");
  }
  if ($("prefill")) {
    const renderInline = () => { renderFlow(); renderChunks(); };
    document.addEventListener("kv-languagechange", renderInline);
    renderInline();
    return;
  }
  let theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  try {
    theme = JSON.parse(localStorage.getItem("kv-lab-theme")) || theme;
  } catch {
    /* Storage is optional. */
  }
  function renderTheme() {
    document.documentElement.dataset.theme = theme;
    $("theme-button").textContent = theme === "dark" ? t("浅色模式", "Light mode") : t("深色模式", "Dark mode");
  }
  $("theme-button").addEventListener("click", () => {
    theme = theme === "dark" ? "light" : "dark";
    renderTheme();
    try {
      localStorage.setItem("kv-lab-theme", JSON.stringify(theme));
    } catch {
      /* Optional. */
    }
  });
  $("print-button").addEventListener("click", () => window.print());
  function render() {
    renderTheme();
    renderFlow();
    renderChunks();
    renderReferences();
  }
  document.addEventListener("kv-languagechange", render);
  render();
  function updateProgress() {
    const maximum = document.documentElement.scrollHeight - innerHeight;
    const progress = maximum > 0 ? Math.min(100, Math.max(0, (scrollY / maximum) * 100)) : 0;
    $("progress-value").textContent = Math.round(progress) + "%";
    $("progress-bar").style.width = progress + "%";
    let active = "flow";
    document.querySelectorAll(".chapter").forEach((section) => {
      if (section.getBoundingClientRect().top < 180) active = section.id;
    });
    document.querySelectorAll("#chapter-nav a").forEach((link) => {
      const selected = link.hash === "#" + active;
      link.classList.toggle("active", selected);
      if (selected) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  let pending = false;
  addEventListener(
    "scroll",
    () => {
      if (!pending) {
        pending = true;
        requestAnimationFrame(() => {
          updateProgress();
          pending = false;
        });
      }
    },
    { passive: true }
  );
  addEventListener("resize", updateProgress);
  document.addEventListener("kv-languagechange", () => requestAnimationFrame(updateProgress));
  updateProgress();
  addEventListener("beforeprint", () =>
    document.querySelectorAll("details").forEach((d) => {
      d.dataset.wasOpen = String(d.open);
      d.open = true;
    })
  );
  addEventListener("afterprint", () =>
    document.querySelectorAll("details").forEach((d) => {
      d.open = d.dataset.wasOpen === "true";
    })
  );
  window.PrefillLab = { stats };
})();
