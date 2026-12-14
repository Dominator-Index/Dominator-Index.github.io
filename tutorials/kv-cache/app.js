(function () {
  "use strict";
  const $ = (id) => document.getElementById(id),
    K = window.KVLab,
    t = window.KVI18n.t;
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
    $("theme-button").textContent = theme === "dark" ? t("浅色模式", "Light mode") : t("深色模式", "Dark mode");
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
    $("decode-play").textContent = t("自动播放", "Play");
    $("decode-play").setAttribute("aria-pressed", "false");
  }
  function renderDecode() {
    const step = Number($("decode-step").value),
      cached = $("decode-cache").checked,
      s = K.decodeStats(step, cached);
    $("decode-step-label").textContent =
      step === 0
        ? t("Prefill · 4 个 prompt tokens", "Prefill · 4 prompt tokens")
        : "Decode " + step + t(" · 当前长度 ", " · Current length ") + s.length;
    $("token-stream").innerHTML = tokens
      .map(
        (token, i) =>
          `<span class="token ${i >= s.length ? "future" : i === s.length - 1 || step === 0 || !cached ? "fresh" : "cached"}" title="${t(
            "位置",
            "Position"
          )} ${i + 1}">${esc(token)}</span>`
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
            const label = fresh ? t("算", "+") : kind === "Q" ? "·" : t("存", "\u21ba");
            return `<span class="projection-cell ${cls}" title="${kind} ${i + 1}：${
              fresh
                ? t("本步计算", "Computed this step")
                : kind === "Q"
                  ? t("旧 Query 不需要重算", "Old Query not needed")
                  : t("复用缓存", "Reused from cache")
            }">${label}</span>`;
          }).join("")
      )
      .join("");
    const grid = $("attention-grid");
    window.KVAttentionMatrix.render(grid, {
      size: s.length,
      stageKey: `${step}:${cached}`,
      rowState: (row) => (!cached || step === 0 ? "recomputed" : row === s.length - 1 ? "visible" : "inactive"),
    });
    grid.setAttribute(
      "aria-label",
      t(
        `${s.length} 乘 ${s.length} 的因果矩阵，本步 ${s.pairs} 个有效配对`,
        `${s.length} by ${s.length} causal matrix, ${s.pairs} valid pairs this step`
      )
    );
    $("attention-caption").textContent =
      cached && step > 0
        ? t(
            "本步计算最后一行：当前 qₜ 与 k₁…kₜ 分别计算 score，再沿该行做 softmax 得到 αₜ,ⱼ。浅色行展示先前位置，上三角由因果 mask 屏蔽。",
            "This step computes the final row: current qₜ scores k₁…kₜ, then row-wise softmax produces αₜ,ⱼ. Pale rows show earlier positions; the causal mask blocks the upper triangle."
          )
        : t(
            "处理全部已有位置的因果 attention。第 t 行用 qₜ 对 k₁…kₜ 逐个计算 score，再沿行做 softmax。格子 (t, j) 对应 qₜ 与 kⱼ 的配对。",
            "Compute causal attention for every existing position. Row t scores k₁…kₜ using qₜ, then applies softmax along that row. Cell (t, j) pairs qₜ with kⱼ."
          );
    $("decode-new").textContent = s.positions;
    $("decode-stored").textContent = s.vectors;
    $("decode-pairs").textContent = s.pairs;
    $("decode-explanation").textContent =
      step === 0
        ? t(
            "图中展示一层的一个头。Prefill 建立 4 个位置的状态。最后一个位置的输出预测下一个 token，该 token 的 K/V 将在下一次 forward 中写入。",
            "This shows one head in one layer. Prefill builds states for four positions. The final output predicts the next token, whose K/V will be stored during the next forward pass."
          )
        : cached
          ? t(
              `当前输入第 ${s.length} 个 token，只计算该位置各层的 Q/K/V。历史 ${s.length - 1} 个位置的 K/V 直接复用，用当前 Query 读取全部 ${
                s.length
              } 个位置。`,
              `Token ${s.length} is the current input. Compute Q/K/V only for this position in every layer. Reuse K/V for the previous ${
                s.length - 1
              } positions. The current Query reads all ${s.length} positions.`
            )
          : t(
              `关闭缓存后，对 ${s.length} 个位置重新计算。本步仍有临时 K/V，但不跨步保存，所以“持久保存”计数为 0。`,
              `With caching disabled, recompute all ${s.length} positions. This step still has temporary K/V, but none persist to the next step, so the persistent count is zero.`
            );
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
    $("decode-play").textContent = t("暂停", "Pause");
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
      $("mem-total").textContent = t("参数待补全", "Check parameters");
      $("memory-chart").innerHTML = "";
      return;
    }
    const result = K.kvBytes(p),
      gib = result.total / 2 ** 30;
    $("mem-total").innerHTML = `${gib.toFixed(gib < 1 ? 3 : 2)} <small>GiB</small>`;
    $("mem-breakdown").textContent = t(
      `纯 K/V 载荷 ${(result.payload / 2 ** 30).toFixed(3)} GiB，附加 ${p.overhead}% 假设开销。`,
      `K/V payload: ${(result.payload / 2 ** 30).toFixed(3)} GiB, plus ${p.overhead}% assumed overhead.`
    );
    $("mem-per-token").textContent = t(
      `每新增一个 token 位置（全 batch）：${num(Math.round(result.perToken))} bytes。`,
      `Per additional token position across the batch: ${num(Math.round(result.perToken))} bytes.`
    );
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
    let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${t(
      `长度 ${num(p.length)} 时占用 ${gib.toFixed(3)} GiB，容量随长度线性增长`,
      `${gib.toFixed(3)} GiB at length ${num(p.length)}. Capacity grows linearly with length.`
    )}"><title>${t("KV 缓存容量随长度增长", "KV cache capacity versus length")}</title>`;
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
          return `<div><div class="allocation-label">${t("请求", "Request")} ${"ABCD"[i]} · ${
            n === 0 ? t("已释放", "Released") : n + " tokens"
          }</div><div class="allocation-request request-${i}">${Array.from(
            { length: slots },
            (_, j) =>
              `<span class="${j < n ? "used" : ""} ${paged && (j + 1) % block === 0 ? "block-end" : ""}" title="${"ABCD"[i]} ${t(
                "位置",
                "position"
              )} ${j + 1}：${j < n ? t("有效 KV", "Live KV") : t("已分配但空闲", "Allocated but unused")}"></span>`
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
    $("page-release").textContent = released ? t("恢复请求 B", "Restore request B") : t("释放请求 B", "Release request B");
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
              }" title="Token ${r + 1}, channel ${c + 1}：${x.toFixed(5)}${t("，误差 ", ", error ")}${(x - original[r][c]).toFixed(
                5
              )}" aria-label="Token ${r + 1}, channel ${c + 1}${t("，值 ", ", value ")}${x.toFixed(3)}${t("，误差 ", ", error ")}${(
                x - original[r][c]
              ).toFixed(3)}">${x.toFixed(1)}</span>`;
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
    $("dynamic-phase").textContent =
      phase +
      1 +
      " / 5 · " +
      t(K.phases[phase], ["Confirm constraints", "Call tools", "Analyze results", "Revisit constraints", "Generate the answer"][phase]);
    $("dynamic-regions").innerHTML = result.regions
      .map(
        (r) =>
          `<div class="region ${r.hot ? "hot" : ""}"><div class="region-header"><span>R${r.id + 1} ${t(
            r.name,
            ["User constraints", "Tool specifications", "Retrieved passages", "Tool results", "Intermediate plan", "Verification log"][r.id]
          )}</span><small>${
            r.hot ? t("8-bit 近似", "8-bit approximation") : t("4-bit 基础", "4-bit base")
          }</small></div><div class="signal-row"><span>π</span><div class="signal-track"><span style="width:${
            r.pi * 100
          }%"></span></div><span>${r.pi.toFixed(
            2
          )}</span></div><div class="signal-row risk"><span>d</span><div class="signal-track"><span style="width:${
            r.risk * 100
          }%"></span></div><span>${r.risk.toFixed(2)}</span></div><div class="region-score">${t("排序分数", "Ranking score")} ${r.score.toFixed(
            3
          )}</div></div>`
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
    const ids = (list) => list.map((id) => "R" + (id + 1)).join(", ");
    $("dynamic-explanation").textContent = t(
      `当前升级：${ids(result.selected)}。${
        phase === 0
          ? "第一阶段从仅有基础表示开始。"
          : added.length
            ? `相对前一教学阶段，需加载 ${ids(added)} 的残差。`
            : "相对前一教学阶段，无需新加载残差。"
      }${
        removed.length ? ` ${ids(removed)} 释放 GPU 残差，主机仍保留恢复信息。` : ""
      } 改变排序信号，可以比较“经常被关注”和“对精度敏感”是否选出同一区域。`,
      `Upgraded: ${ids(result.selected)}. ${
        phase === 0
          ? "The first phase starts with only the bases on the GPU."
          : added.length
            ? `Compared with the previous teaching phase, load residuals for ${ids(added)}.`
            : "No new residuals are loaded compared with the previous teaching phase."
      }${
        removed.length ? ` Release GPU residuals for ${ids(removed)}. Recovery information remains on the host.` : ""
      } Change the ranking signal to compare frequent attention with sensitivity to precision.`
    );
    $("dynamic-next").textContent = phase === 4 ? t("回到第一阶段", "Back to first phase") : t("进入下一阶段", "Next phase");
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
    $("prefix-result").textContent = t(
      `最长公共前缀：${result.count} 个示意 token。请求 B 后续的 ${
        result.right.length - result.count
      } 个 token 需要继续计算，即使其中部分文字也出现在 A 中。这里假设模型、adapter、位置和 mask 等缓存身份条件一致。`,
      `Longest common prefix: ${result.count} illustrative tokens. Request B still needs computation for its remaining ${
        result.right.length - result.count
      } tokens, even if some also appear in A. This assumes matching model, adapter, positions, masks, and other cache identity conditions.`
    );
  }
  ["prefix-a", "prefix-b"].forEach((id) => $(id).addEventListener("input", renderPrefix));
  renderPrefix();
  // Reading list: persistent local read markers, filters, and resilient citation jumps.
  const resources = window.KV_RESOURCES || [],
    categories = [
      ["all", "全部方向", "All topics"],
      ["foundations", "基础原理", "Foundations"],
      ["systems", "推理系统", "Serving systems"],
      ["quantization", "量化", "Quantization"],
      ["eviction", "淘汰与压缩", "Eviction and compression"],
      ["reuse", "缓存复用", "Cache reuse"],
    ];
  let category = "all";
  const savedRead = getSaved("kv-lab-read", []);
  const read = new Set(Array.isArray(savedRead) ? savedRead : []);
  function renderFilters() {
    $("library-filters").innerHTML = categories
      .map(
        ([id, zh, en]) =>
          `<button class="chip ${id === category ? "active" : ""}" data-category="${id}" aria-pressed="${id === category}">${t(zh, en)}</button>`
      )
      .join("");
  }
  renderFilters();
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
          (!search ||
            [r.id, r.title, r.shortName, r.year, r.why, r.question, r.whyEn, r.questionEn, r.authors, r.venue]
              .join(" ")
              .toLowerCase()
              .includes(search)))
    );
    $("library-count").textContent = filtered.length + " / " + resources.length + t(" 条资料", " resources");
    $("read-count").textContent = t("已读 ", "Read: ") + resources.filter((r) => read.has(r.id)).length;
    $("resource-list").innerHTML = filtered.length
      ? filtered
          .map((r) => {
            const why = t(r.why, r.whyEn),
              question = t(r.question, r.questionEn);
            const date = r.published || r.year || t("无标注日期", "n.d.");
            return `<article id="ref-${r.id}" class="resource-card"><div class="resource-meta"><span class="resource-id">${r.id}</span><span>${esc(
              r.venue
            )}${r.year ? " · " + r.year : ""}</span>${
              r.dynamicRef ? `<span class="cited-badge">${t("DynamicKV 引用", "Cited by DynamicKV")}</span>` : ""
            }</div>
        <h3>${esc(r.title)}</h3>
        <p class="reference-authors">${esc(r.authors)} · ${esc(date)}</p>
        <p class="reference-note">${esc(t(r.note, r.noteEn))}${r.kind === "web" ? ` · ${t("访问日期", "Accessed")} ${esc(r.accessed)}` : ""}</p>
        <p>${esc(why)}</p>${question ? `<div class="resource-question">${esc(question)}</div>` : ""}
        <div class="resource-links"><a href="${esc(r.url)}" target="_blank" rel="noopener">${
          r.kind === "paper" ? t("原文 PDF", "Original PDF") : t("原网页", "Original page")
        }</a>
        ${
          r.sourceUrl && r.sourceUrl !== r.url
            ? `<a href="${esc(r.sourceUrl)}" target="_blank" rel="noopener">${t("文献信息", "Source record")}</a>`
            : ""
        }
        ${r.archive ? `<a href="${esc(r.archive)}" target="_blank" rel="noopener">${t("归档与导读", "Archive and guide")}</a>` : ""}
        <label><input type="checkbox" data-read="${r.id}" ${read.has(r.id) ? "checked" : ""} aria-label="${t(
          `将 ${r.id} 标记为已读`,
          `Mark ${r.id} as read`
        )}">${t("已读", "Read")}</label></div></article>`;
          })
          .join("")
      : `<p class="micro">${t("没有匹配资料，试试清空搜索或切换分类。", "No matching resources. Clear the search or change the filters.")}</p>`;
    $("resource-list")
      .querySelectorAll("[data-read]")
      .forEach((input) =>
        input.addEventListener("change", () => {
          if (input.checked) read.add(input.dataset.read);
          else read.delete(input.dataset.read);
          save("kv-lab-read", [...read]);
          $("read-count").textContent = t("已读 ", "Read: ") + resources.filter((r) => read.has(r.id)).length;
        })
      );
  }
  $("library-filters").addEventListener("click", (event) => {
    const button = event.target.closest("[data-category]");
    if (!button) return;
    category = button.dataset.category;
    renderFilters();
    renderLibrary();
  });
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
  document.addEventListener("kv-languagechange", () => {
    setTheme(document.documentElement.dataset.theme);
    $("decode-play").textContent = timer ? t("暂停", "Pause") : t("自动播放", "Play");
    renderDecode();
    renderMemory();
    renderPages();
    renderQuant();
    renderDynamic();
    renderPrefix();
    renderFilters();
    renderLibrary();
    requestAnimationFrame(updateProgress);
  });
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

(function () {
  function expandTopic() {
    const target = document.getElementById(location.hash.slice(1));
    const topic = target?.closest("details.in-depth");
    if (topic) {
      topic.open = true;
      target.scrollIntoView();
    }
  }
  window.addEventListener("hashchange", expandTopic);
  expandTopic();
})();
