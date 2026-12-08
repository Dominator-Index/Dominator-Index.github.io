(function () {
  "use strict";
  const $ = (id) => document.getElementById(id),
    t = window.KVI18n.t,
    C = window.ParallelismCompute;
  let selected = 0;
  function renderMesh() {
    const c = C.mesh(Number($("mesh-pp").value), Number($("mesh-tp").value));
    const kind = $("mesh-group").value,
      members = C.group(c, selected, kind);
    $("mesh-equation").textContent = `16 GPUs = DP ${c.dp} × PP ${c.pp} × TP ${c.tp} · CP 1`;
    $("mesh-grid").innerHTML = Array.from(
      { length: c.dp },
      (_, d) =>
        `<div class="mesh-replica"><b>${t("数据副本", "Data replica")} ${d + 1}</b><div class="mesh-stages" style="--stages:${c.pp}">${Array.from(
          { length: c.pp },
          (_, p) =>
            `<div class="mesh-stage"><span>Stage ${p + 1} · ${t("层", "Layers")} ${(p * 32) / c.pp + 1}–${((p + 1) * 32) / c.pp}</span>${Array.from(
              { length: c.tp },
              (_, shard) => {
                const rank = d * c.pp * c.tp + p * c.tp + shard;
                return `<button type="button" class="gpu ${members.includes(rank) ? "member" : ""} ${
                  rank === selected ? "selected" : ""
                }" data-rank="${rank}" aria-pressed="${rank === selected}" aria-label="GPU ${rank}, ${t(
                  "选择作为分组起点",
                  "select as group origin"
                )}">GPU ${rank}<small>TP ${shard + 1}/${c.tp}</small></button>`;
              }
            ).join("")}</div>`
        ).join("")}</div></div>`
    ).join("");
    const notes = {
      TP: ["这些 GPU 共同计算相同层的不同矩阵分片。", "These GPUs jointly compute different matrix shards of the same layers."],
      PP: [
        "这些 GPU 沿深度处理不同 stage。TP>1 时，每个 stage 还需同组 TP rank 参与计算。",
        "These GPUs span different stages in depth. When TP>1, each stage also needs its other TP ranks.",
      ],
      DP: [
        "这些 GPU 持有相同的层与 TP shard，处理不同数据并同步对应梯度。",
        "These GPUs own matching layers and TP shards, process different data, and synchronize corresponding gradients.",
      ],
    };
    $("mesh-note").textContent =
      `GPU ${selected} · ${kind}: [${members.join(", ")}] — ${t(...notes[kind])} ` +
      t(`每个模型副本跨 ${c.pp * c.tp} 张卡。`, `Each model replica spans ${c.pp * c.tp} GPUs.`);
  }
  function renderPipeline() {
    const c = C.pipeline(Number($("pipe-p").value), Number($("pipe-m").value));
    $("pipe-slot").max = c.slots - 1;
    const current = Math.min(Number($("pipe-slot").value), c.slots - 1);
    $("pipe-slot").value = current;
    const cell = 38,
      left = 86,
      top = 38,
      w = left + c.slots * cell + 8,
      height = top + c.p * 44 + 28;
    const title = t(
      "前向流水线：行是 stage，列是时间槽，F 编号是 microbatch",
      "Forward pipeline: rows are stages, columns are time slots, F numbers identify microbatches"
    );
    let svg = `<svg viewBox="0 0 ${w} ${height}" role="img" aria-labelledby="pipe-title pipe-desc"><title id="pipe-title">${title}</title><desc id="pipe-desc">p=${
      c.p
    }, m=${c.m}. ${t("紫色列是所选时间槽。", "The purple column is the selected time slot.")}</desc>`;
    for (let slot = 0; slot < c.slots; slot++)
      svg += `<text x="${left + slot * cell + 17}" y="23" text-anchor="middle" class="pipe-muted" font-size="12">${slot + 1}</text>`;
    c.cells.forEach((row, stage) => {
      const y = top + stage * 44;
      svg += `<text x="0" y="${y + 23}" class="pipe-label" font-size="13">Stage ${stage + 1}</text>`;
      row.forEach((micro, slot) => {
        const x = left + slot * cell;
        svg += `<rect x="${x}" y="${y}" width="34" height="34" rx="5" class="${
          slot === current ? "pipe-current" : micro === null ? "pipe-empty" : "pipe-work"
        }"/><text x="${x + 17}" y="${y + 22}" text-anchor="middle" font-size="11" class="pipe-label">${
          micro === null ? "·" : "F" + (micro + 1)
        }</text>`;
      });
    });
    $("pipe-svg").innerHTML = svg + "</svg>";
    const busy = c.cells.filter((row) => row[current] !== null).length;
    $("pipe-stats").textContent = t(
      `时间槽 ${current + 1}/${c.slots}：${busy}/${c.p} 个 stage 正在工作。整个前向的理想空闲比例 ${(100 * c.idle).toFixed(
        1
      )}%。Fₙ 是 microbatch n，圆点表示等待。`,
      `Slot ${current + 1}/${c.slots}: ${busy}/${c.p} stages are working. Ideal idle fraction over the whole forward: ${(100 * c.idle).toFixed(
        1
      )}%. Fₙ is microbatch n; dots indicate waiting.`
    );
    $("pipe-slot").setAttribute("aria-valuetext", $("pipe-stats").textContent);
  }
  function renderExperts() {
    const token = Number($("ep-token").value),
      route = C.routes[token];
    const destinations = route.experts.map((e, i) => `E${e} (GPU ${Math.floor(e / 2)}, ${route.weights[i]})`);
    $("ep-route").textContent = `Token ${token + 1} · GPU ${route.source} → ${destinations.join(" + ")} → GPU ${route.source}`;
    $("ep-gpus").innerHTML = Array.from(
      { length: 4 },
      (_, gpu) =>
        `<div class="expert-gpu"><b>GPU ${gpu}</b>${[gpu * 2, gpu * 2 + 1]
          .map((expert) => {
            const index = route.experts.indexOf(expert);
            return `<span class="expert ${index >= 0 ? "active" : ""}">E${expert}${
              index >= 0 ? `<br/>${t("权重", "Weight")} ${route.weights[index]}` : ""
            }</span>`;
          })
          .join("")}</div>`
    ).join("");
    const remote = route.experts.filter((expert) => Math.floor(expert / 2) !== route.source).length;
    $("ep-note").textContent =
      `y = ${route.weights[0]}·E${route.experts[0]}(x) + ${route.weights[1]}·E${route.experts[1]}(x). ` +
      t(
        `本例有 ${remote} 个远端专家分支。落在同一目标 GPU 的 token 副本可打包传输，因此分支数不等于网络消息数。高亮专家处理当前 token，其余专家可以处理其他 token。`,
        `This route has ${remote} remote expert branches. Copies destined for the same GPU can be packed, so branch count is not network-message count. Highlighted experts handle this token; other experts can serve other tokens.`
      );
  }
  $("mesh-grid").addEventListener("click", (event) => {
    const button = event.target.closest("[data-rank]");
    if (!button) return;
    selected = Number(button.dataset.rank);
    renderMesh();
    $("mesh-grid").querySelector(`[data-rank="${selected}"]`).focus({ preventScroll: true });
  });
  ["mesh-pp", "mesh-tp", "mesh-group"].forEach((id) => $(id).addEventListener("change", renderMesh));
  ["pipe-p", "pipe-m"].forEach((id) => $(id).addEventListener("change", renderPipeline));
  $("pipe-slot").addEventListener("input", renderPipeline);
  $("ep-token").addEventListener("change", renderExperts);
  let theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  try {
    const saved = JSON.parse(localStorage.getItem("kv-lab-theme"));
    if (["light", "dark"].includes(saved)) theme = saved;
  } catch {
    /* Optional storage. */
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
      /* Optional storage. */
    }
  });
  $("print-button").addEventListener("click", () => window.print());
  function progress() {
    const maximum = document.documentElement.scrollHeight - innerHeight;
    const value = maximum > 0 ? Math.max(0, Math.min(100, (scrollY / maximum) * 100)) : 0;
    $("progress-value").textContent = Math.round(value) + "%";
    $("progress-bar").style.width = value + "%";
    let active = "intuition";
    document.querySelectorAll(".chapter").forEach((s) => {
      if (s.getBoundingClientRect().top < 180) active = s.id;
    });
    document.querySelectorAll("#chapter-nav a").forEach((a) => {
      const selected = a.hash === "#" + active;
      a.classList.toggle("active", selected);
      if (selected) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    });
  }
  function render() {
    renderMesh();
    renderPipeline();
    renderExperts();
    renderTheme();
    requestAnimationFrame(progress);
  }
  document.addEventListener("kv-languagechange", render);
  let pending = false;
  addEventListener(
    "scroll",
    () => {
      if (!pending) {
        pending = true;
        requestAnimationFrame(() => {
          progress();
          pending = false;
        });
      }
    },
    { passive: true }
  );
  addEventListener("resize", progress);
  render();
})();
