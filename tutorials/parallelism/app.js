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
                  "select as group origin",
                )}">GPU ${rank}<small>TP ${shard + 1}/${c.tp}</small></button>`;
              },
            ).join("")}</div>`,
        ).join("")}</div></div>`,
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
  let timer;
  function renderPipeline() {
    const c = C.pipeline(Number($("pipe-p").value), Number($("pipe-m").value));
    const slider = $("pipe-slot");
    slider.max = c.slots - 1;
    const current = Number(slider.value);
    const backward = current >= c.slots / 2;
    const focus = backward ? "B1" : "F1";
    const active = c.cells.findIndex((row) => row[current] === focus);
    const last = c.p - 1;
    const layers = (i) => {
      const first = Math.floor((12 * i) / c.p) + 1,
        end = Math.floor((12 * (i + 1)) / c.p);
      return "Block " + first + (first === end ? "" : "–" + end);
    };
    $("stage-map").className = backward ? "reverse" : "";
    $("stage-map").innerHTML = c.cells
      .map(
        (row, i) => `
      <div class="stage-card ${i === active ? "focus" : ""}">
        <strong>GPU ${i} · Stage ${i + 1}</strong>
        <span>${i === 0 ? "Token IDs → Embedding" : ""}</span>
        <b>${layers(i)}</b>
        <span>${i === last ? "Final Norm → LM Head → Cross-Entropy" : ""}</span>
        <small>${row[current] || t("等待", "Idle")}</small>
      </div>`,
      )
      .join("");
    const trace =
      active < 0
        ? backward
          ? t("B1 已完成，等待其他微批次完成反向。", "B1 is done. The remaining microbatches are still running backward.")
          : t(
              "F1 的损失已算出。保留中间激活，等待其余前向结束。",
              "F1 has a loss. Keep its activations until the remaining forward passes finish.",
            )
        : "GPU " +
          active +
          " · " +
          focus +
          " — " +
          (backward
            ? (active === last
                ? t("从交叉熵经 LM Head 和最终归一化回传。", "Backpropagate from cross-entropy through the LM head and final norm. ")
                : "") +
              t("逆序计算 " + layers(active) + " 的参数梯度，", "Accumulate parameter gradients through " + layers(active) + " in reverse, ") +
              (active === 0
                ? t("再累积词嵌入权重的梯度。", "then accumulate embedding weight gradients.")
                : t("把输入梯度传给 GPU " + (active - 1) + "。", "then send input gradients to GPU " + (active - 1) + "."))
            : (active === 0 ? t("将 token ID 映射为向量。", "Embed token IDs. ") : "") +
              t("运行 " + layers(active) + "，", "Run " + layers(active) + ", ") +
              (active === last
                ? t(
                    "归一化后用 LM Head 产生 logits，与目标 token 计算交叉熵。",
                    "normalize, project to logits with the LM head and compute cross-entropy against target tokens.",
                  )
                : t("把激活传给 GPU " + (active + 1) + "。", "send activations to GPU " + (active + 1) + ".")));
    $("pipe-trace").textContent = trace;
    $("prev-slot").disabled = current === 0;
    $("next-slot").disabled = current === c.slots - 1;
    $("prev-slot").ariaLabel = t("上一时隙", "Previous slot");
    $("next-slot").ariaLabel = t("下一时隙", "Next slot");
    $("play-pipe").textContent = timer ? t("暂停", "Pause") : current === c.slots - 1 ? t("重播", "Replay") : t("播放", "Play");
    const grid = $("pipe-svg");
    grid.innerHTML =
      "<table><thead><tr><th>GPipe</th>" +
      c.cells[0].map((_, j) => '<th class="' + (j === current ? "now" : "") + '">' + (j + 1) + "</th>").join("") +
      "</tr></thead><tbody>" +
      c.cells
        .map(
          (row, i) =>
            "<tr><th>GPU " +
            i +
            "<br>" +
            layers(i) +
            "</th>" +
            row.map((v, j) => '<td class="' + (v?.[0] || "idle") + (j === current ? " now" : "") + '">' + (v || "·") + "</td>").join("") +
            "</tr>",
        )
        .join("") +
      "</tbody></table>";
    const col = grid.querySelector(".now");
    grid.scrollLeft = col.offsetLeft - grid.clientWidth / 2;
    const idle = (100 * c.idle).toFixed(1) + "%";
    $("pipe-stats").textContent =
      t("时隙 ", "Slot ") +
      (current + 1) +
      "/" +
      c.slots +
      t(" · F 前向 ↓ · B 反向 ↑ · 点表示等待 · 理想空闲率 ", " · F forward ↓ · B backward ↑ · dots mark idle slots · ideal idle ") +
      idle;
    slider.setAttribute("aria-valuetext", $("pipe-stats").textContent + " " + trace);
  }
  function moveSlot(offset, playing = false) {
    const slider = $("pipe-slot");
    slider.value = Number(slider.value) + offset;
    if (!playing || slider.value === slider.max) {
      clearInterval(timer);
      timer = null;
    }
    renderPipeline();
  }
  $("prev-slot").onclick = () => moveSlot(-1);
  $("next-slot").onclick = () => moveSlot(1);
  $("play-pipe").onclick = () => {
    if (timer) return moveSlot(0);
    const slider = $("pipe-slot");
    if (slider.value === slider.max) slider.value = 0;
    timer = setInterval(() => moveSlot(1, true), 2200);
    renderPipeline();
  };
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
          .join("")}</div>`,
    ).join("");
    const remote = route.experts.filter((expert) => Math.floor(expert / 2) !== route.source).length;
    $("ep-note").textContent =
      `y = ${route.weights[0]}·E${route.experts[0]}(x) + ${route.weights[1]}·E${route.experts[1]}(x). ` +
      t(
        `本例有 ${remote} 个远端专家分支。落在同一目标 GPU 的 token 副本可打包传输，因此分支数不等于网络消息数。高亮专家处理当前 token，其余专家可以处理其他 token。`,
        `This route has ${remote} remote expert branches. Copies destined for the same GPU can be packed, so branch count is not network-message count. Highlighted experts handle this token; other experts can serve other tokens.`,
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
  ["pipe-p", "pipe-m"].forEach((id) =>
    $(id).addEventListener("change", () => {
      $("pipe-slot").value = 0;
      moveSlot(0);
    }),
  );
  $("pipe-slot").addEventListener("input", () => moveSlot(0));
  $("ep-token").addEventListener("change", renderExperts);
  function render() {
    renderMesh();
    renderPipeline();
    renderExperts();
  }
  document.addEventListener("kv-languagechange", render);
  render();
})();
