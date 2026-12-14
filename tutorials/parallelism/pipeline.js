(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const t = window.KVI18n?.t ?? ((zh, en) => en);
  const C = window.ParallelismCompute;
  let timer;
  function renderPipeline() {
    const c = C.pipeline(Number($("pipe-p").value), Number($("pipe-m").value), $("pipe-mode").value);
    const slider = $("pipe-slot");
    slider.max = c.slots - 1;
    const current = Number(slider.value);
    const backward = current >= c.cells[c.p - 1].indexOf("B1");
    const focus = backward ? "B1" : "F1";
    const active = c.cells.findIndex((row) => row[current] === focus);
    const last = c.p - 1;
    const layers = (i) => {
      const first = Math.floor((12 * i) / c.p) + 1,
        end = Math.floor((12 * (i + 1)) / c.p);
      return "Block " + first + (first === end ? "" : "–" + end);
    };
    if ($("stage-map")) {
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
    }
    $("prev-slot").disabled = current === 0;
    $("next-slot").disabled = current === c.slots - 1;
    $("prev-slot").ariaLabel = t("上一时隙", "Previous slot");
    $("next-slot").ariaLabel = t("下一时隙", "Next slot");
    $("play-pipe").textContent = timer ? t("暂停", "Pause") : current === c.slots - 1 ? t("重播", "Replay") : t("播放", "Play");
    const grid = $("pipe-svg");
    grid.innerHTML =
      "<table><thead><tr><th>" +
      c.mode +
      "</th>" +
      c.cells[0].map((_, j) => '<th class="' + (j === current ? "now" : "") + '">' + (j + 1) + "</th>").join("") +
      "</tr></thead><tbody>" +
      c.cells
        .map(
          (row, i) =>
            "<tr><th>GPU " +
            i +
            "<br>" +
            ($("stage-map") ? layers(i) : "S" + (i + 1)) +
            "</th>" +
            row.map((v, j) => '<td class="' + (v?.[0] || "idle") + (j === current ? " now" : "") + '">' + (v || "·") + "</td>").join("") +
            "</tr>",
        )
        .join("") +
      "</tbody></table>";
    const col = grid.querySelector(".now");
    grid.scrollLeft = col.offsetLeft - grid.clientWidth / 2;
    let held = 0,
      peak = 0;
    for (const op of c.cells[0]) {
      if (op) held += op[0] === "F" ? 1 : -1;
      peak = Math.max(peak, held);
    }
    const total = c.slots * c.p;
    const empty = total - 2 * c.p * c.m;
    $("pipe-count").textContent =
      t("空闲格 ", "Idle cells ") + empty + " / " + total + t(" · 第一段最多保存的微批次数 ", " · Peak microbatches held by stage 1 ") + peak;
    const idle = (100 * c.idle).toFixed(1) + "%";
    $("pipe-stats").textContent =
      t("时隙 ", "Slot ") +
      (current + 1) +
      "/" +
      c.slots +
      t(" · F 前向 ↓ · B 反向 ↑ · 点表示等待 · 理想空闲率 ", " · F forward ↓ · B backward ↑ · dots mark idle slots · ideal idle ") +
      idle;
    slider.setAttribute("aria-valuetext", $("pipe-stats").textContent + " " + ($("pipe-trace")?.textContent ?? ""));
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
    timer = setInterval(() => moveSlot(1, true), 1100);
    renderPipeline();
  };
  ["pipe-p", "pipe-m", "pipe-mode"].forEach((id) =>
    $(id).addEventListener("change", () => {
      $("pipe-slot").value = 0;
      moveSlot(0);
    }),
  );
  $("pipe-slot").addEventListener("input", () => moveSlot(0));
  document.addEventListener("kv-languagechange", renderPipeline);
  renderPipeline();
})();
