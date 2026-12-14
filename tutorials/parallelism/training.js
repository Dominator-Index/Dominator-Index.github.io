(function () {
  "use strict";
  const $ = (id) => document.getElementById(id),
    t = window.KVI18n.t;
  function row(label, widths, caption) {
    const line = document.createElement("div");
    line.className = "strip";
    const bar = document.createElement("div");
    widths.forEach((width) => {
      const segment = document.createElement("i");
      segment.style.width = width + "%";
      bar.append(segment);
    });
    line.append(label, bar, caption);
    return line;
  }
  function memory() {
    const p = Number($("size").value),
      n = Number($("ranks").value);
    $("ledger").replaceChildren();
    ["DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3"].forEach((label, i) => {
      const parts = [2 / (i >= 3 ? n : 1), 2 / (i >= 2 ? n : 1), 12 / (i >= 1 ? n : 1)];
      const total = parts.reduce((a, b) => a + b) * p;
      $("ledger").append(
        row(
          label,
          parts.map((v) => (100 * v) / 16),
          total + " GB",
        ),
      );
    });
    const left = 80 - (16 * p) / n;
    $("budget").textContent = t(
      "ZeRO-3 每卡" + (left < 0 ? "还缺" : "剩余") + Math.abs(left) + " GB，未计激活与临时缓冲。",
      "ZeRO-3 leaves " + Math.abs(left) + " GB " + (left < 0 ? "over budget" : "free") + " per GPU before activations and buffers.",
    );
  }
  function schedule() {
    const index = Number($("micro").value),
      m = 2 ** index,
      slots = m + 3;
    $("count").value = m;
    $("micro").setAttribute("aria-valuetext", String(m));
    $("timeline").replaceChildren();
    for (let stage = 0; stage < 4; stage++) {
      const line = document.createElement("div");
      line.className = "track";
      line.style.gridTemplateColumns = "repeat(" + 2 * slots + ",1fr)";
      for (let j = 0; j < 2 * slots; j++) {
        const cell = document.createElement("i");
        const start = j < slots ? stage : slots + 3 - stage;
        if (j >= start && j < start + m) cell.className = j < slots ? "fwd" : "bwd";
        line.append(cell);
      }
      $("timeline").append(line);
    }
    const times = [91.2, 61.9, 52, 48.6, 58.8, 86.2],
      idle = [75.9, 71, 53, 53, 54, 61];
    $("stats").textContent =
      t("理想气泡 ", "Ideal bubble ") +
      (300 / slots).toFixed(1) +
      "% · " +
      t("实测空闲 ", "Measured idle ") +
      idle[index] +
      "% · " +
      times[index] +
      " ms";
    $("times").replaceChildren(
      ...times.map((ms, i) => {
        const line = row("m = " + 2 ** i, [ms], ms.toFixed(1) + " ms");
        line.classList.toggle("selected", i === index);
        return line;
      }),
    );
  }
  ["size", "ranks"].forEach((id) => $(id).addEventListener("change", memory));
  $("micro").addEventListener("input", schedule);
  document.addEventListener("kv-languagechange", schedule);
  document.addEventListener("kv-languagechange", memory);
  memory();
  schedule();
})();
