// Table 1 in thousandths of validation loss. Sync and async at 360M, then 135M.
// The last value is 360M with error feedback (Table 2).
(() => {
  const runs = [
    ["Muon", 2578, 2590, 2841, 2855, 2583],
    ["Adan", 2641, 2651, 2896, 2902, 2653],
    ["NorMuon", 2574, 2588, 2837, 2858, 2579],
    ["AdaMuon", 2579, 2596, 2845, 2867, 2588],
    ["SOAP", 2581, 2608, 2850, 2872, 2590],
    ["Lion", 2624, 2654, 2870, 2894, 2642],
    ["MARS-M", 2578, 2607, 2840, 2875],
    ["NAdam", 2651, 2694, 2896, 2936, 2703],
    ["MARS", 2615, 2897, 2874, 3343, 2657],
    ["AdamW", 2612, 2890, 2877, 3227, 2640],
  ];
  const el = (id) => document.getElementById(id);
  const t = window.KVI18n.t;
  const fmt = (x) => (x / 1000).toFixed(3);
  const opt = el("opt");
  runs.filter((r) => r.length === 6).forEach(([name]) => opt.add(new Option(name, name)));
  function render() {
    const i = el("size").value === "360M" ? 1 : 3;
    const limit = el("zoom").checked ? 50 : 500;
    el("loss-bars").innerHTML =
      runs
        .map((row) => {
          const a = row[i],
            b = row[i + 1],
            gap = b - a;
          if (gap >= limit) return "";
          return `<div class="delay-row"><b>${row[0]}</b><span>${fmt(a)} → ${fmt(b)}</span><strong>+${fmt(
            gap,
          )}</strong><div><i style="width:${(100 * gap) / limit}%"></i></div></div>`;
        })
        .join("") + `<small>0 — ${fmt(limit)} · ${t("验证损失增量", "Validation loss increase")}</small>`;
    const [, sync, asyncLoss, , , ef] = runs.find((row) => row[0] === opt.value);
    el("ef-result").innerHTML =
      [
        [t("同步", "Sync"), sync],
        [t("异步", "Async"), asyncLoss],
        [t("异步 + EF", "Async + EF"), ef],
      ]
        .map(([label, value]) => `<div>${label}<b>${fmt(value)}</b></div>`)
        .join("") +
      `<strong>${
        ef < asyncLoss
          ? t("反馈让验证损失下降", "EF lowers validation loss by")
          : t("反馈让验证损失上升", "EF raises validation loss by")
      } ${fmt(Math.abs(ef - asyncLoss))}</strong>`;
  }
  for (const id of ["size", "zoom", "opt"]) el(id).addEventListener("change", render);
  document.addEventListener("kv-languagechange", render);
  render();
})();
