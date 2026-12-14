(function () {
  "use strict";
  const $ = (id) => document.getElementById(id),
    t = window.KVI18n.t,
    K = window.KVLab;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const colors = ["#008477", "#366ec5", "#8751bc"],
    membership = [0, 0, 1, 1, 2, 2];
  const names = [
    ["任务约束", "Instructions"],
    ["检索片段", "Retrieved context"],
    ["工具结果", "Tool results"],
  ];
  const tokenLabels = [
    ["[指令]", "[Inst]"],
    ["[格式]", "[Fmt]"],
    ["[文档A]", "[DocA]"],
    ["[数据B]", "[DataB]"],
    ["[函数名]", "[Tool]"],
    ["[返回值]", "[Output]"],
  ];
  const tokenLabel = (i) => t(...tokenLabels[i]);
  const stages = [
    ["读取目标", "Read the task"],
    ["查找信息", "Find information"],
    ["分析工具返回", "Inspect tool results"],
    ["继续计算", "Continue computing"],
    ["核对证据", "Check evidence"],
    ["回看约束", "Revisit constraints"],
    ["组织答案", "Organize the answer"],
    ["确认回答", "Finalize the answer"],
  ];
  const initial = [
    [45, 25, 10, 10, 5, 5],
    [20, 20, 15, 25, 10, 10],
    [5, 10, 10, 15, 25, 35],
    [4, 6, 8, 12, 30, 40],
    [5, 10, 10, 15, 30, 30],
    [20, 20, 15, 20, 10, 15],
    [35, 30, 10, 10, 5, 10],
    [40, 30, 5, 10, 5, 10],
  ];
  let history = initial.map((row) => row.map(Math.log)),
    step = 2,
    region = 0;
  let theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  try {
    theme = JSON.parse(localStorage.getItem("kv-lab-theme")) || theme;
  } catch {
    /* Optional storage. */
  }
  const percentage = (value) => (100 * value).toFixed(1) + "%";
  const regionName = (r) => "R" + (r + 1) + " " + t(...names[r]);
  const current = () => K.regionShares(history[step], membership);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  function diagramSVG(mobile = matchMedia("(max-width: 600px)").matches) {
    const { weights, shares } = current(),
      ink = css("--ink"),
      surface = css("--surface"),
      muted = css("--muted");
    const width = mobile ? 360 : 720,
      height = mobile ? 555 : 355;
    const description = t(
      `当前 Query 的注意力分给 6 个 token，汇总为 R1 ${percentage(shares[0])}、R2 ${percentage(shares[1])}、R3 ${percentage(shares[2])}。`,
      `The current Query distributes attention across six tokens: R1 ${percentage(shares[0])}, R2 ${percentage(shares[1])}, R3 ${percentage(
        shares[2]
      )}.`
    );
    let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="share-svg-title share-svg-description" font-family="system-ui, sans-serif"><title id="share-svg-title">${esc(
      t("Attention share：从 token 到 region", "Attention share: tokens to regions")
    )}</title><desc id="share-svg-description">${esc(description)}</desc><rect width="100%" height="100%" fill="${surface}"/><defs>`;
    colors.forEach((c, i) => {
      svg += `<marker id="share-arrow-${i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 Z" fill="${c}"/></marker>`;
    });
    svg += "</defs>";
    const qx = mobile ? 90 : 260,
      qy = 12,
      qw = mobile ? 180 : 200;
    for (let i = 0; i < 6; i++) {
      const r = membership[i],
        x = mobile ? (i % 2 ? 250 : 110) : [75, 185, 305, 415, 535, 645][i],
        y = mobile ? 125 + r * 150 : 170;
      const path = mobile
        ? i % 2
          ? `M270,38 H${328 + r * 10} V${y} H298`
          : `M90,38 H${32 - r * 10} V${y} H62`
        : `M360,66 C360,105 ${x},100 ${x},137`;
      svg += `<path d="${path}" fill="none" stroke="${colors[r]}" stroke-width="${
        1.2 + weights[i] * 12
      }" stroke-opacity="0.8" marker-end="url(#share-arrow-${r})"/>`;
      const cy = mobile ? y + 49 : 266,
        center = mobile ? 180 : [130, 360, 590][r];
      svg += `<path d="M${x},${y + 32} Q${x},${cy - 8} ${center},${cy}" fill="none" stroke="${colors[r]}" stroke-width="1.5"/>`;
      svg += `<rect x="${x - 47}" y="${y - 32}" width="94" height="64" rx="9" fill="${surface}" stroke="${
        colors[r]
      }" stroke-width="1.4"/><text x="${x}" y="${y - 7}" text-anchor="middle" fill="${ink}" font-size="18" font-weight="600">x${
        i + 1
      }<tspan font-size="11"> ${esc(tokenLabel(i))}</tspan></text><text x="${x}" y="${y + 18}" text-anchor="middle" fill="${
        colors[r]
      }" font-size="18">${percentage(weights[i])}</text>`;
    }
    svg += `<rect x="${qx}" y="${qy}" width="${qw}" height="54" rx="10" fill="${surface}" stroke="${ink}" stroke-width="1.3"/><text x="${
      qx + qw / 2
    }" y="${qy + 33}" text-anchor="middle" fill="${ink}" font-size="19" font-weight="600">${esc(t("当前 Query qₜ", "Current Query qₜ"))}</text>`;
    shares.forEach((share, r) => {
      const x = mobile ? 180 : [130, 360, 590][r],
        y = mobile ? 174 + r * 150 : 266,
        w = mobile ? 210 : 205;
      svg += `<rect x="${x - w / 2}" y="${y}" width="${w}" height="57" rx="9" fill="${surface}" stroke="${colors[r]}" stroke-width="${
        r === region ? 2.5 : 1.2
      }"/><text x="${x}" y="${y + 21}" text-anchor="middle" fill="${ink}" font-size="14">${esc(regionName(r))}</text><text x="${x}" y="${
        y + 45
      }" text-anchor="middle" fill="${colors[r]}" font-weight="700" font-size="22">${percentage(share)}</text>`;
    });
    svg += `<text x="${width / 2}" y="${height - 10}" text-anchor="middle" fill="${muted}" font-size="12">${esc(
      t("教学数据 · 单层单头 · 所有区域占比合计 100%", "Teaching data · One layer and head · Region shares total 100%")
    )}</text></svg>`;
    return svg;
  }
  function renderControls(rebuild = false) {
    if (rebuild || !$("share-controls").children.length) {
      $("share-controls").innerHTML = membership
        .map(
          (r, i) =>
            `<label class="share-control" style="--region-color:${colors[r]}"><span>x${i + 1} ${esc(tokenLabel(i))}</span><span>z${
              i + 1
            } <output id="share-z-${i}"></output></span><input type="range" min="-4" max="5" step="any" data-logit="${i}" aria-label="${esc(
              t(`token ${i + 1} ${tokenLabel(i)} 的匹配分数 z${i + 1}`, `Matching score z${i + 1} for token ${i + 1} ${tokenLabel(i)}`)
            )}"><small id="share-weight-${i}"></small></label>`
        )
        .join("");
    }
    const { weights } = current();
    membership.forEach((_, i) => {
      $("share-controls").querySelector(`[data-logit="${i}"]`).value = history[step][i];
      $("share-z-" + i).textContent = history[step][i].toFixed(2);
      $("share-weight-" + i).textContent = "α" + (i + 1) + " = " + percentage(weights[i]);
    });
  }
  function renderHeatmap() {
    const rows = history.map((scores) => K.regionShares(scores, membership).shares);
    let cells = `<span></span>` + rows.map((_, i) => `<span class="share-heat-heading">t${i + 1}</span>`).join("");
    for (let r = 0; r < 3; r++) {
      cells += `<button class="share-row-label" data-region="${r}" style="color:${colors[r]}" aria-pressed="${r === region}">R${r + 1}</button>`;
      rows.forEach((shares, i) => {
        const a = shares[r],
          rgb = [Math.round(235 * (1 - a)), Math.round(244 + (127 - 244) * a), Math.round(243 + (115 - 243) * a)];
        cells += `<button data-step="${i}" data-region="${r}" class="share-heat-cell ${
          step === i && region === r ? "selected" : ""
        }" style="background:rgb(${rgb.join(",")});color:${a > 0.6 ? "white" : "#122e2b"}" aria-pressed="${
          step === i && region === r
        }" aria-label="${esc(regionName(r))}, t${i + 1}, ${percentage(a)}">${(a * 100).toFixed(1)}%</button>`;
      });
    }
    $("share-heatmap").innerHTML = `<div class="share-heat-grid">${cells}</div>`;
    const mobile = matchMedia("(max-width: 600px)").matches,
      width = mobile ? 360 : 720,
      height = 230,
      left = 42,
      right = 18,
      top = 35,
      bottom = 35;
    const xx = (i) => left + (i / 7) * (width - left - right),
      yy = (value) => height - bottom - value * (height - top - bottom);
    const ink = css("--ink"),
      line = css("--line"),
      col = colors[region],
      values = rows.map((shares) => shares[region]);
    let chart = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(
      t(`${regionName(region)} 随阶段变化的占比`, `${regionName(region)} share across stages`)
    )}" font-family="system-ui, sans-serif">`;
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      chart += `<line x1="${left}" y1="${yy(v)}" x2="${width - right}" y2="${yy(v)}" stroke="${line}"/><text x="${left - 8}" y="${
        yy(v) + 4
      }" text-anchor="end" font-size="11" fill="${ink}">${v * 100}%</text>`;
    });
    chart += `<polyline points="${values.map((v, i) => `${xx(i)},${yy(v)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2.5"/>`;
    values.forEach((v, i) => {
      chart += `<circle cx="${xx(i)}" cy="${yy(v)}" r="${i === step ? 6 : 3.5}" fill="${col}"/><text x="${xx(i)}" y="${
        height - 12
      }" text-anchor="middle" font-size="12" fill="${ink}">t${i + 1}</text>`;
    });
    chart += `<text x="${xx(step)}" y="${Math.max(17, yy(values[step]) - 13)}" text-anchor="${
      step === 0 ? "start" : step === 7 ? "end" : "middle"
    }" font-size="14" fill="${col}" font-weight="600">${percentage(values[step])}</text></svg>`;
    $("share-line").innerHTML = chart;
    $("share-timeline-note").textContent = t(
      `当前查看 ${regionName(region)}，t${step + 1} 的占比为 ${percentage(values[step])}。点击其他行可切换区域。拖动分数会修改选中阶段的教学数据。`,
      `Viewing ${regionName(region)}: ${percentage(values[step])} at t${
        step + 1
      }. Click another row to select a region. Moving a score slider edits the teaching data for the selected stage.`
    );
  }
  function renderVisuals() {
    const { weights, shares } = current();
    $("share-diagram").innerHTML = diagramSVG();
    $("share-bars").innerHTML = shares
      .map(
        (share, r) =>
          `<button class="share-bar-row ${r === region ? "active" : ""}" data-region="${r}" aria-pressed="${r === region}"><span>${esc(
            regionName(r)
          )}</span><span class="share-bar-track"><span style="width:${share * 100}%;background:${colors[r]}"></span></span><strong>${percentage(
            share
          )}</strong></button>`
      )
      .join("");
    const first = region * 2;
    $("share-explanation").textContent = t(
      `${regionName(region)}：${percentage(weights[first])} + ${percentage(weights[first + 1])} ≈ ${percentage(
        shares[region]
      )}。当前分母覆盖全部 6 个可见 token，三个区域的占比合计为 100%。`,
      `For ${regionName(region)}: ${percentage(weights[first])} + ${percentage(weights[first + 1])} ≈ ${percentage(
        shares[region]
      )}. The denominator covers all six visible tokens, so the three region shares total 100%.`
    );
    renderControls();
    renderHeatmap();
  }
  $("share-controls").addEventListener("input", (event) => {
    if (event.target.matches("[data-logit]")) {
      history[step][Number(event.target.dataset.logit)] = Number(event.target.value);
      renderVisuals();
    }
  });
  $("share-step").addEventListener("change", () => {
    step = Number($("share-step").value);
    renderVisuals();
  });
  $("share-reset").addEventListener("click", () => {
    history = initial.map((row) => row.map(Math.log));
    step = 2;
    region = 0;
    $("share-step").value = step;
    renderVisuals();
  });
  ["share-bars", "share-heatmap"].forEach((id) =>
    $(id).addEventListener("click", (event) => {
      const button = event.target.closest("[data-region]");
      if (!button) return;
      region = Number(button.dataset.region);
      if (button.dataset.step !== undefined) {
        step = Number(button.dataset.step);
        $("share-step").value = step;
      }
      renderVisuals();
    })
  );
  $("share-download").addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([diagramSVG(false)], { type: "image/svg+xml;charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `attention-share-t${step + 1}-${window.KVI18n.language}.svg`;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  function renderReferences() {
    $("share-references").innerHTML = ["P01", "P11", "W01"]
      .map((id) => {
        const r = window.KV_RESOURCES.find((item) => item.id === id);
        return `<article id="ref-${id}" class="resource-card"><div class="resource-meta"><span class="resource-id">${id}</span><span>${esc(
          r.venue
        )} · ${r.year || "n.d."}</span></div><h3><a href="${esc(r.sourceUrl)}" target="_blank" rel="noopener">${esc(
          r.title
        )}</a></h3><p class="reference-authors">${esc(r.authors)}</p><p>${esc(t(r.note, r.noteEn))}${
          r.kind === "web" ? ` · ${t("访问日期", "Accessed")} ${r.accessed}` : ""
        }</p><a href="index.html#ref-${id}">${t("主教程中的导读", "Reading guide in the main tutorial")} →</a></article>`;
      })
      .join("");
  }
  function renderTheme() {
    document.documentElement.dataset.theme = theme;
    $("theme-button").textContent = theme === "dark" ? t("浅色模式", "Light mode") : t("深色模式", "Dark mode");
  }
  if ($("attention-share")) {
    document.addEventListener("kv-languagechange", render);
    addEventListener("resize", renderVisuals);
    $("attention-share").addEventListener("toggle", renderVisuals);
    new MutationObserver(renderVisuals).observe(document.documentElement, {attributes:true, attributeFilter:["data-theme"]});
    render();
    return;
  }
  $("theme-button").addEventListener("click", () => {
    theme = theme === "dark" ? "light" : "dark";
    renderTheme();
    renderVisuals();
    try {
      localStorage.setItem("kv-lab-theme", JSON.stringify(theme));
    } catch {
      /* Optional. */
    }
  });
  $("print-button").addEventListener("click", () => window.print());
  function render() {
    if (!$("attention-share")) renderTheme();
    $("share-step").innerHTML = stages.map(([zh, en], i) => `<option value="${i}">t${i + 1} · ${t(zh, en)}</option>`).join("");
    $("share-step").value = step;
    renderControls(true);
    renderVisuals();
    if (!$("attention-share")) renderReferences();
  }
  document.addEventListener("kv-languagechange", render);
  render();
  function progress() {
    const max = document.documentElement.scrollHeight - innerHeight,
      v = max > 0 ? Math.min(100, Math.max(0, (100 * scrollY) / max)) : 0;
    $("progress-value").textContent = Math.round(v) + "%";
    $("progress-bar").style.width = v + "%";
    const scrollPadding = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
    let active = "intuition";
    document.querySelectorAll("#intuition, .chapter").forEach((s) => {
      const anchorOffset = scrollPadding + (parseFloat(getComputedStyle(s).scrollMarginTop) || 0);
      if (s.getBoundingClientRect().top <= Math.max(180, anchorOffset + 1)) active = s.id;
    });
    if (max > 0 && scrollY >= max - 2) active = "sources";
    document.querySelectorAll("#chapter-nav a").forEach((a) => {
      const on = a.hash === "#" + active;
      a.classList.toggle("active", on);
      if (on) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    });
  }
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
  addEventListener("resize", () => {
    renderVisuals();
    progress();
  });
  document.addEventListener("kv-languagechange", () => requestAnimationFrame(progress));
  progress();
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
  window.AttentionShareLab = { getState: () => ({ step, region, ...current() }), diagramSVG };
})();
