(function () {
  "use strict";
  const states = new WeakMap();
  const t = (...args) => window.KVI18n.t(...args);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const symbol = (name, ...indices) => `${name}<sub>${indices.join(",")}</sub>`;
  function details(host, state) {
    const row = state.row + 1,
      col = state.col + 1,
      masked = col > row;
    const q = symbol("q", row),
      k = symbol("k", col),
      score = symbol("s", row, col),
      weight = symbol("α", row, col);
    const status = masked
      ? t("因果 mask", "Causal mask")
      : {
          visible: t("本次 forward 计算", "Computed in this forward"),
          recomputed: t("本次 forward 计算", "Computed in this forward"),
          inactive: t("先前位置的行", "Earlier-position row"),
          pending: t("等待 forward", "Awaiting a forward pass"),
        }[state.options.rowState(state.row)];
    host.querySelectorAll("[data-am-row]").forEach((button) => {
      const selected = Number(button.dataset.amRow) === state.row && Number(button.dataset.amCol) === state.col;
      button.classList.toggle("am-selected", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
    host.querySelector(".am-detail").innerHTML = `
      <div class="am-detail-heading"><strong>${t(
        `格子 (${row}, ${col})：q${row} → k${col}`,
        `Cell (${row}, ${col}): q${row} → k${col}`
      )}</strong><span>${status}</span></div>
      <div class="am-equation"><span class="am-step">1 · Score</span><span>${score} = ${
        masked ? "−∞" : `${q}<sup>⊤</sup>${k} / √d<sub>k</sub>`
      }</span></div>
      <div class="am-equation"><span class="am-step">2 · ${t("注意力权重", "Attention weight")}</span><span>${weight} = ${
        masked ? "0" : `exp(${score}) / ∑<sub>r=1…${row}</sub> exp(${symbol("s", row, "r")})`
      }</span></div>
      <div class="am-equation"><span class="am-step">3 · ${t("该行输出", "Row output")}</span><span>${symbol(
        "o",
        row
      )} = ∑<sub>r=1…${row}</sub> ${symbol("α", row, "r")}${symbol("v", "r")}</span></div>
      <p>${
        masked
          ? t(
              `第 ${col} 个位置在第 ${row} 个位置之后，mask 将该项 score 设为 −∞，对应权重为 0。`,
              `Position ${col} comes after position ${row}, so the mask sets this score to −∞ and its weight to 0.`
            )
          : t(
              `固定 q${row}，对 k₁ 到 k${row} 的全部 score 做一次 softmax。这一行可见位置的 α 合计为 1。`,
              `With q${row} fixed, apply softmax across the scores for k₁ through k${row}. The visible α weights in this row sum to 1.`
            )
      }</p>`;
  }
  function draw(host, state) {
    const { size } = state.options;
    host.innerHTML = `<div class="am-toolbar"><label>${t("格子标注", "Cell labels")} <select data-am-mode aria-label="${t(
      "选择 score 或注意力权重标注",
      "Choose score or attention weight labels"
    )}"><option value="score">Score · sₜ,ⱼ</option><option value="weight">${t("权重", "Weight")} · αₜ,ⱼ</option></select></label></div>
      <p class="am-guide">${t(
        "行：Query qₜ · 列：Key kⱼ。点击格子查看公式。",
        "Rows: Query qₜ · Columns: Key kⱼ. Click a cell to inspect its formulas."
      )}</p>
      <div class="am-scroll" role="region" tabindex="0" aria-label="${t(
        "可横向滚动的因果 attention 矩阵",
        "Horizontally scrollable causal attention matrix"
      )}"><table class="am-table"><thead><tr><th scope="col">q ↓ k →</th>${Array.from(
        { length: size },
        (_, j) => `<th scope="col">${symbol("k", j + 1)}</th>`
      ).join("")}</tr></thead><tbody>${Array.from(
        { length: size },
        (_, i) =>
          `<tr><th scope="row">${symbol("q", i + 1)}</th>${Array.from({ length: size }, (_, j) => {
            const masked = j > i,
              kind = masked ? "masked" : state.options.rowState(i);
            const label =
              state.mode === "weight"
                ? masked
                  ? "0"
                  : symbol("α", i + 1, j + 1)
                : masked
                  ? "−∞"
                  : `${symbol("q", i + 1)}<sup>⊤</sup>${symbol("k", j + 1)}<small>/ √d<sub>k</sub></small>`;
            const accessible = masked
              ? t(
                  `第 ${i + 1} 行，第 ${j + 1} 列，因果 mask，score 为负无穷，α 为 0`,
                  `Row ${i + 1}, column ${j + 1}, causal mask: score is negative infinity, α is 0`
                )
              : t(
                  `第 ${i + 1} 行，第 ${j + 1} 列：s 等于 q${i + 1} 转置乘 k${j + 1} 除以根号 d_k，沿行 softmax 后得到 α${i + 1},${j + 1}`,
                  `Row ${i + 1}, column ${j + 1}: s is q${i + 1} transpose times k${j + 1} divided by square root of d_k; row-wise softmax gives α${
                    i + 1
                  },${j + 1}`
                );
            return `<td><button type="button" class="attention-cell am-cell ${kind}" data-am-row="${i}" data-am-col="${j}" aria-label="${esc(
              accessible
            )}">${label}</button></td>`;
          }).join("")}</tr>`
      ).join("")}</tbody></table></div>
      <p class="am-guide">${t(
        "t 是 Query 的位置，j 是 Key 的位置，dₖ 是 Query/Key 的向量维度。对角线 qₜ⊤kₜ 对应当前位置看自己。颜色表示计算范围，格内展示公式符号。",
        "t indexes the Query position, j indexes the Key position, and dₖ is the Query/Key vector dimension. Diagonal qₜ⊤kₜ pairs a position with itself. Colors mark computation scope; cells display symbolic formulas."
      )}</p>
      <div class="am-detail" aria-live="polite"></div>
      <p class="am-reference">${t(
        "定义见",
        "Definition:"
      )} <a href="#ref-P01">[P01] Attention Is All You Need</a> · <a href="index.html#attention-share">${t(
        "α 如何汇总为 Attention share →",
        "From α to attention share →"
      )}</a></p>`;
    host.querySelector("[data-am-mode]").value = state.mode;
    details(host, state);
  }
  function render(host, options) {
    let state = states.get(host);
    if (!state) {
      state = { mode: "score", row: options.size - 1, col: 0 };
      states.set(host, state);
      host.addEventListener("change", (event) => {
        if (!event.target.matches("[data-am-mode]")) return;
        state.mode = event.target.value;
        draw(host, state);
        host.querySelector("[data-am-mode]").focus({ preventScroll: true });
      });
      host.addEventListener("click", (event) => {
        const button = event.target.closest("[data-am-row]");
        if (!button) return;
        state.row = Number(button.dataset.amRow);
        state.col = Number(button.dataset.amCol);
        details(host, state);
      });
    }
    if (state.options?.size !== options.size || state.options?.stageKey !== options.stageKey) {
      state.row = options.size - 1;
      state.col = 0;
    }
    state.options = options;
    draw(host, state);
  }
  window.KVAttentionMatrix = { render };
})();
