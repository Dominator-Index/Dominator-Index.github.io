document.addEventListener("DOMContentLoaded", () => {
  const slider = document.getElementById("angle");
  const fresco = !!document.getElementById("fresco");
  function draw() {
    const deg = Number(slider.value);
    const a = (deg * Math.PI) / 180;
    const x = Math.cos(a),
      y = Math.sin(a);
    const t = window.KVI18n.t;
    const green = "var(--accent)",
      purple = "var(--purple)";
    const arrow = (vx, vy, color) => {
      const length = Math.hypot(vx, vy);
      if (length < 1) return "";
      return `<g transform="translate(60 168) rotate(${(Math.atan2(-vy, vx) * 180) / Math.PI})" stroke="${color}" stroke-width="4" fill="${color}"><path d="M0 0 H${length}"/><path d="M${length} 0 l-7 -4 v8 z"/></g>`;
    };
    let picture, caption;
    if (fresco) {
      const u = 136 * x,
        v = 136 * y;
      picture = `<path d="M20 168 H305 M${60 + u} ${168 - v} H60" stroke="currentColor" stroke-dasharray="4 4"/>
      ${arrow(u, v, green)}${arrow(0, v, purple)}
      <text x="292" y="190">q</text><text x="228" y="52" style="fill:${green}">Δ</text>
      <text x="228" y="79" style="fill:${purple}">Δ′</text>
      <text x="253" y="52">1.00</text><text x="253" y="79">${y.toFixed(2)}</text>`;
      caption =
        t("输出变化", "Output change") + "  " + x.toFixed(3) + " → 0  ·  " + t("保留长度", "Length retained") + " " + (100 * y).toFixed(1) + "%";
    } else {
      const H = [1 + 8 * x * x, 8 * x * y, 8 * x * y, 1 + 8 * y * y];
      picture = `<g transform="translate(98 104) rotate(${-deg})" stroke="${green}" fill="none">
        ${[1, 2, 3].map((i) => `<ellipse rx="${9 * i}" ry="${27 * i}"/>`).join("")}
        <path d="M-45 0H45 M0 -88V88" stroke="${purple}"/></g>
        <path d="M6 104H190 M98 12V196" stroke="currentColor" stroke-dasharray="4 4"/>
        <text x="260" y="43" text-anchor="middle">H</text>
        ${H.map((n, i) => `<g transform="translate(${204 + (i % 2) * 57} ${52 + Math.floor(i / 2) * 54})"><rect width="54" height="51" rx="5" fill="#08776d" opacity="${0.08 + n * 0.09}"/><text x="27" y="31" text-anchor="middle" style="fill:${n > 5 ? "white" : "#162f44"}">${n.toFixed(2)}</text></g>`).join("")}`;
      caption = t("非对角元素", "Off-diagonal entry") + " = " + H[1].toFixed(2) + "  ·  λ = 9, 1";
    }
    document.getElementById("drawing").innerHTML = `<svg viewBox="0 0 330 208" aria-hidden="true">${picture}</svg>`;
    document.getElementById("readout").textContent = deg + "° · " + caption;
  }
  slider.addEventListener("input", draw);
  document.addEventListener("kv-languagechange", draw);
  draw();
});
