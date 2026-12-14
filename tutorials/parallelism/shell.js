(function () {
  "use strict";
  const $ = (id) => document.getElementById(id),
    t = window.KVI18n?.t ?? ((zh, en) => en);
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
    let active = document.querySelector(".chapter").id;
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
    { passive: true },
  );
  addEventListener("resize", progress);
  render();
})();
