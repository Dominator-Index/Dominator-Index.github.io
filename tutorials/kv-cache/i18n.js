(function () {
  "use strict";
  const normalize = (text) => text.replace(/\s+/g, " ").trim();
  const translations = window.KV_TRANSLATIONS;
  const bindings = [];
  let language = "zh";
  try {
    language = localStorage.getItem("kv-lab-language") === "en" ? "en" : "zh";
  } catch {
    /* The language switch also works without storage. */
  }
  const requested = new URL(location.href).searchParams.get("lang");
  if (requested === "en" || requested === "zh") language = requested;

  // Keep text-node references: switching never replaces controls, event listeners,
  // formula markup, input values, or open details elements.
  const walker = document.createTreeWalker(document.documentElement, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (node.parentElement.closest("script, style, noscript, [data-language-control]")) continue;
    const key = normalize(node.textContent);
    if (Object.hasOwn(translations, key)) {
      bindings.push({ node, original: node.textContent, english: translations[key] });
    }
  }
  document.querySelectorAll("*").forEach((node) => {
    if (node.closest("[data-language-control]")) return;
    ["aria-label", "title", "placeholder", "content"].forEach((attribute) => {
      const original = node.getAttribute(attribute);
      if (original && Object.hasOwn(translations, normalize(original))) {
        bindings.push({ node, attribute, original, english: translations[normalize(original)] });
      }
    });
  });

  function setLanguage(next, announce = false) {
    // Keep the same reading location despite different paragraph lengths.
    const anchor =
      announce && [...document.querySelectorAll(".hero, .chapter, .resource-card")].filter((node) => node.getBoundingClientRect().top <= 160).at(-1);
    const offset = anchor ? anchor.getBoundingClientRect().top : 0;
    const anchorId = anchor?.id;
    language = next === "en" ? "en" : "zh";
    document.documentElement.lang = language === "en" ? "en" : "zh-CN";
    bindings.forEach(({ node, attribute, original, english }) => {
      const value = language === "en" ? english : original;
      if (attribute) node.setAttribute(attribute, value);
      else node.textContent = language === "en" ? " " + value + " " : value;
    });
    document.querySelectorAll("[data-language]").forEach((button) => {
      const selected = button.dataset.language === language;
      button.setAttribute("aria-pressed", String(selected));
      button.classList.toggle("active", selected);
    });
    const pageTitle = language === "en" ? document.documentElement.dataset.titleEn : document.documentElement.dataset.titleZh;
    document.title = (pageTitle || (language === "en" ? "KV Cache Lab · Interactive tutorial" : "KV Cache Lab · 交互式教程")) + " · Zhuoli Ouyang";
    try {
      localStorage.setItem("kv-lab-language", language);
    } catch {
      /* Optional. */
    }
    if (announce) {
      const url = new URL(location.href);
      url.searchParams.set("lang", language);
      history.replaceState(null, "", url);
      document.dispatchEvent(new CustomEvent("kv-languagechange", { detail: language }));
      document.getElementById("language-status").textContent = language === "en" ? "Language changed to English" : "已切换为中文";
      requestAnimationFrame(() => {
        const current = anchorId ? document.getElementById(anchorId) : anchor;
        if (current) window.scrollBy({ top: current.getBoundingClientRect().top - offset, behavior: "instant" });
      });
    }
  }
  window.KVI18n = {
    t: (zh, en) => (language === "en" ? en : zh),
    get language() {
      return language;
    },
    setLanguage,
  };
  document.querySelectorAll("[data-language]").forEach((button) => {
    button.addEventListener("click", () => setLanguage(button.dataset.language, true));
  });
  setLanguage(language);
})();
