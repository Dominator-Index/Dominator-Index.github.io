(() => {
  const body = document.getElementById("markdown-content");
  const nav = document.getElementById("chapter-nav");
  for (const heading of body.querySelectorAll(":scope > h2")) {
    const title = heading.textContent.trim();
    const number = title.match(/^(\d+)\.\s*/);
    const label = number ? number[1].padStart(2, "0") : "A";
    const section = document.createElement("section");
    section.className = "chapter";
    section.id = heading.id;
    heading.removeAttribute("id");
    heading.before(section);
    const header = document.createElement("div");
    header.className = "chapter-heading";
    const badge = document.createElement("span");
    badge.className = "chapter-number";
    badge.textContent = label;
    if (number) heading.firstChild.textContent = heading.firstChild.textContent.replace(/^\d+\.\s*/, "");
    header.append(badge, heading);
    section.append(header);
    while (section.nextSibling && section.nextSibling.nodeName !== "H2") section.append(section.nextSibling);
    const link = document.createElement("a");
    link.href = "#" + section.id;
    link.append(badge.cloneNode(true), heading.textContent.replace(/^Appendix: /, ""));
    link.firstChild.className = "";
    nav.append(link);
  }
  for (const table of body.querySelectorAll("table")) {
    const wrap = document.createElement("div");
    wrap.className = "diagram-scroll";
    table.before(wrap);
    wrap.append(table);
  }
  for (const img of body.querySelectorAll("figure picture")) {
    const link = document.createElement("a");
    link.href = img.querySelector("img").src;
    link.target = "_blank";
    link.rel = "noopener";
    link.setAttribute("aria-label", "Enlarge figure");
    img.before(link);
    link.append(img);
  }
})();
