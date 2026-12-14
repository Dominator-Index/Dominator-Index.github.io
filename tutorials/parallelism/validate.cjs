const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const C = require("./compute.js");

for (const pp of [1, 2, 4])
  for (const tp of [1, 2, 4]) {
    const c = C.mesh(pp, tp);
    assert.equal(c.dp * pp * tp, 16);
    assert.equal(new Set(c.ranks.map((r) => `${r.d}/${r.p}/${r.t}`)).size, 16);
    for (const rank of c.ranks)
      for (const kind of ["TP", "PP", "DP"]) {
        const members = C.group(c, rank.rank, kind);
        assert.equal(members.length, c[kind.toLowerCase()]);
        assert(members.includes(rank.rank));
        for (const member of members) assert.deepEqual(C.group(c, member, kind), members);
      }
    // Every tensor shard of every stage has exactly one copy per data replica.
    for (let p = 0; p < pp; p++) for (let t = 0; t < tp; t++) assert.equal(c.ranks.filter((r) => r.p === p && r.t === t).length, c.dp);
  }
for (const p of [2, 4, 8])
  for (const m of [1, 2, 4, 8, 16]) {
    for (const mode of ["GPipe", "1F1B"]) {
      const c = C.pipeline(p, m, mode);
      assert.equal(c.slots, 2 * (m + p - 1));
      assert.equal(c.cells.flat().filter((v) => v !== null).length, 2 * p * m);
      for (let stage = 0; stage < p; stage++)
        for (let micro = 0; micro < m; micro++) {
          const f = "F" + (micro + 1),
            b = "B" + (micro + 1);
          const start = c.cells[stage].indexOf(f),
            end = c.cells[stage].indexOf(b);
          assert(start >= 0 && end > start);
          if (mode === "GPipe") assert(end >= c.slots / 2);
          if (stage > 0) assert(c.cells[stage - 1].indexOf(f) < start);
          if (stage < p - 1) assert(c.cells[stage + 1].indexOf(b) < end);
        }
      c.cells.forEach((row, stage) => {
        let live = 0,
          peak = 0;
        for (const op of row) {
          if (op) live += op.startsWith("F") ? 1 : -1;
          peak = Math.max(peak, live);
        }
        assert.equal(peak, mode === "GPipe" ? m : Math.min(p - stage, m));
      });
      assert(Math.abs(c.idle - c.cells.flat().filter((v) => v === null).length / (p * c.slots)) < 1e-12);
    }
  }
assert.equal(C.pipeline(4, 1).idle, 0.75);
assert(C.pipeline(4, 16).idle < C.pipeline(4, 4).idle);
for (const route of C.routes) {
  assert.equal(new Set(route.experts).size, 2);
  assert(route.experts.every((e) => Number.isInteger(e) && e >= 0 && e < 8));
  assert(Math.abs(route.weights.reduce((a, b) => a + b, 0) - 1) < 1e-12);
}

const html = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
assert.equal(new Set(ids).size, ids.length, "Duplicate IDs");
assert.equal(ids.filter((id) => /^ref-\d+$/.test(id)).length, 11);
assert.equal((html.match(/class="chapter"/g) || []).length, 9);
const siteRoot = path.resolve(__dirname, "../..");
const routes = new Set(["/"]);
for (const entry of fs.readdirSync(path.join(siteRoot, "_pages"))) {
  const page = fs.readFileSync(path.join(siteRoot, "_pages", entry), "utf8");
  const route = page.match(/^permalink:\s*(\S+)/m);
  if (route) routes.add(route[1]);
}
for (const entry of fs.readdirSync(path.join(siteRoot, "_training"))) {
  const page = fs.readFileSync(path.join(siteRoot, "_training", entry), "utf8");
  routes.add(page.match(/^permalink: (.+)$/m)[1]);
}
for (const match of html.matchAll(/(?:src|href)="([^"]+)"/g)) {
  const url = match[1];
  if (url.startsWith("#")) assert(ids.includes(url.slice(1)), `Missing anchor ${url}`);
  else if (!/^https?:/.test(url)) {
    const pathname = new URL(url, "https://example.com/tutorials/parallelism/").pathname;
    assert(routes.has(pathname) || fs.existsSync(path.join(siteRoot, pathname)), `Missing asset or page ${url}`);
  }
}
const sandbox = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "translations.js"), "utf8"), sandbox);
const entries = Object.entries(sandbox.window.KV_TRANSLATIONS);
assert(entries.length > 100);
for (const [zh, en] of entries) {
  assert.equal(typeof en, "string");
  assert(en.trim().length > 0);
  assert(!/[\u3400-\u9fff]/.test(en), `Untranslated English: ${zh}`);
}
console.log(
  "PASS: GPU group partitions, pipeline dependencies and idle fractions, top-2 routes, local assets, anchors, and English translation entries.",
);
