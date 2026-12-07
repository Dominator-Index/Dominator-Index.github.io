const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const K = require("./compute.js");
const example = { batch: 1, layers: 32, length: 8192, heads: 8, dim: 128, bits: 16 };
assert.equal(K.kvBytes(example).payload, 2 ** 30);
assert.equal(K.kvBytes({ ...example, heads: 32 }).payload, 4 * 2 ** 30);
assert.equal(K.kvBytes({ ...example, heads: 1 }).payload, 2 ** 27);
assert.equal(K.kvBytes({ ...example, bits: 4, batch: 4 }).payload, 2 ** 30);
assert.equal(K.kvBytes({ ...example, overhead: 25 }).total, 1.25 * 2 ** 30);
assert.throws(() => K.kvBytes({ ...example, batch: 0 }), RangeError);
assert.equal(K.decodeStats(0, true).pairs, 10);
assert.equal(K.decodeStats(8, true).pairs, 12);
assert.equal(K.decodeStats(8, false).pairs, 78);
assert.equal(K.decodeStats(8, false).vectors, 0);
assert.equal(K.pageStats([7, 13, 5, 18], 4).pagedWaste, 9);
assert.equal(K.pageStats([7, 13, 5, 18], 4).contiguousWaste, 53);
assert.equal(K.pageStats([7, 0, 5, 18], 4).pagedWaste, 6);
assert.equal(K.commonPrefix("a b c d", "a b X d").count, 2);
assert.equal(K.commonPrefix("", "a").count, 0);
assert.equal(K.commonPrefix(" a   b ", "a b").count, 2);
const keys = K.toyKeys(true);
assert(K.quantize(keys, 4, "channel").mse < K.quantize(keys, 4, "token").mse);
assert(K.quantize(keys, 8, "channel").mse < K.quantize(keys, 2, "channel").mse);
assert.equal(
  K.quantize(
    [
      [2, 2],
      [2, 2],
    ],
    2,
    "tensor"
  ).mse,
  0
);
assert.deepEqual(K.attention([1, 0], [[1, 0]], [[3, 4]]), [3, 4]);
assert.equal(K.attentionError(keys, keys), 0);
const shares = K.regionShares([1, 2, 2, 3, 5, 7].map(Math.log), [0, 0, 1, 1, 2, 2]);
[0.15, 0.25, 0.6].forEach((expected, i) => assert(Math.abs(shares.shares[i] - expected) < 1e-12));
assert(Math.abs(shares.weights.reduce((a, b) => a + b, 0) - 1) < 1e-12);
const shiftedShares = K.regionShares(
  [1, 2, 2, 3, 5, 7].map((x) => Math.log(x) + 1000),
  [0, 0, 1, 1, 2, 2]
);
shares.shares.forEach((expected, i) => assert(Math.abs(shiftedShares.shares[i] - expected) < 1e-12));
const unequal = K.regionShares(Array(10).fill(0), [0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
[0.2, 0.4, 0.4].forEach((expected, i) => assert(Math.abs(unequal.shares[i] - expected) < 1e-12));
assert.throws(() => K.regionShares([], []), RangeError);
assert.throws(() => K.regionShares([0, 1], [0]), RangeError);
for (let phase = 0; phase < 5; phase++) {
  for (const budget of [1, 2, 3, 6]) {
    for (const policy of ["joint", "demand", "risk"]) {
      const r = K.allocation(phase, budget, policy);
      assert.equal(r.selected.length, budget);
      assert.equal(new Set(r.selected).size, budget);
      assert.equal(r.regions.filter((x) => x.hot).length, budget);
      assert(r.gpuRatio >= 0.25 && r.gpuRatio <= 0.5);
    }
  }
}
assert(K.allocation(0, 2).selected.includes(0));
assert(!K.allocation(2, 2).selected.includes(0));
assert(K.allocation(3, 2).selected.includes(0));
const context = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "resources.js"), "utf8"), context);
const resources = context.window.KV_RESOURCES;
assert.equal(resources.filter((r) => r.kind === "paper").length, 22);
assert.equal(resources.filter((r) => r.kind === "web").length, 11);
assert.equal(new Set(resources.map((r) => r.id)).size, 33);
const bib = fs.readFileSync(path.join(__dirname, "references.bib"), "utf8");
const references = fs.readFileSync(path.join(__dirname, "references.md"), "utf8");
for (const resource of resources) {
  for (const key of ["authors", "whyEn", "note", "noteEn", "sourceUrl", "accessed"]) {
    assert(resource[key], `${resource.id}: missing ${key}`);
  }
  if (resource.kind === "paper") assert(resource.questionEn, `${resource.id}: missing English reading question`);
  assert(new URL(resource.sourceUrl).protocol === "https:");
  assert(bib.includes("{KVLab" + resource.id + ","), "Missing BibTeX entry " + resource.id);
  assert(references.includes("## [" + resource.id + "]"), "Missing reference " + resource.id);
}
assert.equal([...bib.matchAll(/^@/gm)].length, 33);
assert(bib.includes("@unpublished{KVLabP11,"), "DynamicKV must not be represented as an accepted conference paper");
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "translations.js"), "utf8"), context);
assert(Object.values(context.window.KV_TRANSLATIONS).every((value) => typeof value === "string" && value.trim()));
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "prefill-translations.js"), "utf8"), context);
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "attention-share-translations.js"), "utf8"), context);
assert(Object.values(context.window.KV_TRANSLATIONS).every((value) => typeof value === "string" && value.trim()));
for (const filename of ["index.html", "prefill.html", "attention-share.html"]) {
  const html = fs.readFileSync(path.join(__dirname, filename), "utf8");
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((x) => x[1]);
  assert.equal(new Set(ids).size, ids.length, "Duplicate HTML IDs in " + filename);
  for (const [, id] of html.matchAll(/href="#ref-([PW]\d{2})"/g))
    assert(
      resources.some((r) => r.id === id),
      "Missing citation " + id
    );
  for (const [, href] of html.matchAll(/(?:href|src)="([^"]+)"/g)) {
    if (/^https?:\/\//.test(href)) continue;
    const target = href.split(/[?#]/)[0];
    if (target && !target.endsWith("/")) assert(fs.existsSync(path.resolve(__dirname, target)), "Missing asset " + target);
  }
}
console.log("PASS: memory units, causal work counts, paging, quantization, reversible allocation, references and local assets.");
