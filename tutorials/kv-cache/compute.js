/* Deterministic teaching calculations, shared by the page and Node validation. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.KVLab = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";
  function kvBytes({ batch, layers, length, heads, dim, bits, overhead = 0 }) {
    const factors = [batch, layers, length, heads, dim, bits];
    if (factors.some((x) => !Number.isFinite(x) || x <= 0) || !Number.isFinite(overhead) || overhead < 0)
      throw new RangeError("Invalid memory parameters");
    const payload = (2 * batch * layers * length * heads * dim * bits) / 8;
    return { payload, total: payload * (1 + overhead / 100), perToken: payload / length };
  }
  function decodeStats(step, cached, prompt = 4) {
    const length = prompt + step;
    return {
      length,
      positions: cached && step > 0 ? 1 : length,
      vectors: cached ? 2 * length : 0,
      pairs: cached && step > 0 ? length : (length * (length + 1)) / 2,
    };
  }
  function quantize(matrix, bits, axis) {
    const n = matrix.length,
      m = matrix[0].length,
      levels = 2 ** bits - 1;
    const out = matrix.map((row) => row.slice());
    const groups =
      axis === "channel"
        ? Array.from({ length: m }, (_, c) => Array.from({ length: n }, (_, r) => [r, c]))
        : axis === "token"
          ? Array.from({ length: n }, (_, r) => Array.from({ length: m }, (_, c) => [r, c]))
          : [matrix.flatMap((row, r) => row.map((_, c) => [r, c]))];
    groups.forEach((group) => {
      const values = group.map(([r, c]) => matrix[r][c]);
      const lo = Math.min(...values),
        hi = Math.max(...values),
        scale = (hi - lo) / levels;
      group.forEach(([r, c]) => {
        out[r][c] = scale === 0 ? lo : lo + Math.max(0, Math.min(levels, Math.round((matrix[r][c] - lo) / scale))) * scale;
      });
    });
    const mse = matrix.flatMap((row, r) => row.map((x, c) => (x - out[r][c]) ** 2)).reduce((a, b) => a + b, 0) / (n * m);
    return { matrix: out, mse, groups: groups.length };
  }
  function toyKeys(outlier) {
    return Array.from({ length: 8 }, (_, r) =>
      Array.from({ length: 8 }, (_, c) =>
        c === 0 && outlier ? 11 + 1.1 * Math.sin(r * 1.7) : 1.8 * Math.sin((r + 1) * (c + 1) * 0.73) + 0.2 * Math.cos(c + r)
      )
    );
  }
  function attention(query, keys, values) {
    const scores = keys.map((key) => key.reduce((s, x, i) => s + x * query[i], 0) / Math.sqrt(query.length));
    const max = Math.max(...scores),
      exps = scores.map((x) => Math.exp(x - max)),
      total = exps.reduce((a, b) => a + b, 0);
    return values[0].map((_, c) => values.reduce((s, row, r) => s + (row[c] * exps[r]) / total, 0));
  }
  function attentionError(keys, reconstructed) {
    const query = [0.35, 0.8, -0.7, 0.5, -0.3, 0.9, 0.2, -0.6];
    const values = Array.from({ length: 8 }, (_, r) => Array.from({ length: 4 }, (_, c) => Math.sin((r + 1) * (c + 1) * 0.4) + 0.3));
    const exact = attention(query, keys, values),
      approximate = attention(query, reconstructed, values);
    return Math.sqrt(
      exact.reduce((s, x, i) => s + (x - approximate[i]) ** 2, 0) /
        Math.max(
          1e-20,
          exact.reduce((s, x) => s + x * x, 0)
        )
    );
  }
  function regionShares(logits, membership) {
    if (
      !logits.length ||
      logits.length !== membership.length ||
      logits.some((x) => !Number.isFinite(x)) ||
      membership.some((g) => !Number.isInteger(g) || g < 0 || g >= logits.length)
    )
      throw new RangeError("Invalid attention inputs");
    const maximum = Math.max(...logits),
      exponentials = logits.map((x) => Math.exp(x - maximum));
    const total = exponentials.reduce((sum, x) => sum + x, 0),
      weights = exponentials.map((x) => x / total);
    const shares = Array.from({ length: Math.max(...membership) + 1 }, () => 0);
    weights.forEach((weight, i) => {
      shares[membership[i]] += weight;
    });
    return { weights, shares };
  }
  function pageStats(lengths, block, capacity = 24) {
    const active = lengths.filter((x) => x > 0),
      used = active.reduce((a, b) => a + b, 0);
    const paged = active.reduce((a, n) => a + Math.ceil(n / block) * block, 0);
    return { used, contiguous: capacity * active.length, paged, contiguousWaste: capacity * active.length - used, pagedWaste: paged - used };
  }
  function commonPrefix(a, b) {
    const tokenize = (s) => (s.trim() ? s.trim().split(/\s+/) : []);
    const left = tokenize(a),
      right = tokenize(b);
    let count = 0;
    while (count < Math.min(left.length, right.length) && left[count] === right[count]) count++;
    return { left, right, count };
  }
  const phases = ["确认约束", "调用工具", "分析结果", "回看约束", "生成回答"];
  const regionNames = ["用户约束", "工具规范", "检索片段", "工具返回", "中间计划", "校验记录"];
  const demand = [
    [0.95, 0.85, 0.55, 0.3, 0.18, 0.14],
    [0.15, 0.5, 0.92, 0.8, 0.4, 0.2],
    [0.12, 0.22, 0.3, 0.95, 0.89, 0.5],
    [0.9, 0.75, 0.2, 0.3, 0.55, 0.8],
    [0.95, 0.2, 0.2, 0.45, 0.88, 0.85],
  ];
  const risk = [
    [0.9, 0.25, 0.8, 0.2, 0.7, 0.3],
    [0.75, 0.4, 0.85, 0.6, 0.3, 0.9],
    [0.8, 0.2, 0.6, 0.15, 0.85, 0.7],
    [0.95, 0.8, 0.2, 0.4, 0.65, 0.75],
    [0.9, 0.2, 0.4, 0.45, 0.8, 0.5],
  ];
  function allocation(phase, budget, policy = "joint") {
    const regions = regionNames.map((name, id) => ({
      id,
      name,
      pi: demand[phase][id],
      risk: risk[phase][id],
      score: policy === "demand" ? demand[phase][id] : policy === "risk" ? risk[phase][id] : demand[phase][id] * risk[phase][id],
    }));
    const selected = [...regions]
      .sort((a, b) => b.score - a.score || a.id - b.id)
      .slice(0, budget)
      .map((r) => r.id);
    return {
      regions: regions.map((r) => ({ ...r, hot: selected.includes(r.id) })),
      selected,
      gpuRatio: (6 * 4 + budget * 4) / (6 * 16),
      hostRatio: (6 * 4) / (6 * 16),
    };
  }
  return { kvBytes, decodeStats, quantize, toyKeys, attention, attentionError, regionShares, pageStats, commonPrefix, allocation, phases };
});
