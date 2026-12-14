(function (root) {
  "use strict";
  function mesh(pp, tp) {
    if (![1, 2, 4].includes(pp) || ![1, 2, 4].includes(tp)) throw new RangeError("Unsupported mesh");
    const dp = 16 / (pp * tp);
    return {
      pp,
      tp,
      dp,
      ranks: Array.from({ length: 16 }, (_, rank) => ({
        rank,
        d: Math.floor(rank / (pp * tp)),
        p: Math.floor(rank / tp) % pp,
        t: rank % tp,
      })),
    };
  }
  function group(config, rank, kind) {
    const selected = config.ranks[rank];
    return config.ranks
      .filter((r) =>
        kind === "TP"
          ? r.d === selected.d && r.p === selected.p
          : kind === "PP"
            ? r.d === selected.d && r.t === selected.t
            : r.p === selected.p && r.t === selected.t,
      )
      .map((r) => r.rank);
  }
  function pipeline(p, m, mode = "GPipe") {
    const half = m + p - 1,
      slots = 2 * half;
    const cells = Array.from({ length: p }, () => Array(slots).fill(null));
    // Stage-local order. Each pass also waits for the adjacent stage to finish.
    const queues = cells.map((_, stage) => {
      const warmup = mode === "1F1B" ? Math.min(p - stage, m) : m;
      const tasks = [];
      for (let n = 1; n <= m; n++) {
        tasks.push("F" + n);
        if (n >= warmup) tasks.push("B" + (n - warmup + 1));
      }
      for (let n = m - warmup + 2; n <= m; n++) tasks.push("B" + n);
      return tasks;
    });
    const ready = cells.map(() => new Set());
    for (let j = 0; j < slots; j++) {
      queues.forEach((q, i) => {
        const task = q[0];
        if (!task) return;
        const source = task[0] === "F" ? i - 1 : i + 1;
        if (!ready[source] || ready[source].has(task)) cells[i][j] = q.shift();
      });
      cells.forEach((row, i) => {
        if (row[j]) ready[i].add(row[j]);
      });
    }
    return { p, m, slots, cells, mode, idle: (p - 1) / half };
  }
  // Authored top-2 routes, not measurements or a learned router.
  const routes = [
    { source: 0, experts: [1, 6], weights: [0.7, 0.3] },
    { source: 1, experts: [4, 5], weights: [0.6, 0.4] },
    { source: 2, experts: [0, 7], weights: [0.8, 0.2] },
    { source: 3, experts: [2, 6], weights: [0.55, 0.45] },
  ];
  const api = { mesh, group, pipeline, routes };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ParallelismCompute = api;
})(typeof window !== "undefined" ? window : globalThis);
