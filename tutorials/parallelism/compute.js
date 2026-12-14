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
  function pipeline(p, m) {
    const half = m + p - 1,
      slots = 2 * half;
    return {
      p,
      m,
      slots,
      idle: (p - 1) / half,
      cells: Array.from({ length: p }, (_, stage) =>
        Array.from({ length: slots }, (_, slot) => {
          const forward = slot < half;
          const microbatch = forward ? slot - stage : slot - half - (p - 1 - stage);
          return microbatch >= 0 && microbatch < m ? (forward ? "F" : "B") + (microbatch + 1) : null;
        }),
      ),
    };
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
