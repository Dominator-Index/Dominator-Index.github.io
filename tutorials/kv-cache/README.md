# KV Cache Lab

Public URL: https://dominator-index.github.io/tutorials/kv-cache/

A Chinese-language interactive tutorial with nine numbered chapters, six browser-local experiments, and 33 reading resources. The page is static and is copied by the existing Jekyll/GitHub Pages workflow. Navigation is registered in `_pages/tutorials.md`.

The tutorial's JavaScript is excluded from the legacy Jekyll Uglifier pass in `_config.yml`, because that parser does not support its modern browser syntax. The files are served directly.

## Files

- `index.html`: tutorial narrative, formulas and accessible controls
- `styles.css`: responsive layout, themes and print styles
- `compute.js`: deterministic teaching calculations shared with validation
- `app.js`: experiments, filters, citation navigation and local reading markers
- `resources.js`: generated reading library with original-source links
- `kv_cache_reference.py`: two-layer causal attention and cache-invalidation experiment
- `validate.cjs`: numerical, data and local-asset checks

## Validation

```bash
node tutorials/kv-cache/validate.cjs
python tutorials/kv-cache/kv_cache_reference.py
python -m http.server 8765
```

Open `http://localhost:8765/tutorials/kv-cache/` for browser QA. Desktop (1440px) and mobile (390px) interactions, filtering, read-state persistence, HTML escaping and PDF printing were checked with Chromium on 2026-12-07.

The DynamicKV experiment uses synthetic prediction scores and equal-sized regions. It illustrates allocation mechanics, not the trained paper predictors or empirical performance. The memory calculator reports KV capacity under explicit assumptions, not total model inference memory. The original-paper attribution is deliberately separated from the history of the underlying Transformer architecture.

The library source and local PDF/HTML archives live in the separate MLSystem repository under `KV-Cache/Tutorial`. Rebuild the library with its `scripts/sync_library.py --site <absolute-path-to-this-directory>`. Original webpage snapshots and the newly collected PDFs remain local. Public pages link to original publishers and provide original reading guides.
