# KV Cache Lab

Public URL: https://dominator-index.github.io/tutorials/kv-cache/

A Chinese/English interactive tutorial with nine numbered chapters, six browser-local experiments, and 33 reading resources. The page is static and is copied by the existing Jekyll/GitHub Pages workflow. Navigation is registered in `_pages/tutorials.md`.

Use the **中文 / EN** switch in the header. It translates the narrative, controls, chart descriptions, accessibility labels, and reading guides without resetting experiments or reading markers. The preference is stored locally. Share `?lang=en` or `?lang=zh` links to select a language explicitly. Without JavaScript, the original Chinese narrative remains readable.

The tutorial's JavaScript is excluded from the legacy Jekyll Uglifier pass in `_config.yml`, because that parser does not support its modern browser syntax. The files are served directly.

## Files

- `index.html`: tutorial narrative, formulas and accessible controls
- `styles.css`: responsive layout, themes and print styles
- `compute.js`: deterministic teaching calculations shared with validation
- `app.js`: experiments, filters, citation navigation and local reading markers
- `attention-matrix.js`, `attention-matrix.css`: shared labeled causal matrices for the main decoding experiment and Prefill walkthrough. Rows identify Queries, columns identify Keys, and cells switch between scaled dot-product scores and softmax weight symbols. Selecting a cell shows its score, row normalization, and Value aggregation.
- `translations.js`: authored English translations keyed by normalized Chinese source text
- `i18n.js`: text-node translation, language state, URL override, and accessible language switch
- `resources.js`: generated reading library with original-source links
- `references.bib`, `references.md`: complete downloadable references, including authors, venues, source links, access dates, and version/status notes
- `kv_cache_reference.py`: two-layer causal attention and cache-invalidation experiment
- `validate.cjs`: numerical, data and local-asset checks

## Prefill deep dive

`prefill.html` is standalone chapter 02A, linked from the decoding chapter and the Tutorials landing page. It explains prompt processing, causal parallelism, the handoff from prefill to decode, TTFT and memory costs, chunked prefill, and prefix-cache reuse. The first walkthrough tracks processed positions, cached positions, and returned tokens separately. The second processes a 12-token prompt in configurable chunks.

`prefill.js`, `prefill.css`, and `prefill-translations.js` supply the two demonstrations and bilingual text. The page shares the main tutorial's styles, language/theme preferences, and reference metadata. D01 links to the additional vLLM chunked-prefill documentation, with an access date. The P/W bibliography download covers the shared main library.

## Attention-share figure

`attention-share.html` is chapter 01A. It defines region share as a sum of normalized token attention weights, with a linked Query-to-token diagram, regional bars, editable logits, and a time heatmap/trace. `attention-share.js`, `attention-share.css`, and `attention-share-translations.js` provide the presentation. The numerical calculation is `regionShares` in `compute.js`. `attention-share-example.svg` and `.png` provide the default Chinese diagram for sharing.

The worked example has six visible tokens and three disjoint regions, with shares of 15%, 25%, and 60%. Time traces use authored teaching data. The paper discussion cites DynamicKV Figure 1 and Section 4.2, Equation (2), states the aggregation denominator, and distinguishes regional totals from per-token averages. The current diagram can be exported as a standalone SVG.

## Validation

```bash
node tutorials/kv-cache/validate.cjs
python tutorials/kv-cache/kv_cache_reference.py
python -m http.server 8765
```

Open `http://localhost:8765/tutorials/kv-cache/` for browser QA. Desktop (1440px) and mobile (390px) interactions, filtering, read-state persistence, HTML escaping and PDF printing were checked with Chromium on 2026-12-07.

The labeled attention matrices were checked on 2026-12-08 across prefill/decode stages, cache settings, causal masks, Chinese/English switching, and viewport widths from 320 to 1440px.

The DynamicKV experiment uses synthetic prediction scores and equal-sized regions to illustrate budget allocation and residual recovery. The memory calculator reports KV capacity under explicit assumptions. Full inference memory planning also includes model weights, workspaces, and allocator overhead. The historical overview follows the Transformer, MQA, and GQA papers.

The library source and local PDF/HTML archives live in the separate MLSystem repository under `KV-Cache/Tutorial`. Rebuild the library with its `scripts/sync_library.py --site <absolute-path-to-this-directory>`. Original webpage snapshots and the newly collected PDFs remain local. Public pages link to original publishers and provide original reading guides.

Edit `annotations.en.csv` and `references.csv` in that repository to update English reading guides or bibliographic metadata. The generator checks complete ID coverage and writes the site data and reference downloads. Do not edit generated files in isolation. When editing Chinese narrative text, update its matching translation key in `translations.js` too. Formulas and computations are shared by both languages.
