# Distributed Systems

Public URL: https://dominator-index.github.io/tutorials/parallelism/

A bilingual companion to the distributed training chapters. Nine numbered sections connect DP, state sharding, TP, PP, EP, SP/CP, pretraining, and RL generation. Three browser-local experiments illustrate logical GPU groups, GPipe and synchronous 1F1B schedules, and authored top-2 expert routes.

- `index.html`: Chinese source narrative, numbered references, controls, and reading links. It remains readable without JavaScript.
- `translations.js`: English translations keyed by normalized Chinese text, used by the shared KV Lab `i18n.js`. Update both languages together.
- `compute.js`: pure GPU-group, pipeline schedule, and example-route data. CommonJS export supports validation.
- `app.js`: GPU and expert routing diagrams.
- `pipeline.js`: shared schedule player for the interactive guide and Chapter 7.
- `chapters.js` and `chapters.css`: section navigation and layout for all training chapters. Theme, printing and progress use `shell.js`.
- `styles.css`: local styles, including mobile and print layouts. Base layout and light/dark colors come from `../kv-cache/styles.css`.
- `validate.cjs`: group coverage, pipeline dependencies, route arithmetic, bilingual coverage, and local-reference checks.

Language and theme preferences are shared with KV Cache Lab. `?lang=zh` / `?lang=en` override the saved language. Changing languages preserves experiment settings. No external runtime libraries are required. Modern browser scripts are excluded from Jekyll's legacy Uglifier pass in `_config.yml`.

## Scope of the diagrams

The GPU grid fixes 16 GPUs, 32 dense layers, and CP=1. It shows logical groups, not rack topology. The pipeline assumes equal stage times and no transfer overhead, and shows forward and backward for a 12-block model. Expert routes and normalized weights are authored teaching data. They are not benchmarks or configurations of the cited models. EP group accounting follows MiniMax-01's explicitly attributed definitions.

## Validation

```bash
node tutorials/parallelism/validate.cjs
python -m http.server 8765
```

Browser checks cover all mesh and schedule options, language switching, saved preferences, light/dark themes, narrow screens, navigation, and PDF rendering. Reference claims distinguish disclosed configurations from unreported details. Sources checked on 2026-12-08.
