# Extending ChintanLM

ChintanLM is built to grow: a standard chat product shell (sidebar/pages/settings) over a small, config-driven model core with a versioned weights format. This guide maps the extension points.

## Architecture at a glance

```
index.html (built single file)
 └─ js/tensor.js      autograd ops (matmul, softmax, layernorm, gelu, ...)
    js/tokenizer.js   byte-BPE (twin: python/tokenizer.py)
    js/model.js       transformer + presets + sampling (twin: python/model.py)
    js/train.js       AdamW + async training loop (twin: python/train.py)
    js/samples.js     built-in training samples
    js/benchmarks.js  eval suites (twin: python/benchmark.py)
    js/app.js         pages, chats, settings, generation UX
tools/build_browser.py  bundles js/+css/+weights -> index.html
```

## Adding a page (e.g. "Library" or "Tools")

1. In `tools/template.html`, add a sidebar `<button class="nav-btn" data-page="library">` and a `<section class="page" data-page-panel="library">…`.
2. In `js/app.js`, `showPage(name)` already switches any `[data-page-panel]`; nav buttons are bound generically. Extra wiring goes in `bindUI()`.
3. Rebuild: `python3 tools/build_browser.py`.

## Adding a model size (preset ladder)

Presets live in **both** `js/model.js` (`MODEL_PRESETS`) and `python/model.py` (`PRESETS`) — keep them identical:

| preset | d_model | layers | heads | context | params (vocab 768) |
|---|---|---|---|---|---|
| mini | 160 | 5 | 5 | 256 | 1,710,560 |
| small | 192 | 6 | 6 | 256 | 2,866,176 |
| medium | 256 | 8 | 8 | 512 | 6,646,272 |

Weights files carry their own `config`, so any preset loads anywhere: the browser instantiates from the file's config (`applyPayload`), and the Python tools size the model from the file too (`ChintanLM.from_q8` in `generate.py` / `benchmark.py`; `train.py --init-from` adopts the file's config unless you pass `--preset`/`--d-model`…). The browser embeds only one starter (mini); train others in the Training Studio (from-scratch mode) or on Mac (`train.py --preset small|medium`, or `--d-model/--n-layer/--n-head/--context-len`).

Future ladder ideas: `large` (d384 L12 ctx1024, ~15M) for Mac-only training; RoPE positions for longer contexts (requires architecture revision in both twins + format bump).

## Weights format versioning

Current: `chintan-q8-v1` (per-tensor int8, `assistant_name` field). Legacy `sparklm-q8-v1` files still load (persona falls back to "Spark"). Rules for future formats:

- Bump the format string (`chintan-q8-v2`…), keep loaders accepting older versions.
- Never reuse a tensor name with a different shape meaning.
- New fields must be optional (old loaders ignore unknowns; new loaders default sensibly).

## Generation modes & personas

Modes (`MODES` in `js/app.js`) are temperature/top-K/repetition-penalty/max-token presets; personas are few-shot seed exchanges prepended to the prompt (`personaSeed()`). Add a persona = add a seed exchange in the trained `You:/Assistant:` format using the model's own assistant tag. For reliability, train persona examples into the corpus (`python/make_corpus.py`) rather than only prompting.

## Training improvements roadmap (hooks already in place)

- **Prefix-cache reuse across turns** — both twins already cache K/V per layer while generating (`createKVCache` / `forwardStep` / `prefillCache` in `js/model.js`; `create_kv_cache` / `forward_step` / `prefill_cache` in `python/model.py`). Reusing the unchanged chat-prefix cache between turns instead of re-prefilling the whole prompt is the next latency win.
- **WebGPU** — tensor ops in `js/tensor.js` are isolated; a GPU matmul backend can slot behind `matmul()` with the same semantics.
- **LoRA-style adapters** — train.js optimizer operates on `model.paramList`; adapters would be extra low-rank matrices added to frozen weights.
- **Streaming evaluation** — `js/benchmarks.js` suites are pure functions over a `(prompt, opts) => reply` generator; swap in any model/backend.

## Keeping twins in sync (hard rule)

Tokenizer algorithm, architecture equations, preset table, arithmetic-case LCG and benchmark cases exist in JS and Python. `node tests/run-tests.mjs` pins gradient correctness, tokenizer parity (via shipped files), preset counts and scoring determinism. `python3 tests/run-python-tests.py` pins cross-language tokenizer + greedy full-model and KV-cache parity, cached-vs-forward logits, benchmark numbers vs `docs/BENCHMARKS.md`, corpus reproducibility (`--offline --check` against `data/sources/`), and the `train.py` flows. Run both (plus `python3 tools/build_browser.py --check`) after touching either side — CI does the same on every push.
