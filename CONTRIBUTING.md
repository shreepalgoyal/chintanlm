# Contributing to ChintanLM

Thanks for hacking on a tiny LLM with us! ChintanLM aims to stay:
dependency-free in the browser, readable enough to learn from, and
honestly small.

## Ground rules

1. **Keep Python and JS in sync.** The tokenizer algorithm, transformer
   architecture, weight names/layout and q8 format live twice
   (`python/` ↔ `js/`). Change one, change both, and run the parity checks.
2. **No new runtime dependencies in the browser.** Vanilla JS + inline CSS
   is a feature. Python changes should stick to `torch` + stdlib (+ numpy,
   already used by `train.py`).
3. **Keep `index.html` rebuilt.** It's a committed build artifact (for
   GitHub Pages / double-click use). After touching `js/` or `css/`, run:
   ```bash
   python3 tools/build_browser.py
   ```
4. **Tests green:**
   ```bash
   node tests/run-tests.mjs
   node tests/smoke-bundle.mjs
   python3 tests/run-python-tests.py     # needs torch + numpy
   python3 tools/build_browser.py --check
   ```

## Dev workflow

```bash
node tests/run-tests.mjs               # gradchecks, parity, smoke tests
node tests/smoke-bundle.mjs            # headless run of the built index.html
python3 tools/build_browser.py         # rebuild single-file app (--check to verify only)
python3 tests/run-python-tests.py      # PyTorch twin suite (parity + regressions)
python3 -m http.server 8000            # serve locally -> http://localhost:8000
python3 python/make_corpus.py --offline --check   # rebuild corpus from cached verified sources and compare
python3 python/train.py --steps 50     # quick training sanity run
```

## Ideas welcome

WebGPU training path, prefix-cache reuse across chat turns, RoPE/long-context
variant, additional language corpora, better browser UX (streaming charts,
per-mode presets), and logit-level (not just greedy-token) Python↔JS parity
in CI.

## Style

- Clear comments explaining *why*, especially around autograd math.
- Deterministic tie-breaking anywhere randomness meets cross-language parity.
- Honest docs: if a change affects capability claims, update README/docs.
