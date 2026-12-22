# ChintanLM Benchmarks — methodology

ChintanLM ships with its own evaluation harness, like other model cards publish numbers. It runs **locally** in two identical implementations:

- **Browser:** Benchmarks page in `index.html` (uses `js/benchmarks.js`)
- **Mac/terminal:** `python3 python/benchmark.py` (uses `python/benchmark.py`)

Both run the exact same cases (same questions, same seeded arithmetic generator), so scores are comparable across runtimes and across trainings of the model. The point is honest comparison *of Chintan against itself* (before/after fine-tuning, Mini vs Small vs Medium) and regression checks — not leaderboard claims against datacentre models trained on trillions of tokens.

## Suites

### 1. Greedy QA (16 questions)
Fixed questions across Science, India, Code, Study, Life, Hinglish, Identity, Creative. Decoding is **greedy** (always pick the most likely next token), max 52 new tokens, prompt format `You: …\n<Assistant>:`. (52 rather than a smaller budget so longer answers such as the Gandhi reply are not cut mid-sentence.)

**Scoring:** a case passes if the reply (lowercased) contains any of its expected keyword phrases (e.g. gravity → "pulls objects toward each other"). Keyword scoring is lenient about wording but strict about content presence. Replies are shown in results so you can judge borderline cases yourself.

Caveat: most QA cases are in-domain for the starter corpus (they measure whether training stuck, like a school test on taught chapters). They are **not** a measure of general world knowledge. Novel-topic probes belong in your own fine-tuning tests.

### 2. Arithmetic (20 sums, exact)
Seeded LCG (identical in JS and Python) generates +/−/× sums with 2–3 digit operands. A case passes only if the reply contains `= <correct answer>` (word-boundary checked). Tiny models are notoriously weak at multi-digit arithmetic without a calculator — expect this suite to be the hardest, and treat improvements from decomposition-style training data ("Show the steps") as real progress.

### 3. Perplexity per domain (science / code / Hinglish)
Mean next-token negative log-likelihood (via cross-entropy) over up to six 64-token windows of held-out-style texts, converted with `exp(loss)`. Lower = the model predicts that domain's text better. Perplexities across *domains* aren't comparable to each other (code is inherently more predictable); compare the same domain across model versions.

### 4. Speed probe
Wall-clock tokens/sec for 20 greedy tokens from a fixed prompt, measured on the current device. Browser numbers vary by device (Mac ≫ iPhone); the Python number is this machine's CPU. Both twins use a KV cache (`createKVCache` / `forwardStep` in `js/model.js`, `create_kv_cache` / `forward_step` in `python/model.py`) — one single-token forward step per new token — so compare each side against itself across versions rather than browser-vs-Python.

## Reproducing

```bash
# Mac (after training or with shipped weights)
python3 python/benchmark.py                       # human-readable + markdown table
python3 python/benchmark.py --json results.json   # machine-readable

# Browser
python3 tools/build_browser.py   # embed current weights
# open index.html -> Benchmarks -> Run benchmark (~30-90s on phone, faster on Mac)
```

## Shipped starter results (Mini, v2 weights)

<!-- Filled from python/benchmark.py run on the shipped weights. -->

| Suite | Score | Notes |
|---|---|---|
| Greedy QA (keyword) | **16/16** | in-domain questions, greedy, 52-token budget |
| Arithmetic exact | **5/20** | all 5 passes are multiplication; 3-digit +/− mostly fail — known tiny-model weakness |
| Perplexity science | **174.65** | unseen textbook prose (loss ≈5.16/token) |
| Perplexity code | **1484.12** | unseen function — novel identifiers fragment to bytes |
| Perplexity hinglish | **610.04** | novel Roman-Hindi exchange |
| Speed (reference CPU) | **≈1350 tok/s** | Python/torch greedy probe, short context, KV-cached `forward_step` (≈4.5× faster than recomputing the full forward); browser also uses its KV cache |

How to read this honestly: QA 16/16 shows the *taught* knowledge stuck; perplexity on *unseen* text is high because a 1.7M model trained on a 0.5M-token corpus has very little spare predictive capacity for novel wording — perplexity is the suite to watch improve as you scale presets/data/steps. Arithmetic exact-match is the hardest suite (multi-digit carry algorithms don't emerge reliably at this scale); the 5 passes are multiplication patterns the model memorized. Run `python3 python/benchmark.py` to reproduce these numbers (speed varies by machine).

## Comparison context

Other small models publish standard suites (HellaSwag, ARC, MMLU, GSM8K…) — e.g. SmolLM2-135M, trained on 2T tokens, and SmolLM2-1.7B on 11T tokens, report those numbers on their cards. ChintanLM's corpus is ~0.5M tokens with ~10M training exposures: roughly eight orders of magnitude less training compute. Its benchmark page therefore emphasises (a) whether the taught behaviour stuck, (b) per-domain language fit, and (c) on-device speed/practicality — the dimensions that matter for a personal, trainable, offline model. The Benchmarks page includes a context table (params / pretraining tokens / browser-trainable).

## Adding cases

Edit `BENCH_QA` in **both** `js/benchmarks.js` and `python/benchmark.py` (keep them identical), or generate a private suite the same way. Keep decoding greedy for reproducibility; if you add sampling-based suites, fix and record the seed.
