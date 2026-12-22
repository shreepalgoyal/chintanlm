# ChintanLM Architecture

This document describes every algorithm in ChintanLM precisely enough to
reimplement it. There are two implementations — PyTorch (`python/`) and
dependency-free JavaScript (`js/`) — which must agree exactly. The test
suites (`tests/run-tests.mjs` for the JS side, `tests/run-python-tests.py`
for the PyTorch twin) pin tokenizer parity, and via greedy decoding
(`tests/parity-check.mjs` + `benchmark.py` fixtures) full-model parity.

## 1. Overview

```
raw text
   │  byte-BPE encode
   ▼
token ids ──► token embedding + position embedding ──► 5 × pre-norm blocks
                                                          (causal MHSA + MLP)
                                                          │
                                            final LayerNorm ──► @ token_embᵀ (tied)
                                                          ▼
                                                     logits over vocab
                                                          │
                                            temperature / top-k / top-p sampling
```

d_model = 160, n_head = 5 (head dim 32), n_layer = 5, MLP hidden = 640,
context = 256 tokens, vocab = 768. Total parameters: 1,710,560.

## 2. Tokenizer — byte-level BPE

File: `python/tokenizer.py`, `js/tokenizer.js` (identical algorithm).

### 2.1 Pre-tokenization

One regex (works identically in Python `re` and JS `RegExp`):

```
 ?[A-Za-z]+ |  ?[0-9]+ |  ?[^\sA-Za-z0-9]+ | \s+
```

i.e. an optional leading space followed by a word, a number, or a run of
punctuation/symbols; or a whitespace run. This keeps word pieces from
merging across categories and makes the space attach to the following word
(`" gravity"` is one pre-token), the GPT-2 convention.

### 2.2 Vocabulary and merges

- Token ids `0..255` are the raw UTF-8 bytes. **Any** text can therefore be
  encoded — unseen scripts (e.g. Devanagari at 3 bytes/char) fall back to
  bytes until merges cover them.
- Remaining ids are learned merges, in merge order. Starter: 512 merges,
  vocab 768.

### 2.3 Training (Sennrich-style, over pre-token types)

1. Count pre-token frequencies over the corpus → *types* (unique chunks
   with weights). Starter corpus (v2): 1,136,021 chars → 512,037 tokens at
   the final vocab (≈2.22 chars/token). (v1 was 789k chars → 336,695 tokens.)
2. Repeat `vocab_size − 256` times:
   a. Count adjacent symbol pairs across all types, weighted by type
      frequency.
   b. Pick the most frequent pair. **Tie-break:** higher count first, then
      lexicographically smallest `(a, b)` — deterministic in both languages.
   c. Append the merged symbol sequence as a new token; rewrite all types.
   d. Stop early if the best count < 2.

### 2.4 Encoding / decoding

Encoding a chunk: start from its UTF-8 bytes and repeatedly merge the
adjacent pair with the lowest merge rank (earliest learned) until no ranked
pair remains. Decoding concatenates token byte strings and UTF-8 decodes
(invalid tails → U+FFFD).

## 3. Transformer

Pre-norm GPT. For input ids `x₁…x_T`:

**Embeddings.** `h = E_token[x_t] + E_pos[t]`, learned tables
`E_token ∈ R^{768×160}`, `E_pos ∈ R^{256×160}`.

**Per block** (residual stream `x`):

```
x ← x + Attn(LN₁(x))
x ← x + MLP(LN₂(x))
```

LayerNorm over the last dim: `LN(x) = (x − μ)/√(σ² + ε) ⊙ γ + β`, ε = 1e-5,
biased variance (divide by d).

**Attention.** One projection `QKV = LN₁(x) W_qkv + b_qkv`,
`W_qkv ∈ R^{160×480}`, split into Q, K, V; each split into 5 heads of 32:

```
scores = Q Kᵀ / √32 + causal_mask          (mask: −1e9 where j > i)
attn   = softmax(scores, last dim)
out    = AttnHeads @ W_o + b_o             W_o ∈ R^{160×160}
```

**MLP.** `MLP(h) = GELU(h W₁ + b₁) W₂ + b₂`, `W₁ ∈ R^{160×640}`,
`W₂ ∈ R^{640×160}`, GELU = tanh approximation:

```
gelu(x) = ½x (1 + tanh( √(2/π) (x + 0.044715 x³) ))
```

**Head (weight tying).** `logits = LN_f(x) E_tokenᵀ` — no separate
`lm_head` matrix; the token embedding is reused, saving 768×160 parameters
and keeping input/output representations aligned.

**Parameter layout (export names)** — identical in Python (torch) and JS.
Linear weights are exported transposed `[in, out]` (PyTorch stores
`[out, in]`; export transposes so JS does plain `x @ W`):

| name | shape | | name | shape |
|---|---|---|---|---|
| `wte` | [768,160] | | `l{i}.attn_qkv_w/b` | [160,480] / [480] |
| `wpe` | [256,160] | | `l{i}.attn_out_w/b` | [160,160] / [160] |
| `l{i}.ln1_w/b`, `ln2_w/b` | [160] | | `l{i}.fc_w/b` | [160,640] / [640] |
| `lnf_w/b` | [160] | | `l{i}.fc2_w/b` | [640,160] / [160] |

## 4. Autograd engine (JavaScript)

File: `js/tensor.js`. Reverse-mode AD over dense row-major `Float32Array`
tensors (≤4-D). Each op records a local backward closure; `Tensor.backward()`:

1. Iterative **post-order DFS** from the loss (node appended after its
   inputs) → topological order.
2. Zero the loss grad, set `grad[0] = 1`, walk the reversed order — every
   consumer contributes before a node’s backward reads its grad. (Getting
   this order wrong silently zeroes most gradients; the training smoke
   test guards it.)

Ops implemented: `reshape`, `transpose` (arbitrary permutation),
`narrow` (slice one dim), `add`/`mul` (right-aligned broadcasting, with
fast paths for row-bias and attention-mask shapes), `mulScalar`,
`matmul` (2D@2D and batched 3D@3D; i-k-j loop order for cache friendliness),
`softmax` (last dim), `layerNorm`, `gelu`, `embedding` (gather +
scatter-add backward), `crossEntropy` (fused softmax+NLL, mean reduction;
backward is `(p − onehot)/N`).

Key backward formulas:

- **Softmax:** `dx = y ⊙ (dy − Σ(dy ⊙ y))` per row.
- **LayerNorm:** with `dx̂ = dy ⊙ γ` per row,
  `dx = invStd · (dx̂ − mean(dx̂) − x̂ · mean(dx̂ ⊙ x̂))`;
  `dγ = Σ_rows dy ⊙ x̂`, `dβ = Σ_rows dy`.
- **GELU (tanh):** derivative of §3 via `d/dinner tanh = 1 − tanh²`.
- **Matmul:** `dA = dOut Bᵀ`, `dB = Aᵀ dOut` (per batch for 3D).

All ops are finite-difference checked in `tests/run-tests.mjs`
(max error ~1e-5 at ε=1e-3 in float32).

## 5. Training algorithm

Identical recipe in `js/train.js` and `python/train.py`:

- **Data:** token stream → random contiguous windows
  `(x = ids[i..i+T), y = ids[i+1..i+T+1))`, batch B.
- **Loss:** mean cross-entropy over next-token predictions.
- **Optimizer:** AdamW, β = (0.9, 0.95), ε = 1e-8, weight decay 0.1
  (decoupled: `p ← p − lr·(m̂/(√v̂+ε) + λp)`).
- **Schedule:** linear warmup (5% of steps) → cosine decay to `min_lr`.
- **Clipping:** global grad-norm clip at 1.0.
- **Init:** N(0, 0.02) embeddings/linears, zero biases, LN γ=1, β=0.

Browser loop (`trainLoop`) is `async` and yields to the event loop between
steps so phones stay responsive; Python uses torch AdamW with the same
hyperparameters.

**Cost.** One step ≈ forward+backward ≈ 3× the forward matmuls:
attention scores cost `O(B·H·T²·d_h)`; linears/MLP cost `O(B·T·d²·(1+2·ratio))`.
The browser implementation is single-threaded typed-array loops — expect
roughly 1–10 steps/sec at batch 8 × seq 64 depending on device
(Mac ≫ iPhone). Training always recomputes forward+backward over a window;
generation uses the KV cache described in section 6.

## 6. Generation / sampling

Autoregressive: the context is the last ≤ `context_len` tokens. The browser
decoder uses a **KV cache** (`createKVCache` / `forwardStep` / `prefillCache`
in `js/model.js`): the prompt window is prefilled once, then each new token
runs a single-token forward pass that reuses cached keys/values for earlier
positions — `O(T)` attention work per token instead of re-encoding all `T`.
The fast path is autograd-free raw Float32Array math that mirrors
`tensor.js` accumulation order exactly, so cached logits are bit-identical to
`forward()` (pinned in `tests/run-tests.mjs`). When the window slides past
`context_len`, absolute positions restart at 0, so the cache is re-prefilled
for the new window.

The PyTorch twin mirrors the same cache in `python/model.py`:
`create_kv_cache`, `forward_step`, `prefill_cache` and `generate_cached`.
`python/generate.py` and the greedy path in `python/benchmark.py` use it;
cached logits match `forward()` within float32 tolerance (~2e-5) and greedy
tokens match the JS cached path token-for-token (`tests/run-python-tests.py`).
Sampling (`sampleToken`):

- `temperature ≤ 0.01` → greedy argmax. **Recommended: near-greedy (0.05,
  top-K 1 — the app's default Precise mode); ≈0.3–0.6 only if you want
  variety** — at 0.8+ sampling errors compound and text drifts off-topic.
  With top-K 1, T=0.05 and greedy pick the same token (the repetition
  penalty is applied before either path).
- Else softmax(logits/T), keep the smallest top-K set whose cumulative
  probability reaches top-P (both filters applied), renormalize, sample.

The chat UI stops at the first `\nYou:` marker (the exchange format the
model was trained on) and streams tokens as they are produced.

## 7. Weight interchange format — `chintan-q8-v1`

`model/weights.q8.json`:

```jsonc
{
  "format": "chintan-q8-v1",
  "config":  { "vocab_size": 768, "d_model": 160, "n_layer": 5, "n_head": 5,
               "context_len": 256, "mlp_ratio": 4, "ln_eps": 1e-5 },
  "tokenizer": { "type": "byte-bpe", "vocab_size": 768,
                 "token_bytes_b64": ["AA==", "AQ==", ...],
                 "merges": [[97, 98], ...] },
  "tensors": {
    "wte":        { "shape": [768,160], "dtype": "int8", "scale": 0.00123,
                    "data": [12, -7, ...] },
    "l0.attn_qkv_w": { "...": "..." },
    ...
  }
}
```

**Quantization:** per tensor, `scale = max|w| / 127`,
`q = clamp(round(w/scale), −127, 127)`, dequantize `ŵ = q·scale`.
1,710,560 params → ~1.7 MB raw int8 (≈7 MB as JSON numbers; ≈2.3 MB
base64 when embedded in `index.html` by `tools/build_browser.py`).
Roundtrip error vs float weights < 0.02 abs (test-checked); greedy output
is token-identical between the float Python model loaded from q8 and the
JS model loaded from the same file.

The browser builder embeds the q8 tensors into `index.html` as a manifest
`[{name, shape, scale, offset, length}]` + base64 blob assigned to
`globalThis.__CHINTAN_EMBEDDED__` (legacy `__SPARK_EMBEDDED__` also accepted); `js/app.js` decodes it at startup and
falls back to fetching `model/weights.q8.json` over http(s), then to an
untrained byte-level model (so the Train tab always works).

## 8. Starter-model training runs (provenance)

| run | steps | batch×seq | lr | result |
|---|---|---|---|---|
| from scratch | 900 | 32×128 | 3e-3 → 3e-4 cosine | train loss 6.68 → 1.92, val 6.69 → 0.63 |
| continuation | 1200 | 32×128 | 1.2e-3 → 1.5e-4 cosine | train loss 1.92 → 1.15, val 0.63 → 0.51; sampling noticeably more stable |
| v2 (Chintan tag + India/multiturn corpus) | 1400 | 32×128 | 9e-4 → 1.2e-4 cosine | train loss 2.89 → 0.78, val 3.91 → 0.39; greedy QA 16/16 (docs/BENCHMARKS.md) |

Corpus v2: 1,136,021 chars (Alice 144k + Sherlock excerpt 340k + original
India-first instruction/facts/multi-turn text repeated ×8 shuffled) → 512,037 tokens.
(v1 corpus was 789k chars / 336,695 tokens.)
See `python/make_corpus.py` for exact composition. The raw Gutenberg files
are cached in `data/sources/` and checked against pinned SHA-256s before use;
`python3 python/make_corpus.py --offline --check` rebuilds the default corpus
from those cached files and compares it with `data/corpus.txt`
(SHA-256 `6865f73ec20370f7a713df400892546856550229c7e487aca8ea28107d3de9b8`).
Note the 95/5
train/val split slices the corpus sequentially, so “val” (last 5%) is
instruction-heavy and optimistic; treat train loss as the honest number.

## 9. Scaling ladder & why the app is ~2.4 MB

Presets (identical tables in `js/model.js` / `python/model.py`; `train.py --preset`):

| preset | d_model | layers | heads | context | params (vocab 768) | embedded size (int8) |
|---|---|---|---|---|---|---|
| mini | 160 | 5 | 5 | 256 | 1,710,560 | ~1.7 MB (2.3 MB base64 in HTML) |
| small | 192 | 6 | 6 | 256 | 2,866,176 | ~2.9 MB |
| medium | 256 | 8 | 8 | 512 | 6,646,272 | ~6.6 MB |

**Size arithmetic.** Parameters are stored at 1 byte each (per-tensor int8: `q = clamp(round(w/scale))`, `scale = max|w|/127`). So embedded size ≈ param count bytes, base64-inflated ×4/3 in the single-file HTML. The same model in float32 JSON would be ~4× the binary size (~6.8 MB for Mini) and ~15–20 MB as decimal JSON text. Dequantization error is small (roundtrip max diff < 0.02 in tests) because per-tensor scaling keeps resolution where the weights are. Quality levers, in order of impact at this scale: **more training steps/tokens, better data (incl. multi-turn format), then parameters**. See `docs/TRAINING.md`.

## 10. Generation UX safeguards (anti-drift)

Tiny models drift multi-turn because generated errors enter the context. The app's sampler (`js/app.js generateRaw` → `sampleToken` in `js/model.js`) counters this with:

- **Response modes** — **Precise (T 0.05, top-K 1, rep 1.05) is the default** · Balanced (0.45/20/1.18) · Creative (0.75/40/1.35); custom sliders in Settings.
- **Repetition penalty** (CTRL-style): tokens already generated in this reply get positive logits ÷ penalty, negative logits × penalty (penalty 1.0 = off).
- **Stop markers**: generation stops and the reply is cut at the earliest `\nYou:` or `\n<Assistant>:` inside the decoded text (other-name hallucinations like a mid-answer persona tag are thus truncated, not shown).
- **Clean-history rule**: only complete, shorter-than-1200-char exchanges are fed back as context, and chat memory defaults to **0 exchanges (off)** — a previous exchange can hijack a new topic, so enable 1–3 turns in Settings only for follow-up threads.
- **Auto-retry** (default on): a heuristic degenerate-output detector (word-loop runs, low unique-word ratio, invented long words, symbol noise, and **tokens-per-word fragmentation > 2.6** for replies since invented vocab shatters into byte/subword tokens — `isDegenerate` in `js/benchmarks.js`) regenerates once greedily (T 0.05); a still-degenerate single-line prose reply is cut to its first sentence, never inside code blocks.

Training-side, v2 added explicit multi-turn conversations (contiguous exchange blocks) so follow-ups ("Why?", "Give an example.") condition on the previous exchange instead of a fresh random topic.

## 11. File map

| file | role |
|---|---|
| `js/tensor.js` | autograd ops + backward |
| `js/tokenizer.js` / `python/tokenizer.py` | byte-BPE (twins) |
| `js/model.js` / `python/model.py` | transformer (twins), KV-cache decode (JS + Python), sampling, q8 io |
| `js/train.js` / `python/train.py` | AdamW, schedules, batching, CLI |
| `js/benchmarks.js` / `python/benchmark.py` | eval suites (QA, arithmetic LCG, perplexity, speed) |
| `js/app.js` | browser UI (pages, chats, settings, async generate/train, benchmarks runner) |
| `tools/build_browser.py` | single-file `index.html` builder (`--check` verifies sync) |
| `tests/run-tests.mjs` | gradchecks, parity, training smoke test |
| `tests/run-python-tests.py` | PyTorch twin suite: parity, KV cache, benchmark regression, corpus reproducibility, train.py flows |
| `data/sources/` | cached public-domain Gutenberg raw files (SHA-256 pinned in `python/make_corpus.py`) |
| `tests/parity-check.mjs` | JS reference ids/tokens consumed by the Python suite |
| `tests/smoke-bundle.mjs` | headless drive of the built `index.html` |
| `.github/workflows/ci.yml` | CI: Node tests, build-drift check, Python twin tests |
