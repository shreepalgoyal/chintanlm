# ChintanLM Learning Path

A guided route from "I have seen micrograd / nanoGPT" to "I can read, modify
and verify every line of a browser LLM". Written for students, self-learners
and anyone who wants to understand a Transformer under the hood without a GPU.

- **Reference manual:** [ARCHITECTURE.md](ARCHITECTURE.md) has the exact
  equations, tensor layouts and hyperparameters. Keep it open alongside this
  page.
- **Visual companion:** [VISUAL_GUIDE.md](VISUAL_GUIDE.md) draws every tensor
  shape (embeddings, attention, tied head, KV cache) and names the function
  behind each arrow.
- **Hands-on companion:** every module ends with small exercises and the exact
  command to check your work.
- **Honest scope:** ChintanLM's Mini preset is 1,710,560 parameters. It can
  answer what it was taught and copy the style of text you fine-tune it on;
  it cannot reason like a datacentre model. That is a feature — every matrix
  multiply runs in code you can read.

## Concept map: known tutorial → ChintanLM

| Familiar idea | ChintanLM file | What to notice |
|---|---|---|
| micrograd scalar autograd | `js/tensor.js` | Same reverse-mode idea, but tensor ops over `Float32Array` with hand-written backward closures |
| Karpathy's makemore / GPT-2 BPE | `js/tokenizer.js`, `python/tokenizer.py` | Byte-level BPE: 256 byte tokens + 512 learned merges = vocab 768; identical algorithm in JS and Python |
| nanoGPT `model.py` | `js/model.js`, `python/model.py` | Pre-norm GPT with tied embeddings; both files have a KV-cache decoder (autograd-free raw math in JS, PyTorch slices in Python) |
| nanoGPT `train.py` | `js/train.js`, `python/train.py` | AdamW, warmup + cosine LR, gradient clipping; browser loop yields between steps |
| eval / `estimate_loss` | `js/benchmarks.js`, `python/benchmark.py` | Greedy QA, seeded arithmetic, per-domain perplexity, speed probe |
| training loop only | `js/app.js`, `tools/build_browser.py`, `tools/template.html` | Product UI, chat storage, single-file bundler and embedded int8 weights |

## Reading order

### Module 1 — Autograd in ~550 lines (`js/tensor.js`)

Read `Tensor` first: `data`, `shape`, `requiresGrad`, `grad`, `_prev`, and
`_backward`. Then `backward()`:

1. Build a post-order DFS list of the graph from the loss (inputs before
   consumers).
2. Zero the loss gradient, set `grad[0] = 1`, and walk the list in reverse so
   every consumer adds its gradient before a node runs its own `_backward`.
3. Each op (`reshape`, `transpose`, `narrow`, `add`, `mul`, `mulScalar`,
   `matmul`, `softmax`, `layerNorm`, `gelu`, `embedding`, `crossEntropy`)
   computes its forward pass and registers a closure that pushes gradients to
   its inputs.

Key formulas are in [ARCHITECTURE.md §4](ARCHITECTURE.md). Two details worth
internalising:

- `matmul` forward uses an **i-k-j** loop (row `i` of A, inner dimension `k`,
  output column `j`), and backward is `dA = dOut Bᵀ`, `dB = Aᵀ dOut`. That
  loop order is later mirrored in the KV-cache fast path so cached logits are
  bit-identical to the autograd path.
- `crossEntropy` fuses softmax + negative log-likelihood; its backward is
  simply `(probs − onehot) / N`.

**Exercise.** Derive `softmax` backward (`dx = y ⊙ (dy − Σ(dy ⊙ y))`) on
paper, then check your understanding by reading `softmax()` in `tensor.js`.
Then run the finite-difference checks (ε = 1e-3, float32):

```bash
node tests/run-tests.mjs        # 10 gradchecks + parity + training smoke
```

### Module 2 — Byte-level BPE (`js/tokenizer.js`, `python/tokenizer.py`)

1. `pretokenize()` splits text with one regex (optional leading space + word /
   number / symbol run, or whitespace run) — the GPT-2 convention, so
   `" gravity"` stays one chunk.
2. Token ids `0..255` are raw UTF-8 bytes, so **any** script is encodable.
   Learned merges fill ids `256..767`.
3. Training counts adjacent symbol pairs across unique pre-tokens, merges the
   most frequent pair (tie-break: count, then lexicographically smallest
   pair), and repeats until the vocab is full or the best pair counts < 2.
4. Encoding repeatedly applies the lowest-rank merge; decoding concatenates
   byte strings and UTF-8-decodes.

Starter corpus size: 1,136,021 characters → 512,037 tokens at vocab 768
(≈ 2.22 chars/token). Devanagari has no dedicated merges yet, so Hindi text
falls back to ~3 bytes per character — a good first contribution would be a
Devanagari-heavy merge table.

**Exercise.** Encode a short Hindi sentence in both twins and count tokens
per character. Then ask: why does byte fallback guarantee the tokenizer never
produces `<unk>`?

```bash
node tests/parity-check.mjs
python3 tests/run-python-tests.py   # includes JS↔Python tokenizer + greedy parity (needs torch)
```

### Module 3 — The Transformer forward pass (`js/model.js`, `python/model.py`)

Follow the shapes with diagrams in [VISUAL_GUIDE.md](VISUAL_GUIDE.md) §1–§5
while reading this module.

Mini config: `d_model = 160`, `n_head = 5` (head dim 32), `n_layer = 5`,
MLP ratio 4 (`hidden = 640`), `context_len = 256`, `vocab_size = 768`.

Trace the shapes for a single sequence of `T = 8` tokens:

| Step | Shape | Operation |
|---|---|---|
| Embeddings | `[8, 160]` | `wte[ids] + wpe[0..7]` |
| `qkv` | `[8, 480]` | `LayerNorm(x) @ W_qkv + b` |
| Split Q/K/V | 3 × `[8, 160]` | slices of the 480 columns |
| Per-head Q/K/V | `[5, 8, 32]` | reshape → transpose to `(B·H, T, d_h)` |
| Attention scores | `[5, 8, 8]` | `Q @ Kᵀ / √32` + causal mask (`−1e9` for `j > i`) |
| Attention weights | `[5, 8, 8]` | softmax over the key dimension |
| Head output | `[5, 8, 32]` | `attn @ V`, then merge heads → `[8, 160]` |
| Attention out | `[8, 160]` | `@ W_o + b_o`, added to residual |
| MLP | `[8, 640] → [8, 160]` | `GELU(LN₂(x) W₁ + b₁) W₂ + b₂`, added to residual |
| Logits | `[8, 768]` | after 5 blocks: `LN_f(x) @ wteᵀ` (weight tying) |

The weight names and `[in, out]` row-major layout are identical in JS and
PyTorch export — see [ARCHITECTURE.md §3](ARCHITECTURE.md).

**KV cache (JS + Python, `forwardStep` / `prefillCache`; `forward_step` /
`prefill_cache`).** Generation used to recompute the whole window for every
new token. Now `prefillCache(ids, cache)` fills per-layer key/value arrays for
the prompt once, and each new token runs one single-token pass that reads the
cache. The raw JS loops deliberately copy the exact float32 accumulation order
of `tensor.js`, so cached logits equal `forward()` **bit-for-bit**
(`maxDiff = 0` in `tests/run-tests.mjs`). The Python twin mirrors the same
flow in `python/model.py` (`generate_cached`), with cached logits within
float32 tolerance (~2e-5) and token-identical greedy output
(`tests/run-python-tests.py`); `python/generate.py` and `python/benchmark.py`
use it. Because the model uses absolute learned position embeddings, sliding
past `context_len` restarts positions at 0 and therefore re-prefills the
window on both sides.

**Exercise.** Hand-compute the softmax attention weights for two tokens and
one head. Then find the `cachedOut === naiveOut` test in `tests/run-tests.mjs`
and explain why the context-window slide must re-prefill instead of just
shifting cached rows.

### Module 4 — Training (`js/train.js`, `python/train.py`)

The recipe is shared:

- Random contiguous windows `x = ids[i..i+T)`, `y = ids[i+1..i+T+1)`.
- Mean cross-entropy → `loss.backward()` → clip global gradient norm to 1.0.
- AdamW (`β = 0.9/0.95`, `ε = 1e-8`, decoupled weight decay 0.1), warmup for
  5% of steps then cosine decay to `min_lr`.
- Init: `N(0, 0.02)` weights, zero biases, LayerNorm γ = 1.

The shipped starter is the result of three runs totalling 3,500 steps (900
from scratch + 1,200 continuation + 1,400 v2 on the India/multi-turn corpus),
reaching train loss ≈ 0.78 and greedy QA 16/16. Provenance and the caveat
about the optimistic last-5% validation slice are in
[ARCHITECTURE.md §8](ARCHITECTURE.md).

**Overfitting warning.** On a small personal text, loss below ~0.15 usually
means the model is memorising lines word-for-word — great for recall, poor
for reworded questions. The Training Studio shows a warning when that
happens; add more varied text or use fewer steps.

**Exercise.** Fine-tune the starter for 50 steps on a short notes file and
watch the loss curve in the browser, then in the terminal:

```bash
python3 python/train.py --init-from model/weights.q8.json --data my-notes.txt --steps 50 --out /tmp/my-notes.q8.json
python3 python/generate.py --weights /tmp/my-notes.q8.json
```

### Module 5 — Evaluation and honest claims (`js/benchmarks.js`, `python/benchmark.py`)

Four deterministic suites, identical in both runtimes:

1. **Greedy QA** — 16 in-domain questions, keyword scoring. Shipped starter:
   **16/16**.
2. **Arithmetic** — 20 seeded LCG-generated sums, exact `= <answer>` match.
   Shipped starter: **5/20** (all multiplications it saw in training; multi-digit
   carries do not emerge at this scale).
3. **Perplexity** — mean NLL on up to six 64-token windows per domain, then
   `exp(loss)`. Shipped starter: science **174.65**, code **1484.12**,
   Hinglish **610.04**.
4. **Speed probe** — tokens/sec for 20 greedy tokens on the current device.
   Both the browser and the Python probe use the KV cache.

The point is self-comparison across model versions and fine-tunes, not
leaderboard claims. Full methodology: [BENCHMARKS.md](BENCHMARKS.md).

**Parity tests are the honesty mechanism.** `tests/parity-check.mjs` emits
tokenizer ids and greedy tokens from the JS KV-cache path;
`tests/run-python-tests.py` reproduces them with PyTorch and fails if the
twins disagree. CI runs both suites plus a README-documented benchmark
regression. If you change one side, change the other.

**Exercise.** Add one question to `BENCH_QA` in `js/benchmarks.js` and the
matching case in `python/benchmark.py`; run both and confirm the same reply.

### Module 6 — App, single-file build, weights (`js/app.js`, `tools/`)

- `js/app.js` holds app state, localStorage chats/settings, prompt building
  (`buildPrompt` with persona seeds), streaming generation (`generateRaw` uses
  `prefillCache` / `forwardStep`), anti-drift cleanup (`cleanReply`,
  `isDegenerate`, auto-retry), Training Studio, Benchmarks UI and
  export/import.
- `tools/build_browser.py` concatenates the ES modules in dependency order
  (`tensor.js → tokenizer.js → model.js → train.js → samples.js →
  benchmarks.js → app.js`), strips imports/`export`, inlines
  `css/style.css` and `tools/template.html`, and embeds the int8 weights as
  base64. Because all modules then share one scope, **top-level names must be
  unique across files** (that is why `model.js` uses `KV_GELU_C`, not
  `GELU_C`). `--check` fails CI if `index.html` is stale.
- Weights format `chintan-q8-v1`: per-tensor int8 with `scale = max|w|/127`
  (`~1.7 MB` for Mini, embedded as `~2.3 MB` base64). The file carries its own
  config, tokenizer and `assistant_name`, so any preset loads anywhere.

**Exercise.** Change a Training Studio sample in `js/samples.js`, rebuild,
and confirm the check passes:

```bash
python3 tools/build_browser.py
python3 tools/build_browser.py --check
node tests/smoke-bundle.mjs     # drives the built index.html headlessly
```

## Where to go next

Pick a real gap from [EXTENDING.md](EXTENDING.md) or the roadmap:
add a WebGPU matmul backend, prefix-cache reuse across chat turns, LoRA
adapters, RoPE for longer context, a Devanagari-first tokenizer, or more
benchmark suites. Keep the hard rule: JS and Python twins stay in sync, tests
stay green, and `index.html` is rebuilt whenever `js/`, `css/` or the
template changes.

## Citing ChintanLM

If this project helps a course project, workshop or paper, see
[`CITATION.cff`](../CITATION.cff).
