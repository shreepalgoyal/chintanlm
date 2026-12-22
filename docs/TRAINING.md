# Training ChintanLM — browser & Mac guide

ChintanLM can be trained in two places, and the results are interchangeable:

- **Browser** (`index.html`, Train tab) — zero install, works on iPhone/Mac. Best for fine-tuning on personal text and experiments.
- **Python** (`python/train.py`) — PyTorch, much faster per step. Best for longer pretraining runs on a Mac.

Both export/load the same `chintan-q8-v1` weights file (`model/weights.q8.json` shape), so you can start in one and continue in the other.

---

## 1. Browser training

1. Open `index.html` → **Train** tab.
2. Paste text, or load a sample (diary / code notes / science notes) to try instantly.
3. Pick a mode (below), press **Start training**, watch the loss curve.
4. Switch to **Chat** and talk to your fine-tuned model. **Download weights** to keep it; **Load weights** to bring it back.

### Modes

| Mode | What happens | Use when |
|---|---|---|
| **Fine-tune current model** (default) | Keeps starter knowledge + tokenizer; nudges all weights toward your text | Almost always. Personal style, your notes, your Q&A topics |
| **Train from scratch** | Random weights, starter tokenizer | Experiments; understanding training from zero |
| ↳ + *Retrain tokenizer* checkbox | Also relearns the BPE vocabulary from your text (resets model) | Text in a very different language/script balance (e.g. mostly Devanagari). Needs a decent amount of text (≥ ~50–100k chars for a good vocab) |

### Data tips (this matters most)

- **Format chat examples exactly like the training data:**
  ```
  You: <question>
  Chintan: <answer>
  ```
  Blank line between exchanges. Consistency helps a tiny model a lot.
- **More relevant, clean text beats huge random text.** 5–20k chars of your notes will personalize the model noticeably; 200k+ chars of mixed web text mostly teaches general fluency.
- **Repetition is okay** (like the starter corpus repeats instructions ×8): repeated formats teach the pattern. But identical copies many times over can make the model parrot one phrasing — shuffle/vary if you repeat.
- Plain text / prose works too (the model learns style and vocabulary). For Q&A behavior, use the `You:/Chintan:` format.
- Numbers, code indentation, and newlines are all tokenized normally — no preprocessing needed.

### Settings guide

| Setting | iPhone (gentle) | Mac (default) | Notes |
|---|---|---|---|
| Steps | 100–300 | 120–500 | More steps = more memorization of your text. Watch the loss curve flatten |
| Batch size | 4 | 8–16 | Bigger batch = smoother loss, more compute/memory per step |
| Seq length | 32 | 64 | Longer context per example; needs enough tokens (text ≫ seq×batch×4) |
| Learning rate | 3e-4 (fine-tune) / 1e-3 (fresh) | same | Too high → loss explodes or output turns to mush; too low → nothing changes |

Typical experience: fine-tuning loss starts ~2–3 (the starter model already knows English) and falls toward ~1–1.5 on your text; from scratch it starts ~6.6 (= ln 768, uniform guessing) and falls with enough steps. **If loss is flat, raise LR or steps; if loss spikes/NaN appears in theory (rare here), lower LR.**

### After training

- **Chat tab** uses your updated model immediately.
- **Download weights (.json)** saves your personal model (~2–7 MB depending on format path). Keep the file somewhere safe — it's your trained brain.
- **Load weights file** restores it later (any device/browser).
- **Restore starter model** reloads the embedded pretrained weights.

---

## 2. Mac / Python training

### Setup (once)

```bash
cd chintanlm
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build is plenty
# Apple Silicon / GPU: a CUDA or MPS torch build works too; train.py auto-picks CUDA if present.
```

### Build the corpus (once, or use the bundled one)

`data/corpus.txt` is already in the repo. To rebuild it (2 public-domain books + the original instruction dataset):

```bash
python3 python/make_corpus.py                 # use cached sources or download, then write data/corpus.txt
python3 python/make_corpus.py --offline       # rebuild from cached sources in data/sources/ (no network)
python3 python/make_corpus.py --offline --check  # verify the rebuild is byte-identical to data/corpus.txt
python3 python/make_corpus.py --repeats 12    # repeat instruction block more (more chatty model)
```

The raw Gutenberg files live in `data/sources/11-0.txt` and
`data/sources/1661-0.txt` and every copy is verified against the SHA-256
pinned in `python/make_corpus.py` before use; a mismatch stops with a clear
error. The default build's corpus SHA-256 is `6865f73ec20370f7a713df400892546856550229c7e487aca8ea28107d3de9b8`.

### Train from scratch

```bash
python3 python/train.py --steps 900
```

Reference timing (this sandbox's CPU): ~0.65 s/step at batch 32 × seq 128 → 900 steps ≈ 10 min; val loss 6.69 → 0.63, train loss → 1.92 (the shipped starter then got a 1,200-step continuation to train ≈ 1.15). A modern Mac laptop is in the same ballpark (often faster). It prints loss every 100 steps and a sample generation at the end, then writes `model/weights.q8.json` + `model/tokenizer.json`.

> **Heads-up:** the default `--out` is `model/weights.q8.json`, i.e. training overwrites the shipped Mini starter (which is how you rebuild the embedded model). To keep the starter intact, write elsewhere and point the tools at it, e.g. `--out model/small.q8.json`, then `python3 python/generate.py --weights model/small.q8.json` (or `git checkout model/weights.q8.json` to restore).

Useful flags: `--batch`, `--seq`, `--lr`, `--min-lr`, `--vocab-size`, `--seed`, `--data <file>`, `--out <weights.json>`.

### Fine-tune the starter (or your browser-trained weights)

```bash
python3 python/train.py --init-from model/weights.q8.json \
    --data my-notes.txt --steps 300 --lr 3e-4 --out model/my-model.q8.json
```

Notes:
- With `--init-from`, both the tokenizer **and** the architecture embedded in the weights file are reused automatically — any preset (Mini / Small / Medium / custom, including browser-trained files) fine-tunes without extra flags. Passing `--preset`/`--d-model`… that conflicts with the file is an error, not a silent mismatch. (To change tokenizer, train from scratch instead.)
- The exported file embeds its tokenizer too, so weights + tokenizer always travel together. `model/tokenizer.json` is also written alongside for convenience.
- **Chat with any weights file in the terminal:**
  ```bash
  python3 python/generate.py --weights model/my-model.q8.json --temperature 0.5
  ```

### Rebuilding the browser app after Python training

```bash
python3 tools/build_browser.py    # re-embeds model/weights.q8.json into index.html
```

---

### Scaling up (--preset)

```bash
python3 python/train.py --preset small  --steps 1200   # 2.9M params (d192 L6)
python3 python/train.py --preset medium --steps 1200   # 6.6M params (d256 L8, ctx 512)
python3 python/train.py --d-model 224 --n-layer 6 --n-head 7 --steps 1200  # custom shape
```

Bigger presets are slower per step and embed larger (int8 ≈ 1 byte/param). Fine-tuning a *different* preset from Mini weights is not possible (shapes differ) — train it from scratch or from same-preset weights. In the browser, the Training Studio architecture selector does the same for from-scratch runs.

### After training: benchmark it

```bash
python3 python/benchmark.py                    # QA + arithmetic + perplexity + speed
python3 python/benchmark.py --json results.json
```

Compare against the shipped starter's numbers in `docs/BENCHMARKS.md` — same suites, same greedy decoding. In the browser, the Benchmarks page does the same thing on-device.

## 3. Choosing temperature (generation)

Tiny models have fuzzy distributions: greedy decoding reproduces trained answers faithfully, while high temperature (0.8+) compounds sampling errors into word-salad within a few tokens.

- **0.05–0.3** — safest, near-verbatim recall of training text. Best for factual Q&A from your notes. **Browser default: 0.05** (Precise mode — at 1.7M params sampling drift hijacks topics, so near-greedy ships as the default).
- **0.4–0.6** — a little variety, still mostly coherent. Pick **Balanced** mode in the topbar for this.
- **0.7–1.2** — creative/chaotic. Fun for poems and “what-if” generation, unreliable for facts. Pick **Creative** mode.

Rule of thumb: the less you've trained, the lower the temperature you should use.

## 4. Troubleshooting

| Symptom | Fix |
|---|---|
| Loss stuck ≈ 6.6 | LR too low or far too few steps for from-scratch. Raise LR to 3e-3, train longer |
| Loss falls but chat is gibberish | Lower temperature (see §3); train more steps; check you're prompting with `You: …\nChintan:` |
| Model answers off-topic | Your fine-tune data didn't cover it, or fine-tune too light. Add Q&A examples in `You:/Chintan:` format and retrain |
| Training frozen/slow on iPhone | Batch 4, seq 32, fewer steps; plug in charger (thermal throttling is real) |
| “text too short” error | Need tokens ≫ seq_len × 4. Add text or reduce seq length |
| Loaded weights give garbage | Tokenizer mismatch: weights must be paired with their own tokenizer (the q8 file embeds one — loading via the app handles this). If you retrained tokenizer in browser, old weights won't match — restore starter or use the paired download |
| Python: tokenizer vocab ≠ weights | Cohort mismatch from mixing files. Re-export a matched pair: train.py writes both `weights.q8.json` (with embedded tokenizer) and `tokenizer.json` together |

## 4b. Response modes, personas & multi-turn behaviour

- **Modes** (chat topbar / Settings): **Precise** (T0.05, topK1, rep1.05) is the default — safest for facts; Balanced (0.45/20/1.18) for a little variety; Creative (0.75/40/1.35) for poems/ideas. Custom sliders override a mode.
- **Repetition penalty** (Settings, default 1.05): penalizes tokens already used in the current reply — the main cure for "likely, likely, likely…" loops. Raise toward 1.3–1.4 if loops persist; lower if answers feel evasive.
- **Chat memory** (Settings): how many past exchanges are sent as context. Default **0 (off)** — a previous exchange can hijack a new topic at this model size. Set 1–3 for genuine follow-up threads.
- **Personas**: few-shot seed exchanges (Teacher / Hinglish friend / Coder) prepended to the prompt. For durable persona behaviour, *train* examples in that style instead of only seeding.
- **Multi-turn data**: contiguous exchange blocks (no blank lines inside a conversation) teach follow-ups. The Training Studio's dataset stats count `You:` lines; for multi-turn training keep related exchanges back-to-back.

## 5. Experiment ideas

1. Fine-tune on your class notes → ask exam-style questions.
2. Train from scratch on a single book/story and compare greedy samples at step 200 vs 900.
3. Fine-tune twice with different LR and compare loss curves (export the chart by screenshot — or reimplement a tiny CSV logger in `trainLoop`'s `onStep`).
4. Build a Hinglish corpus (Roman Hindi `You:/Chintan:` pairs) and fine-tune — see how quickly persona/style shifts with steps.
5. Quantization check: compare greedy outputs float-trained model vs q8-loaded model — they should be near-identical (and are, for the shipped starter, token-identical on tested prompts vs the float predecessor at export time).
