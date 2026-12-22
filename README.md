# ⚡ ChintanLM — Bharat's tiny browser LLM

**ChintanLM** (चिंतन = "deep thought") is a real, from-scratch Transformer language model made in India that **trains and runs entirely in one HTML file** — on your Mac, your iPhone, anywhere with a browser. Open it, chat with the built-in starter model, then *train it yourself* on your own text in the Training Studio tab. No server. No API keys. No ML libraries. The tokenizer, transformer, backpropagation and AdamW optimizer are implemented from scratch in JavaScript and Python, share one versioned weights format, and are verified to produce identical greedy output.

[![CI](https://github.com/shreepalgoyal/chintanlm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shreepalgoyal/chintanlm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**▶ Try it live:** [shreepalgoyal.github.io/chintanlm](https://shreepalgoyal.github.io/chintanlm/) — no install, runs fully in your browser. Or clone and open `index.html` offline.

![ChintanLM — chat page with the embedded Mini starter model](docs/assets/screenshot.png)

---

## ✨ Features

- **ChatGPT-style app, fully offline** — sidebar with searchable chat history (saved on-device), model & response-mode pickers, suggestion cards, streaming replies with copy/regenerate/👍👎, light+dark themes, and an attach menu for training files & weights.
- **Five pages** — 💬 Chat · 🎓 Training Studio · 📊 Benchmarks · 📚 Docs & Learn · ⚙️ Settings (generation modes, personas, repetition penalty, chat memory, export/import).
- **Anti-drift generation** — repetition penalty, stop-markers, clean-history rules, Precise/Balanced/Creative modes, and auto-retry of garbled replies. Multi-turn conversations are in the training data so follow-ups stay on topic.
- **KV-cached inference** — prompt prefill + one cached single-token forward step per new token in both JS and PyTorch twins (JS logits bit-identical to the full forward pass), so streaming replies stay snappy on phones.
- **Train it in the browser** — paste a diary, notes, essays or code (or open a .txt file); dataset stats, hyperparameter presets (Phone/Laptop/Deep), live loss chart with ETA, then download *your* weights.
- **Self-benchmarking** — greedy QA hit-rate, seeded arithmetic, per-domain perplexity and device speed, measured live in the browser or via `python/benchmark.py`. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Scalable ladder** — Mini 1.7M (embedded starter) → Small 2.9M → Medium 6.6M presets in both runtimes; weights files are self-describing (config + tokenizer + persona tag) and backward compatible.
- **Indian by design** — trained with India-first content: Indian polity/geography, exams (UPSC/SSC/railway), UPI/GST/Aadhaar know-how, masala chai & aloo paratha, and Roman-Hinglish chat. (Not to be confused with the unrelated 13B "BharatLM" project.)

## 🚀 Quick start (browser)

**Open `index.html`** (double-click), or serve the folder:

```bash
git clone https://github.com/shreepalgoyal/chintanlm.git && cd chintanlm
python3 -m http.server 8000   # then open http://localhost:8000
```
(Or skip the server entirely and just double-click `index.html`.)

On iPhone: open the [live GitHub Pages demo](https://shreepalgoyal.github.io/chintanlm/) in Safari → *Add to Home Screen*. (Or host your own fork's Pages from `main`.)

1. **Chat** — ask a question (suggestion cards help). Response modes (top-right): 🎯 Precise (safest) · ⚖️ Balanced · 🎨 Creative.
2. **Training Studio** — add text, press *Start training*, watch loss fall, then chat & download your weights.
3. **Benchmarks** — press *Run benchmark* to score the current model on this device.
4. **Settings** — creativity, repetition penalty, chat memory, persona seed, theme, chat export/import.

### Chat format the model understands

```
You: What is gravity?
Chintan: Gravity is a force that pulls objects toward each other...
```

## 💻 Quick start (Mac / Linux terminal)

```bash
cd chintanlm
pip install -r python/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python3 python/make_corpus.py                    # corpus (checksum-verified public-domain books + original India-first data)
python3 python/train.py --steps 900              # train Mini from scratch (~10 min CPU)
python3 python/train.py --preset small --steps 900   # or scale up: small (2.9M) / medium (6.6M)
python3 python/generate.py                       # chat in terminal
python3 python/benchmark.py                      # score the model
```

Fine-tune the shipped starter (or your browser-trained weights) on your own file:

```bash
python3 python/train.py --init-from model/weights.q8.json --data my-notes.txt --steps 300 --lr 3e-4
```

## 🧠 Architecture at a glance

| | |
|---|---|
| Type | Decoder-only Transformer (pre-norm GPT), causal LM, tied embeddings |
| Presets | **Mini** 1,710,560 params (embedded) · **Small** 2,866,176 · **Medium** 6,646,272 |
| Mini config | 5 layers · 5 heads · d_model 160 · head dim 32 · context 256 |
| Tokenizer | Byte-level BPE, vocab 768 (256 bytes + 512 merges) — any script, incl. Hindi bytes |
| Training | AdamW (β 0.9/0.95, wd 0.1), warmup+cosine LR, grad-clip 1.0 |
| Weights | `chintan-q8-v1` per-tensor int8 (legacy `sparklm-q8-v1` loads too); ~1 byte/param |
| Starter training | 3,500 steps total (v1+v2 continuation) on ~0.5M-token corpus; train loss ≈ 0.78, greedy QA 16/16 (see docs/BENCHMARKS.md) |

Why is the whole app ~2.4 MB? 1.7M int8 weights ≈ 1.7 MB (+ base64 in HTML) + ~13 KB tokenizer + a few hundred KB of code/CSS. Float32 would be ~6.8 MB. Bigger presets scale linearly. Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

New to Transformers or teaching a class? [`docs/LEARNING_PATH.md`](docs/LEARNING_PATH.md) is a guided reading path from autograd to browser training, mapped to micrograd/nanoGPT concepts, with exercises and test commands. Prefer pictures? [`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md) traces every tensor shape end to end with diagrams.

### Sample outputs (greedy, shipped starter)

```
You: What is gravity?
Chintan: Gravity is a force that pulls objects toward each other. Earth's gravity
         pulls things toward its center, which is why...

You: Namaste, kaise ho?
Chintan: Namaste! Main theek hoon, aap sunao, main aapki kya madad kar sakta hoon?
```

## 📁 Project structure

```
chintanlm/
├── index.html              ← the app (built single file; just open it)
├── js/
│   ├── tensor.js           ← autograd engine (matmul, softmax, layernorm, gelu…)
│   ├── tokenizer.js        ← byte-BPE tokenizer (twin of python/tokenizer.py)
│   ├── model.js            ← Transformer + presets + sampling (twin of python/model.py)
│   ├── train.js            ← AdamW + async training loop
│   ├── benchmarks.js       ← QA / arithmetic / perplexity suites (twin of python/benchmark.py)
│   ├── samples.js          ← built-in sample texts for Training Studio
│   └── app.js              ← pages, chats, settings, generation UX
├── css/style.css           ← ChatGPT-style layout, light/dark themes (inlined by builder)
├── tools/
│   ├── template.html       ← page template for the single-file build
│   └── build_browser.py    ← bundles js/ + css/ + weights → index.html
├── python/
│   ├── model.py            ← PyTorch reference model, presets, q8 export/import
│   ├── tokenizer.py        ← BPE tokenizer (must match js/tokenizer.js)
│   ├── make_corpus.py      ← builds data/corpus.txt (Gutenberg + original India-first data)
│   ├── train.py            ← train/fine-tune any preset + export weights
│   ├── benchmark.py        ← terminal twin of the Benchmarks page
│   ├── generate.py         ← chat in a terminal (persona tag read from weights)
│   └── requirements.txt    ← torch + numpy for the Python twin
├── model/
│   ├── weights.q8.json     ← starter pretrained weights (Mini, int8)
│   └── tokenizer.json      ← starter tokenizer vocabulary + merges
├── data/corpus.txt         ← training corpus for the starter model
├── data/sources/           ← cached Gutenberg raw files (SHA-256 verified by make_corpus.py)
├── docs/
│   ├── ARCHITECTURE.md     ← algorithms, equations, scaling, weight format
│   ├── LEARNING_PATH.md    ← student path: autograd → tokenizer → transformer → training
│   ├── VISUAL_GUIDE.md     ← tensor-shape diagrams from embeddings to KV cache
│   ├── TRAINING.md         ← how to train well (browser + Mac), modes & personas
│   ├── BENCHMARKS.md       ← evaluation methodology & latest scores
│   ├── EXTENDING.md        ← adding pages, presets, formats, roadmap hooks
│   └── assets/screenshot.png
├── CITATION.cff            ← cite ChintanLM in course projects / papers
├── .github/workflows/ci.yml ← CI: Node tests, build-drift check, Python twin tests
├── tests/
│   ├── run-tests.mjs       ← gradient checks, parity, presets, scoring, training smoke
│   ├── smoke-bundle.mjs    ← runs the built index.html headlessly (chat + training)
│   ├── run-python-tests.py ← PyTorch twin: parity, KV cache, benchmark + corpus regressions, train.py flows
│   └── parity-check.mjs    ← JS reference values consumed by run-python-tests.py
└── LICENSE                 ← MIT
```

> `index.html` is a built file committed for instant use (GitHub Pages / double-click). After changing `js/` or `css/`, rebuild: `python3 tools/build_browser.py`.

## 🧪 Tests & benchmarks

```bash
node tests/run-tests.mjs              # Node ≥ 18, zero dependencies (gradchecks, parity, smoke)
node tests/smoke-bundle.mjs           # drives the built index.html headlessly (chat + training)
python3 tools/build_browser.py --check  # fails if index.html drifted from js/ + css/
python3 tests/run-python-tests.py     # PyTorch twin: JS↔Python greedy parity, benchmark & train.py regressions
python3 python/benchmark.py           # model scores (QA / arithmetic / perplexity / speed)
```

CI (`.github/workflows/ci.yml`) runs the Node suite, the bundle smoke test, the build-drift check and the Python twin suite on every push and pull request.

## ⚠️ Honest limitations

ChintanLM is deliberately tiny: it hallucinates fluent-sounding wrong answers (especially unseen arithmetic/facts), its context is 256–512 tokens, and long chats can drift (mitigated in-app by modes, repetition penalty, clean-history and auto-retry). Verify anything important. Its strengths are privacy, offline use, personalization on your text, and being small enough to fully understand.

## 🗺️ Roadmap

WebGPU training backend · LoRA adapters · RoPE long-context preset · Devanagari-first starter tokenizer · more benchmark suites (translation, summarisation probes).

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/EXTENDING.md](docs/EXTENDING.md). Hard rule: keep Python and JS twins in sync; keep `node tests/run-tests.mjs` and `python3 tests/run-python-tests.py` green, and rebuild `index.html` after touching `js/` or `css/`.

## 📄 License

MIT — see [LICENSE](LICENSE). Book text is public domain (Project Gutenberg); instruction data, code and the India-first additions were written for this project. Starter weights were trained on that corpus. Using ChintanLM in a course project or paper? Cite it with [`CITATION.cff`](CITATION.cff).
