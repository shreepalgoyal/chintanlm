"""Train ChintanLM on data/corpus.txt and export model/weights.q8.json.

Examples (Mac / Linux / Windows):

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    python3 python/make_corpus.py            # build the training corpus
    python3 python/train.py --steps 900      # train from scratch (~minutes on CPU)
    python3 python/train.py --init-from model/weights.q8.json --steps 300 \
        --data my-notes.txt --lr 3e-4         # fine-tune the shipped starter model

The exported weights.q8.json is loaded by BOTH this Python code
(python/generate.py) and the browser app (index.html). Per-tensor int8
quantization keeps the file small (~2 MB) with negligible quality loss.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from model import DEFAULT_CONFIG, PRESETS, ChintanLM, assistant_name_for
from tokenizer import ByteBPE

ROOT = Path(__file__).resolve().parent.parent


def get_batch(data: np.ndarray, batch: int, seq: int, gen: torch.Generator):
    ix = torch.randint(len(data) - seq - 1, (batch,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + seq].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + seq].astype(np.int64)) for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss(model, splits, batch, seq, device):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = []
        # One generator per split, advanced across the 12 draws so we average
        # over 12 different windows (not the same window 12 times).
        gen = torch.Generator().manual_seed(1234)
        for _ in range(12):
            x, y = get_batch(data, batch, seq, gen)
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)).item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def lr_at(step, total, warmup, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= total:
        return min_lr
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * t))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data" / "corpus.txt"))
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=3e-4)
    ap.add_argument("--vocab-size", type=int, default=768)
    ap.add_argument("--tokenizer", default=str(ROOT / "model" / "tokenizer.json"),
                    help="existing tokenizer to reuse (only retrained if missing)")
    ap.add_argument("--init-from", default=None,
                    help="weights.q8.json to start from (fine-tuning)")
    ap.add_argument("--out", default=str(ROOT / "model" / "weights.q8.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preset", choices=list(PRESETS), default=None,
                    help="architecture preset: mini (1.7M) / small (2.9M) / medium (6.6M)")
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--n-layer", type=int, default=None)
    ap.add_argument("--n-head", type=int, default=None)
    ap.add_argument("--context-len", type=int, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    text = Path(args.data).read_text(encoding="utf-8")
    print(f"corpus: {len(text):,} chars from {args.data}")

    tok_path = Path(args.tokenizer)
    tokenizer = None
    init_payload = None
    if args.init_from:
        # Fine-tuning MUST reuse the tokenizer the weights were trained with
        # (it is embedded in the q8 file). Retraining it on new data would
        # silently remap token ids and corrupt the loaded model.
        with open(args.init_from, encoding="utf-8") as f:
            init_payload = json.load(f)
        payload_tok = init_payload.get("tokenizer")
        if payload_tok:
            tokenizer = ByteBPE.from_dict(payload_tok)
            print(f"loaded tokenizer from {args.init_from}: vocab {tokenizer.vocab_size}")
    if tokenizer is None and tok_path.exists():
        tokenizer = ByteBPE.load(str(tok_path))
        print(f"loaded tokenizer: vocab {tokenizer.vocab_size}")
        if tokenizer.vocab_size != args.vocab_size:
            print("warning: tokenizer vocab != --vocab-size; keeping tokenizer as-is")
    if tokenizer is None:
        print(f"training BPE tokenizer (vocab={args.vocab_size}) ...")
        t0 = time.time()
        tokenizer = ByteBPE.train(text, vocab_size=args.vocab_size,
                                  progress=lambda done, total: print(f"  merges {done}/{total}", end="\r") if done % 64 == 0 else None)
        print(f"\ntokenizer trained in {time.time() - t0:.1f}s")
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(tok_path))

    explicit_arch = any(v is not None for v in (args.preset, args.d_model, args.n_layer,
                                                args.n_head, args.context_len))
    cfg = dict(DEFAULT_CONFIG)
    if init_payload is not None and not explicit_arch:
        # Fine-tuning a weights file: adopt the architecture stored inside it
        # so any preset (mini / small / medium / custom) resumes correctly.
        cfg.update(init_payload.get("config") or {})
        print(f"architecture from {args.init_from}: d_model={cfg['d_model']} n_layer={cfg['n_layer']} "
              f"n_head={cfg['n_head']} context={cfg['context_len']}")
    if args.preset:
        cfg.update(PRESETS[args.preset])
        print(f"preset: {args.preset} -> d_model={cfg['d_model']} n_layer={cfg['n_layer']} "
              f"n_head={cfg['n_head']} context={cfg['context_len']}")
    for key, val in (("d_model", args.d_model), ("n_layer", args.n_layer),
                     ("n_head", args.n_head), ("context_len", args.context_len)):
        if val is not None:
            cfg[key] = val
    assert cfg["d_model"] % cfg["n_head"] == 0, "d_model must be divisible by n_head"
    cfg["vocab_size"] = tokenizer.vocab_size
    model = ChintanLM(cfg).to(device)
    if args.init_from:
        print(f"initialising from {args.init_from}")
        try:
            model.load_q8(args.init_from)
        except ValueError as e:
            raise SystemExit(f"error: {e}")
    print(f"parameters: {model.num_params():,}")

    ids = np.array(tokenizer.encode(text), dtype=np.int32)
    print(f"tokens: {len(ids):,}  (avg {len(text)/max(1,len(ids)):.2f} chars/token)")
    min_tokens = args.seq + 2
    if len(ids) < min_tokens:
        raise SystemExit(f"corpus too short: {len(ids)} tokens; need at least {min_tokens} "
                         f"(seq={args.seq}). Add data or lower --seq.")
    n = min(len(ids), max(min_tokens, int(0.95 * len(ids))))
    train_ids, val_ids = ids[:n], ids[n:]
    if len(val_ids) < min_tokens:
        # Tiny fine-tune file: the 5% tail cannot fill a window, so validate on
        # a short tail slice instead of crashing in get_batch.
        val_ids = ids[-min(len(ids), max(min_tokens, 64)):]
    splits = {"train": train_ids, "val": val_ids}

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(10, args.steps // 20)
    gen = torch.Generator().manual_seed(args.seed)
    model.train()
    t0 = time.time()

    for step in range(args.steps + 1):
        lr = lr_at(step, args.steps, warmup, args.lr, args.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        if step % 100 == 0:
            losses = estimate_loss(model, splits, args.batch, args.seq, device)
            el = time.time() - t0
            print(f"step {step:5d}  lr {lr:.2e}  train {losses['train']:.3f}  "
                  f"val {losses['val']:.3f}  ({el:.0f}s elapsed)")
            model.train()
        if step == args.steps:
            break
        x, y = get_batch(splits["train"], args.batch, args.seq, gen)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    print(f"training done in {time.time() - t0:.0f}s")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.export_q8(tokenizer, args.out)
    # Keep a standalone tokenizer next to the weights (default --out
    # model/weights.q8.json -> model/tokenizer.json). Writing beside --out
    # keeps custom runs from overwriting the shipped starter's tokenizer.
    tokenizer.save(str(Path(args.out).with_name("tokenizer.json")))
    size_mb = Path(args.out).stat().st_size / 1e6
    print(f"wrote {args.out} ({size_mb:.2f} MB)")

    # A quick sample so you can see it learned something.
    model.eval()
    assistant = assistant_name_for(init_payload)
    prompt = f"You: What is gravity?\n{assistant}:"
    markers = ("\nYou:", f"\n{assistant}:")
    ids_in = tokenizer.encode(prompt)
    x = torch.tensor([ids_in], dtype=torch.long, device=device)
    out_ids = []
    with torch.no_grad():
        for _ in range(60):
            out = model(x[:, -model.config["context_len"]:])
            probs = torch.softmax(out[0, -1] / 0.8, dim=-1)
            nxt = torch.multinomial(probs, 1).item()
            out_ids.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
            if any(m in tokenizer.decode(out_ids) for m in markers):
                break
    sample = tokenizer.decode(out_ids)
    for marker in markers:
        at = sample.find(marker)
        if at >= 0:
            sample = sample[:at]
    print("\n--- sample ---")
    print(prompt + sample)


if __name__ == "__main__":
    main()
