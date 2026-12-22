"""Benchmark ChintanLM -- the Mac/terminal twin of the browser Benchmarks page.

Suites (all deterministic, greedy decoding):
  1. Greedy QA (16 questions, keyword hit-rate -- same cases as js/benchmarks.js)
  2. Arithmetic (20 seeded sums; LCG identical to the JS side)
  3. Perplexity on science / code / Hinglish texts
  4. Generation speed probe

Usage:
    python3 python/benchmark.py
    python3 python/benchmark.py --weights model/weights.q8.json --json results.json

Methodology and how to interpret scores: docs/BENCHMARKS.md.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch

from model import ChintanLM, assistant_name_for
from tokenizer import ByteBPE

ROOT = Path(__file__).resolve().parent.parent

BENCH_QA = [
    ("Science", "What is gravity?", ["pulls objects toward each other"]),
    ("Science", "What is photosynthesis?", ["sunlight", "make food"]),
    ("Science", "Why is the sky blue?", ["scatter"]),
    ("Science", "What is DNA?", ["genetic", "instructions"]),
    ("India", "What is the capital of India?", ["New Delhi"]),
    ("India", "What is the capital of Rajasthan?", ["Jaipur"]),
    ("India", "Who was Mahatma Gandhi?", ["freedom", "nonviolence"]),
    ("India", "When did India become independent?", ["15 August 1947"]),
    ("Code", "Write a Python function to add two numbers.", ["def add", "return a + b"]),
    ("Code", "Write a Python loop to print numbers from 1 to 5.", ["for i in range"]),
    ("Study", "Give me tips to study better for exams.", ["test yourself", "revise", "timetable"]),
    ("Life", "How do I make masala chai?", ["ginger", "tea leaves", "milk"]),
    ("Hinglish", "Namaste, kaise ho?", ["Namaste", "theek"]),
    ("Identity", "Who are you?", ["Chintan", "tiny"]),
    ("Identity", "Are you ChatGPT?", ["No", "tiny", "browser"]),
    ("Creative", "Write a haiku about rain.", ["rain"]),
]

BENCH_TEXTS = {
    "science": "The water cycle begins when the sun heats lakes, rivers and oceans, causing water to evaporate into the air. As the vapour rises and cools, it condenses into tiny droplets that form clouds. When droplets grow heavy enough, they fall back to Earth as rain or snow, collecting in streams and groundwater, and the cycle begins again.",
    "code": "def average_marks(marks):\n    total = 0\n    for mark in marks:\n        total = total + mark\n    return total / len(marks)\n\nresults = [72, 85, 91, 64]\nprint(average_marks(results))",
    "hinglish": "You: Aaj school mein kya hua?\nChintan: Aaj maths mein decimals seekhe. Teacher ne kaha ki roz dus sums practice karo, phir mistakes khatam ho jayengi.\nYou: Shaam ko kya karoge?\nChintan: Pehle homework karunga, phir doston ke saath cricket khelunga.",
}


def make_arithmetic_cases(seed=42, count=20):
    """Identical LCG to js/benchmarks.js makeArithmeticCases."""
    state = seed & 0xFFFFFFFF

    def rnd():
        nonlocal state
        # JS: (imul(state, 1103515245) + 12345) & 0x7fffffff (32-bit wrap).
        state = ((state * 1103515245 + 12345) & 0xFFFFFFFF)
        if state >= 0x80000000:
            state -= 0x100000000
        state = state & 0x7FFFFFFF
        return state / 0x7FFFFFFF

    cases = []
    for i in range(count):
        op = ["+", "-", "x"][i % 3]
        if op == "x":
            a = 3 + int(rnd() * 17)
            b = 3 + int(rnd() * 17)
            answer = a * b
        else:
            a = 11 + int(rnd() * 180)
            b = 11 + int(rnd() * 180)
            if op == "-" and b > a:
                a, b = b, a
            answer = a + b if op == "+" else a - b
        cases.append({"a": a, "b": b, "op": op, "answer": answer, "q": f"What is {a} {op} {b}?"})
    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(ROOT / "model" / "weights.q8.json"))
    ap.add_argument("--json", default=None, help="also write machine-readable results here")
    args = ap.parse_args()

    # Size the model from the weights file's own config (any preset loads).
    model, payload = ChintanLM.from_q8(args.weights)
    assistant = assistant_name_for(payload)
    if isinstance(payload, dict) and payload.get("tokenizer"):
        tokenizer = ByteBPE.from_dict(payload["tokenizer"])
    else:
        tokenizer = ByteBPE.load(str(ROOT / "model" / "tokenizer.json"))
    model.eval()
    stop = tokenizer.encode("\nYou:")

    def greedy(prompt, max_tokens):
        x = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
        out = []
        with torch.no_grad():
            for _ in range(max_tokens):
                nxt = int(torch.argmax(model(x[:, -model.config["context_len"]:])[0, -1]))
                out.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
                if out[-len(stop):] == stop:
                    out = out[:-len(stop)]
                    break
        text = tokenizer.decode(out)
        for marker in ("\nYou:", f"\n{assistant}:"):
            at = text.find(marker)
            if at >= 0:
                text = text[:at]
        return text.strip()

    print(f"ChintanLM benchmark · {model.num_params():,} params · assistant={assistant}\n")

    qa_details = []
    for category, q, expect in BENCH_QA:
        reply = greedy(f"You: {q}\n{assistant}:", 52)
        expect_adj = [e.replace("Chintan", assistant) for e in expect]
        passed = any(e.lower() in reply.lower() for e in expect_adj)
        qa_details.append({"category": category, "q": q, "reply": reply[:120], "pass": passed})
        print(f"  [{'PASS' if passed else 'miss'}] {category}: {q}")
    qa_pass = sum(d["pass"] for d in qa_details)
    print(f"QA: {qa_pass}/{len(qa_details)}\n")

    arith_details = []
    for c in make_arithmetic_cases():
        reply = greedy(f"You: {c['q']}\n{assistant}:", 24)
        passed = re.search(rf"=\s*{c['answer']}(?!\d)", reply) is not None
        arith_details.append({**c, "reply": reply[:120], "pass": passed})
    arith_pass = sum(d["pass"] for d in arith_details)
    print(f"Arithmetic: {arith_pass}/{len(arith_details)}")
    for d in arith_details:
        if not d["pass"]:
            print(f"  [miss] {d['q']} (expected {d['answer']}) -> {d['reply']!r}")
    print()

    ppl = {}
    for name, text in BENCH_TEXTS.items():
        ids = tokenizer.encode(text.replace("Chintan:", f"{assistant}:"))
        seq = 64
        losses = []
        for start in range(0, min(len(ids), seq * 6) - seq, seq):
            x = torch.tensor([ids[start:start + seq]], dtype=torch.long)
            y = torch.tensor([ids[start + 1:start + seq + 1]], dtype=torch.long)
            with torch.no_grad():
                logits = model(x)
                losses.append(torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), y.view(-1)).item())
        ppl[name] = math.exp(sum(losses) / len(losses)) if losses else float("nan")
        print(f"Perplexity [{name}]: {ppl[name]:.2f}")
    print()

    t0 = time.time()
    greedy(f"You: What is gravity?\n{assistant}:", 20)
    tok_sec = 20 / max(0.01, time.time() - t0)
    print(f"Generation speed: {tok_sec:.1f} tok/s (greedy, this machine)")

    results = {
        "params": model.num_params(),
        "assistant_name": assistant,
        "qa": {"pass": qa_pass, "total": len(qa_details), "details": qa_details},
        "arith": {"pass": arith_pass, "total": len(arith_details), "details": arith_details},
        "perplexity": ppl,
        "tok_sec": tok_sec,
    }
    print("\n--- markdown summary ---")
    print(f"| Suite | Score |")
    print(f"|---|---|")
    print(f"| Greedy QA (keyword) | {qa_pass}/{len(qa_details)} |")
    print(f"| Arithmetic exact | {arith_pass}/{len(arith_details)} |")
    print(f"| Perplexity science | {ppl.get('science', float('nan')):.2f} |")
    print(f"| Perplexity code | {ppl.get('code', float('nan')):.2f} |")
    print(f"| Perplexity hinglish | {ppl.get('hinglish', float('nan')):.2f} |")
    print(f"| Speed (this machine) | {tok_sec:.1f} tok/s |")

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
