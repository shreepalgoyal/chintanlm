"""Chat with ChintanLM in your terminal (Mac/Linux/Windows).

    python3 python/generate.py
    python3 python/generate.py --prompt "You: What is DNA?\nChintan:"

Loads model/weights.q8.json -- the same weights the browser app uses.
Type 'reset' to start a fresh conversation, 'quit' to exit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import ChintanLM, assistant_name_for
from tokenizer import ByteBPE

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(ROOT / "model" / "weights.q8.json"))
    ap.add_argument("--temperature", type=float, default=0.55)
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--prompt", default=None)
    args = ap.parse_args()

    # Size the model from the weights file's own config (any preset loads).
    model, payload = ChintanLM.from_q8(args.weights)
    # Persona tag comes from the weights file (legacy files: "Spark").
    assistant = assistant_name_for(payload)
    # Prefer the tokenizer embedded in the weights file (always matched).
    if isinstance(payload, dict) and payload.get("tokenizer"):
        tokenizer = ByteBPE.from_dict(payload["tokenizer"])
    else:
        tokenizer = ByteBPE.load(str(ROOT / "model" / "tokenizer.json"))
    model.eval()
    print(f"ChintanLM loaded ({model.num_params():,} params). Type 'quit' to exit.\n")

    def generate(prompt_ids, max_new):
        x = torch.tensor([prompt_ids], dtype=torch.long)
        stop = tokenizer.encode("\nYou:")
        out = []
        with torch.no_grad():
            for _ in range(max_new):
                logits = model(x[:, -model.config["context_len"]:])
                probs = torch.softmax(logits[0, -1] / args.temperature, dim=-1)
                nxt = torch.multinomial(probs, 1).item()
                out.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
                if out[-len(stop):] == stop:
                    out = out[:-len(stop)]
                    break
        return tokenizer.decode(out)

    if args.prompt:
        print(args.prompt + generate(tokenizer.encode(args.prompt), args.max_tokens))
        return

    history = f"You: Hello\n{assistant}: Hello! I am {assistant}, a tiny AI that runs on your machine. Ask me something.\n"
    print(history)
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in ("quit", "exit"):
            break
        if user.lower() == "reset":
            history = f"You: Hello\n{assistant}: Hello! I am {assistant}, a tiny AI that runs on your machine. Ask me something.\n"
            print(history)
            continue
        history += f"You: {user}\n{assistant}:"
        reply = generate(tokenizer.encode(history), args.max_tokens)
        # Keep only what the model generated up to the stop marker.
        reply = reply.split("\nYou:")[0].split(f"\n{assistant}:")[0]
        print(f"{assistant}:{reply}\n")
        history += reply + "\n"


if __name__ == "__main__":
    main()
