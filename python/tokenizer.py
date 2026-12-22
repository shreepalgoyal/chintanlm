"""Byte-level BPE tokenizer for ChintanLM.

Design goals (shared with js/tokenizer.js -- the two implementations MUST
produce identical token ids for identical text):

* Byte-level: the initial vocabulary is the 256 UTF-8 bytes, so *any*
  text (English, Hindi in Devanagari, emojis, code) can be encoded.
* Pre-tokenization with one regex that behaves the same in Python and JS:
      " ?[A-Za-z]+ |  ?[0-9]+ |  ?[^\\sA-Za-z0-9]+ | \\s+"
  (optional leading space + word / digits / punctuation, or a whitespace run)
* BPE merges are trained Sennrich-style over pre-token *types* weighted by
  frequency, which is fast enough for a laptop. Tie-breaking is
  deterministic: highest pair count, then lexicographically smallest pair.
"""
from __future__ import annotations

import base64
import json
import re
from collections import Counter

PRETOKEN_RE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def pretokenize(text: str) -> list[str]:
    return [m.group(0) for m in PRETOKEN_RE.finditer(text)]


def _merge_symbols(symbols: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    a, b = pair
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


class ByteBPE:
    def __init__(self, token_bytes: list[bytes], merges: list[tuple[int, int]]):
        self.token_bytes = token_bytes
        self.merges = merges
        self.ranks = {pair: i for i, pair in enumerate(merges)}

    # ------------------------------------------------------------------ train
    @classmethod
    def train(cls, text: str, vocab_size: int = 768, progress=None) -> "ByteBPE":
        counts = Counter(pretokenize(text))
        types: list[list[int]] = [list(w.encode("utf-8")) for w in counts]
        freqs: list[int] = list(counts.values())

        token_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        merges: list[tuple[int, int]] = []

        for _ in range(vocab_size - 256):
            pair_counts: Counter = Counter()
            for symbols, freq in zip(types, freqs):
                for i in range(len(symbols) - 1):
                    pair_counts[(symbols[i], symbols[i + 1])] += freq
            if not pair_counts:
                break
            # Highest count wins; ties -> lexicographically smallest pair.
            best = min(pair_counts, key=lambda p: (-pair_counts[p], p))
            if pair_counts[best] < 2:
                break
            new_id = len(token_bytes)
            a, b = best
            token_bytes.append(token_bytes[a] + token_bytes[b])
            merges.append(best)
            types = [_merge_symbols(s, best, new_id) for s in types]
            if progress:
                progress(len(merges), vocab_size - 256)
        return cls(token_bytes, merges)

    # ------------------------------------------------------------------ codec
    def encode_chunk(self, chunk: str) -> list[int]:
        symbols = list(chunk.encode("utf-8"))
        while len(symbols) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(symbols) - 1):
                rank = self.ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = (symbols[i], symbols[i + 1])
            if best_pair is None:
                break
            symbols = _merge_symbols(symbols, best_pair, 256 + best_rank)
        return symbols

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in pretokenize(text):
            ids.extend(self.encode_chunk(chunk))
        return ids

    def decode(self, ids) -> str:
        raw = b"".join(self.token_bytes[i] for i in ids if 0 <= i < len(self.token_bytes))
        return raw.decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes)

    # ------------------------------------------------------------------- io
    def to_dict(self) -> dict:
        return {
            "type": "byte-bpe",
            "vocab_size": self.vocab_size,
            "token_bytes_b64": [base64.b64encode(b).decode("ascii") for b in self.token_bytes],
            "merges": [[a, b] for a, b in self.merges],
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def from_dict(cls, d: dict) -> "ByteBPE":
        token_bytes = [base64.b64decode(s) for s in d["token_bytes_b64"]]
        merges = [(int(a), int(b)) for a, b in d["merges"]]
        return cls(token_bytes, merges)

    @classmethod
    def load(cls, path: str) -> "ByteBPE":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
