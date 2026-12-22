"""ChintanLM -- a tiny decoder-only Transformer (PyTorch reference model).

This file is the *reference* definition. js/model.js implements exactly the
same architecture with a hand-written autograd engine, and both sides read
the same weights file (model/weights.q8.json). Keep them in sync!

Architecture (pre-norm GPT):
    x = token_emb(ids) + pos_emb(positions)
    for each block:
        x = x + Attention(LN1(x))
        x = x + MLP(LN2(x))                    MLP: Linear -> GELU(tanh) -> Linear
    logits = LNf(x) @ token_emb.weight.T       (weight tying: no head matrix)

Attention: QKV in one Linear, split into heads, scores scaled by
1/sqrt(head_dim), causal mask, softmax, out-projection.

Weight-export convention: every Linear weight is stored transposed as
[in_features, out_features] row-major so the JS side can do a plain
`x @ W` matmul. LayerNorm weight/bias and embeddings are stored as-is.
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CONFIG = {
    "vocab_size": 768,
    "d_model": 160,
    "n_layer": 5,
    "n_head": 5,
    "context_len": 256,
    "mlp_ratio": 4,
    "ln_eps": 1e-5,
}

# The assistant persona name is stored inside every weights file
# (payload["assistant_name"]) so older files still load and prompt
# correctly: legacy "sparklm-q8-v1" files used "Spark", current
# "chintan-q8-v1" files use "Chintan".
ASSISTANT_NAME = "Chintan"


def assistant_name_for(payload: dict | None) -> str:
    """Persona tag for a weights payload, with legacy fallback.

    Matches the browser's loadWeights logic: an explicit assistant_name wins;
    old "sparklm-q8-v1" files without one fall back to "Spark"; anything else
    defaults to "Chintan".
    """
    if isinstance(payload, dict):
        name = payload.get("assistant_name")
        if name:
            return str(name)
        if str(payload.get("format", "")).startswith("sparklm"):
            return "Spark"
    return ASSISTANT_NAME


# Scalable architecture ladder. JS has the identical table in
# js/model.js (MODEL_PRESETS) -- keep them in sync.
PRESETS = {
    "mini":   {"d_model": 160, "n_layer": 5, "n_head": 5, "context_len": 256},   # ~1.7M params, ships in browser
    "small":  {"d_model": 192, "n_layer": 6, "n_head": 6, "context_len": 256},   # ~2.9M params
    "medium": {"d_model": 256, "n_layer": 8, "n_head": 8, "context_len": 512},   # ~6.6M params
}


def preset_config(name):
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(PRESETS[name])
    return cfg


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["d_model"]
        self.cfg = cfg
        self.ln1 = nn.LayerNorm(d, eps=cfg["ln_eps"])
        self.attn_qkv = nn.Linear(d, 3 * d)
        self.attn_out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d, eps=cfg["ln_eps"])
        self.fc = nn.Linear(d, cfg["mlp_ratio"] * d)
        self.fc2 = nn.Linear(cfg["mlp_ratio"] * d, d)

    def forward(self, x):
        cfg = self.cfg
        B, T, C = x.shape
        H, Dh = cfg["n_head"], C // cfg["n_head"]

        h = self.ln1(x)
        qkv = self.attn_qkv(h).view(B, T, 3, H, Dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]          # [B,T,H,Dh]
        q = q.transpose(1, 2)                                        # [B,H,T,Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(Dh))   # [B,H,T,T]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        attn = F.softmax(scores + mask, dim=-1)
        y = attn @ v                                                 # [B,H,T,Dh]
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.attn_out(y)

        h = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc(h), approximate="tanh"))
        return x


class ChintanLM(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update(config)
        cfg = self.config
        self.wte = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
        self.wpe = nn.Embedding(cfg["context_len"], cfg["d_model"])
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg["n_layer"]))
        self.lnf = nn.LayerNorm(cfg["d_model"], eps=cfg["ln_eps"])
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids):
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)
        x = self.wte(ids) + self.wpe(pos).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        x = self.lnf(x)
        return x @ self.wte.weight.t()                               # tied head

    def num_params(self):
        # wte is counted once (tied). wpe counts once.
        return sum(p.numel() for p in self.parameters())

    # ---------------------------------------------------- KV-cache decode
    @torch.no_grad()
    def create_kv_cache(self, max_len: int | None = None) -> dict:
        """Allocate per-layer K/V storage for incremental decoding.

        Mirrors js/model.js createKVCache: each layer owns two float32 arrays
        of shape [max_len, d_model], token-major, so row t holds all heads
        concatenated for position t. max_len is clamped to context_len.
        """
        cfg = self.config
        ctx = int(cfg["context_len"])
        n = min(ctx if max_len is None else int(max_len), ctx)
        d = int(cfg["d_model"])
        w = self.wte.weight
        return {
            "max_len": n,
            "len": 0,
            "k": [torch.zeros(n, d, device=w.device, dtype=w.dtype) for _ in range(cfg["n_layer"])],
            "v": [torch.zeros(n, d, device=w.device, dtype=w.dtype) for _ in range(cfg["n_layer"])],
        }

    @torch.no_grad()
    def forward_step(self, token_id: int, cache: dict) -> torch.Tensor:
        """Decode ONE token at position cache['len'] using cached K/V.

        Returns 1D logits [vocab_size] for the next token and advances
        cache['len']. Earlier positions are read from the cache, so attention
        work is O(t) for this token instead of re-encoding the whole window.
        """
        cfg = self.config
        C, H = cfg["d_model"], cfg["n_head"]
        Dh = C // H
        t = cache["len"]
        if t >= cache["max_len"] or t >= cfg["context_len"]:
            raise ValueError(f"forward_step: cache full at position {t} (re-prefill the window)")
        w = self.wte.weight
        ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=w.device)
        pos = torch.tensor([t], dtype=torch.long, device=w.device)
        x = self.wte(ids) + self.wpe(pos).unsqueeze(0)                   # [1,1,C]
        scale = 1.0 / math.sqrt(Dh)

        for li, blk in enumerate(self.blocks):
            h = blk.ln1(x)                                               # [1,1,C]
            qkv = blk.attn_qkv(h).view(1, 1, 3, H, Dh)
            q = qkv[:, :, 0].transpose(1, 2)                             # [1,H,1,Dh]
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            # Append this position's K/V row (heads concatenated along C).
            cache["k"][li][t] = k.reshape(C)
            cache["v"][li][t] = v.reshape(C)
            # Keys/values for every cached position s <= t (no causal mask
            # needed: we only ever attend to rows that already exist).
            ks = cache["k"][li][:t + 1].view(t + 1, H, Dh).transpose(0, 1).unsqueeze(0)
            vs = cache["v"][li][:t + 1].view(t + 1, H, Dh).transpose(0, 1).unsqueeze(0)
            scores = (q @ ks.transpose(-2, -1)) * scale                  # [1,H,1,t+1]
            attn = F.softmax(scores, dim=-1)
            y = attn @ vs                                                # [1,H,1,Dh]
            y = y.transpose(1, 2).contiguous().view(1, 1, C)
            x = x + blk.attn_out(y)

            x = x + blk.fc2(F.gelu(blk.fc(blk.ln2(x)), approximate="tanh"))

        x = self.lnf(x)
        logits = (x @ w.t())[0, 0]                                       # [vocab]
        cache["len"] = t + 1
        return logits

    @torch.no_grad()
    def prefill_cache(self, ids, cache: dict):
        """Reset cache, feed the window ids[:-1], return logits for ids[-1].

        The window is the last cache['max_len'] ids, exactly like the JS
        prefillCache: when it slides, absolute positions restart at 0, which
        is why a slide requires re-prefilling instead of shifting rows.
        Returns None for an empty prompt.
        """
        cache["len"] = 0
        if isinstance(ids, torch.Tensor):
            ids = ids.reshape(-1).tolist()
        ctx = [int(i) for i in ids]
        n = len(ctx)
        if n == 0:
            return None
        if n > cache["max_len"]:
            ctx = ctx[n - cache["max_len"]:]
        for tid in ctx[:-1]:
            self.forward_step(tid, cache)
        return self.forward_step(ctx[-1], cache)

    @torch.no_grad()
    def generate_cached(self, prompt_ids, max_new_tokens: int, *, temperature: float = 0.0,
                        stop_tokens=None) -> list[int]:
        """Generate tokens using the KV cache (greedy when temperature <= 0.01).

        Mirrors js/model.js generate: one forward_step per new token while the
        window is unchanged, re-prefilling only when the context window slides.
        stop_tokens, if given, ends generation once produced at the tail and is
        removed from the returned ids.
        """
        ctx_max = int(self.config["context_len"])
        if isinstance(prompt_ids, torch.Tensor):
            prompt_ids = prompt_ids.reshape(-1).tolist()
        ids = [int(i) for i in prompt_ids]
        stop = [int(i) for i in stop_tokens] if stop_tokens else None
        out: list[int] = []
        cache = None
        for _ in range(int(max_new_tokens)):
            if cache is None or cache["len"] != min(len(ids), ctx_max) - 1:
                cache = self.create_kv_cache(ctx_max)
                logits = self.prefill_cache(ids, cache)
            else:
                logits = self.forward_step(ids[-1], cache)
            if logits is None:
                break
            if temperature <= 0.01:
                nxt = int(torch.argmax(logits))
            else:
                probs = torch.softmax(logits / float(temperature), dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            out.append(nxt)
            ids.append(nxt)
            if stop and len(out) >= len(stop) and out[-len(stop):] == stop:
                out = out[:-len(stop)]
                break
        return out

    # ------------------------------------------------------------ export
    def named_tensors(self):
        """Yield (js_name, tensor shaped for JS) in export convention."""
        yield "wte", self.wte.weight.detach()
        yield "wpe", self.wpe.weight.detach()
        for i, blk in enumerate(self.blocks):
            p = f"l{i}."
            yield p + "ln1_w", blk.ln1.weight.detach()
            yield p + "ln1_b", blk.ln1.bias.detach()
            yield p + "attn_qkv_w", blk.attn_qkv.weight.detach().t().contiguous()  # [d,3d]
            yield p + "attn_qkv_b", blk.attn_qkv.bias.detach()
            yield p + "attn_out_w", blk.attn_out.weight.detach().t().contiguous()
            yield p + "attn_out_b", blk.attn_out.bias.detach()
            yield p + "ln2_w", blk.ln2.weight.detach()
            yield p + "ln2_b", blk.ln2.bias.detach()
            yield p + "fc_w", blk.fc.weight.detach().t().contiguous()              # [d,4d]
            yield p + "fc_b", blk.fc.bias.detach()
            yield p + "fc2_w", blk.fc2.weight.detach().t().contiguous()            # [4d,d]
            yield p + "fc2_b", blk.fc2.bias.detach()
        yield "lnf_w", self.lnf.weight.detach()
        yield "lnf_b", self.lnf.bias.detach()

    def export_q8(self, tokenizer, path: str):
        """Save int8-quantized weights (per-tensor scale) + config + tokenizer."""
        tensors = {}
        for name, t in self.named_tensors():
            flat = t.detach().cpu().float().flatten()
            scale = float(flat.abs().max()) / 127.0 if flat.numel() else 1.0
            if scale == 0.0:
                scale = 1.0
            q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
            tensors[name] = {
                "shape": list(t.shape),
                "dtype": "int8",
                "scale": scale,
                "data": [int(v) for v in q.tolist()],
            }
        payload = {
            "format": "chintan-q8-v1",
            "assistant_name": ASSISTANT_NAME,
            "config": self.config,
            "tokenizer": tokenizer.to_dict() if tokenizer is not None else None,
            "tensors": tensors,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path

    @classmethod
    def from_q8(cls, path: str):
        """Load a weights file into a model sized by the file's own config.

        Returns (model, payload). Use this whenever the weights may come from
        any preset (mini / small / medium / custom) -- the config travels in
        the file, so callers do not need to know the architecture up front.
        """
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        model = cls(payload.get("config") or {})
        model.load_payload(payload)
        return model, payload

    def load_payload(self, payload: dict):
        """Load parsed q8/float weights into this model. Its config must match."""
        cfg = payload["config"]
        for key in ("vocab_size", "d_model", "n_layer", "n_head", "context_len"):
            expected = int(self.config[key])
            actual = int(cfg.get(key, expected))
            if actual != expected:
                raise ValueError(
                    f"weights {key}={actual} does not match model {key}={expected}; "
                    "construct the model from the weights file's config "
                    "(e.g. ChintanLM.from_q8(path), or --init-from without --preset)")

        def deq(name):
            t = payload["tensors"][name]
            data = torch.tensor(t["data"], dtype=torch.float32) * float(t["scale"])
            return data.view(t["shape"])

        # Build a map from JS name -> the torch parameter to fill.
        targets = {"wte": self.wte.weight, "wpe": self.wpe.weight,
                   "lnf_w": self.lnf.weight, "lnf_b": self.lnf.bias}
        for i, blk in enumerate(self.blocks):
            p = f"l{i}."
            targets[p + "ln1_w"] = blk.ln1.weight
            targets[p + "ln1_b"] = blk.ln1.bias
            targets[p + "attn_qkv_w"] = blk.attn_qkv.weight
            targets[p + "attn_qkv_b"] = blk.attn_qkv.bias
            targets[p + "attn_out_w"] = blk.attn_out.weight
            targets[p + "attn_out_b"] = blk.attn_out.bias
            targets[p + "ln2_w"] = blk.ln2.weight
            targets[p + "ln2_b"] = blk.ln2.bias
            targets[p + "fc_w"] = blk.fc.weight
            targets[p + "fc_b"] = blk.fc.bias
            targets[p + "fc2_w"] = blk.fc2.weight
            targets[p + "fc2_b"] = blk.fc2.bias
        transposed = {"attn_qkv_w", "attn_out_w", "fc_w", "fc2_w"}
        with torch.no_grad():
            for name, param in targets.items():
                val = deq(name)
                if any(name.endswith(suf) for suf in transposed):
                    val = val.t().contiguous()
                param.copy_(val.view(param.shape))
        # Return the full payload: callers need assistant_name/config.
        return payload

    def load_q8(self, path: str):
        """Load a weights file into this model (config must already match)."""
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        return self.load_payload(payload)
