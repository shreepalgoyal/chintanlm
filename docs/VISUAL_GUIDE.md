# ChintanLM Visual Guide — tensor shapes end to end

Diagrams only, checked against the code. Every shape below is for **Chintan
Mini** (what ships in `index.html`) with a single sequence of **T = 8** tokens
and batch **B = 1**. No math is hidden: each stage names the function that
implements it in both twins.

- Exact equations and hyperparameters: [ARCHITECTURE.md](ARCHITECTURE.md)
- Guided reading order + exercises: [LEARNING_PATH.md](LEARNING_PATH.md)
- Code anchors: `ChintanLM.forward` in `js/model.js`, `Block.forward` and
  `ChintanLM.forward` in `python/model.py`, and the ops in `js/tensor.js`

## 0. Configurations at a glance

| Preset | `d_model` | `n_layer` | `n_head` | `head_dim` | MLP hidden (`4×d`) | `context_len` | Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mini** (embedded) | 160 | 5 | 5 | 32 | 640 | 256 | 1,710,560 |
| Small | 192 | 6 | 6 | 32 | 768 | 256 | 2,866,176 |
| Medium | 256 | 8 | 8 | 32 | 1024 | 512 | 6,646,272 |

All presets share `vocab_size = 768`, `mlp_ratio = 4`, `ln_eps = 1e-5`, and
`head_dim = d_model / n_head = 32`. Weights always store linear matrices in
**[in, out] row-major** order (the transpose of PyTorch's `nn.Linear`), which
is why JS can call `x @ W` directly. `python/model.py` transposes on export
(`named_tensors`) and import (`load_payload`).

## 1. Whole model (one forward pass)

```
 token ids  [T]             ids = [t0, t1, ..., t7]           (ints 0..767)
     │
     ├── embedding(wte, ids) ──► [T, 160]   rows picked from wte  [768, 160]
     ├── embedding(wpe, 0..T-1)► [T, 160]   rows picked from wpe  [256, 160]
     │
     ▼  add  (js/model.js: forward -> embedding + add; python: ChintanLM.forward)
 x  [T, 160]
     │
     ▼  repeat 5× : Block.forward  (see §2)
 x  [T, 160]
     │
     ▼  layerNorm(lnf_w[160], lnf_b[160], eps=1e-5)
 hf [T, 160]
     │
     ▼  matmul(hf, wte^T)      wte is reused here (weight tying, see §4)
 logits [T, 768]              logits[t, v] = score of token v after position t
     │
     ▼  take the last row [1, 768] -> temperature / top-k / top-p
 next-token probabilities [768] -> sampleToken(...)
```

**Param count for this shape:** `wte` 768×160 = 122,880, `wpe` 256×160 =
40,960, `lnf` 2×160 = 320, five blocks × 309,280 = 1,546,400 →
**1,710,560** (see `tensorSpecs` in `js/model.js`).

## 2. One pre-norm Transformer block

`x` enters unchanged and is added back twice (residual stream). Both
normalizations are LayerNorm over the last dimension only (`layerNorm` in
`js/tensor.js`):

```
                 x  [T, 160]
      ┌──────────────┼───────────────────────────────┐
      │              ▼                               │
      │   LN1(x)  [T, 160]                          │
      │              │                              │
      │              ▼  matmul(h, attn_qkv_w[160, 480]) + attn_qkv_b[480]
      │          qkv [T, 480]
      │              │  split last dim into 3 chunks of 160:
      │              ▼
      │     q [T,160]   k [T,160]   v [T,160]
      │              │
      │              ▼  causal multi-head attention (§3)
      │         y  [T, 160]          (heads re-joined)
      │              │
      │              ▼  matmul(y, attn_out_w[160,160]) + attn_out_b[160]
      │         attnOut [T, 160]  ──► (+) ◄── residual x
      │                                 │
      │                             x1 [T, 160]
      │                                 │
      │              ┌──────────────────┘
      │              ▼
      │   LN2(x1)  [T, 160]
      │              │
      │              ▼  matmul(h, fc_w[160,640]) + fc_b[640]
      │          fc [T, 640]
      │              │
      │              ▼  GELU(tanh)  (gelu in js/tensor.js; F.gelu(..., approximate="tanh"))
      │         act [T, 640]
      │              │
      │              ▼  matmul(act, fc2_w[640,160]) + fc2_b[160]
      │          fc2 [T, 160]  ──► (+) ◄── residual x1
      ▼                                 │
 out x'  [T, 160]  (input to the next block, or LN_f for the last block)
```

Two details worth remembering:

- Attention and MLP are **pre-norm**: the LayerNorm sits on the branch, never
  on the residual path itself (`x = x + branch(LN(x))`).
- The activation is the tanh-approximated GELU both twins use:
  `0.5·v·(1 + tanh(√(2/π)·(v + 0.044715·v³)))` (no learned parameters).

## 3. Causal multi-head attention (inside one block)

The 480 columns of `qkv` are split into 3 chunks of 160, then each chunk is
reshaped into 5 heads of 32 values:

```
 qkv [T, 480]                        (B = 1 omitted in shapes below)
   │  reshape [B, T, 3, 160] → narrow(dim=2, 0/1/2, 1) → reshape [B, T, 160]
   │  → q, k, v each [T, 160]
   │  reshape [T, 5, 32]   → transpose(B,H,T,Dh)  → [5, T, 32] per tensor
   ▼
 Q [5, 8, 32]     K [5, 8, 32]     V [5, 8, 32]     H = 5 heads, Dh = 32
   │
   ▼  scores = (Q @ Kᵀ) / √32                 js/tensor.js: matmul, mulScalar
 [5, 8, 8]        row t holds dot(q_t, k_s) for every s = 0..7
   │
   ▼  add causal mask  +0 where s ≤ t,  -1e9 where s > t
 [5, 8, 8]        (causalMask(T) in js/model.js; torch.triu(-inf, diagonal=1) in Python)
   │
   ▼  softmax over the last dimension (row t sums to 1; masked cols ≈ 0)
 P [5, 8, 8]
   │
   ▼  y = P @ V  →  [5, 8, 32]  →  transpose/reshape  →  y [8, 160]
 y [8, 160]       (concatenate the 5 heads, then attn_out projection in §2)
```

Causal mask for `T = 4` (rows = query position `t`, cols = key position `s`;
`0` = visible, `−∞` = blocked — Chintan uses the finite `−1e9`):

```
              s=0   s=1   s=2   s=3
   t=0  [     0   −1e9  −1e9  −1e9 ]     row 0 sees only token 0
   t=1  [     0     0   −1e9  −1e9 ]     row 1 sees tokens 0..1
   t=2  [     0     0     0   −1e9 ]     row 2 sees tokens 0..2
   t=3  [     0     0     0     0  ]     row 3 sees tokens 0..3
```

So position `t` can never look at a future token. That is what makes
autoregressive generation valid — and what the KV cache exploits.

## 4. Tied output head

There is no separate `lm_head` matrix. The final hidden state is projected
with the **same** `wte` used for the input embeddings, transposed:

```
 hf [T, 160]                  LN_f(x) after the last block
      │
      │   matmul(hf, transpose(wte, [1, 0]))
      ▼
 wte [768, 160] ──(transpose)──► wteᵀ [160, 768]
      │
      ▼
 logits [T, 768]  = hf @ wteᵀ        (weight tying: saves 768×160 = 122,880 params)
```

For a 1D step the same product is `logits[j] = Σ_k hf[k] · wte[j·160 + k]`
over `k = 0..159` — exactly the loop at the end of `forwardStep` in
`js/model.js` (`js/model.js: logits = hf @ wte^T`).

## 5. KV cache: prefill once, then one row per token

The full `forward()` recomputes attention for every position on every token.
Generation instead keeps per-layer key/value rows for the tokens already
seen (`createKVCache` / `prefillCache` / `forwardStep` in `js/model.js`;
same idea in the Python twin). Each layer owns two arrays of shape
`[maxLen, d_model]`, token-major with all heads concatenated in each row:

```
 cache.K[li]  [maxLen, 160]      cache.V[li]  [maxLen, 160]      li = 0..4
        row 0  ← position 0             row 0  ← position 0
        row 1  ← position 1             row 1  ← position 1
        ...                             ...
        row t  ← written by forwardStep(t) (K from qkv[160:320], V from qkv[320:480])
```

**Prefill** (prompt of 6 tokens → logits for the 6th):

```
prefillCache(ids, cache):
  cache.len = 0
  for i in 0..4:   forwardStep(ids[i], cache)     # fills cache rows 0..4, positions 0..4
  return           forwardStep(ids[5], cache)     # uses cached rows 0..4, returns logits for next token
```

**One decode step** (`forwardStep(tokenId, cache)` at position `t = cache.len`):

```
 tokenId ──► x = wte[id] + wpe[t]         [160]          (only ONE position!)
   │
   ├─ for each layer li = 0..4:
   │     LN1(x) → qkv [480]                              (no [T, 480] matrix!)
   │     K[li][t] = qkv[160:320]   V[li][t] = qkv[320:480]   ← append one row
   │     for each head h = 0..4:
   │         scores[s] = dot(q_h, K[li][s, h]) / √32     for s = 0..t
   │         probs[s]  = softmax(scores[0..t])           (no mask needed: s ≤ t only)
   │         y_h       = Σ_{s=0..t} probs[s] · V[li][s, h]
   │     x = x + attn_out(y)
   │     x = x + fc2(GELU(fc(LN2(x))))
   │
   ▼
 hf = LNf(x) [160] ──► logits [768] = hf @ wteᵀ          cache.len = t + 1
```

The raw loops deliberately use the same `Float32Array` accumulation order
as `js/tensor.js`, so a cached decode is **bit-identical** to `forward()`
(`maxDiff = 0`, pinned in `tests/run-tests.mjs`).

**When the context window slides**, absolute positions restart at 0, so the
cached rows no longer line up with `wpe[0..]`. The generator detects that
and rebuilds the cache (`generate` in `js/model.js`):

```
 if (!cache || cache.len !== min(ids.length, context_len) - 1):
       cache = createKVCache(context_len)
       logits = prefillCache(ids, cache)      # window = last context_len ids
 else:
       logits = forwardStep(ids[ids.length - 1], cache)
```

```
 prompt ids:  [a b c d | e f g h]     context_len = 8, before slide
 positions:    0 1 2 3   4 5 6 7      cache.len = 7 → next step reuses rows 0..7
 new token i:  [b c d e | f g h i]     ids.length = 9 > 8 → window slides
 positions:    0 1 2 3   4 5 6 7      positions RESTART at 0 → full re-prefill
```

## 6. Where each stage lives

| Stage | JS (`js/`) | Python (`python/`) |
|---|---|---|
| Autograd ops (matmul, softmax, layerNorm, gelu, embedding) | `tensor.js` | PyTorch `torch` / `F` |
| Full forward | `ChintanLM.forward` (`model.js`) | `Block.forward`, `ChintanLM.forward` (`model.py`) |
| Causal mask | `ChintanLM.causalMask` (`model.js`) | `torch.triu(...)` in `Block.forward` |
| Weight names & shapes | `tensorSpecs` (`model.js`) | `ChintanLM.named_tensors` (`model.py`) |
| KV cache (JS incremental; Python twin) | `createKVCache`, `forwardStep`, `prefillCache`, `generate` (`model.js`) | `create_kv_cache`, `forward_step`, `prefill_cache`, `generate_cached` (`model.py`) |
| Export / load q8 | `exportWeightsQ8`, `loadWeights` (`model.js`) | `export_q8`, `from_q8`, `load_payload` (`model.py`) |
| Tests that pin this | `tests/run-tests.mjs` | `tests/run-python-tests.py` |

## 7. Quick self-check exercises

1. For `B = 1, T = 8`, put the shape after every arrow in §1 from memory,
   then open `ChintanLM.forward` and compare.
2. In §3, why is the mask applied **before** softmax? What would happen to
   the row sum if you masked probabilities after softmax?
3. In §5, explain why a sliding window needs a re-prefill while an unchanged
   window lets the cache grow by one row.
4. Change `T` from 8 to 1 in the §3 table — which shape becomes `[5, 1, 1]`
   and why is no mask value ever `−1e9` in that case?
