// model.js -- ChintanLM transformer in pure JavaScript (twin of python/model.py).
//
// Pre-norm decoder-only GPT:
//   x = token_emb(ids) + pos_emb(positions)
//   x = x + Attention(LN1(x))     (causal, multi-head, weight-tied output)
//   x = x + MLP(LN2(x))           (Linear -> GELU(tanh) -> Linear)
//   logits = LNf(x) @ token_emb.T
//
// Weight *names and layout* are identical to the Python export so a model
// trained on a Mac in PyTorch loads here unchanged, and vice versa:
//   wte [V,d]  wpe [ctx,d]  l{i}.ln1_w/b  l{i}.attn_qkv_w [d,3d] ...
// Linear weights are stored [in, out] (transposed vs PyTorch) row-major.

import {
  Tensor, add, embedding, gelu, layerNorm, matmul, mulScalar,
  narrow, reshape, softmax, transpose,
} from './tensor.js';

// ---------------------------------------------------------------------------
// Raw (autograd-free) inference helpers for the KV-cache fast path.
// These mirror the exact float32 accumulation order of the Tensor ops in
// tensor.js (e.g. float32 rounding after every multiply-add in matmul), so a
// cached greedy decode is token-identical to the generic forward() path.
// ---------------------------------------------------------------------------
const KV_GELU_C = Math.sqrt(2 / Math.PI);

function layerNormRowInto(src, dst, D, w, b, eps) {
  let mean = 0;
  for (let j = 0; j < D; j++) mean += src[j];
  mean /= D;
  let varSum = 0;
  for (let j = 0; j < D; j++) { const diff = src[j] - mean; varSum += diff * diff; }
  const inv = 1 / Math.sqrt(varSum / D + eps);
  for (let j = 0; j < D; j++) {
    const xh = (src[j] - mean) * inv;
    dst[j] = xh * w[j] + b[j];
  }
}

// dst = inp @ W + bias for one row; W is [Din, Dout] (same layout as weights).
function linearRowInto(dst, inp, W, bias, Din, Dout) {
  dst.fill(0);
  for (let kk = 0; kk < Din; kk++) {
    const a = inp[kk];
    const wRow = kk * Dout;
    for (let j = 0; j < Dout; j++) dst[j] = dst[j] + a * W[wRow + j];
  }
  if (bias) for (let j = 0; j < Dout; j++) dst[j] = dst[j] + bias[j];
}

export const DEFAULT_CONFIG = {
  vocab_size: 768,
  d_model: 160,
  n_layer: 5,
  n_head: 5,
  context_len: 256,
  mlp_ratio: 4,
  ln_eps: 1e-5,
};

// Scalable architecture ladder (identical table in python/model.py PRESETS).
// `mini` ships embedded in index.html; small/medium are for training
// bigger models on a Mac (or in the Train tab) -- weights files carry
// their own config, so any preset loads anywhere.
export const MODEL_PRESETS = {
  mini:   { label: 'Chintan Mini · 1.7M',   d_model: 160, n_layer: 5, n_head: 5, context_len: 256 },
  small:  { label: 'Chintan Small · 2.9M',  d_model: 192, n_layer: 6, n_head: 6, context_len: 256 },
  medium: { label: 'Chintan Medium · 6.6M', d_model: 256, n_layer: 8, n_head: 8, context_len: 512 },
};

export function presetConfig(name) {
  const preset = MODEL_PRESETS[name] || MODEL_PRESETS.mini;
  const { label, ...dims } = preset;
  return { ...DEFAULT_CONFIG, ...dims };
}

export function countParams(config) {
  return tensorSpecs(config).reduce((s, [, shape]) => s + shape.reduce((a, b) => a * b, 1), 0);
}

export function tensorSpecs(config) {
  const cfg = { ...DEFAULT_CONFIG, ...config };
  const d = cfg.d_model, m = cfg.mlp_ratio * d;
  const specs = [
    ['wte', [cfg.vocab_size, d]],
    ['wpe', [cfg.context_len, d]],
  ];
  for (let i = 0; i < cfg.n_layer; i++) {
    const p = `l${i}.`;
    specs.push(
      [p + 'ln1_w', [d]], [p + 'ln1_b', [d]],
      [p + 'attn_qkv_w', [d, 3 * d]], [p + 'attn_qkv_b', [3 * d]],
      [p + 'attn_out_w', [d, d]], [p + 'attn_out_b', [d]],
      [p + 'ln2_w', [d]], [p + 'ln2_b', [d]],
      [p + 'fc_w', [d, m]], [p + 'fc_b', [m]],
      [p + 'fc2_w', [m, d]], [p + 'fc2_b', [d]],
    );
  }
  specs.push(['lnf_w', [d]], ['lnf_b', [d]]);
  return specs;
}

// Deterministic small RNG (mulberry32) + Box-Muller normals for init.
function makeInitRng(seed) {
  let a = seed >>> 0;
  let spare = null;
  const next = () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  next.normal = () => {
    if (spare !== null) { const v = spare; spare = null; return v; }
    let u = 0, v = 0;
    do { u = next(); } while (u === 0);
    v = next();
    const r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  };
  return next;
}

export class ChintanLM {
  constructor(config = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    // Assistant persona tag used in prompts ("You: ...\nChintan:").
    // Weights files carry their own (payload.assistant_name, set in
    // loadWeights); legacy sparklm-q8-v1 files used "Spark".
    this.assistantName = 'Chintan';
    this.params = new Map();
    this.paramList = [];
    this._masks = new Map();
    for (const [name, shape] of tensorSpecs(this.config)) {
      const t = new Tensor(new Float32Array(shape.reduce((x, y) => x * y, 1)), shape, true);
      this.params.set(name, t);
      this.paramList.push(t);
    }
  }

  p(name) {
    return this.params.get(name);
  }

  numParams() {
    return this.paramList.reduce((s, t) => s + t.data.length, 0);
  }

  zeroGrads() {
    for (const t of this.paramList) t.zeroGrad();
  }

  /** Random init matching the Python side's scale choices (not identical values). */
  initRandom(seed = 42) {
    const rng = makeInitRng(seed);
    for (const [name, t] of this.params) {
      const d = t.data;
      if (name.endsWith('_w') && !name.includes('ln')) {
        for (let i = 0; i < d.length; i++) d[i] = rng.normal() * 0.02;
      } else if (name === 'wte' || name === 'wpe') {
        for (let i = 0; i < d.length; i++) d[i] = rng.normal() * 0.02;
      } else if (name.includes('ln') && name.endsWith('_w')) {
        d.fill(1);
      } else {
        d.fill(0);
      }
      t.zeroGrad();
    }
    return this;
  }

  causalMask(T) {
    if (!this._masks.has(T)) {
      const data = new Float32Array(T * T);
      for (let i = 0; i < T; i++) {
        for (let j = 0; j < T; j++) data[i * T + j] = j > i ? -1e9 : 0;
      }
      this._masks.set(T, new Tensor(data, [T, T], false));
    }
    return this._masks.get(T);
  }

  /**
   * Forward pass. ids: Int32Array of length B*T (batch-major).
   * Returns logits Tensor of shape [B*T, vocab].
   */
  forward(ids, B, T) {
    const cfg = this.config;
    const C = cfg.d_model, H = cfg.n_head, Dh = C / H, V = cfg.vocab_size;
    const N = B * T;
    if (ids.length !== N) throw new Error(`forward: expected ${N} ids, got ${ids.length}`);
    const pos = new Int32Array(N);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) pos[b * T + t] = t;

    let x = add(embedding(this.p('wte'), ids), embedding(this.p('wpe'), pos));
    x = reshape(x, [B, T, C]);
    const mask = this.causalMask(T);
    const scale = 1 / Math.sqrt(Dh);

    for (let li = 0; li < cfg.n_layer; li++) {
      const p = `l${li}.`;
      // ---- attention block ----
      const residual = x;
      const h = layerNorm(x, this.p(p + 'ln1_w'), this.p(p + 'ln1_b'), cfg.ln_eps);
      const h2 = reshape(h, [N, C]);
      const qkv = add(matmul(h2, this.p(p + 'attn_qkv_w')), this.p(p + 'attn_qkv_b'));
      const qkv4 = reshape(qkv, [B, T, 3, C]);
      const parts = [0, 1, 2].map((s) => reshape(narrow(qkv4, 2, s, 1), [B, T, C]));
      const splitHeads = (t) => reshape(
        transpose(reshape(t, [B, T, H, Dh]), [0, 2, 1, 3]), [B * H, T, Dh]);
      const [qh, kh, vh] = parts.map(splitHeads);
      let scores = matmul(qh, transpose(kh, [0, 2, 1]));
      scores = mulScalar(scores, scale);
      scores = add(scores, mask);
      const attn = softmax(scores);
      const yh = matmul(attn, vh);                                   // [B*H, T, Dh]
      let y = reshape(yh, [B, H, T, Dh]);
      y = transpose(y, [0, 2, 1, 3]);
      y = reshape(y, [N, C]);
      const attnOut = add(matmul(y, this.p(p + 'attn_out_w')), this.p(p + 'attn_out_b'));
      x = add(residual, reshape(attnOut, [B, T, C]));

      // ---- MLP block ----
      const residual2 = x;
      const h3 = layerNorm(x, this.p(p + 'ln2_w'), this.p(p + 'ln2_b'), cfg.ln_eps);
      const h3d = reshape(h3, [N, C]);
      const fc = gelu(add(matmul(h3d, this.p(p + 'fc_w')), this.p(p + 'fc_b')));
      const fc2 = add(matmul(fc, this.p(p + 'fc2_w')), this.p(p + 'fc2_b'));
      x = add(residual2, reshape(fc2, [B, T, C]));
    }

    const hf = layerNorm(x, this.p('lnf_w'), this.p('lnf_b'), cfg.ln_eps);
    const hf2 = reshape(hf, [N, C]);
    return matmul(hf2, transpose(this.p('wte'), [1, 0]));
  }

  // ---------------------------------------------------------- KV-cache decode
  /**
   * Allocate a KV cache for incremental decoding: one Float32Array per layer
   * for keys and values, shape [maxLen, d_model], token-major with all heads
   * concatenated inside each token's d_model slice. maxLen is clamped to the
   * model's context_len.
   */
  createKVCache(maxLen = this.config.context_len) {
    const { n_layer, d_model, context_len } = this.config;
    const len = Math.min(maxLen, context_len);
    return {
      maxLen: len,
      len: 0,
      K: Array.from({ length: n_layer }, () => new Float32Array(len * d_model)),
      V: Array.from({ length: n_layer }, () => new Float32Array(len * d_model)),
    };
  }

  /**
   * Decode ONE token at position cache.len using the cached K/V of earlier
   * tokens. Returns fresh logits (Float32Array[vocab_size]) for the next token
   * and advances cache.len.
   *
   * The raw loops below deliberately mirror the float32 accumulation order of
   * the Tensor ops (matmul i-k-j, softmax's unrounded double sum, the exact
   * layerNorm/gelu expressions), so cached decoding is token-for-token
   * identical to forward() -- tests/run-tests.mjs pins the logits equality.
   */
  forwardStep(tokenId, cache) {
    const cfg = this.config;
    const C = cfg.d_model, H = cfg.n_head, L = cfg.n_layer;
    const Dh = C / H, M = cfg.mlp_ratio * C, V = cfg.vocab_size;
    const eps = cfg.ln_eps, scale = 1 / Math.sqrt(Dh);
    const t = cache.len;
    if (t >= cache.maxLen || t >= cfg.context_len) {
      throw new Error(`forwardStep: cache full at position ${t} (re-prefill the window)`);
    }
    const wte = this.p('wte').data, wpe = this.p('wpe').data;

    // x = token_emb(id) + pos_emb(t)
    const x = new Float32Array(C);
    for (let j = 0; j < C; j++) x[j] = wte[tokenId * C + j] + wpe[t * C + j];

    const h = new Float32Array(C);
    const qkv = new Float32Array(3 * C);
    const y = new Float32Array(C);
    const tmpC = new Float32Array(C);
    const fc = new Float32Array(M);
    const headOut = new Float32Array(Dh);
    const scores = new Float32Array(t + 1);
    const probs = new Float32Array(t + 1);

    for (let li = 0; li < L; li++) {
      const pre = `l${li}.`;

      // ---- attention block ----
      layerNormRowInto(x, h, C, this.p(pre + 'ln1_w').data, this.p(pre + 'ln1_b').data, eps);
      linearRowInto(qkv, h, this.p(pre + 'attn_qkv_w').data, this.p(pre + 'attn_qkv_b').data, C, 3 * C);
      const Kc = cache.K[li], Vc = cache.V[li];
      const off = t * C;
      for (let j = 0; j < C; j++) {
        Kc[off + j] = qkv[C + j];        // key = qkv[C .. 2C)
        Vc[off + j] = qkv[2 * C + j];    // value = qkv[2C .. 3C)
      }
      for (let hi = 0; hi < H; hi++) {
        const ho = hi * Dh;
        // scores[s] = q_h . k_h[s], float32 accumulation with kk ascending
        scores.fill(0);
        for (let kk = 0; kk < Dh; kk++) {
          const qv = qkv[ho + kk];
          for (let s = 0; s <= t; s++) {
            scores[s] = scores[s] + qv * Kc[s * C + ho + kk];
          }
        }
        // scale, causal mask (+0 for every cached s <= t), softmax over s
        let max = -Infinity;
        for (let s = 0; s <= t; s++) {
          scores[s] = scores[s] * scale + 0;
          if (scores[s] > max) max = scores[s];
        }
        let sum = 0;
        for (let s = 0; s <= t; s++) {
          const e = Math.exp(scores[s] - max);
          probs[s] = e; // store float32, but sum the unrounded e like tensor.js
          sum += e;
        }
        const inv = 1 / sum;
        for (let s = 0; s <= t; s++) probs[s] *= inv;
        // headOut = sum_s probs[s] * v_h[s], float32 with s ascending
        headOut.fill(0);
        for (let s = 0; s <= t; s++) {
          const a = probs[s];
          const vBase = s * C + ho;
          for (let d = 0; d < Dh; d++) headOut[d] = headOut[d] + a * Vc[vBase + d];
        }
        y.set(headOut, ho);
      }
      linearRowInto(tmpC, y, this.p(pre + 'attn_out_w').data, this.p(pre + 'attn_out_b').data, C, C);
      for (let j = 0; j < C; j++) x[j] = x[j] + tmpC[j];

      // ---- MLP block ----
      layerNormRowInto(x, h, C, this.p(pre + 'ln2_w').data, this.p(pre + 'ln2_b').data, eps);
      linearRowInto(fc, h, this.p(pre + 'fc_w').data, this.p(pre + 'fc_b').data, C, M);
      for (let j = 0; j < M; j++) {
        const v = fc[j];
        // identical expression to gelu() in tensor.js
        fc[j] = 0.5 * v * (1 + Math.tanh(KV_GELU_C * (v + 0.044715 * v * v * v)));
      }
      linearRowInto(tmpC, fc, this.p(pre + 'fc2_w').data, this.p(pre + 'fc2_b').data, M, C);
      for (let j = 0; j < C; j++) x[j] = x[j] + tmpC[j];
    }

    const hf = new Float32Array(C);
    layerNormRowInto(x, hf, C, this.p('lnf_w').data, this.p('lnf_b').data, eps);
    // logits = hf @ wte^T (i-k-j float32 accumulation, k ascending)
    const logits = new Float32Array(V);
    for (let kk = 0; kk < C; kk++) {
      const a = hf[kk];
      for (let j = 0; j < V; j++) logits[j] = logits[j] + a * wte[j * C + kk];
    }
    cache.len = t + 1;
    return logits;
  }

  /**
   * Reset cache, feed the window ids[0..n-2], then return logits for ids[n-1]
   * (the same row forward() gives for that window). The window is the last
   * cache.maxLen ids, exactly like generate(): when it slides, positions
   * restart at 0, which is why a slide requires re-prefilling.
   */
  prefillCache(ids, cache) {
    cache.len = 0;
    const n = ids.length;
    if (n === 0) return null;
    const ctx = n > cache.maxLen ? ids.slice(n - cache.maxLen) : ids;
    for (let i = 0; i < ctx.length - 1; i++) this.forwardStep(ctx[i], cache);
    return this.forwardStep(ctx[ctx.length - 1], cache);
  }

  /**
   * Autoregressive sampling. Options:
   *   maxNewTokens, temperature (<=0.01 = greedy), topK (0 = off),
   *   topP (1 = off), rng () => [0,1), decode (ids => string),
   *   stopStrings (strings that end generation; stripped from output).
   * Uses the KV cache: one forward step per new token while the window is
   * unchanged, re-prefilling only when the context window slides.
   */
  generate(promptIds, opts = {}) {
    const {
      maxNewTokens = 80, temperature = 0.8, topK = 40, topP = 0.95,
      rng = Math.random, decode = null, stopStrings = [],
    } = opts;
    const ctxMax = this.config.context_len;
    const ids = promptIds.slice();
    const out = [];
    let text = '';
    let cache = null;
    for (let step = 0; step < maxNewTokens; step++) {
      let row;
      if (!cache || cache.len !== Math.min(ids.length, ctxMax) - 1) {
        cache = this.createKVCache(ctxMax);
        row = this.prefillCache(ids, cache);
      } else {
        row = this.forwardStep(ids[ids.length - 1], cache);
      }
      if (!row) break; // empty prompt
      const next = sampleToken(row, temperature, topK, topP, rng);
      out.push(next);
      ids.push(next);
      if (decode && stopStrings.length) {
        text = decode(out);
        let stopped = false;
        for (const s of stopStrings) {
          if (text.endsWith(s)) {
            text = text.slice(0, text.length - s.length);
            stopped = true;
            break;
          }
        }
        if (stopped) break;
      }
    }
    return { tokens: out, text: decode ? decode(out) : text };
  }

  // ------------------------------------------------------------- weights io
  /** Load a weights payload ({config, tensors}) in float or int8-q8 form. */
  loadWeights(payload) {
    // Persona tag travels inside the file; legacy files predate the field.
    this.assistantName = payload.assistant_name
      || (payload.format && payload.format.includes('sparklm') ? 'Spark' : 'Chintan');
    const tensors = payload.tensors;
    for (const [name, shape] of tensorSpecs(this.config)) {
      const entry = tensors[name];
      if (!entry) throw new Error(`loadWeights: missing tensor ${name}`);
      const param = this.p(name);
      let data;
      if (entry.dtype === 'int8') {
        const scale = entry.scale;
        data = new Float32Array(entry.data.length);
        for (let i = 0; i < data.length; i++) data[i] = entry.data[i] * scale;
      } else {
        data = Float32Array.from(entry.data);
      }
      if (data.length !== param.data.length) {
        throw new Error(`loadWeights: ${name} has ${data.length} values, model expects ${param.data.length}`);
      }
      param.data = data;
      param.grad = new Float32Array(data.length);
      param.shape = shape.slice();
    }
    this._masks.clear();
    return this;
  }

  /** Export weights in the same int8-quantized format the Python side writes. */
  exportWeightsQ8(tokenizerJson = null) {
    const tensors = {};
    for (const [name, t] of this.params) {
      let max = 0;
      for (let i = 0; i < t.data.length; i++) {
        const a = Math.abs(t.data[i]);
        if (a > max) max = a;
      }
      const scale = max > 0 ? max / 127 : 1;
      const data = new Array(t.data.length);
      for (let i = 0; i < t.data.length; i++) {
        let q = Math.round(t.data[i] / scale);
        if (q > 127) q = 127; else if (q < -127) q = -127;
        data[i] = q;
      }
      tensors[name] = { shape: t.shape.slice(), dtype: 'int8', scale, data };
    }
    return {
      format: 'chintan-q8-v1',
      assistant_name: this.assistantName,
      config: { ...this.config },
      tokenizer: tokenizerJson,
      tensors,
    };
  }
}

/**
 * Sample one token. options.repetitionPenalty (>1 discourages tokens in
 * options.penalizeIds -- CTRL-style: positive logits / penalty, negative
 * logits × penalty) is the main defence against tiny-model repetition
 * loops; options.penalizeIds is typically the ids generated so far in
 * this reply (plus optionally recent prompt ids).
 */
export function sampleToken(logits, temperature = 0.8, topK = 40, topP = 0.95, rng = Math.random, options = {}) {
  const V = logits.length;
  const { repetitionPenalty = 1.0, penalizeIds = null } = options || {};
  let work = logits;
  if (repetitionPenalty !== 1.0 && penalizeIds && penalizeIds.length) {
    work = Float32Array.from(logits);
    for (const id of new Set(penalizeIds)) {
      if (id < 0 || id >= V) continue;
      work[id] = work[id] > 0 ? work[id] / repetitionPenalty : work[id] * repetitionPenalty;
    }
  }
  if (temperature <= 0.01) {
    let best = 0;
    for (let i = 1; i < V; i++) if (work[i] > work[best]) best = i;
    return best;
  }
  const scaled = new Float32Array(V);
  let max = -Infinity;
  for (let i = 0; i < V; i++) { scaled[i] = work[i] / temperature; if (scaled[i] > max) max = scaled[i]; }
  const probs = new Float32Array(V);
  let sum = 0;
  for (let i = 0; i < V; i++) { probs[i] = Math.exp(scaled[i] - max); sum += probs[i]; }
  const order = Array.from({ length: V }, (_, i) => i).sort((x, y) => probs[y] - probs[x]);
  let cutoff = V;
  if (topK > 0) cutoff = Math.min(cutoff, topK);
  if (topP < 1) {
    let cum = 0;
    for (let i = 0; i < order.length; i++) {
      cum += probs[order[i]] / sum;
      if (cum >= topP) { cutoff = Math.min(cutoff, i + 1); break; }
    }
  }
  let total = 0;
  for (let i = 0; i < cutoff; i++) total += probs[order[i]];
  let r = rng() * total;
  for (let i = 0; i < cutoff; i++) {
    r -= probs[order[i]];
    if (r <= 0) return order[i];
  }
  return order[0];
}
