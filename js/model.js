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

  /**
   * Autoregressive sampling. Options:
   *   maxNewTokens, temperature (<=0.01 = greedy), topK (0 = off),
   *   topP (1 = off), rng () => [0,1), decode (ids => string),
   *   stopStrings (strings that end generation; stripped from output).
   */
  generate(promptIds, opts = {}) {
    const {
      maxNewTokens = 80, temperature = 0.8, topK = 40, topP = 0.95,
      rng = Math.random, decode = null, stopStrings = [],
    } = opts;
    const V = this.config.vocab_size;
    const ids = promptIds.slice();
    const out = [];
    let text = '';
    for (let step = 0; step < maxNewTokens; step++) {
      const ctx = ids.slice(-this.config.context_len);
      const logits = this.forward(Int32Array.from(ctx), 1, ctx.length);
      const off = (ctx.length - 1) * V;
      const row = logits.data.subarray(off, off + V);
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
