// train.js -- training loop for ChintanLM in the browser.
//
// Same recipe as python/train.py: AdamW (betas 0.9/0.95, weight decay 0.1),
// warmup + cosine LR decay, global-norm gradient clipping at 1.0, random
// contiguous batches from a token stream.
//
// The loop is async by design: it yields to the event loop between steps so
// the page (and the loss chart) stays alive on phones. On a modern laptop
// expect a few steps per second with the default batch 8 x seq 64; on an
// iPhone, use smaller batches.

import { crossEntropy } from './tensor.js';

export function makeRng(seed = 42) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function cosineLR(step, total, warmup, lr, minLr) {
  if (step < warmup) return lr * (step + 1) / Math.max(1, warmup);
  if (step >= total) return minLr;
  const t = (step - warmup) / Math.max(1, total - warmup);
  return minLr + 0.5 * (lr - minLr) * (1 + Math.cos(Math.PI * t));
}

export class AdamW {
  constructor(params, { lr = 3e-3, betas = [0.9, 0.95], eps = 1e-8, weightDecay = 0.1 } = {}) {
    this.params = params;
    this.lr = lr;
    this.b1 = betas[0];
    this.b2 = betas[1];
    this.eps = eps;
    this.weightDecay = weightDecay;
    this.t = 0;
    this.m = params.map((p) => new Float32Array(p.data.length));
    this.v = params.map((p) => new Float32Array(p.data.length));
  }

  step(lr = this.lr) {
    this.t += 1;
    const { b1, b2, eps, weightDecay } = this;
    const bc1 = 1 - Math.pow(b1, this.t);
    const bc2 = 1 - Math.pow(b2, this.t);
    for (let pi = 0; pi < this.params.length; pi++) {
      const p = this.params[pi];
      if (!p.grad) continue;
      const m = this.m[pi], v = this.v[pi];
      const pd = p.data, gd = p.grad;
      for (let i = 0; i < pd.length; i++) {
        const g = gd[i];
        m[i] = b1 * m[i] + (1 - b1) * g;
        v[i] = b2 * v[i] + (1 - b2) * g * g;
        const mHat = m[i] / bc1;
        const vHat = v[i] / bc2;
        pd[i] -= lr * (mHat / (Math.sqrt(vHat) + eps) + weightDecay * pd[i]);
      }
    }
  }
}

export function clipGradNorm(params, maxNorm = 1.0) {
  let total = 0;
  for (const p of params) {
    if (!p.grad) continue;
    for (let i = 0; i < p.grad.length; i++) total += p.grad[i] * p.grad[i];
  }
  const norm = Math.sqrt(total);
  if (norm > maxNorm && norm > 0) {
    const scale = maxNorm / norm;
    for (const p of params) {
      if (!p.grad) continue;
      for (let i = 0; i < p.grad.length; i++) p.grad[i] *= scale;
    }
  }
  return norm;
}

/**
 * Sample random contiguous windows from a token stream.
 * tokens: number[] or Int32Array. Returns {inputs, targets} as
 * Int32Array(B*T) / Int32Array(B*T) ready for model.forward + crossEntropy.
 */
export function makeBatch(tokens, batchSize, seqLen, rng = Math.random) {
  const inputs = new Int32Array(batchSize * seqLen);
  const targets = new Int32Array(batchSize * seqLen);
  const maxStart = tokens.length - seqLen - 1;
  if (maxStart < 1) throw new Error('Training text is too short for the chosen sequence length. Add more text or reduce seq length.');
  for (let b = 0; b < batchSize; b++) {
    const start = Math.floor(rng() * maxStart);
    const off = b * seqLen;
    for (let t = 0; t < seqLen; t++) {
      inputs[off + t] = tokens[start + t];
      targets[off + t] = tokens[start + t + 1];
    }
  }
  return { inputs, targets, batchSize, seqLen };
}

export function trainStep(model, batch, optimizer, lr) {
  const { inputs, targets, batchSize, seqLen } = batch;
  const logits = model.forward(inputs, batchSize, seqLen);
  const loss = crossEntropy(logits, targets);
  model.zeroGrads();
  loss.backward();
  clipGradNorm(model.paramList, 1.0);
  optimizer.step(lr);
  return loss.data[0];
}

/**
 * Train for `steps` steps, yielding to the event loop regularly.
 * opts: {steps, batchSize, seqLen, lr, minLr, warmup, seed,
 *        onStep(step, loss, lr), shouldStop() => bool, yieldEvery}
 * Returns {losses: number[], stepsRun: number}.
 */
export async function trainLoop(model, tokens, opts = {}) {
  const {
    steps = 100, batchSize = 8, seqLen = 64,
    lr = 3e-3, minLr = 3e-4, warmup = Math.max(5, Math.floor(steps * 0.05)),
    seed = 42, onStep = null, shouldStop = null, yieldEvery = 1,
  } = opts;
  const rng = makeRng(seed);
  const optimizer = new AdamW(model.paramList, { lr });
  const losses = [];
  let stepsRun = 0;
  for (let step = 0; step < steps; step++) {
    if (shouldStop && shouldStop()) break;
    const curLr = cosineLR(step, steps, warmup, lr, minLr);
    const batch = makeBatch(tokens, batchSize, seqLen, rng);
    const loss = trainStep(model, batch, optimizer, curLr);
    losses.push(loss);
    stepsRun = step + 1;
    if (onStep) onStep(step, loss, curLr);
    if (yieldEvery > 0 && (step + 1) % yieldEvery === 0) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }
  return { losses, stepsRun, optimizer };
}
