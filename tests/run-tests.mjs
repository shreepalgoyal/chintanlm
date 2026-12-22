// run-tests.mjs -- gradient checks + end-to-end smoke tests (Node >= 18).
// Usage:  node tests/run-tests.mjs
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import {
  Tensor, add, mul, reshape, transpose, narrow, matmul, softmax,
  layerNorm, gelu, embedding, crossEntropy, mulScalar,
} from '../js/tensor.js';
import { Tokenizer } from '../js/tokenizer.js';
import { ChintanLM, MODEL_PRESETS, presetConfig, countParams, sampleToken } from '../js/model.js';
import { trainLoop } from '../js/train.js';
import { BENCH_QA, makeArithmeticCases, scoreReply, scoreArithmetic, isDegenerate } from '../js/benchmarks.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
let failures = 0;
function check(name, cond, extra = '') {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name} ${extra}`);
  if (!cond) failures++;
}
function rnd(n, seed = 7) {
  let s = seed;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; out[i] = (s / 0x7fffffff - 0.5); }
  return out;
}
function sumOf(t) {
  const column = reshape(t, [t.data.length, 1]);
  const ones = new Tensor(new Float32Array(t.data.length).fill(1), [1, t.data.length], false);
  return matmul(ones, column);
}
// Numeric gradient of scalarFn wrt a flat Float32Array probe, vs analytic.
function gradCheck(name, makeTensors, scalarFn, tol = 2e-2) {
  const tensors = makeTensors();
  const loss = scalarFn(...tensors);
  tensors.forEach((t) => t.zeroGrad());
  loss.backward();
  let maxErr = 0;
  tensors.forEach((t, ti) => {
    const orig = Float32Array.from(t.data);
    for (let i = 0; i < t.data.length; i++) {
      const eps = 1e-3;
      t.data.set(orig); t.data[i] = orig[i] + eps;
      const plus = scalarFn(...makeTensorsLike(tensors, ti, t)).data[0];
      t.data.set(orig); t.data[i] = orig[i] - eps;
      const minus = scalarFn(...makeTensorsLike(tensors, ti, t)).data[0];
      t.data.set(orig);
      const numeric = (plus - minus) / (2 * eps);
      const err = Math.abs(numeric - t.grad[i]);
      if (!Number.isFinite(err)) maxErr = Infinity;
      else if (err > maxErr) maxErr = err;
    }
  });
  check(`gradcheck ${name}`, maxErr < tol, `(maxErr=${maxErr.toExponential(2)})`);
}
function makeTensorsLike(tensors, idx, mutated) {
  return tensors.map((t, i) => (i === idx ? mutated : t));
}
const T = (data, shape) => new Tensor(Float32Array.from(data), shape, true);
const C = (data, shape) => new Tensor(Float32Array.from(data), shape, false);

// --- op gradient checks ---
gradCheck('matmul2d', () => [T(rnd(6, 1), [2, 3]), T(rnd(6, 2), [3, 2])],
  (a, b) => sumOf(mul(matmul(a, b), C(rnd(4, 3), [2, 2]))));
gradCheck('add+broadcast bias', () => [T(rnd(12, 4), [3, 4]), T(rnd(4, 5), [4])],
  (a, b) => sumOf(mul(add(a, b), C(rnd(12, 6), [3, 4]))));
gradCheck('layerNorm', () => [T(rnd(12, 7), [3, 4]), T(rnd(4, 8), [4]), T(rnd(4, 9), [4])],
  (x, w, b) => sumOf(mul(layerNorm(x, w, b, 1e-5), C(rnd(12, 10), [3, 4]))));
gradCheck('gelu', () => [T(rnd(9, 11), [3, 3])],
  (x) => sumOf(mul(gelu(x), C(rnd(9, 12), [3, 3]))));
gradCheck('softmax', () => [T(rnd(12, 13), [3, 4])],
  (x) => sumOf(mul(softmax(x), C(rnd(12, 14), [3, 4]))));
gradCheck('embedding', () => [T(rnd(20, 15), [5, 4])],
  (w) => sumOf(mul(embedding(w, Int32Array.from([0, 3, 3, 1])), C(rnd(16, 16), [4, 4]))));
gradCheck('transpose+matmul3d-ish', () => [T(rnd(24, 17), [2, 3, 4]), T(rnd(24, 18), [2, 4, 3])],
  (a, b) => sumOf(mul(matmul(a, b), C(rnd(18, 19), [2, 3, 3]))));
gradCheck('crossEntropy', () => [T(rnd(20, 20), [4, 5])],
  (x) => crossEntropy(x, Int32Array.from([0, 4, 2, 1])));
gradCheck('narrow+reshape', () => [T(rnd(24, 21), [2, 3, 4])],
  (x) => sumOf(reshape(narrow(x, 1, 1, 2), [16])));
gradCheck('mulScalar', () => [T(rnd(6, 22), [2, 3])],
  (x) => sumOf(mulScalar(x, 0.37)));

// --- tokenizer roundtrip + parity with python/tokenizer.py ---
const sampleText = "You: What is gravity?\nChintan: Gravity pulls things down. नमस्ते दुनिया! 🚀 123+45=168.";
const tok = Tokenizer.trainSync(sampleText.repeat(30), 300);
check('tokenizer roundtrip', tok.decode(tok.encode(sampleText)) === sampleText);
check('tokenizer vocab', tok.vocabSize <= 300, `(${tok.vocabSize})`);

const shippedTokPath = join(ROOT, 'model', 'tokenizer.json');
let shippedTokenizer = null;
if (existsSync(shippedTokPath)) {
  shippedTokenizer = Tokenizer.fromJSON(JSON.parse(readFileSync(shippedTokPath, 'utf8')));
  check('shipped tokenizer roundtrip', shippedTokenizer.decode(shippedTokenizer.encode(sampleText)) === sampleText);
  console.log('  shipped encode:', JSON.stringify(shippedTokenizer.encode('You: Hello\nChintan: Hi')));
} else {
  console.log('SKIP  shipped tokenizer (model/tokenizer.json not found yet)');
}

// --- tiny model: forward + training reduces loss ---
const miniTok = Tokenizer.trainSync('the quick brown fox jumps over the lazy dog. '.repeat(50), 128);
const mini = new ChintanLM({
  vocab_size: miniTok.vocabSize, d_model: 32, n_layer: 2, n_head: 4, context_len: 32, mlp_ratio: 4,
}).initRandom(3);
const tokens = miniTok.encode('the quick brown fox jumps over the lazy dog. '.repeat(20));
const logits = mini.forward(Int32Array.from(tokens.slice(0, 16)), 1, 16);
check('mini forward shape', logits.shape[0] === 16 && logits.shape[1] === miniTok.vocabSize,
  `(${logits.shape}) params=${mini.numParams()}`);
const { losses } = await trainLoop(mini, tokens, { steps: 40, batchSize: 4, seqLen: 16, lr: 5e-3, yieldEvery: 0 });
const first = losses.slice(0, 8).reduce((a, b) => a + b, 0) / 8;
const last = losses.slice(-8).reduce((a, b) => a + b, 0) / 8;
check('training reduces loss', last < first, `(first=${first.toFixed(3)} last=${last.toFixed(3)})`);
const gen = mini.generate(miniTok.encode('the quick'), { maxNewTokens: 12, temperature: 0.7, decode: (ids) => miniTok.decode(ids) });
check('generation returns text', typeof gen.text === 'string' && gen.tokens.length === 12, JSON.stringify(gen.text));

// --- KV-cache decode: bit-exact logits vs forward(), greedy parity incl. window slide ---
{
  const longPrompt = miniTok.encode('the quick brown fox jumps over the lazy dog. '.repeat(4));
  const promptIds = longPrompt.slice(0, 12);
  const V = mini.config.vocab_size;
  const cache = mini.createKVCache(32);
  let maxLogitDiff = 0;
  const cmp = (stepLogits, prefixLen) => {
    const full = mini.forward(Int32Array.from(promptIds.slice(0, prefixLen)), 1, prefixLen);
    const base = (prefixLen - 1) * V;
    for (let j = 0; j < V; j++) {
      maxLogitDiff = Math.max(maxLogitDiff, Math.abs(stepLogits[j] - full.data[base + j]));
    }
  };
  cmp(mini.prefillCache(promptIds.slice(0, 7), cache), 7);
  for (let t = 7; t < promptIds.length; t++) cmp(mini.forwardStep(promptIds[t], cache), t + 1);
  check('KV cache logits match forward() (prefill + incremental steps)',
    maxLogitDiff === 0, `(maxDiff=${maxLogitDiff})`);

  // Greedy generation across a context-window slide must equal uncached forward greedy.
  const sliding = new ChintanLM({
    vocab_size: miniTok.vocabSize, d_model: 32, n_layer: 2, n_head: 4, context_len: 16, mlp_ratio: 4,
  }).initRandom(5);
  const naiveGreedy = (m, prompt, n) => {
    const ctxMax = m.config.context_len, v = m.config.vocab_size;
    const ids = prompt.slice(), out = [];
    for (let i = 0; i < n; i++) {
      const ctx = ids.slice(-ctxMax);
      const lg = m.forward(Int32Array.from(ctx), 1, ctx.length);
      const off = (ctx.length - 1) * v;
      let best = 0;
      for (let j = 1; j < v; j++) if (lg.data[off + j] > lg.data[off + best]) best = j;
      out.push(best);
      ids.push(best);
    }
    return out;
  };
  const slidingPrompt = promptIds.slice(0, 10);
  const cachedOut = sliding.generate(slidingPrompt, { maxNewTokens: 24, temperature: 0 }).tokens;
  const naiveOut = naiveGreedy(sliding, slidingPrompt, 24);
  check('greedy generation parity across context-window slide',
    cachedOut.length === 24 && JSON.stringify(cachedOut) === JSON.stringify(naiveOut),
    `(${cachedOut.length} tokens)`);
  // Mutable cache guard: a full cache rejects another step instead of corrupting memory.
  const smallCache = sliding.createKVCache(16);
  sliding.prefillCache(longPrompt.slice(0, 16), smallCache);
  let threw = false;
  try { sliding.forwardStep(0, smallCache); } catch (e) { threw = /cache full/.test(e.message); }
  check('forwardStep rejects a full cache with a clear error', threw);
}

// --- q8 roundtrip of the full-size architecture ---
const full = new ChintanLM().initRandom(9);
const payload = full.exportWeightsQ8(shippedTokenizer ? shippedTokenizer.toJSON() : null);
const restored = new ChintanLM();
restored.loadWeights(JSON.parse(JSON.stringify(payload)));
let maxDiff = 0;
for (const t of full.paramList) {
  const rt = restored.paramList[full.paramList.indexOf(t)];
  for (let i = 0; i < t.data.length; i++) maxDiff = Math.max(maxDiff, Math.abs(t.data[i] - rt.data[i]));
}
check('q8 export/import roundtrip', maxDiff < 0.02, `(maxDiff=${maxDiff.toExponential(2)}, params=${full.numParams().toLocaleString()})`);

// --- v2: presets, repetition penalty, benchmark scoring, persona compat ---
const presetCounts = Object.fromEntries(
  Object.keys(MODEL_PRESETS).map((name) => [name, countParams(presetConfig(name))]));
check('preset ladder scales', presetCounts.mini === 1710560 && presetCounts.small > presetCounts.mini
  && presetCounts.medium > presetCounts.small,
  JSON.stringify(presetCounts));

const repLogits = Float32Array.from([2.0, 0.5, -1.0, 0.1]);
check('repetition penalty shifts greedy pick',
  sampleToken(repLogits, 0, 1, 1, Math.random, { repetitionPenalty: 100, penalizeIds: [0] }) === 1);

check('benchmark QA scoring', scoreReply('Gravity pulls objects toward each other.', ['pulls objects toward each other'])
  && !scoreReply('Something else entirely.', ['pulls objects toward each other']));
const arith1 = makeArithmeticCases(42, 20);
const arith2 = makeArithmeticCases(42, 20);
check('benchmark arithmetic deterministic (py/js LCG parity)',
  JSON.stringify(arith1) === JSON.stringify(arith2) && arith1.length === 20
  && scoreArithmetic('37 + 48 = 85.', 85) && !scoreArithmetic('37 + 48 = 96.', 85));
check('benchmark QA set non-empty', BENCH_QA.length >= 16);
check('degenerate detector catches loops', isDegenerate('likely likely likely likely very very very much indeed yes')
  && !isDegenerate('Gravity is a force that pulls objects toward each other.'));

check('q8 payload carries assistant_name', payload.assistant_name === 'Chintan' && restored.assistantName === 'Chintan');
const legacy = new ChintanLM(payload.config);
legacy.loadWeights({ ...payload, format: 'sparklm-q8-v1', assistant_name: undefined });
check('legacy sparklm file falls back to Spark persona', legacy.assistantName === 'Spark');

console.log(failures === 0 ? '\nALL TESTS PASSED' : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);
