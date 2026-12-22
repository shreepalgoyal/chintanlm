// parity-check.mjs -- emit JS-side reference values for tests/run-python-tests.py.
//
// Prints JSON: tokenizer ids for a sample string plus greedy (argmax, no
// penalties) token ids for two prompts with the shipped weights. The Python
// test suite reproduces the same numbers with python/model.py + tokenizer.py
// and fails if the two twins ever disagree.
//
// Usage:  node tests/parity-check.mjs [weights.json]
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { ChintanLM } from '../js/model.js';
import { Tokenizer } from '../js/tokenizer.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const weightsPath = process.argv[2] || join(ROOT, 'model', 'weights.q8.json');
const payload = JSON.parse(readFileSync(weightsPath, 'utf8'));
const tok = Tokenizer.fromJSON(payload.tokenizer);
const model = new ChintanLM(payload.config);
model.loadWeights(payload);
const V = model.config.vocab_size;
const ctxMax = model.config.context_len;
const assistant = model.assistantName || payload.assistant_name || 'Chintan';

function greedyIds(prompt, n) {
  const ids = tok.encode(prompt);
  const out = [];
  for (let i = 0; i < n; i++) {
    const ctx = ids.slice(-ctxMax);
    const logits = model.forward(Int32Array.from(ctx), 1, ctx.length);
    const base = (ctx.length - 1) * V;
    let best = 0;
    for (let j = 1; j < V; j++) if (logits.data[base + j] > logits.data[base + best]) best = j;
    out.push(best);
    ids.push(best);
  }
  return out;
}

const prompts = [
  `You: What is gravity?\n${assistant}:`,
  `You: Namaste, kaise ho?\n${assistant}:`,
];

console.log(JSON.stringify({
  encode: {
    text: 'You: Hello\nChintan: Hi',
    ids: tok.encode('You: Hello\nChintan: Hi'),
  },
  greedy: prompts.map((prompt) => ({ prompt, ids: greedyIds(prompt, 16) })),
}));
