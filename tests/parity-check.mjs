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
  // Uses the KV-cache path (same as the browser app) so Python parity also
  // covers incremental decoding.
  const ids = tok.encode(prompt);
  const out = [];
  const cache = model.createKVCache(ctxMax);
  let logits = model.prefillCache(ids, cache);
  for (let i = 0; i < n; i++) {
    if (!logits) break;
    let best = 0;
    for (let j = 1; j < V; j++) if (logits[j] > logits[best]) best = j;
    out.push(best);
    ids.push(best);
    if (i === n - 1) break;
    const windowLen = Math.min(ids.length, ctxMax);
    if (cache.len === windowLen - 1) {
      logits = model.forwardStep(ids[ids.length - 1], cache);
    } else {
      logits = model.prefillCache(ids, cache);
    }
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
