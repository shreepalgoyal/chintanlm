// tokenizer.js -- byte-level BPE tokenizer (JS twin of python/tokenizer.py).
//
// Both implementations MUST stay identical: same pre-tokenization regex,
// same frequency-weighted merge selection, same tie-breaking (highest count,
// then lexicographically smallest pair). tests/run-tests.mjs pins this.
//
// Byte-level means the first 256 tokens are raw UTF-8 bytes, so any text --
// English, Hindi, emoji, code -- can always be encoded. BPE merges then learn
// common pieces like " the" or "ing".

const PRETOKEN_RE = / ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+/g;

export function pretokenize(text) {
  return text.match(PRETOKEN_RE) || [];
}

function mergeSymbols(symbols, a, b, newId) {
  const out = [];
  let i = 0;
  while (i < symbols.length) {
    if (i < symbols.length - 1 && symbols[i] === a && symbols[i + 1] === b) {
      out.push(newId);
      i += 2;
    } else {
      out.push(symbols[i]);
      i += 1;
    }
  }
  return out;
}

// base64 helpers that work in both browsers and Node.
function bytesToB64(bytes) {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function b64ToBytes(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

export class Tokenizer {
  constructor(tokenBytes, merges) {
    this.tokenBytes = tokenBytes; // Array<Uint8Array>
    this.merges = merges;         // Array<[a, b]> token-id pairs, in rank order
    this.ranks = new Map();
    merges.forEach(([a, b], i) => this.ranks.set(a * 100000 + b, i));
  }

  get vocabSize() {
    return this.tokenBytes.length;
  }

  /**
   * Train BPE merges from raw text. Async so the UI stays responsive:
   * `await` points are inserted every few merges via onProgress callbacks
   * in the caller's loop (train() is chunked here to keep it simple/sync
   * for small texts; large texts still finish in ~seconds).
   */
  static trainSync(text, vocabSize = 768) {
    const encoder = new TextEncoder();
    const freq = new Map();
    for (const chunk of pretokenize(text)) {
      freq.set(chunk, (freq.get(chunk) || 0) + 1);
    }
    let types = [...freq.keys()].map((w) => Array.from(encoder.encode(w)));
    const freqs = [...freq.values()];

    const tokenBytes = [];
    for (let i = 0; i < 256; i++) tokenBytes.push(new Uint8Array([i]));
    const merges = [];

    const targetMerges = vocabSize - 256;
    for (let m = 0; m < targetMerges; m++) {
      const pairCounts = new Map();
      for (let t = 0; t < types.length; t++) {
        const symbols = types[t];
        const f = freqs[t];
        for (let i = 0; i < symbols.length - 1; i++) {
          const key = symbols[i] * 100000 + symbols[i + 1];
          pairCounts.set(key, (pairCounts.get(key) || 0) + f);
        }
      }
      if (pairCounts.size === 0) break;
      // Highest count wins; ties -> lexicographically smallest (a, b).
      let bestKey = null, bestCount = -1, bestA = Infinity, bestB = Infinity;
      for (const [key, count] of pairCounts) {
        const a = Math.floor(key / 100000), b = key % 100000;
        if (count > bestCount || (count === bestCount && (a < bestA || (a === bestA && b < bestB)))) {
          bestKey = key; bestCount = count; bestA = a; bestB = b;
        }
      }
      if (bestCount < 2) break;
      const newId = tokenBytes.length;
      const merged = new Uint8Array(tokenBytes[bestA].length + tokenBytes[bestB].length);
      merged.set(tokenBytes[bestA], 0);
      merged.set(tokenBytes[bestB], tokenBytes[bestA].length);
      tokenBytes.push(merged);
      merges.push([bestA, bestB]);
      types = types.map((s) => mergeSymbols(s, bestA, bestB, newId));
    }
    return new Tokenizer(tokenBytes, merges);
  }

  encodeChunk(chunk) {
    let symbols = Array.from(new TextEncoder().encode(chunk));
    while (symbols.length >= 2) {
      let bestRank = Infinity, bestA = -1, bestB = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = this.ranks.get(symbols[i] * 100000 + symbols[i + 1]);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank; bestA = symbols[i]; bestB = symbols[i + 1];
        }
      }
      if (bestA < 0) break;
      symbols = mergeSymbols(symbols, bestA, bestB, 256 + bestRank);
    }
    return symbols;
  }

  encode(text) {
    const ids = [];
    for (const chunk of pretokenize(text)) ids.push(...this.encodeChunk(chunk));
    return ids;
  }

  decode(ids) {
    let total = 0;
    for (const id of ids) if (this.tokenBytes[id]) total += this.tokenBytes[id].length;
    const bytes = new Uint8Array(total);
    let off = 0;
    for (const id of ids) {
      const chunk = this.tokenBytes[id];
      if (!chunk) continue;
      bytes.set(chunk, off);
      off += chunk.length;
    }
    return new TextDecoder('utf-8').decode(bytes);
  }

  toJSON() {
    return {
      type: 'byte-bpe',
      vocab_size: this.vocabSize,
      token_bytes_b64: this.tokenBytes.map(bytesToB64),
      merges: this.merges,
    };
  }

  static fromJSON(json) {
    const tokenBytes = json.token_bytes_b64.map(b64ToBytes);
    return new Tokenizer(tokenBytes, json.merges);
  }

  /** Byte length of a token id (for display / debugging). */
  tokenByteLength(id) {
    return this.tokenBytes[id] ? this.tokenBytes[id].length : 0;
  }
}
