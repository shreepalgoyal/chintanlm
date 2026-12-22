// benchmarks.js -- ChintanLM evaluation suites (browser side).
//
// Three deterministic suites, all computed locally with the model itself:
//   1. Greedy QA      -- fixed questions, greedy decoding, keyword hit-rate.
//   2. Arithmetic     -- generated sums (seeded LCG identical to
//                        python/benchmark.py), exact-answer check.
//   3. Perplexity     -- mean next-token NLL on held-out domain texts.
// Plus a generation-speed probe. Methodology: docs/BENCHMARKS.md.
// Scores are only comparable within the same suite/model/config.

export const BENCH_QA = [
  { category: 'Science', q: 'What is gravity?', expect: ['pulls objects toward each other'] },
  { category: 'Science', q: 'What is photosynthesis?', expect: ['sunlight', 'make food'] },
  { category: 'Science', q: 'Why is the sky blue?', expect: ['scatter'] },
  { category: 'Science', q: 'What is DNA?', expect: ['genetic', 'instructions'] },
  { category: 'India', q: 'What is the capital of India?', expect: ['New Delhi'] },
  { category: 'India', q: 'What is the capital of Rajasthan?', expect: ['Jaipur'] },
  { category: 'India', q: 'Who was Mahatma Gandhi?', expect: ['freedom', 'nonviolence'] },
  { category: 'India', q: 'When did India become independent?', expect: ['15 August 1947'] },
  { category: 'Code', q: 'Write a Python function to add two numbers.', expect: ['def add', 'return a + b'] },
  { category: 'Code', q: 'Write a Python loop to print numbers from 1 to 5.', expect: ['for i in range'] },
  { category: 'Study', q: 'Give me tips to study better for exams.', expect: ['test yourself', 'revise', 'timetable'] },
  { category: 'Life', q: 'How do I make masala chai?', expect: ['ginger', 'tea leaves', 'milk'] },
  { category: 'Hinglish', q: 'Namaste, kaise ho?', expect: ['Namaste', 'theek'] },
  { category: 'Identity', q: 'Who are you?', expect: ['Chintan', 'tiny'] },
  { category: 'Identity', q: 'Are you ChatGPT?', expect: ['No', 'tiny', 'browser'] },
  { category: 'Creative', q: 'Write a haiku about rain.', expect: ['rain'] },
];

// Held-out-ish domain texts for perplexity (not verbatim training lines).
export const BENCH_TEXTS = {
  science: 'The water cycle begins when the sun heats lakes, rivers and oceans, causing water to evaporate into the air. As the vapour rises and cools, it condenses into tiny droplets that form clouds. When droplets grow heavy enough, they fall back to Earth as rain or snow, collecting in streams and groundwater, and the cycle begins again.',
  code: 'def average_marks(marks):\n    total = 0\n    for mark in marks:\n        total = total + mark\n    return total / len(marks)\n\nresults = [72, 85, 91, 64]\nprint(average_marks(results))',
  hinglish: 'You: Aaj school mein kya hua?\nChintan: Aaj maths mein decimals seekhe. Teacher ne kaha ki roz dus sums practice karo, phir mistakes khatam ho jayengi.\nYou: Shaam ko kya karoge?\nChintan: Pehle homework karunga, phir doston ke saath cricket khelunga.',
};

// Deterministic LCG -- the Python benchmark uses the identical generator
// so both sides evaluate the exact same arithmetic cases.
export function makeArithmeticCases(seed = 42, count = 20) {
  let state = seed >>> 0;
  const rnd = () => {
    state = (Math.imul(state, 1103515245) + 12345) & 0x7fffffff;
    return state / 0x7fffffff;
  };
  const cases = [];
  for (let i = 0; i < count; i++) {
    const op = ['+', '-', 'x'][i % 3];
    let a, b, answer;
    if (op === 'x') {
      a = 3 + Math.floor(rnd() * 17);
      b = 3 + Math.floor(rnd() * 17);
      answer = a * b;
    } else {
      a = 11 + Math.floor(rnd() * 180);
      b = 11 + Math.floor(rnd() * 180);
      if (op === '-' && b > a) [a, b] = [b, a];
      answer = op === '+' ? a + b : a - b;
    }
    cases.push({ a, b, op, answer, q: `What is ${a} ${op} ${b}?` });
  }
  return cases;
}

const norm = (s) => s.toLowerCase().replace(/\s+/g, ' ').trim();

/** QA scoring: pass if any expected keyword phrase appears (greedy reply). */
export function scoreReply(reply, expect) {
  const text = norm(reply);
  return expect.some((phrase) => text.includes(norm(phrase)));
}

/** Arithmetic scoring: reply must contain "= <answer>" with word boundaries. */
export function scoreArithmetic(reply, answer) {
  const pattern = new RegExp(`=\\s*${answer}(?!\\d)`);
  return pattern.test(reply);
}

/** Degenerate-output heuristic used for auto-retry in chat.
 * tokensPerWord (optional): tokenizer fragments per word in the reply --
 * invented words shatter into many byte/subword tokens (>2.6), normal
 * text stays ~1-2. The app supplies it from its tokenizer. */
export function isDegenerate(text, tokensPerWord = null) {
  if (!text || text.trim().length < 8) return false;
  const words = text.toLowerCase().match(/[a-z]+/g) || [];
  if (words.length >= 8) {
    const unique = new Set(words).size;
    if (unique / words.length < 0.35) return true; // loop-y
    let run = 1, maxRun = 1;
    for (let i = 1; i < words.length; i++) {
      run = words[i] === words[i - 1] ? run + 1 : 1;
      maxRun = Math.max(maxRun, run);
    }
    if (maxRun >= 4) return true;
    const longWords = words.filter((w) => w.length > 14).length;
    if (longWords / words.length > 0.35) return true; // invented long words
    const veryLong = words.filter((w) => w.length > 11).length;
    if (veryLong / words.length > 0.3) return true;
    if (tokensPerWord !== null && tokensPerWord > 2.6) return true; // fragmented/invented vocab
  }
  const weird = (text.match(/[^\w\s.,;:!?'"()\-]/g) || []).length;
  if (weird / Math.max(1, text.length) > 0.2) return true;
  return false;
}
