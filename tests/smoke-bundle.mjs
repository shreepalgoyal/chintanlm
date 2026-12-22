// smoke-bundle.mjs -- run the *built* index.html app code headlessly.
//
// Extracts the inline module script from index.html, installs a tiny DOM
// stub, imports it, then drives the real UI handlers: load starter weights
// (embedded), send a chat message (greedy), and run a few training steps.
//
// Usage:  python3 tools/build_browser.py && node tests/smoke-bundle.mjs
import { readFileSync, writeFileSync, existsSync, unlinkSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { tmpdir } from 'node:os';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const indexPath = join(ROOT, 'index.html');
if (!existsSync(indexPath)) {
  console.log('SKIP: index.html not built yet (run: python3 tools/build_browser.py)');
  process.exit(0);
}
const html = readFileSync(indexPath, 'utf8');
const match = html.match(/<script type="module">([\s\S]*?)<\/script>/);
if (!match) { console.log('FAIL: no module script found in index.html'); process.exit(1); }
const bundlePath = join(tmpdir(), `chintan-bundle-${process.pid}-${Date.now()}.mjs`);
writeFileSync(bundlePath, match[1]);

// ---------------------------------------------------------------- DOM stub
const ctxStub = new Proxy({}, {
  get: (_t, prop) => (prop in _t ? _t[prop] : () => {}),
  set: (t, prop, v) => { t[prop] = v; return true; },
});
class El {
  constructor(tag = 'div') {
    this.tagName = tag; this.children = []; this.style = {}; this.dataset = {};
    this.classList = { add() {}, remove() {}, toggle() {} };
    this._listeners = {}; this.textContent = ''; this.value = '';
    this.disabled = false; this.scrollTop = 0; this.scrollHeight = 0;
    this.width = 800; this.height = 260; this.checked = false;
  }
  addEventListener(ev, fn) { (this._listeners[ev] ??= []).push(fn); }
  appendChild(c) { this.children.push(c); return c; }
  getContext() { return ctxStub; }
  focus() {}
  click() {}
  fire(ev, arg = {}) { (this._listeners[ev] || []).forEach((fn) => fn(arg)); }
}
const byId = new Map();
const created = [];
const defaults = {
  tempRange: '0.05', topKRange: '20', maxTokensSel: '30',
  stepsRange: '6', batchSel: '4', seqSel: '32', lrSel: '0.003',
  postTrainPrompt: 'You: Hello\nChintan:',
};
const _store = new Map();
globalThis.localStorage = {
  getItem: (k) => (_store.has(k) ? _store.get(k) : null),
  setItem: (k, v) => _store.set(k, String(v)),
  removeItem: (k) => _store.delete(k),
};
globalThis.getComputedStyle = () => ({ getPropertyValue: () => '#888888' });
globalThis.document = {
  documentElement: { dataset: {}, style: {} },
  addEventListener() {},
  getElementById(id) {
    if (!byId.has(id)) {
      const el = new El(id === 'lossCanvas' ? 'canvas' : 'div');
      el.value = defaults[id] ?? '';
      byId.set(id, el);
    }
    return byId.get(id);
  },
  createElement(tag) { const el = new El(tag); created.push(el); return el; },
  querySelectorAll() { return []; },
  querySelector(sel) { return sel.includes('trainMode') ? { value: 'finetune' } : null; },
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(label, cond, timeoutMs = 120000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    if (cond()) return true;
    await sleep(100);
  }
  console.log(`FAIL: timeout waiting for ${label}`);
  return false;
}
let failures = 0;
const check = (name, cond, extra = '') => {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name} ${extra}`);
  if (!cond) failures++;
};

// ------------------------------------------------------------------- drive
await import(bundlePath);
const pill = document.getElementById('statusPill');
check('embedded starter weights loaded', await waitFor('pill', () => /loaded|ready/i.test(pill.textContent)), pill.textContent);
check('model info populated', /1,710,560/.test(document.getElementById('infoParams').textContent),
  document.getElementById('infoParams').textContent);

// chat: greedy "What is gravity?"
document.getElementById('chatInput').value = 'What is gravity?';
const before = created.length;
document.getElementById('chatForm').fire('submit', { preventDefault() {} });
const gravityEl = () => created.find((e) => /Gravity is a force/.test((e.textContent || '') + (e.innerHTML || '')));
const replyDone = await waitFor('chat reply', () => Boolean(gravityEl()), 180000);
check('chat reply (gravity)', replyDone, gravityEl() ? JSON.stringify(((gravityEl().textContent || '') + (gravityEl().innerHTML || '')).slice(0, 90)) : 'no bubble');

// training: a few steps on a small diary-like text
document.getElementById('trainText').value =
  'My day went well. I studied maths and english.\n'
  + 'You: How do I study well?\nChintan: Practice a little every day and test yourself.\n'.repeat(40);
document.getElementById('trainBtn').fire('click');
const trained = await waitFor('training done', () => {
  return document.getElementById('trainBtn').disabled === false
    && /Done/.test(document.getElementById('trainLog').textContent);
}, 180000);
check('browser training runs via bundle', trained, document.getElementById('trainProgressText').textContent);

try { unlinkSync(bundlePath); } catch (_) { /* best-effort temp cleanup */ }
console.log(failures === 0 ? '\nBUNDLE SMOKE TEST PASSED' : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);
