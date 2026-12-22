// app.js -- ChintanLM browser app: Chat / Training Studio / Benchmarks /
// Docs / Settings, all in one page. Everything runs locally; chats and
// settings persist in localStorage (guarded -- sandboxed previews may
// block storage, and the app must still work).

import { ChintanLM, sampleToken, MODEL_PRESETS, presetConfig, countParams } from './model.js';
import { Tokenizer } from './tokenizer.js';
import { trainLoop } from './train.js';
import { crossEntropy } from './tensor.js';
import { SAMPLE_TEXTS } from './samples.js';
import {
  BENCH_QA, BENCH_TEXTS, makeArithmeticCases, scoreReply, scoreArithmetic, isDegenerate,
} from './benchmarks.js';

// ------------------------------------------------------------------- state
let model = null;
let tokenizer = null;
let weightsSource = 'none';
let generating = false;
let stopGeneration = false;
let training = false;
let stopTraining = false;
let benchRunning = false;
let stopBench = false;
let lossHistory = [];
let chats = [];
let activeChatId = null;
let lastTrainFileName = null;

const $ = (id) => document.getElementById(id);
const tick = () => new Promise((r) => setTimeout(r, 0));
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function storeGet(key) {
  try { const v = globalThis.localStorage && localStorage.getItem(key); return v ? JSON.parse(v) : null; }
  catch (_) { return null; }
}
function storeSet(key, value) {
  try { if (globalThis.localStorage) localStorage.setItem(key, JSON.stringify(value)); }
  catch (_) { /* storage unavailable (sandbox) -- app still works in-memory */ }
}

// ---------------------------------------------------------------- settings
const MODES = {
  precise:  { label: '🎯 Precise',  temperature: 0.05, topK: 1, repPenalty: 1.05, maxTokens: 64 },
  balanced: { label: '⚖️ Balanced', temperature: 0.45, topK: 20, repPenalty: 1.18, maxTokens: 80 },
  creative: { label: '🎨 Creative', temperature: 0.75, topK: 40, repPenalty: 1.35, maxTokens: 110 },
};
const DEFAULT_SETTINGS = {
  // Precise (near-greedy) by default: at 1.7M params this is dramatically
  // more reliable -- verified by replaying real multi-turn failures:
  // greedy answers trained topics correctly where sampling hijacks topics.
  // Chat memory defaults OFF for the same reason: a previous exchange in
  // context can hijack a new topic ("gravity" after a greeting -> leap
  // years!). Enable 1-2 turns in Settings for true follow-up threads.
  mode: 'precise', temperature: 0.05, topK: 1, repPenalty: 1.05,
  maxTokens: 64, contextTurns: 0, persona: 'default', autoRetry: true, theme: 'system',
};
let settings = { ...DEFAULT_SETTINGS, ...(storeGet('chintan.settings.v2') || {}) };

function saveSettings() { storeSet('chintan.settings.v2', settings); }

function resolveTheme() {
  if (settings.theme === 'light' || settings.theme === 'dark') return settings.theme;
  try {
    return globalThis.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  } catch (_) { return 'light'; }
}
function cssVar(name) {
  try {
    return getComputedStyle(document.documentElement).getPropertyValue(name) || '';
  } catch (_) { return ''; }
}

function applyTheme() {
  const resolved = resolveTheme();
  if (document.documentElement) document.documentElement.dataset.theme = resolved;
  const btn = $('themeToggleBtn');
  if (btn) btn.textContent = resolved === 'dark' ? '☀️' : '🌙';
  const sel = $('themeSel');
  if (sel) sel.value = settings.theme;
}

function applyMode(name, { silent = false } = {}) {
  if (MODES[name]) {
    settings.mode = name;
    const m = MODES[name];
    settings.temperature = m.temperature;
    settings.topK = m.topK;
    settings.repPenalty = m.repPenalty;
    settings.maxTokens = m.maxTokens;
  } else {
    settings.mode = 'custom';
  }
  syncSettingsUI();
  if (!silent) saveSettings();
}

function syncSettingsUI() {
  const set = (id, v) => { const el = $(id); if (el) el.value = String(v); };
  set('tempRange', settings.temperature);
  set('topKRange', settings.topK);
  set('repRange', settings.repPenalty);
  set('maxTokensSel', settings.maxTokens);
  set('contextSel', settings.contextTurns);
  set('personaSel', settings.persona);
  set('modeSel', settings.mode);
  if ($('tempVal')) $('tempVal').textContent = Number(settings.temperature).toFixed(2);
  if ($('topKVal')) $('topKVal').textContent = settings.topK;
  if ($('repVal')) $('repVal').textContent = Number(settings.repPenalty).toFixed(2);
  const chk = $('autoRetryChk'); if (chk) chk.checked = !!settings.autoRetry;
  if ($('modeBtnLabel')) $('modeBtnLabel').textContent = MODES[settings.mode]?.label || '🎛️ Custom';
  document.querySelectorAll('.mode-check').forEach((el) => {
    el.textContent = el.dataset.mode === settings.mode ? '✓' : '';
  });
}

// --------------------------------------------------------- screen reader live
// Streamed replies update the visible bubble per token; announcing every
// token would double-speak the reply. Instead a single polite live region
// gets throttled sentence-boundary updates and one final announcement.
let srTimer = null;
function srAnnounce(text, immediate = false) {
  const el = $('srStatus');
  if (!el) return;
  el.textContent = '';
  clearTimeout(srTimer);
  srTimer = setTimeout(() => { el.textContent = text || ''; }, immediate ? 20 : 0);
}

// --------------------------------------------------------------------- toast
function toast(msg, ms = 3200) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), ms);
}
function setStatus(text, kind = 'ok') {
  const pill = $('statusPill');
  if (!pill) return;
  pill.textContent = text;
  pill.dataset.kind = kind;
}

// --------------------------------------------------------------------- pages
function showPage(name) {
  document.querySelectorAll('.nav-btn').forEach((b) => b.classList.toggle('active', b.dataset.page === name));
  document.querySelectorAll('[data-page-panel]').forEach((p) => {
    p.classList.toggle('active', p.dataset.pagePanel === name);
  });
  closeSidebar();
  const panel = document.querySelector(`[data-page-panel="${name}"]`);
  if (panel) panel.scrollTop = 0;
}
function openSidebar() {
  const sb = $('sidebar'); if (sb) sb.classList.add('open');
  const sc = $('sidebarScrim'); if (sc) sc.classList.add('show');
  $('menuBtn')?.setAttribute?.('aria-expanded', 'true');
}
function closeSidebar() {
  const sb = $('sidebar'); if (sb) sb.classList.remove('open');
  const sc = $('sidebarScrim'); if (sc) sc.classList.remove('show');
  $('menuBtn')?.setAttribute?.('aria-expanded', 'false');
}

const DROPDOWN_PAIRS = [
  ['modelSelectBtn', 'modelMenu'],
  ['modeBtn', 'modeMenu'],
  ['attachBtn', 'attachMenu'],
];
function closeDropdowns(exceptId = null) {
  for (const [btnId, menuId] of DROPDOWN_PAIRS) {
    if (menuId !== exceptId) {
      const el = $(menuId); if (el) el.classList.add('hidden');
      const btn = $(btnId); if (btn) btn.setAttribute?.('aria-expanded', 'false');
    }
  }
}
function bindDropdown(btnId, menuId) {
  const btn = $(btnId), menu = $(menuId);
  if (!btn || !menu) return;
  btn.setAttribute?.('aria-controls', menuId);
  btn.setAttribute?.('aria-expanded', 'false');
  menu.querySelectorAll?.('.dd-item').forEach((item) => item.setAttribute?.('role', 'menuitem'));
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    const willOpen = menu.classList.contains('hidden');
    closeDropdowns(menuId);
    menu.classList.toggle('hidden', !willOpen);
    btn.setAttribute?.('aria-expanded', String(willOpen));
  });
  menu.addEventListener('click', (e) => e.stopPropagation());
}

// -------------------------------------------------------------------- chats
function saveChats() { storeSet('chintan.chats.v2', chats); }
function loadChats() {
  const stored = storeGet('chintan.chats.v2');
  if (Array.isArray(stored)) chats = stored.filter((c) => c && Array.isArray(c.messages));
}
function activeChat() { return chats.find((c) => c.id === activeChatId) || null; }
function newChatId() { return `c${Date.now().toString(36)}${Math.floor(Math.random() * 1e6).toString(36)}`; }

function ensureChat(firstText) {
  let chat = activeChat();
  if (!chat) {
    chat = {
      id: newChatId(),
      title: (firstText || 'New chat').replace(/\s+/g, ' ').trim().slice(0, 44) || 'New chat',
      createdAt: Date.now(),
      messages: [],
    };
    chats.unshift(chat);
    activeChatId = chat.id;
  }
  return chat;
}

function groupLabel(ts) {
  const day = 86400000;
  const startToday = new Date(); startToday.setHours(0, 0, 0, 0);
  if (ts >= startToday.getTime()) return 'Today';
  if (ts >= startToday.getTime() - day) return 'Yesterday';
  if (ts >= startToday.getTime() - 7 * day) return 'Previous 7 days';
  return 'Older';
}

function renderChatList() {
  const list = $('chatList');
  if (!list) return;
  const query = (($('chatSearch')?.value) || '').toLowerCase();
  list.innerHTML = '';
  const visible = chats.filter((c) => !query || c.title.toLowerCase().includes(query));
  if (!visible.length) {
    const empty = document.createElement('div');
    empty.className = 'chat-empty';
    empty.textContent = query ? 'No chats match your search.' : 'No saved chats yet. Start a conversation!';
    list.appendChild(empty);
    return;
  }
  let lastGroup = null;
  for (const chat of visible) {
    const group = groupLabel(chat.createdAt);
    if (group !== lastGroup) {
      lastGroup = group;
      const label = document.createElement('div');
      label.className = 'side-label';
      label.textContent = group;
      list.appendChild(label);
    }
    const row = document.createElement('div');
    row.className = `chat-item${chat.id === activeChatId ? ' active' : ''}`;
    const open = document.createElement('button');
    open.type = 'button';
    open.className = 'open-chat';
    open.textContent = chat.title;
    open.title = chat.title;
    open.addEventListener('click', () => openChat(chat.id));
    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'del-chat';
    del.textContent = '🗑';
    del.title = 'Delete chat';
    del.setAttribute('aria-label', 'Delete chat');
    del.addEventListener('click', () => deleteChat(chat.id));
    row.appendChild(open);
    row.appendChild(del);
    list.appendChild(row);
  }
}

function openChat(id) {
  activeChatId = id;
  const chat = activeChat();
  renderChatList();
  renderMessages();
  showPage('chat');
  if (chat) toast(`Opened “${chat.title}”`);
}

function deleteChat(id) {
  chats = chats.filter((c) => c.id !== id);
  if (activeChatId === id) { activeChatId = null; renderMessages(); }
  saveChats();
  renderChatList();
}

function startNewChat() {
  activeChatId = null;
  renderChatList();
  renderMessages();
  showPage('chat');
  const input = $('chatInput');
  if (input) input.focus();
}

// ------------------------------------------------------------- message render
function renderMD(text) {
  // Tiny safe renderer: code fences, inline code, bold, "- " lists, paragraphs.
  const escaped = esc(text);
  const blocks = escaped.split(/```/).map((chunk, i) => {
    if (i % 2 === 1) return `<pre><code>${chunk.replace(/^\n/, '')}</code></pre>`;
    return chunk
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .split(/\n{2,}/)
      .map((para) => {
        const lines = para.split('\n');
        if (lines.every((l) => /^\s*[-•]\s+/.test(l) && l.trim())) {
          return `<ul>${lines.map((l) => `<li>${l.replace(/^\s*[-•]\s+/, '')}</li>`).join('')}</ul>`;
        }
        return `<p>${lines.join('<br>')}</p>`;
      })
      .join('');
  });
  return blocks.join('');
}

function createMessageEl(role, text, chatIndex) {
  const wrap = document.createElement('div');
  wrap.className = `msg ${role}`;
  if (chatIndex !== undefined) wrap.dataset.idx = String(chatIndex);
  if (role === 'assistant') {
    const head = document.createElement('div');
    head.className = 'msg-head';
    const avatar = document.createElement('span');
    avatar.className = 'avatar ai';
    avatar.textContent = 'चिं';
    const name = document.createElement('span');
    name.className = 'msg-name';
    name.textContent = model ? model.assistantName : 'Chintan';
    head.appendChild(avatar);
    head.appendChild(name);
    wrap.appendChild(head);
  }
  const bubble = document.createElement('div');
  bubble.className = role === 'user' ? 'bubble' : 'bubble bubble-stream';
  if (role === 'user') bubble.textContent = text;
  else bubble.innerHTML = renderMD(text);
  wrap.appendChild(bubble);
  return { wrap, bubble };
}

function actionsEl(chatIndex, fb) {
  const bar = document.createElement('div');
  bar.className = 'msg-actions';
  const defs = [
    ['copy', '⧉', 'Copy reply'],
    ['regen', '↻', 'Regenerate'],
    ['up', '👍', 'Good reply'],
    ['down', '👎', 'Bad reply'],
  ];
  for (const [act, icon, title] of defs) {
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.act = act;
    b.dataset.idx = String(chatIndex);
    b.textContent = icon;
    b.title = title;
    b.setAttribute?.('aria-label', title);
    if ((act === 'up' && fb === 'up') || (act === 'down' && fb === 'down')) b.classList.add('on');
    bar.appendChild(b);
  }
  return bar;
}

function scrollChatToBottom() {
  const scroller = $('chatScroll');
  if (scroller) scroller.scrollTop = scroller.scrollHeight;
}

function renderMessages() {
  const container = $('chatMessages');
  if (!container) return;
  container.innerHTML = '';
  const chat = activeChat();
  const hasMessages = chat && chat.messages.length > 0;
  const empty = $('emptyState');
  if (empty) empty.style.display = hasMessages ? 'none' : '';
  if (!hasMessages) return;
  chat.messages.forEach((msg, i) => {
    const { wrap } = createMessageEl(msg.role, msg.text, i);
    if (msg.role === 'assistant') wrap.appendChild(actionsEl(i, msg.fb));
    container.appendChild(wrap);
  });
  scrollChatToBottom();
}

function appendUserBubble(text, chatIndex) {
  const empty = $('emptyState');
  if (empty) empty.style.display = 'none';
  const { wrap } = createMessageEl('user', text, chatIndex);
  $('chatMessages').appendChild(wrap);
  scrollChatToBottom();
  return wrap;
}

// --------------------------------------------------------------- generation
function stopMarkers() {
  const a = model ? model.assistantName : 'Chintan';
  return [`\nYou:`, `\n${a}:`];
}
function cleanReply(text) {
  let cut = text.length;
  for (const marker of stopMarkers()) {
    const at = text.indexOf(marker);
    if (at >= 0) cut = Math.min(cut, at);
  }
  return text.slice(0, cut).replace(/^\s+/, '');
}

function getPairs() {
  const chat = activeChat();
  if (!chat) return [];
  const pairs = [];
  for (let i = 0; i + 1 < chat.messages.length; i += 2) {
    const q = chat.messages[i], a = chat.messages[i + 1];
    if (q.role === 'user' && a.role === 'assistant' && a.text && a.text.length < 1200 && !isDegenerate(a.text)) {
      pairs.push({ q: q.text, a: a.text });
    }
  }
  return pairs;
}

function personaSeed() {
  const a = model ? model.assistantName : 'Chintan';
  switch (settings.persona) {
    case 'teacher':
      return `You: Explain photosynthesis in one line.\n${a}: Plants use sunlight, water and carbon dioxide to make food and release oxygen.\n`;
    case 'friend':
      return `You: Namaste, kaise ho?\n${a}: Namaste! Main theek hoon, aap sunao, kya haal hai?\n`;
    case 'coder':
      return `You: How do I print hello in Python?\n${a}: Use print("Hello") -- for example:\nprint("Hello")\n`;
    default: return '';
  }
}

function buildPrompt(question) {
  const a = model ? model.assistantName : 'Chintan';
  let prompt = personaSeed();
  const turns = Math.max(0, parseInt(settings.contextTurns, 10) || 0);
  for (const pair of getPairs().slice(-turns)) {
    prompt += `You: ${pair.q}\n${a}: ${pair.a.trim()}\n`;
  }
  prompt += `You: ${question}\n${a}:`;
  return prompt;
}

/** One generation run. onText(text) is called as tokens stream in. */
async function generateRaw(prompt, { temperature, topK, repPenalty, maxTokens, onText }) {
  const ctxMax = model.config.context_len;
  let ids = tokenizer.encode(prompt);
  const out = [];
  let cache = null;
  let logits = null;
  stopGeneration = false;
  while (out.length < maxTokens && !stopGeneration) {
    // KV-cached decoding: reuse keys/values for the unchanged prefix and
    // decode one token per step; only re-prefill when the window slides
    // (absolute positions shift) or on the first token.
    if (!cache || cache.len !== Math.min(ids.length, ctxMax) - 1) {
      cache = model.createKVCache(ctxMax);
      logits = model.prefillCache(ids, cache);
    } else {
      logits = model.forwardStep(ids[ids.length - 1], cache);
    }
    if (!logits) break; // empty prompt
    const next = sampleToken(logits, temperature, topK, 0.95, Math.random, {
      repetitionPenalty: repPenalty, penalizeIds: out,
    });
    out.push(next);
    ids.push(next);
    const decoded = tokenizer.decode(out);
    const cleaned = cleanReply(decoded);
    if (onText) onText(cleaned);
    if (cleaned.length !== decoded.replace(/^\s+/, '').length) break; // hit a stop marker
    await tick();
  }
  return cleanReply(tokenizer.decode(out));
}

function firstSentence(text) {
  const sentences = text.match(/[^.!?\n]+[.!?]+/g);
  if (sentences && sentences.length >= 1) {
    const first = sentences[0].trim();
    if ((first.match(/[A-Za-z]+/g) || []).length >= 4) return first;
  }
  return text;
}

async function streamAssistant(question) {
  const chat = ensureChat(question);
  const { wrap, bubble } = createMessageEl('assistant', '', chat.messages.length);
  bubble.classList.add('stream-caret');
  bubble.innerHTML = '<span class="thinking-dots">• • •</span>';
  $('chatMessages').appendChild(wrap);
  scrollChatToBottom();
  srAnnounce('Chintan is replying…');

  // Polite sentence-boundary updates while streaming (throttled), then one
  // complete announcement once the final reply is settled.
  let announcedLen = 0;
  let announcedAt = Date.now();
  const maybeAnnounce = (t) => {
    if (!t) return;
    const atBoundary = /[.!?।॥\n]\s*$/.test(t);
    if (atBoundary && t.length >= announcedLen + 24 && Date.now() - announcedAt >= 1200) {
      srAnnounce(t);
      announcedLen = t.length;
      announcedAt = Date.now();
    }
  };
  const params = {
    temperature: Number(settings.temperature),
    topK: parseInt(settings.topK, 10),
    repPenalty: Number(settings.repPenalty),
    maxTokens: parseInt(settings.maxTokens, 10),
  };
  let reply = await generateRaw(buildPrompt(question), {
    ...params,
    onText: (t) => {
      bubble.innerHTML = t ? renderMD(t) : '<span class="thinking-dots">• • •</span>';
      scrollChatToBottom();
      maybeAnnounce(t);
    },
  });
  // Anti-drift guardrail: if the reply looped/garbled, regenerate greedily.
  // Token-fragmentation (tokens per word) catches invented-word drift that
  // pure text heuristics miss: real words tokenize to ~1-2 tokens each.
  const replyWords = (reply.match(/[A-Za-z\u0900-\u097F]+/g) || []).length;
  const tokensPerWord = replyWords > 0 ? tokenizer.encode(reply).length / replyWords : 0;
  if (settings.autoRetry && isDegenerate(reply, tokensPerWord)) {
    announcedLen = 0;
    announcedAt = Date.now();
    srAnnounce('Regenerating a cleaner reply…');
    reply = await generateRaw(buildPrompt(question), {
      temperature: 0.05, topK: 1, repPenalty: 1.3, maxTokens: params.maxTokens,
      onText: (t) => {
        bubble.innerHTML = renderMD(t);
        scrollChatToBottom();
        maybeAnnounce(t);
      },
    });
    toast('That reply looked garbled — regenerated a clean one.');
    const retryWords = (reply.match(/[A-Za-z\u0900-\u097F]+/g) || []).length;
    const retryTpw = retryWords > 0 ? tokenizer.encode(reply).length / retryWords : 0;
    if (isDegenerate(reply, retryTpw) && !reply.includes('```')) {
      // Last resort: keep only the clean first sentence rather than a
      // drifting tail (single-line prose replies only; code untouched).
      const clean1 = firstSentence(reply);
      if (clean1 !== reply) reply = clean1;
    }
  }
  reply = reply.trim();
  bubble.classList.remove('stream-caret');
  bubble.innerHTML = renderMD(reply || '…');
  srAnnounce(reply || 'No reply.', true);
  chat.messages.push({ role: 'assistant', text: reply });
  const idx = chat.messages.length - 1;
  wrap.dataset.idx = String(idx);
  wrap.appendChild(actionsEl(idx, undefined));
  saveChats();
  renderChatList();
  scrollChatToBottom();
  return reply;
}

async function sendChat(questionText) {
  if (generating || !model || !tokenizer) return;
  const q = (questionText ?? $('chatInput').value).trim();
  if (!q) return;
  if (questionText === undefined) $('chatInput').value = '';
  autogrow();
  const chat = ensureChat(q);
  chat.messages.push({ role: 'user', text: q });
  appendUserBubble(q, chat.messages.length - 1);
  saveChats();
  generating = true;
  setGeneratingUI(true);
  try {
    await streamAssistant(q);
  } catch (err) {
    toast(`Something went wrong: ${err.message}`);
  } finally {
    generating = false;
    setGeneratingUI(false);
    const input = $('chatInput');
    if (input) input.focus();
  }
}

function setGeneratingUI(on) {
  const send = $('sendBtn'), stop = $('stopBtn');
  const sendHadFocus = on && send && document.activeElement === send;
  if (send) { send.disabled = on; send.classList.toggle('hidden', on); }
  if (stop) stop.classList.toggle('hidden', !on);
  // Send is hidden while generating; keep keyboard focus on the live Stop button.
  if (sendHadFocus && stop) stop.focus?.();
}

async function regenerateLast(atIndex = null) {
  const chat = activeChat();
  if (!chat || generating) return;
  // Regenerate the clicked reply when its index is given, else the last one.
  let aIdx = -1;
  if (Number.isInteger(atIndex) && chat.messages[atIndex]?.role === 'assistant') {
    aIdx = atIndex;
  } else {
    for (let i = chat.messages.length - 1; i >= 0; i--) {
      if (chat.messages[i].role === 'assistant') { aIdx = i; break; }
    }
  }
  if (aIdx < 0 || aIdx === 0) return;
  const question = chat.messages[aIdx - 1].text;
  // Drop this reply and anything after it so the thread stays consistent.
  chat.messages.splice(aIdx);
  chat.messages.forEach((m) => { delete m.fb; });
  saveChats();
  renderMessages();
  generating = true;
  setGeneratingUI(true);
  try { await streamAssistant(question); }
  finally { generating = false; setGeneratingUI(false); }
}

async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(text); }
    else {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    toast('Copied to clipboard');
  } catch (_) { toast('Copy failed — select the text manually'); }
}

function handleMessageAction(act, idx) {
  const chat = activeChat();
  if (!chat || !chat.messages[idx]) return;
  const msg = chat.messages[idx];
  if (act === 'copy') copyText(msg.text);
  else if (act === 'regen') regenerateLast(idx);
  else if (act === 'up' || act === 'down') {
    msg.fb = msg.fb === act ? undefined : act;
    saveChats();
    renderMessages();
    toast(act === 'up' ? 'Thanks! Marked as good.' : 'Thanks — we will avoid answers like that. Export feedback in Settings.');
  }
}

// --------------------------------------------------------------------- train
function estimateTokens(text) {
  if (!tokenizer || !text) return 0;
  const sampleLen = Math.min(text.length, 3000);
  const sampleTokens = Math.max(1, tokenizer.encode(text.slice(0, sampleLen)).length);
  return Math.round((text.length * sampleTokens) / sampleLen);
}

function updateDatasetStats() {
  const text = $('trainText')?.value || '';
  const lines = text ? text.split('\n').length : 0;
  const qaCount = (text.match(/You:/g) || []).length;
  const tokens = estimateTokens(text);
  if ($('dsChars')) $('dsChars').textContent = text.length.toLocaleString();
  if ($('dsTokens')) $('dsTokens').textContent = `≈${tokens.toLocaleString()}`;
  if ($('dsQa')) $('dsQa').textContent = qaCount.toLocaleString();
  if ($('dsLines')) $('dsLines').textContent = lines.toLocaleString();
  if ($('trainCharCount')) $('trainCharCount').textContent = `${text.length.toLocaleString()} chars · ≈${tokens.toLocaleString()} tokens`;
  const hint = $('dsHint');
  if (hint) {
    if (text.length === 0) hint.textContent = '';
    else if (text.length < 800) hint.textContent = 'Tip: add more text (aim for at least a few thousand characters) for a noticeable effect.';
    else if (qaCount === 0) hint.textContent = 'Tip: no “You:” exchanges found. Plain text still trains style — add You:/assistant blocks to teach answering.';
    else if (qaCount < 5) hint.textContent = 'Tip: more Q&A pairs (10+) will teach answering behaviour much better.';
    else hint.textContent = 'Looks good — chat-format data detected. Fine-tuning will teach answers in this style.';
  }
}

function drawLossChart() {
  const canvas = $('lossCanvas');
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (lossHistory.length < 2) {
    ctx.fillStyle = cssVar('--muted') || '#888';
    ctx.font = `${Math.round(H * 0.045)}px system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText('loss curve appears here while training', W / 2, H / 2);
    return;
  }
  const min = Math.min(...lossHistory) * 0.95;
  const max = Math.max(...lossHistory) * 1.05 || 1;
  const pad = 16;
  ctx.strokeStyle = cssVar('--text') || '#888';
  ctx.lineWidth = Math.max(2, H * 0.007);
  ctx.beginPath();
  lossHistory.forEach((v, i) => {
    const x = pad + (i / (lossHistory.length - 1)) * (W - 2 * pad);
    const y = H - pad - ((v - min) / Math.max(1e-9, max - min)) * (H - 2 * pad);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = cssVar('--muted') || '#888';
  ctx.font = `${Math.round(H * 0.042)}px system-ui, sans-serif`;
  ctx.textAlign = 'left';
  ctx.fillText(`loss ${lossHistory[lossHistory.length - 1].toFixed(2)}`, pad, pad + 6);
}

function logTrain(msg) {
  const el = $('trainLog');
  if (!el) return;
  el.textContent = `${msg}\n${el.textContent}`;
  el.textContent = el.textContent.split('\n').slice(0, 8).join('\n');
}

const HP_PRESETS = {
  phone:  { steps: 200, batch: '4',  seq: '32',  lr: '0.001' },
  laptop: { steps: 250, batch: '8',  seq: '64',  lr: '0.001' },
  deep:   { steps: 500, batch: '8',  seq: '64',  lr: '0.003' },
};
function applyHpPreset(name) {
  const p = HP_PRESETS[name];
  if (!p) return;
  $('stepsRange').value = String(p.steps);
  $('stepsVal').textContent = String(p.steps);
  $('batchSel').value = p.batch;
  $('seqSel').value = p.seq;
  $('lrSel').value = p.lr;
  toast(`Preset applied: ${name}`);
}

async function runTraining() {
  if (training) return;
  const text = $('trainText').value.trim();
  if (text.length < 200) {
    toast('Please add at least a few hundred characters of text to train on.');
    return;
  }
  const modeEl = document.querySelector('input[name="trainMode"]:checked');
  const mode = modeEl ? modeEl.value : 'finetune';
  const retrainTok = $('retrainTokenizer').checked;
  const steps = parseInt($('stepsRange').value, 10);
  const batchSize = parseInt($('batchSel').value, 10);
  const seqLen = parseInt($('seqSel').value, 10);
  const lr = parseFloat($('lrSel').value);
  const archName = ($('archPresetSel')?.value) || 'mini';

  training = true;
  stopTraining = false;
  $('trainBtn').disabled = true;
  $('stopTrainBtn').disabled = false;
  $('trainText').disabled = true;
  // Keep keyboard focus on a live control: Start is disabled while training.
  $('stopTrainBtn').focus?.();
  lossHistory = [];
  $('trainProgressBar').style.width = '0%';
  $('trainProgressText').textContent = 'starting…';
  if ($('trainOverfitWarn')) $('trainOverfitWarn').hidden = true;
  drawLossChart();
  logTrain(mode === 'fresh' ? `Training from scratch (${archName})…` : 'Fine-tuning current model…');
  try {
    await tick();
    if (mode === 'fresh') {
      if (retrainTok) {
        logTrain('Training a new BPE tokenizer on your text (may take a few seconds)…');
        await tick();
        tokenizer = Tokenizer.trainSync(text, 768);
        logTrain(`Tokenizer ready: vocab ${tokenizer.vocabSize}.`);
      }
      if (!tokenizer) tokenizer = Tokenizer.trainSync(text, 768);
      model = new ChintanLM({ ...presetConfig(archName), vocab_size: tokenizer.vocabSize }).initRandom(42);
      weightsSource = `fresh from scratch (${archName}, browser)`;
    } else if (!model || !tokenizer) {
      tokenizer = Tokenizer.trainSync(text, 768);
      model = new ChintanLM({ vocab_size: tokenizer.vocabSize }).initRandom(42);
      weightsSource = 'fresh from scratch (browser)';
    } else {
      weightsSource = 'fine-tuned in browser';
    }
    const tokens = tokenizer.encode(text);
    if (tokens.length <= seqLen * 4) {
      throw new Error(`Only ${tokens.length} tokens — add more text or reduce sequence length.`);
    }
    logTrain(`Encoded ${tokens.toLocaleString()} tokens · ${model.numParams().toLocaleString()} params. Training ${steps} steps (batch ${batchSize} × seq ${seqLen})…`);
    updateModelInfo();
    const t0 = performance.now();
    let stepsDone = 0;
    const { stepsRun } = await trainLoop(model, tokens, {
      steps, batchSize, seqLen, lr, minLr: lr * 0.1, seed: 1234,
      shouldStop: () => stopTraining,
      onStep: (step, loss) => {
        lossHistory.push(loss);
        stepsDone = step + 1;
        if (step % 3 === 0 || step === steps - 1) {
          $('trainProgressBar').style.width = `${((step + 1) / steps) * 100}%`;
          const avg = lossHistory.slice(-10).reduce((a, b) => a + b, 0) / Math.min(10, lossHistory.length);
          const elapsed = (performance.now() - t0) / 1000;
          const rate = stepsDone / Math.max(0.1, elapsed);
          const eta = rate > 0 ? Math.ceil((steps - stepsDone) / rate) : 0;
          $('trainProgressText').textContent =
            `step ${step + 1}/${steps} · loss ${loss.toFixed(3)} · avg(last 10) ${avg.toFixed(3)} · ~${eta}s left`;
          if ($('trainOverfitWarn')) $('trainOverfitWarn').hidden = avg >= 0.15;
          drawLossChart();
        }
      },
    });
    logTrain(`Done (${stepsRun} steps). Open Chat, run a benchmark, or download your weights.`);
    toast('Training complete — your model is updated!');
    weightsSource += ' ✓';
    updateModelInfo();
    setStatus(`● Model updated in browser (${model.numParams().toLocaleString()} params)`, 'ok');
  } catch (err) {
    logTrain(`Error: ${err.message}`);
    toast(`Training stopped: ${err.message}`);
  } finally {
    training = false;
    $('trainBtn').disabled = false;
    $('stopTrainBtn').disabled = true;
    $('trainText').disabled = false;
    if (document.activeElement === $('stopTrainBtn')) $('trainBtn').focus?.();
    updateDatasetStats();
  }
}

// ------------------------------------------------------------------ io bits
function downloadJSON(obj, filename) {
  const blob = new Blob([JSON.stringify(obj)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
function downloadText(text, filename, type = 'text/plain') {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

async function postTrainSample() {
  if (!model || !tokenizer) return;
  const prompt = $('postTrainPrompt').value.trim() || `You: Hello\n${model.assistantName}:`;
  const outEl = $('postTrainOut');
  outEl.textContent = 'generating…';
  await tick();
  const { text } = model.generate(tokenizer.encode(prompt), {
    maxNewTokens: 60, temperature: 0.45, topK: 20,
    decode: (ids) => tokenizer.decode(ids),
    stopStrings: ['\nYou:', `\n${model.assistantName}:`],
  });
  outEl.textContent = prompt + text;
}

// ------------------------------------------------------------- model loading
function decodeEmbedded(emb) {
  const binary = atob(emb.b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const tensors = {};
  for (const item of emb.manifest) {
    const data = new Array(item.length);
    for (let i = 0; i < item.length; i++) {
      const b = bytes[item.offset + i];
      data[i] = b > 127 ? b - 256 : b;
    }
    tensors[item.name] = { shape: item.shape, dtype: 'int8', scale: item.scale, data };
  }
  return {
    format: emb.format || 'chintan-q8-v1', assistant_name: emb.assistant_name,
    config: emb.config, tokenizer: emb.tokenizer, tensors,
  };
}

function applyPayload(payload, source) {
  if (payload.tokenizer) tokenizer = Tokenizer.fromJSON(payload.tokenizer);
  model = new ChintanLM(payload.config || {});
  model.loadWeights(payload);
  weightsSource = source;
  updateModelInfo();
  setStatus(source.includes('starter')
    ? `● Starter model loaded (${model.numParams().toLocaleString()} params)`
    : `● Model ready (${model.numParams().toLocaleString()} params)`, 'ok');
}

async function loadStarter() {
  setStatus('◌ Loading starter model…', 'loading');
  const emb = globalThis.__CHINTAN_EMBEDDED__ || globalThis.__SPARK_EMBEDDED__;
  if (emb) {
    applyPayload(decodeEmbedded(emb), 'starter model (embedded)');
    return;
  }
  try {
    const res = await fetch('model/weights.q8.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    applyPayload(await res.json(), 'starter model');
    return;
  } catch (_) { /* fall through */ }
  tokenizer = new Tokenizer(Array.from({ length: 256 }, (_, i) => new Uint8Array([i])), []);
  model = new ChintanLM({ vocab_size: 256 }).initRandom(42);
  weightsSource = 'untrained (train me in Training Studio!)';
  updateModelInfo();
  setStatus('● Untrained model — add text in Training Studio', 'warn');
}

function presetNameFor(model) {
  if (!model) return null;
  const n = model.numParams();
  for (const [name, preset] of Object.entries(MODEL_PRESETS)) {
    if (countParams({ ...presetConfig(name), vocab_size: model.config.vocab_size }) === n) return name;
  }
  return null;
}

function updateModelInfo() {
  if (!model) return;
  if ($('infoParams')) $('infoParams').textContent = model.numParams().toLocaleString();
  if ($('infoVocab')) $('infoVocab').textContent = tokenizer ? tokenizer.vocabSize.toLocaleString() : '-';
  if ($('infoArch')) $('infoArch').textContent =
    `${model.config.n_layer} layers · d_model ${model.config.d_model} · ${model.config.n_head} heads · context ${model.config.context_len}`;
  if ($('infoSource')) $('infoSource').textContent = weightsSource;
  if ($('infoTokenizer')) $('infoTokenizer').textContent = tokenizer
    ? `byte-BPE · vocab ${tokenizer.vocabSize} · ${tokenizer.merges.length} merges` : '-';
  if ($('infoAssistant')) $('infoAssistant').textContent = model.assistantName;
  const preset = presetNameFor(model);
  if ($('modelSelectName')) {
    $('modelSelectName').textContent = preset ? MODEL_PRESETS[preset].label.split(' · ')[0] : 'Custom model';
  }
  const sub = document.querySelector('#modelSelectBtn .model-sub');
  if (sub) sub.textContent = `${(model.numParams() / 1e6).toFixed(1)}M · on-device`;
  document.querySelectorAll('.model-check').forEach((el) => {
    el.textContent = el.dataset.preset === preset ? '✓' : '';
  });
}

// --------------------------------------------------------------- benchmarks
function benchProgress(pct, text) {
  const bar = $('benchProgressBar');
  if (bar) bar.style.width = `${pct}%`;
  const el = $('benchProgressText');
  if (el) el.textContent = text;
}

function renderBenchResults(r, fromStorage = false) {
  if ($('benchQaScore')) $('benchQaScore').textContent = `${r.qa.pass}/${r.qa.total}`;
  if ($('benchQaMeter')) $('benchQaMeter').style.width = `${(100 * r.qa.pass) / Math.max(1, r.qa.total)}%`;
  if ($('benchArithScore')) $('benchArithScore').textContent = `${r.arith.pass}/${r.arith.total}`;
  if ($('benchArithMeter')) $('benchArithMeter').style.width = `${(100 * r.arith.pass) / Math.max(1, r.arith.total)}%`;
  if ($('benchPpl')) $('benchPpl').textContent = r.ppl.science ? r.ppl.science.toFixed(1) : '—';
  if ($('benchTokSec')) $('benchTokSec').textContent = r.tokSec ? r.tokSec.toFixed(1) : '—';
  const qaRows = r.qa.details.map((d) =>
    `<tr><td>${esc(d.category)}</td><td>${esc(d.q)}</td><td class="${d.pass ? 'pass' : 'fail'}">${d.pass ? '✓ pass' : '✗ miss'}</td><td style="color:var(--muted)">${esc(d.reply.slice(0, 70))}</td></tr>`).join('');
  const arithRows = r.arith.details.map((d) =>
    `<tr><td>${esc(d.q)}</td><td class="num">${d.answer}</td><td class="${d.pass ? 'pass' : 'fail'}">${d.pass ? '✓' : '✗'}</td><td style="color:var(--muted)">${esc(d.reply.slice(0, 60))}</td></tr>`).join('');
  const pplText = Object.entries(r.ppl).map(([k, v]) => `${k}: <b>${v.toFixed(2)}</b>`).join(' · ');
  $('benchResults').innerHTML = `
    <h3 style="margin-top:4px">Latest run ${fromStorage ? '(saved — press Run to refresh)' : ''}</h3>
    <p>Perplexity by domain (lower = better): ${pplText}. Speed: <b>${r.tokSec.toFixed(1)} tok/s</b> on this device.</p>
    <h3>Greedy Q&A — ${r.qa.pass}/${r.qa.total}</h3>
    <table class="bench-table"><thead><tr><th>Area</th><th>Question</th><th>Result</th><th>Reply (start)</th></tr></thead><tbody>${qaRows}</tbody></table>
    <h3>Arithmetic — ${r.arith.pass}/${r.arith.total}</h3>
    <table class="bench-table"><thead><tr><th>Sum</th><th>Answer</th><th>Result</th><th>Reply (start)</th></tr></thead><tbody>${arithRows}</tbody></table>`;
}

async function perplexityOf(text) {
  const ids = tokenizer.encode(text);
  const seq = 64;
  let totalLoss = 0, windows = 0;
  for (let start = 0; start + seq < Math.min(ids.length, seq * 6); start += seq) {
    if (stopBench) break;
    const inputs = Int32Array.from(ids.slice(start, start + seq));
    const targets = Int32Array.from(ids.slice(start + 1, start + seq + 1));
    const logits = model.forward(inputs, 1, seq);
    totalLoss += crossEntropy(logits, targets).data[0];
    windows++;
    await tick();
  }
  return windows ? Math.exp(totalLoss / windows) : NaN;
}

async function runBenchmarks() {
  if (benchRunning || !model || !tokenizer) return;
  benchRunning = true;
  stopBench = false;
  $('benchRunBtn').disabled = true;
  $('benchStopBtn').disabled = false;
  const A = model.assistantName;
  // Pure greedy (repPenalty 1.0 = off) to match python/benchmark.py exactly —
  // the two benchmark twins must decode identically.
  const greedy = async (prompt, maxTokens) => generateRaw(prompt, {
    temperature: 0, topK: 1, repPenalty: 1.0, maxTokens, onText: null,
  });
  try {
    // 1. Greedy QA
    const qaDetails = [];
    for (let i = 0; i < BENCH_QA.length; i++) {
      if (stopBench) break;
      const c = BENCH_QA[i];
      benchProgress((i / BENCH_QA.length) * 55, `Q&A ${i + 1}/${BENCH_QA.length}: ${c.q}`);
      const reply = (await greedy(`You: ${c.q}\n${A}:`, 52)).trim();
      qaDetails.push({ ...c, reply, pass: scoreReply(reply, c.expect.map((e) => e.replaceAll('Chintan', A).replace('Spark', A))) });
      await tick();
    }
    // 2. Arithmetic
    const cases = makeArithmeticCases(42, 20);
    const arithDetails = [];
    for (let i = 0; i < cases.length; i++) {
      if (stopBench) break;
      const c = cases[i];
      benchProgress(55 + (i / cases.length) * 25, `Arithmetic ${i + 1}/${cases.length}: ${c.q}`);
      const reply = (await greedy(`You: ${c.q}\n${A}:`, 24)).trim();
      arithDetails.push({ ...c, reply, pass: scoreArithmetic(reply, c.answer) });
      await tick();
    }
    // 3. Perplexity
    benchProgress(82, 'Measuring perplexity (science / code / Hinglish)…');
    const ppl = {};
    for (const [name, text] of Object.entries(BENCH_TEXTS)) {
      if (stopBench) break;
      const adapted = text.replaceAll('Chintan:', `${A}:`);
      ppl[name] = await perplexityOf(adapted);
    }
    // 4. Speed probe
    benchProgress(95, 'Timing generation speed…');
    const t0 = performance.now();
    await greedy(`You: What is gravity?\n${A}:`, 20);
    const tokSec = 20 / Math.max(0.01, (performance.now() - t0) / 1000);

    const results = {
      ts: Date.now(),
      qa: { pass: qaDetails.filter((d) => d.pass).length, total: qaDetails.length, details: qaDetails },
      arith: { pass: arithDetails.filter((d) => d.pass).length, total: arithDetails.length, details: arithDetails },
      ppl, tokSec,
    };
    renderBenchResults(results);
    benchProgress(100, stopBench ? 'Benchmark stopped — partial results above.' : `Done · ${new Date().toLocaleTimeString()} · saved on this device`);
    if (!stopBench) {
      storeSet('chintan.bench.v2', results);
      toast('Benchmark complete!');
    }
  } catch (err) {
    benchProgress(0, `Benchmark error: ${err.message}`);
  } finally {
    benchRunning = false;
    $('benchRunBtn').disabled = false;
    $('benchStopBtn').disabled = true;
  }
}

// --------------------------------------------------------------------- misc
function autogrow() {
  const input = $('chatInput');
  if (!input) return;
  input.style.height = 'auto';
  input.style.height = `${Math.min(180, input.scrollHeight || 52)}px`;
}

function exportActiveChat() {
  const chat = activeChat();
  if (!chat || !chat.messages.length) { toast('No chat to export yet — send a message first.'); return; }
  const a = model ? model.assistantName : 'Chintan';
  const md = chat.messages.map((m) => (m.role === 'user' ? `You: ${m.text}` : `${a}: ${m.text}`)).join('\n\n');
  downloadText(`# ${chat.title}\n\n${md}\n`, `chintan-chat-${chat.id}.md`, 'text/markdown');
}

function exportFeedback() {
  const entries = [];
  for (const chat of chats) {
    chat.messages.forEach((m) => {
      if (m.role === 'assistant' && m.fb) entries.push({ chat: chat.title, rating: m.fb, reply: m.text.slice(0, 300) });
    });
  }
  downloadJSON(entries, 'chintan-feedback.json');
  toast(entries.length ? `Exported ${entries.length} feedback entries` : 'No 👍/👎 feedback yet — rate a reply first.');
}

function loadTextFile(file, apply) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => { apply(String(reader.result || ''), file.name); };
  reader.readAsText(file);
}

function addAttachChip(name) {
  const wrap = $('attachChips');
  if (!wrap) return;
  wrap.innerHTML = '';
  const chip = document.createElement('span');
  chip.className = 'attach-chip';
  const label = document.createElement('span');
  label.textContent = `🎓 ${name}`;
  const x = document.createElement('button');
  x.type = 'button';
  x.textContent = '×';
  x.title = 'Clear training text';
  x.setAttribute?.('aria-label', 'Clear training text');
  x.addEventListener('click', () => {
    $('trainText').value = '';
    lastTrainFileName = null;
    wrap.innerHTML = '';
    updateDatasetStats();
  });
  chip.appendChild(label);
  chip.appendChild(x);
  wrap.appendChild(chip);
}

// --------------------------------------------------------------------- init
function bindUI() {
  // Pages + sidebar
  document.querySelectorAll('.nav-btn').forEach((btn) => {
    btn.addEventListener('click', () => showPage(btn.dataset.page));
  });
  document.querySelectorAll('.nav-jump').forEach((btn) => {
    btn.addEventListener('click', () => showPage(btn.dataset.goto));
  });
  if ($('menuBtn')) $('menuBtn').addEventListener('click', openSidebar);
  if ($('sidebarScrim')) $('sidebarScrim').addEventListener('click', closeSidebar);
  if ($('newChatBtn')) $('newChatBtn').addEventListener('click', startNewChat);
  if ($('chatSearch')) $('chatSearch').addEventListener('input', renderChatList);

  // Dropdowns
  bindDropdown('modelSelectBtn', 'modelMenu');
  bindDropdown('modeBtn', 'modeMenu');
  bindDropdown('attachBtn', 'attachMenu');
  if (document.addEventListener) {
    document.addEventListener('click', () => closeDropdowns());
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape') return;
      let openBtn = null;
      for (const [btnId, menuId] of DROPDOWN_PAIRS) {
        const el = $(menuId);
        if (el && !el.classList.contains?.('hidden')) openBtn = $(btnId);
      }
      closeDropdowns();
      if (openBtn) openBtn.focus?.();
    });
  }
  document.querySelectorAll('.model-opt').forEach((btn) => {
    btn.addEventListener('click', async () => {
      closeDropdowns();
      const preset = btn.dataset.preset;
      if (preset === 'mini') {
        await loadStarter();
        toast('Chintan Mini (embedded starter) restored.');
      } else {
        showPage('train');
        const sel = $('archPresetSel');
        if (sel) sel.value = preset;
        toast(`${MODEL_PRESETS[preset].label} selected for from-scratch training in Training Studio. Current model unchanged.`);
      }
    });
  });
  document.querySelectorAll('.mode-opt').forEach((btn) => {
    btn.addEventListener('click', () => { closeDropdowns(); applyMode(btn.dataset.mode); toast(`Mode: ${MODES[btn.dataset.mode].label}`); });
  });
  if ($('modelMenuWeights')) $('modelMenuWeights').addEventListener('click', () => { closeDropdowns(); $('downloadWeightsBtn')?.click(); });
  document.querySelectorAll('[data-act]').forEach((btn) => {
    btn.addEventListener('click', () => {
      closeDropdowns();
      const act = btn.dataset.act;
      if (act === 'attach-train') $('trainFileInput')?.click();
      else if (act === 'attach-weights') $('loadWeightsInput')?.click();
      else if (act === 'attach-download') $('downloadWeightsBtn')?.click();
    });
  });

  // Chat
  $('chatForm').addEventListener('submit', (e) => { e.preventDefault(); sendChat(); });
  $('chatInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); }
  });
  $('chatInput').addEventListener('input', autogrow);
  $('stopBtn').addEventListener('click', () => { stopGeneration = true; });
  document.querySelectorAll('.suggest-card').forEach((card) => {
    card.addEventListener('click', () => sendChat(card.dataset.prompt));
  });
  $('chatMessages').addEventListener('click', (e) => {
    const btn = e.target.closest?.('button[data-act]');
    if (btn) handleMessageAction(btn.dataset.act, parseInt(btn.dataset.idx, 10));
  });
  if ($('exportChatBtn')) $('exportChatBtn').addEventListener('click', exportActiveChat);

  // Train
  $('trainText').addEventListener('input', updateDatasetStats);
  document.querySelectorAll('[data-sample]').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('trainText').value = SAMPLE_TEXTS[btn.dataset.sample];
      lastTrainFileName = null;
      const wrap = $('attachChips'); if (wrap) wrap.innerHTML = '';
      updateDatasetStats();
      toast(`Loaded the "${btn.dataset.sample}" sample text.`);
    });
  });
  if ($('trainFileInput')) $('trainFileInput').addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    loadTextFile(file, (text, name) => {
      $('trainText').value = text;
      lastTrainFileName = name;
      addAttachChip(name);
      updateDatasetStats();
      showPage('train');
      toast(`Loaded ${name} into Training Studio.`);
    });
    e.target.value = '';
  });
  document.querySelectorAll('.hp-chip').forEach((btn) => {
    btn.addEventListener('click', () => applyHpPreset(btn.dataset.hp));
  });
  $('stepsRange').addEventListener('input', (e) => { $('stepsVal').textContent = e.target.value; });
  $('trainBtn').addEventListener('click', runTraining);
  $('stopTrainBtn').addEventListener('click', () => { stopTraining = true; });
  $('postTrainBtn').addEventListener('click', postTrainSample);

  $('downloadWeightsBtn').addEventListener('click', () => {
    if (!model) return toast('No model loaded yet.');
    downloadJSON(model.exportWeightsQ8(tokenizer ? tokenizer.toJSON() : null), 'chintan-weights.q8.json');
    toast('Weights downloaded — load them anytime, or continue on Mac with train.py --init-from.');
  });
  $('downloadTokenizerBtn').addEventListener('click', () => {
    if (!tokenizer) return toast('No tokenizer yet.');
    downloadJSON(tokenizer.toJSON(), 'chintan-tokenizer.json');
  });
  $('loadWeightsInput').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const payload = JSON.parse(await file.text());
      applyPayload(payload, `loaded ${file.name}`);
      renderMessages();
      toast('Weights loaded successfully.');
    } catch (err) {
      toast(`Could not load those weights: ${err.message}`);
    }
    e.target.value = '';
  });
  $('resetStarterBtn').addEventListener('click', async () => {
    await loadStarter();
    renderMessages();
    toast('Starter model restored.');
  });

  // Benchmarks
  if ($('benchRunBtn')) $('benchRunBtn').addEventListener('click', runBenchmarks);
  if ($('benchStopBtn')) $('benchStopBtn').addEventListener('click', () => { stopBench = true; });

  // Settings
  const onSlider = () => {
    settings.temperature = parseFloat($('tempRange').value);
    settings.topK = parseInt($('topKRange').value, 10);
    settings.repPenalty = parseFloat($('repRange').value);
    settings.mode = 'custom';
    syncSettingsUI();
    saveSettings();
  };
  $('tempRange').addEventListener('input', onSlider);
  $('topKRange').addEventListener('input', onSlider);
  $('repRange').addEventListener('input', onSlider);
  $('maxTokensSel').addEventListener('change', (e) => { settings.maxTokens = parseInt(e.target.value, 10); settings.mode = 'custom'; syncSettingsUI(); saveSettings(); });
  $('modeSel').addEventListener('change', (e) => applyMode(e.target.value));
  $('contextSel').addEventListener('change', (e) => { settings.contextTurns = parseInt(e.target.value, 10); saveSettings(); });
  $('personaSel').addEventListener('change', (e) => { settings.persona = e.target.value; saveSettings(); toast('Persona seed updated.'); });
  $('autoRetryChk').addEventListener('change', (e) => { settings.autoRetry = e.target.checked; saveSettings(); });
  $('themeSel').addEventListener('change', (e) => { settings.theme = e.target.value; applyTheme(); saveSettings(); });
  if ($('themeToggleBtn')) $('themeToggleBtn').addEventListener('click', () => {
    settings.theme = resolveTheme() === 'dark' ? 'light' : 'dark';
    applyTheme();
    saveSettings();
  });
  if ($('exportChatsBtn')) $('exportChatsBtn').addEventListener('click', () => {
    downloadJSON(chats, 'chintan-chats.json');
    toast(`Exported ${chats.length} chat(s).`);
  });
  if ($('importChatsInput')) $('importChatsInput').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (!Array.isArray(data)) throw new Error('expected a JSON array of chats');
      chats = data.filter((c) => c && Array.isArray(c.messages));
      saveChats();
      renderChatList();
      toast(`Imported ${chats.length} chat(s).`);
    } catch (err) { toast(`Import failed: ${err.message}`); }
    e.target.value = '';
  });
  if ($('exportFeedbackBtn')) $('exportFeedbackBtn').addEventListener('click', exportFeedback);
  if ($('clearChatsBtn')) $('clearChatsBtn').addEventListener('click', (e) => {
    const btn = e.currentTarget;
    if (btn.dataset.armed) {
      chats = [];
      activeChatId = null;
      saveChats();
      renderChatList();
      renderMessages();
      delete btn.dataset.armed;
      btn.textContent = 'Delete all chats';
      toast('All chats deleted from this device.');
    } else {
      btn.dataset.armed = '1';
      btn.textContent = 'Click again to confirm delete';
      setTimeout(() => { delete btn.dataset.armed; btn.textContent = 'Delete all chats'; }, 3500);
    }
  });
}

function setGreeting() {
  const h = new Date().getHours();
  const word = h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : 'Good evening';
  const el = $('greetingTitle');
  if (el) el.textContent = `${word} — how can I help?`;
}

async function init() {
  bindUI();
  applyTheme();
  syncSettingsUI();
  setGreeting();
  loadChats();
  if (chats.length) activeChatId = chats[0].id;
  renderChatList();
  renderMessages();
  drawLossChart();
  updateDatasetStats();
  const lastBench = storeGet('chintan.bench.v2');
  if (lastBench && lastBench.qa) renderBenchResults(lastBench, true);
  await loadStarter();
  updateDatasetStats();
}

init();
