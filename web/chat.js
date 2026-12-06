// Bloom Hub runs inference in a web worker and keeps chats in this browser.
// Explicit ratings on Bloom replies can be shared with the training project.
import { hasWeightFile, pickWeightFile, WEIGHTS_FILE } from './bloom/inference.js';
import { browserModels } from './models.js';
import { createOpenRouterBackend } from './openrouter.js';

const HF = 'https://huggingface.co';
const ORG = 'Centauri-Bloom';
const STORE_KEY = 'bloom-chat-v1';
const PREF_KEY = 'bloom-chat-prefs-v1';
const SESSION_KEY = 'bloom-chat-session-v1';
const RATINGS_KEY = 'bloom-chat-ratings-v1';
// The standalone app uses the existing ratings service in production.
const RATINGS_API = ['chat.westonrosch.com', 'westonrosch.com', 'www.westonrosch.com'].includes(location.hostname)
  ? 'https://westonrosch.com/api/bloom-ratings' : null;
const MAX_CHATS = 60;
const MEMORY_CHARS = 1400;

const BASELINE = {
  id: 'baseline-001',
  family: 'baseline-001',
  name: 'baseline-001',
  kind: 'text',
  size: '118.5K',
  versionLabel: 'Verified prototype',
  meta: '118,528 params · byte-level · 100 CPU steps',
  weightsUrl: 'https://raw.githubusercontent.com/InterstellarNerd8760/centauri-bloom/main/experiments/baseline-001/model.safetensors',
  expectedSha: 'f44d8fa110384e32eb917cd6e102924e8af5a006fa4f8d32f9c47314d8f84027',
  cfg: { vocab_size: 256, context: 32, width: 64, heads: 4, layers: 2 },
  approxMB: 0.5
};

// Known families, newest first. Other repos in the org that publish
// model.safetensors are discovered and added automatically.
// Chat models live as PRs on the Text 0.3 repo until a dedicated Chat repo exists.
// Every chat fine-tune is a Chat 0.3 version, labelled by its PR like the Text 0.3
// versions. Add the next fine-tune at the TOP of this list: the first entry is the
// newest and becomes the default. `aliases` keep old ?model= links working.
const CHAT_MODELS = [
  { repo: `${ORG}/Bloom-Text-0.3`, rev: 'refs/pr/9', id: 'chat-0.3-pr9', name: 'Chat 0.3', version: '0.3',
    note: 'instruction-tuned from session 5',
    desc: 'Instruction-tuned 100M chat model, trained on the session 5 base. It answers questions and then stops, but it is still small and often wrong.' },
  { repo: `${ORG}/Bloom-Text-0.3`, rev: 'refs/pr/7', id: 'chat-0.3-pr7', name: 'Chat 0.3', version: '0.3',
    aliases: ['chat-0.5'],
    note: 'instruction-tuned from session 4',
    desc: 'Instruction-tuned 100M chat model, trained on the session 4 base. It answers questions and then stops, but it is still small and often wrong.' },
  { repo: `${ORG}/Bloom-Text-0.3`, rev: 'refs/pr/5', id: 'chat-0.3-pr5', name: 'Chat 0.3', version: '0.3',
    aliases: ['chat-0.4'],
    note: 'instruction-tuned from session 3',
    desc: 'Instruction-tuned 100M chat model, trained on the session 3 base. It answers questions and then stops, but it is still small and often wrong.' },
  { repo: `${ORG}/Bloom-Text-0.3`, rev: 'refs/pr/3', id: 'chat-0.3', name: 'Chat 0.3', version: '0.3',
    note: 'instruction-tuned from session 2',
    desc: 'Instruction-tuned 100M chat model. It answers questions and then stops, but it is still small and often wrong.' }
];
const chatOrder = m => { const i = CHAT_MODELS.findIndex(c => c.repo === m.repo && c.rev === m.rev); return i < 0 ? 1e9 : i; };
const isChatModelRev = (repo, rev) => CHAT_MODELS.some(c => c.repo === repo && c.rev === rev);

const KNOWN = [
  { repo: `${ORG}/Bloom-Text-0.3`, name: 'Text 0.3', kind: 'text', size: '98M', approxMB: 188, tag: '100M base, early preview',
    desc: 'Early base preview of the 100M model, still training. It continues what you write instead of answering, and is often wrong.' },
  { repo: `${ORG}/Bloom-Chat-0.2`, name: 'Chat 0.2', kind: 'chat', size: '54M', approxMB: 229,
    desc: 'Assistant fine-tune of Bloom Text 0.2. It answers questions, often incorrectly.' },
  { repo: `${ORG}/Bloom-Text-0.2`, name: 'Text 0.2', kind: 'text', size: '54M', approxMB: 229,
    desc: 'Base model. It continues whatever you write instead of answering.' },
  { repo: `${ORG}/Bloom-Text-0.1`, name: 'Text 0.1', kind: 'auto', size: '14M', approxMB: 65,
    desc: 'The first 14M Bloom model. Small and fast, mostly story-like text.' }
];

const chatty = kind => kind === 'chat';

function seriesVersion(m) {
  const mm = (m.version || `${m.repo || ''} ${m.name || ''}`).match(/(\d+)\.(\d+)/);
  return mm ? +mm[1] * 1000 + +mm[2] : 0;
}
function seriesLabel(m) {
  const mm = (m.version || `${m.repo || ''} ${m.name || ''}`).match(/(\d+\.\d+)/);
  return mm ? mm[1] : '';
}
function kindWord(m) { return m.kind === 'chat' ? 'Chat' : 'Text'; }
function plainName(m) {
  if (!m || m.id === 'baseline-001') return m ? (m.name || 'baseline-001') : 'Bloom';
  const ver = seriesLabel(m);
  return ver ? `${kindWord(m)} ${ver}` : (m.name || 'Bloom');
}
function revisionLabel(m) {
  if (!m || m.id === 'baseline-001') return (m && m.versionLabel) || '';
  if (m.rev === 'main') return 'Main';
  if (m.rev && m.rev.startsWith('refs/pr/')) return 'PR #' + m.rev.slice(8);
  return m.versionLabel || '';
}
function talkingToLabel(m) {
  if (!m) return 'Talking to: Bloom';
  if (m.id === 'baseline-001' || m.runtime) return `Talking to: ${m.name}`;
  const rev = revisionLabel(m);
  const hf = !rev ? '' : rev.startsWith('PR #') ? `HF ${rev}` : rev === 'Main' ? 'HF main' : rev;
  return `Talking to: Bloom ${plainName(m)}${hf ? ' · ' + hf : ''}`;
}
function prNum(m) {
  const r = m.rev || '';
  return r.startsWith('refs/pr/') ? (+r.slice(8) || 0) : (r === 'main' ? -1 : 0);
}
// Newest chat checkpoint: higher series (0.3 > 0.2), then position in CHAT_MODELS
// (first = newest), then most recently updated, then higher PR.
function pickNewestChat(list) {
  const chats = list.filter(m => m.kind === 'chat');
  if (!chats.length) return null;
  return chats.slice().sort((a, b) =>
    seriesVersion(b) - seriesVersion(a) ||
    chatOrder(a) - chatOrder(b) ||
    (Date.parse(b.updated) || 0) - (Date.parse(a.updated) || 0) ||
    prNum(b) - prNum(a)
  )[0];
}

// Default model: the newest chat (instruction-tuned) series by version, then
// CHAT_MODELS order, then update time, then PR number. If no chat model is found, fall back to the
// newest Text model with the same tie-breakers.
function pickNewestText(list) {
  const texts = list.filter(m => m.kind !== 'chat');
  if (!texts.length) return null;
  return texts.slice().sort((a, b) =>
    seriesVersion(b) - seriesVersion(a) ||
    (Date.parse(b.updated) || 0) - (Date.parse(a.updated) || 0) ||
    prNum(b) - prNum(a)
  )[0];
}
function pickDefault(list) {
  return pickNewestChat(list) || pickNewestText(list);
}
function includeHistory() {
  if (!current || !chatty(current.kind)) return false;
  if (prefs.memoryById && Object.prototype.hasOwnProperty.call(prefs.memoryById, current.id)) {
    return !!prefs.memoryById[current.id];
  }
  if (current.history) return true;
  return !!prefs.memory;
}

const STARTERS = {
  chat: [
    ['Ask', 'What is the moon made of?'],
    ['Explain', 'Explain photosynthesis in simple words.'],
    ['Write', 'Write a short poem about the stars.'],
    ['Math', 'What is 12 times 5?']
  ],
  text: [
    ['Story', 'Once upon a time, there was a little robot'],
    ['Science', 'The ocean covers most of the Earth, and'],
    ['History', 'In 1969, astronauts landed on the moon. They'],
    ['Finish', 'The dog was hungry, so']
  ]
};

const $ = sel => document.querySelector(sel);
const app = $('[data-app]');
const els = {
  sidebar: $('[data-sidebar]'), scrim: $('[data-scrim]'), openSide: $('[data-sidebar-open]'), closeSide: $('[data-sidebar-close]'),
  history: $('[data-history]'), modelButton: $('[data-model-button]'), modelMenu: $('[data-model-menu]'),
  modelName: $('[data-model-name]'), modelVersion: $('[data-model-version]'), modelDot: $('[data-model-dot]'),
  settingsButton: $('[data-settings-button]'), settings: $('[data-settings]'), temp: $('[data-temp]'),
  memory: $('[data-memory]'), economy: $('[data-economy]'), clearCache: $('[data-clear-cache]'),
  load: $('[data-load]'), loadText: $('[data-load-text]'), loadFill: $('[data-load-fill]'),
  downloadModel: $('[data-download-model]'), retryLoad: $('[data-retry-load]'),
  apiForm: $('[data-api-form]'), apiModel: $('[data-api-model]'), apiKey: $('[data-api-key]'),
  apiConnect: $('[data-api-connect]'), apiDisconnect: $('[data-api-disconnect]'), apiStatus: $('[data-api-status]'),
  thread: $('[data-thread]'), empty: $('[data-empty]'), starters: $('[data-starters]'), messages: $('[data-messages]'),
  form: $('[data-form]'), input: $('[data-input]'), send: $('[data-send]'), note: $('[data-note]'), talkingTo: $('[data-talking-to]'), jump: $('[data-jump]'), downloadRatings: $('[data-download-ratings]')
};

/* ---------- storage ---------- */
function readJSON(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } }
function writeJSON(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* quota or private mode */ } }
const store = readJSON(STORE_KEY, { chats: [], activeId: null });
if (!Array.isArray(store.chats)) store.chats = [];
const prefs = Object.assign({ modelId: null, temp: '0.7', memory: false, economy: false }, readJSON(PREF_KEY, {}));
function saveStore() {
  store.chats.sort((a, b) => b.updated - a.updated);
  store.chats = store.chats.slice(0, MAX_CHATS);
  writeJSON(STORE_KEY, store);
}
function savePrefs() { writeJSON(PREF_KEY, prefs); }
const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
function activeChat() { return store.chats.find(c => c.id === store.activeId) || null; }

function sessionId() {
  let id = null;
  try { id = localStorage.getItem(SESSION_KEY); } catch { /* private mode */ }
  if (id && /^[A-Za-z0-9_-]{8,64}$/.test(id)) return id;
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  id = 's' + [...bytes].map(b => b.toString(16).padStart(2, '0')).join('');
  try { localStorage.setItem(SESSION_KEY, id); } catch { /* quota or private mode */ }
  return id;
}
function ratingLog() { return readJSON(RATINGS_KEY, []); }
function rememberRating(rec) {
  if (!rec || !rec.id) return;
  const rows = ratingLog().filter(r => r.id !== rec.id);
  rows.push(rec);
  writeJSON(RATINGS_KEY, rows.slice(-2000));
}
function botDraft() {
  return {
    role: 'bot', text: '', pending: true,
    modelId: current.id, modelName: current.runtime ? current.name : 'Bloom ' + plainName(current),
    modelVersion: revisionLabel(current), kind: current.kind, runtime: current.runtime || 'bloom',
    modelRepo: current.repo || null,
    modelRev: current.rev || (current && current.id === 'baseline-001' ? 'baseline-001' : null),
    modelSha: current.sha || current.expectedSha || null,
    temp: Number(prefs.temp),
    thumb: null, ratingId: 'thumb:' + uid()
  };
}
function isBloomReply(msg) {
  return !msg.runtime || msg.runtime === 'bloom';
}
function modelIdOf(msg) {
  return (msg && msg.modelId) || (current && current.id) || '';
}
function botGroup(chat, index) {
  let i = index;
  while (i > 0 && chat.messages[i].role === 'bot') i--;
  if (!chat.messages[i] || chat.messages[i].role !== 'user') return { userIndex: -1, bots: [index] };
  const userIndex = i;
  const bots = [];
  for (let j = userIndex + 1; j < chat.messages.length; j++) {
    if (chat.messages[j].role !== 'bot') break;
    bots.push(j);
  }
  return { userIndex, bots };
}
function pairFromGroup(chat, index) {
  const { userIndex, bots } = botGroup(chat, index);
  if (userIndex < 0 || !bots.length) return null;
  const user = chat.messages[userIndex];
  const human = (user.humanAnswer || '').trim() || null;
  const msgs = bots.map(i => chat.messages[i]).filter(m => isBloomReply(m) && m.thumb && (m.text || '').trim());
  const seen = new Set();
  const distinct = [];
  for (const m of msgs) {
    const k = m.text.replace(/\s+/g, ' ').trim();
    if (!k || seen.has(k)) continue;
    seen.add(k);
    distinct.push(m);
  }
  if (distinct.length === 1 && distinct[0].thumb === 'down' && human) {
    const a = distinct[0];
    return {
      id: 'pair:' + (a.ratingId || 'a') + ':human',
      kind: 'pair',
      session_id: sessionId(),
      rated_at: new Date().toISOString(),
      source: 'chat_playground',
      model_id: modelIdOf(a),
      parent_repo: a.modelRepo || null,
      parent_revision: a.modelRev || null,
      parent_sha: a.modelSha || null,
      prompt: user.text,
      label: 'both_bad', chosen: null, rejected: null, a: a.text, b: null,
      left: 'a', right: 'b', winner: null,
      task_type: 'chat_playground',
      temperature: a.temp ?? null,
      max_length: a.maxLength ?? null,
      human_answer: human
    };
  }
  if (distinct.length < 2) return null;
  const a = distinct[0], b = distinct[1];
  const aUp = a.thumb === 'up', bUp = b.thumb === 'up';
  const aDown = a.thumb === 'down', bDown = b.thumb === 'down';
  let label, chosen, rejected, winner;
  if (aUp && bDown && !bUp) { label = 'A'; chosen = a.text; rejected = b.text; winner = 'a'; }
  else if (bUp && aDown && !aUp) { label = 'B'; chosen = b.text; rejected = a.text; winner = 'b'; }
  else if (aDown && bDown && !aUp && !bUp) { label = 'both_bad'; chosen = null; rejected = null; winner = null; }
  else if (aUp && bUp && !aDown && !bDown) { label = 'tie'; chosen = null; rejected = null; winner = null; }
  else return null;
  return {
    id: 'pair:' + (a.ratingId || 'a') + ':' + (b.ratingId || 'b'),
    kind: 'pair',
    session_id: sessionId(),
    rated_at: new Date().toISOString(),
    source: 'chat_playground',
    model_id: modelIdOf(b),
    parent_repo: b.modelRepo || a.modelRepo || null,
    parent_revision: b.modelRev || a.modelRev || null,
    parent_sha: b.modelSha || a.modelSha || null,
    prompt: user.text,
    label, chosen, rejected, a: a.text, b: b.text,
    left: 'a', right: 'b', winner,
    task_type: 'chat_playground',
    temperature: b.temp ?? a.temp ?? null,
    max_length: b.maxLength ?? a.maxLength ?? null,
    human_answer: label === 'both_bad' ? human : null
  };
}
function thumbPayload(chat, index) {
  const msg = chat.messages[index];
  const { userIndex } = botGroup(chat, index);
  const prompt = userIndex >= 0 ? chat.messages[userIndex].text : '';
  return {
    id: msg.ratingId || ('thumb:' + chat.id + ':' + index),
    kind: 'thumb',
    session_id: sessionId(),
    rated_at: new Date().toISOString(),
    source: 'chat_playground',
    model_id: modelIdOf(msg),
    parent_repo: msg.modelRepo || null,
    parent_revision: msg.modelRev || null,
    parent_sha: msg.modelSha || null,
    prompt,
    response: msg.text,
    thumb: msg.thumb,
    temperature: msg.temp ?? Number(prefs.temp),
    max_length: msg.maxLength ?? null,
    task_type: 'chat_playground',
    human_answer: (userIndex >= 0 && chat.messages[userIndex].humanAnswer) || null
  };
}
function postRating(rec) {
  if (!RATINGS_API) return;
  return fetch(RATINGS_API, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(rec),
    keepalive: true
  }).then(r => r.json().catch(() => ({}))).catch(() => ({ saved: false }));
}
async function rateMessage(chat, index, thumb) {
  const msg = chat.messages[index];
  if (!msg || msg.role !== 'bot' || msg.pending || !isBloomReply(msg) || msg.noReply) return;
  msg.thumb = msg.thumb === thumb ? null : thumb;
  if (!msg.ratingId) msg.ratingId = 'thumb:' + uid();
  chat.updated = Date.now();
  saveStore();
  const node = els.messages.children[index];
  if (node) fillMeta(node.querySelector('.meta'), msg, index, chat);
  if (!msg.thumb) return;
  const event = thumbPayload(chat, index);
  rememberRating(event);
  postRating(event);
  const pair = pairFromGroup(chat, index);
  if (pair) { rememberRating(pair); postRating(pair); }
}
function saveBetterAnswer(chat, index, text) {
  const { userIndex } = botGroup(chat, index);
  if (userIndex < 0 || !isBloomReply(chat.messages[index])) return;
  const human = String(text || '').trim();
  if (!human) return;
  chat.messages[userIndex].humanAnswer = human.slice(0, 8000);
  chat.updated = Date.now();
  saveStore();
  const pair = pairFromGroup(chat, index);
  if (pair) { rememberRating(pair); postRating(pair); }
  const node = els.messages.children[index];
  if (node) fillMeta(node.querySelector('.meta'), chat.messages[index], index, chat);
}
function dpoLinesFromLog() {
  const rows = ratingLog();
  const pairs = rows.filter(r => r.kind === 'pair' && r.label);
  const have = new Set(pairs.map(r => [r.session_id, r.model_id, r.prompt, r.a, r.b].join('\n')));
  const thumbs = rows.filter(r => r.kind === 'thumb');
  const groups = new Map();
  for (const t of thumbs) {
    const key = [t.session_id, t.model_id, t.prompt].join('\n');
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(t);
  }
  // Reuse pairFromGroup-style synthesis from stored thumbs via a fake chat.
  for (const group of groups.values()) {
    const human = group.map(t => t.human_answer).find(s => typeof s === 'string' && s.trim()) || '';
    if (group.length < 2 && !human) continue;
    const chat = {
      messages: [
        { role: 'user', text: group[0].prompt, humanAnswer: human },
        ...group.map(t => ({ role: 'bot', text: t.response, thumb: t.thumb, ratingId: t.id, modelId: t.model_id, modelRepo: t.parent_repo, modelRev: t.parent_revision, modelSha: t.parent_sha, temp: t.temperature, maxLength: t.max_length }))
      ]
    };
    const pair = pairFromGroup(chat, 1);
    if (!pair) continue;
    const sig = [pair.session_id, pair.model_id, pair.prompt, pair.a, pair.b].join('\n');
    if (have.has(sig)) continue;
    have.add(sig);
    pairs.push(pair);
  }
  return pairs.map(({ session_id, kind, thumb, response, ...row }) => {
    const out = {
      id: row.id, prompt: row.prompt, task_type: row.task_type || 'chat_playground',
      label: row.label, left: row.left || 'a', right: row.right || 'b', winner: row.winner ?? null,
      chosen: row.chosen ?? null, rejected: row.rejected ?? null, a: row.a, b: row.b,
      parent_sha: row.parent_sha || null, parent_repo: row.parent_repo || null,
      parent_revision: row.parent_revision || null, rated_at: row.rated_at,
      source: row.source || 'chat_playground', temperature: row.temperature ?? row.temp ?? null,
      max_length: row.max_length ?? row.maxLength ?? null, model_id: row.model_id,
      human_answer: row.human_answer || null
    };
    return out;
  });
}
function downloadRatings() {
  const pairs = dpoLinesFromLog();
  const raw = ratingLog();
  const lines = pairs.length ? pairs : raw;
  if (!lines.length) {
    if (els.downloadRatings) els.downloadRatings.textContent = 'No ratings yet';
    setTimeout(() => { if (els.downloadRatings) els.downloadRatings.textContent = 'Download my ratings'; }, 2000);
    return;
  }
  const blob = new Blob(lines.map(r => JSON.stringify(r) + '\n'), { type: 'application/x-ndjson' });
  const a = document.createElement('a');
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  a.href = URL.createObjectURL(blob);
  a.download = 'bloom-ratings-' + stamp + '.jsonl';
  a.click();
  URL.revokeObjectURL(a.href);
  if (els.downloadRatings) {
    els.downloadRatings.textContent = 'Downloaded ' + lines.length + (pairs.length ? ' pairs' : ' ratings');
    setTimeout(() => { els.downloadRatings.textContent = 'Download my ratings'; }, 2200);
  }
}

/* ---------- worker ---------- */
function createBackend(runtime) {
  const worker = runtime === 'webllm'
    ? new Worker(new URL('./webllm-worker.js', import.meta.url), { type: 'module' })
    : new Worker(new URL('./chat-worker.js', import.meta.url), { type: 'module' });
  let nextId = 1;
  const pending = new Map();
  worker.onmessage = ({ data: msg }) => {
    const w = pending.get(msg.requestId);
    if (!w) return;
    if (msg.type === 'progress-load' || msg.type === 'token') { w.onEvent && w.onEvent(msg); return; }
    pending.delete(msg.requestId);
    if (msg.type === 'error') w.reject(new Error(msg.message));
    else if (msg.type === 'aborted') w.reject(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
    else w.resolve(msg);
  };
  let failure;
  function fail(err) {
    failure = err;
    pending.forEach(w => w.reject(err));
    pending.clear();
    worker.terminate();
  }
  worker.onerror = e => fail(new Error(e.message || 'Inference worker failed'));
  const request = (payload, onEvent) => new Promise((resolve, reject) => {
    if (failure) { reject(failure); return; }
    const requestId = nextId++;
    pending.set(requestId, { resolve, reject, onEvent });
    worker.postMessage({ ...payload, requestId });
  });
  return {
    load: (opts, onEvent) => request({ type: 'load', ...opts }, onEvent),
    generate: (opts, onEvent) => request({ type: 'generate', ...opts }, onEvent),
    clearCache: () => request({ type: 'clearCache' }),
    stop: () => worker.postMessage({ type: 'stop' }),
    dispose: () => fail(new DOMException('Aborted', 'AbortError')),
    setHidden: hidden => worker.postMessage({ type: 'hidden', hidden })
  };
}
let backend = null;
let apiModel = null;
let apiBackend = null;

/* ---------- model catalog ---------- */
let families = [];         // [{ name, kind, size, desc, versions: [model] }]
const models = new Map();  // id -> model
let current = null;        // selected model
let newest = null;         // default model: newest chat (falls back to newest Text)
let loaded = null;         // id of the model installed in the worker
let ready = false, running = false, loading = false, clearingCache = false, loadToken = 0;

const shortDate = iso => { try { return new Date(iso).toLocaleDateString(undefined, { month: 'short', day: 'numeric' }); } catch { return ''; } };
function runName(title) {
  const t = String(title || '').replace(/^Bloom continuation\s*/i, '').replace(/^bloom-\d+m-/i, '');
  return t.replace(/-\d{8}-\d{6}(?:-\d+)?$/, '').replace(/-/g, ' ').trim();
}
function familyFromRepo(repo) {
  const known = KNOWN.find(k => k.repo === repo);
  if (known) return { ...known };
  const short = repo.split('/')[1];
  const m = short.match(/(\d+)\.(\d+)/);
  return { repo, name: short.replace(/-/g, ' '), kind: /chat|instruct/i.test(short) ? 'chat' : 'auto', size: '', approxMB: 0,
    desc: 'Published in the Centauri-Bloom organization on Hugging Face.', discovered: true, ver: m ? +m[1] * 1000 + +m[2] : 0 };
}
const familyRank = f => {
  const m = f.repo.match(/(\d+)\.(\d+)/);
  const ver = m ? +m[1] * 1000 + +m[2] : 0;
  return ver * 10 + (f.kind === 'chat' ? 1 : 0);
};
async function getJSON(url, signal) {
  const r = await fetch(url, { signal, cache: 'no-cache' });
  if (!r.ok) throw Error('HTTP ' + r.status);
  return r.json();
}
async function revisionInfo(repo, rev) {
  const suffix = rev === 'main' ? '' : '/revision/' + encodeURIComponent(rev);
  return getJSON(`${HF}/api/models/${repo}${suffix}`);
}
async function discoverFamily(fam) {
  const versions = [];
  const [mainInfo, discussions] = await Promise.all([
    revisionInfo(fam.repo, 'main').catch(() => null),
    getJSON(`${HF}/api/models/${fam.repo}/discussions`).then(d => d.discussions || []).catch(() => [])
  ]);
  if (mainInfo && hasWeightFile(mainInfo) && /^[a-f0-9]{40}$/i.test(mainInfo.sha || '')) {
    versions.push({ rev: 'main', sha: mainInfo.sha, updated: mainInfo.lastModified, label: 'Main', note: 'published' });
  }
  const prs = discussions.filter(d => d.isPullRequest && d.status !== 'closed' && d.status !== 'draft').sort((a, b) => b.num - a.num);
  const infos = await Promise.all(prs.map(pr => revisionInfo(fam.repo, `refs/pr/${pr.num}`).then(info => ({ pr, info })).catch(() => null)));
  for (const item of infos) {
    if (!item || !hasWeightFile(item.info) || !/^[a-f0-9]{40}$/i.test(item.info.sha || '')) continue;
    if (mainInfo && item.info.sha === mainInfo.sha) continue;
    const rev = `refs/pr/${item.pr.num}`;
    // Chat models are listed as their own models, not as Text 0.3 checkpoints.
    if (isChatModelRev(fam.repo, rev)) continue;
    versions.push({ rev, sha: item.info.sha, updated: item.info.lastModified, label: `PR #${item.pr.num}`,
      note: [item.pr.status === 'merged' ? 'merged' : 'open PR', runName(item.pr.title)].filter(Boolean).join(' · ') });
  }
  // Latest = main when it has weights, otherwise the newest PR checkpoint.
  return versions.map((v, i) => ({
    id: `${fam.repo}@${v.rev}`, family: fam.name, name: fam.name, kind: fam.kind, size: fam.size, approxMB: fam.approxMB, tag: fam.tag, updated: v.updated,
    repo: fam.repo, rev: v.rev, sha: v.sha, latest: i === 0, versionLabel: i === 0 ? 'Latest' : v.label,
    meta: [v.note, v.updated ? shortDate(v.updated) : null].filter(Boolean).join(' · ')
  }));
}
async function discover() {
  let repos = KNOWN.map(k => k.repo);
  try {
    const list = await getJSON(`${HF}/api/models?author=${ORG}&full=true`);
    for (const m of list) {
      if (!repos.includes(m.id) && hasWeightFile(m)) repos.push(m.id);
    }
  } catch { /* org listing unavailable: use the known catalog */ }
  const fams = repos.map(familyFromRepo).sort((a, b) => familyRank(b) - familyRank(a));
  const results = await Promise.all(fams.map(f => discoverFamily(f).catch(() => [])));
  const out = [];
  fams.forEach((f, i) => { if (results[i].length) out.push({ ...f, versions: results[i] }); });
  const chats = (await Promise.all(CHAT_MODELS.map(c => discoverChatModel(c).catch(() => null)))).filter(Boolean);
  out.unshift(...chats);
  out.push({ name: 'baseline-001', kind: 'text', size: '118.5K', desc: 'The original prototype. Kept for comparison; it produces mostly gibberish.', versions: [BASELINE] });
  return out;
}
async function discoverChatModel(c) {
  const info = await revisionInfo(c.repo, c.rev);
  if (!hasWeightFile(info) || !/^[a-f0-9]{40}$/i.test(info.sha || '')) throw Error(`${c.name} checkpoint missing`);
  const updated = info.lastModified;
  return {
    repo: c.repo, name: c.name, version: c.version, kind: 'chat', size: '98M', approxMB: 188, tag: '100M instruction-tuned',
    desc: c.desc,
    versions: [{
      id: c.id, family: c.name, name: c.name, version: c.version, kind: 'chat', size: '98M', approxMB: 188,
      tag: '100M instruction-tuned', history: true, updated, repo: c.repo, rev: c.rev, sha: info.sha,
      latest: true, versionLabel: 'Latest',
      meta: ['open PR', c.note, updated ? shortDate(updated) : null].filter(Boolean).join(' · ')
    }]
  };
}

/* ---------- model menu ---------- */
let allVersionsOpen = false;
function addModelOption(parent, m, name, meta) {
  const b = document.createElement('button'); b.type = 'button'; b.className = 'model-option';
  b.dataset.id = m.id; b.setAttribute('role', 'menuitemradio'); b.setAttribute('aria-checked', String(!!(current && current.id === m.id)));
  if (current && current.id === m.id) b.setAttribute('aria-current', 'true');
  const main = document.createElement('span'); main.className = 'opt-main';
  const n = document.createElement('span'); n.className = 'opt-name'; n.textContent = name;
  const metaEl = document.createElement('span'); metaEl.className = 'opt-meta'; metaEl.textContent = meta || '';
  main.append(n, metaEl);
  const tick = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); tick.setAttribute('class', 'tick');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use'); use.setAttribute('href', '#i-check'); tick.append(use);
  b.append(main, tick);
  b.addEventListener('click', () => { closeMenus(); selectModel(m.id); });
  parent.append(b);
}
function renderModelMenu() {
  els.modelMenu.replaceChildren();
  const all = [];
  families.forEach(f => f.versions.forEach(v => all.push(v)));
  const newestId = newest && newest.id;
  const others = all.filter(m => m.id !== newestId);
  const currentInOthers = !!(current && others.some(m => m.id === current.id));
  const showAll = allVersionsOpen || currentInOthers || !newest;

  const bloom = document.createElement('div'); bloom.className = 'model-group';
  const bloomTitle = document.createElement('div'); bloomTitle.className = 'model-group-title';
  const bloomLabel = document.createElement('strong'); bloomLabel.textContent = 'Bloom';
  bloomTitle.append(bloomLabel); bloom.append(bloomTitle);
  if (newest) {
    const meta = [revisionLabel(newest), newest.updated ? shortDate(newest.updated) : ''].filter(Boolean).join(' · ');
    addModelOption(bloom, newest, `Bloom ${plainName(newest)} (newest)`, meta);
  }
  els.modelMenu.append(bloom);

  const t = document.createElement('button'); t.type = 'button'; t.className = 'model-older-toggle';
  t.setAttribute('aria-expanded', String(showAll));
  const label = document.createElement('span');
  label.textContent = `All versions · ${others.length}`;
  const chev = document.createElement('span'); chev.className = 'chev'; chev.setAttribute('aria-hidden', 'true'); chev.textContent = showAll ? '\u25B4' : '\u25BE';
  t.append(label, chev);
  t.addEventListener('click', () => { allVersionsOpen = !showAll; renderModelMenu(); els.modelMenu.querySelector('.model-older-toggle')?.focus(); });
  bloom.append(t);

  const box = document.createElement('div'); box.className = 'model-older'; box.hidden = !showAll;
  others.slice().sort((a, b) =>
    (b.kind === 'chat') - (a.kind === 'chat') ||
    seriesVersion(b) - seriesVersion(a) ||
    chatOrder(a) - chatOrder(b) ||
    (Date.parse(b.updated) || 0) - (Date.parse(a.updated) || 0) ||
    prNum(b) - prNum(a)
  ).forEach(m => {
    const name = [plainName(m), m.tag, revisionLabel(m), m.updated ? shortDate(m.updated) : ''].filter(Boolean).join(' · ');
    addModelOption(box, m, name, '');
  });
  bloom.append(box);

  const local = document.createElement('div'); local.className = 'model-group';
  const localTitle = document.createElement('div'); localTitle.className = 'model-group-title';
  const localLabel = document.createElement('strong'); localLabel.textContent = 'On this device';
  localTitle.append(localLabel); local.append(localTitle);
  for (const m of browserModels) {
    addModelOption(local, m, m.name, `About ${m.downloadMiB} MiB · WebGPU · ${m.license}`);
  }
  const connect = document.createElement('button');
  connect.type = 'button';
  connect.className = 'model-option';
  connect.setAttribute('role', 'menuitem');
  connect.textContent = apiModel ? 'Manage OpenRouter connection' : 'Connect OpenRouter…';
  connect.addEventListener('click', () => {
    closeMenus();
    $('[data-api-dialog]').showModal();
    els.apiModel.focus();
  });
  els.modelMenu.prepend(connect);
  els.modelMenu.append(local);
  if (apiModel) addModelOption(els.modelMenu, apiModel, apiModel.name, 'OpenRouter · sends prompts online');
}
function renderModelButton() {
  if (current) {
    const runtime = current.runtime;
    els.economy.closest('label').hidden = runtime === 'api';
    els.memory.closest('label').hidden = current.kind === 'text';
    els.memory.checked = includeHistory();
    els.modelName.textContent = runtime ? current.name : current === newest ? `Bloom ${plainName(current)}` : plainName(current);
    els.modelVersion.textContent = runtime === 'api' ? 'OpenRouter' : runtime === 'webllm' ? 'WebGPU' : current === newest ? 'newest' : revisionLabel(current);
  } else {
    els.modelName.textContent = 'Bloom';
    els.modelVersion.textContent = '';
  }
  els.modelDot.className = 'model-dot ' + (ready ? 'ready' : loadError ? 'error' : 'loading');
  if (els.talkingTo) els.talkingTo.textContent = talkingToLabel(current);
}

/* ---------- loading ---------- */
let loadError = null;
let comparison = null;
function showLoad(text, fraction, isError) {
  els.load.hidden = false;
  els.load.classList.toggle('error', !!isError);
  els.loadText.textContent = text;
  if (fraction == null) { els.loadFill.classList.add('indeterminate'); els.loadFill.style.width = ''; }
  else { els.loadFill.classList.remove('indeterminate'); els.loadFill.style.width = Math.round(fraction * 100) + '%'; }
}
const mb = n => (n / 1048576).toFixed(n > 1048576 * 10 ? 0 : 1) + ' MB';
const ENGINE = ['webgpu', 'wasm', 'js'].includes(new URLSearchParams(location.search).get('engine')) ? new URLSearchParams(location.search).get('engine') : null;
const engineLabel = e => !e ? '' : e.backend === 'webgpu' ? "'s GPU" : e.backend === 'wasm' ? "'s CPU (WebAssembly)" : "'s CPU";
async function selectModel(id, approved = false) {
  const m = models.get(id) || models.get(families[0]?.versions[0]?.id) || BASELINE;
  if (running || clearingCache) return;
  if (comparison && comparison.id !== m.id) comparison = null;
  current = m; prefs.modelId = m.id; savePrefs();
  if (loaded === m.id && ready && (m.runtime !== 'api' || backend === apiBackend)) { renderModelMenu(); renderStarters(); renderModelButton(); await runComparison(); return; }
  const token = ++loadToken;
  ready = false; loading = true; loadError = null;
  els.downloadModel.hidden = true;
  els.retryLoad.hidden = true;
  els.note.textContent = 'Runs on your device';
  renderModelMenu(); renderStarters(); renderModelButton(); syncControls();
  if (backend !== apiBackend) backend?.dispose();
  backend = null;

  try {
    if (m.runtime === 'api') {
      backend = apiBackend;
      loaded = m.id; ready = true;
      els.load.hidden = true;
      els.note.textContent = 'Prompts are sent to OpenRouter and the selected provider.';
      return;
    }
    if (m.runtime === 'webllm') {
      showLoad(approved ? `Preparing ${m.name} for download…` : `Checking device support and saved files for ${m.name}…`, null);
      backend = createBackend('webllm');
      const res = await backend.load({ modelId: m.webllmId, approved }, ev => {
        if (token !== loadToken) return;
        const detail = ev.detail || '';
        const phase = detail.startsWith('Fetching param cache') ? 'Downloading' :
          detail.startsWith('Loading model from cache') ? 'Loading saved weights for' : 'Preparing';
        const size = detail.match(/(\d+)MB (?:fetched|loaded)/);
        const measured = size && ev.progress > 0;
        const amount = measured ? ` · ${size[1]} MiB · ${Math.round(ev.progress * 100)}%` : '';
        showLoad(`${phase} ${m.name}${amount}…`, measured ? ev.progress : null);
      });
      if (token !== loadToken) return;
      if (res.type === 'needs-download') {
        showLoad(`First download: about ${m.downloadMiB} MiB. Your browser will keep the model for later.`, 0);
        els.downloadModel.hidden = false;
        return;
      }
      loaded = m.id; ready = true;
      els.load.hidden = true;
      els.note.textContent = `${m.name} · ${res.cached ? 'loaded from this browser' : 'downloaded'} · runs on your device’s GPU`;
      return;
    }

    let opts;
    if (m === BASELINE) {
      opts = { label: m.name, weightsUrl: m.weightsUrl, expectedSha: m.expectedSha, cfg: m.cfg, tokenizerUrl: null, cacheable: false, engine: ENGINE };
    } else {
      showLoad(`Checking ${m.name}…`, null);
      const info = await revisionInfo(m.repo, m.sha);
      const file = pickWeightFile(info);
      if (!file) throw Error(`${m.name} has no weights on this revision`);
      const base = `${HF}/${m.repo}/resolve/${m.sha}`;
      const [cfg, metrics] = await Promise.all([getJSON(base + '/config.json'), getJSON(base + '/metrics.json').catch(() => ({}))]);
      if (m.kind === 'auto') {
        const instr = metrics.training_track === 'instruction-tuning' && String(metrics.prompt_format || '').includes('Assistant:');
        m.kind = instr ? 'chat' : 'text';
        renderStarters();
      }
      opts = { label: m.name, weightsUrl: `${base}/${file}`, tokenizerUrl: `${base}/tokenizer.json`, cfg,
        expectedSha: file === WEIGHTS_FILE ? (metrics.weights_sha256 || null) : null, cacheable: true, engine: ENGINE };
    }
    if (token !== loadToken) return;
    showLoad(`Downloading ${m.name}…`, null);
    backend = createBackend('bloom');
    const res = await backend.load(opts, ev => {
      if (token !== loadToken) return;
      if (ev.phase === 'cache') showLoad(`Loading ${m.name} from this browser…`, null);
      else if (ev.phase === 'download') {
        const total = ev.total || (m.approxMB ? m.approxMB * 1048576 : 0);
        showLoad(`Downloading ${m.name} · ${mb(ev.loaded)}${total ? ' of ' + mb(total) : ''}`, total ? Math.min(1, ev.loaded / total) : null);
      } else if (ev.phase === 'install') showLoad(`Checking and installing ${m.name}…`, 1);
    });
    if (token !== loadToken) return;
    loaded = m.id; ready = true;
    if (m.kind === 'auto') m.kind = 'text';
    els.load.hidden = true;
    els.note.textContent = `${m.name} · ${res.params.toLocaleString()} parameters · ${res.cached ? 'loaded from this browser' : mb(res.bytes) + ' downloaded'} · runs on your device${engineLabel(res.engine)}`;
  } catch (err) {
    if (err.name === 'AbortError' || token !== loadToken) return;
    loadError = err.message;
    showLoad(`Could not load ${m.name}: ${err.message}.`, 0, true);
    els.retryLoad.hidden = false;
  } finally {
    if (token === loadToken) {
      loading = false;
      renderModelButton(); syncControls();
      if (ready) await runComparison();
    }
  }
}
els.downloadModel.addEventListener('click', () => selectModel(current.id, true));
els.retryLoad.addEventListener('click', () => selectModel(current.id));

/* ---------- rendering ---------- */
function icon(name) {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); s.setAttribute('aria-hidden', 'true');
  const u = document.createElementNS('http://www.w3.org/2000/svg', 'use'); u.setAttribute('href', '#' + name); s.append(u); return s;
}
function renderStarters() {
  const kind = current && chatty(current.kind) ? 'chat' : 'text';
  els.starters.replaceChildren(...STARTERS[kind].map(([tag, text]) => {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'starter';
    const t = document.createElement('span'); t.textContent = tag;
    b.append(t, document.createTextNode(text));
    b.addEventListener('click', () => { els.input.value = text; autosize(); els.input.focus(); });
    return b;
  }));
  els.input.placeholder = current?.runtime ? 'Message ' + current.name
    : kind === 'chat' ? 'Message Bloom' : 'Start some text for Bloom to continue';
}
function renderHistory() {
  els.history.replaceChildren();
  if (!store.chats.length) {
    const p = document.createElement('p'); p.className = 'history-empty'; p.textContent = 'No chats yet.'; els.history.append(p); return;
  }
  for (const c of store.chats) {
    const row = document.createElement('div'); row.className = 'history-item' + (c.id === store.activeId ? ' active' : '');
    const open = document.createElement('button'); open.type = 'button'; open.className = 'open'; open.textContent = c.title || 'New chat';
    if (c.id === store.activeId) open.setAttribute('aria-current', 'true');
    open.addEventListener('click', () => { if (running) return; store.activeId = c.id; saveStore(); renderAll(); closeDrawer(); });
    const del = document.createElement('button'); del.type = 'button'; del.className = 'del'; del.setAttribute('aria-label', 'Delete chat: ' + (c.title || 'New chat'));
    del.append(icon('i-trash'));
    del.addEventListener('click', () => {
      if (running && c.id === store.activeId) return;
      store.chats = store.chats.filter(x => x.id !== c.id);
      if (store.activeId === c.id) store.activeId = null;
      saveStore(); renderAll();
    });
    row.append(open, del); els.history.append(row);
  }
}
function messageNode(msg, index, chat) {
  const wrap = document.createElement('article');
  if (msg.role === 'user') {
    wrap.className = 'msg msg-user';
    const b = document.createElement('div'); b.className = 'bubble';
    const p = document.createElement('p'); p.className = 'text'; p.textContent = msg.text; b.append(p); wrap.append(b);
    const edit = document.createElement('button');
    edit.type = 'button';
    edit.className = 'edit-prompt';
    edit.setAttribute('aria-label', 'Edit and resend');
    edit.title = 'Edit and resend';
    edit.append(icon('i-edit'));
    edit.addEventListener('click', () => {
      if (running) return;
      if (els.input.value.trim() && !confirm('Replace the current draft?')) return;
      els.input.value = msg.text;
      autosize();
      els.input.focus();
    });
    wrap.prepend(edit);
    return { wrap };
  }
  wrap.className = 'msg msg-bot';
  const av = document.createElement('div'); av.className = 'avatar'; av.append(icon('bloom-mark'));
  const body = document.createElement('div'); body.className = 'body';
  const who = document.createElement('div'); who.className = 'who';
  const nm = document.createElement('b'); nm.textContent = msg.modelName || 'Bloom';
  who.append(nm, document.createTextNode(msg.kind === 'text' ? ' · continued your text' : msg.modelVersion ? ' · ' + msg.modelVersion : ''));
  const p = document.createElement('p'); p.className = 'text'; p.textContent = msg.text;
  const meta = document.createElement('div'); meta.className = 'meta';
  body.append(who, p, meta); wrap.append(av, body);
  fillMeta(meta, msg, index, chat);
  return { wrap, p, meta };
}
function fillMeta(meta, msg, index, chat) {
  meta.replaceChildren();
  if (msg.pending) return;
  const copy = document.createElement('button'); copy.type = 'button'; copy.className = 'act'; copy.append(icon('i-copy'), document.createTextNode('Copy'));
  copy.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(msg.text); copy.lastChild.textContent = 'Copied'; setTimeout(() => { copy.lastChild.textContent = 'Copy'; }, 1400); } catch { /* clipboard blocked */ }
  });
  meta.append(copy);
  if (chat && isBloomReply(msg) && !msg.noReply) {
    const addRate = (thumb, name, label, iconName) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'act ' + name + (msg.thumb === thumb ? ' on' : '');
      b.setAttribute('aria-label', label);
      b.setAttribute('aria-pressed', String(msg.thumb === thumb));
      b.append(icon(iconName));
      b.addEventListener('click', () => rateMessage(chat, index, thumb));
      meta.append(b);
      return b;
    };
    addRate('up', 'up', 'Thumbs up, good reply', 'i-thumb-up');
    addRate('down', 'down', 'Thumbs down, poor reply', 'i-thumb-down');
  }
  const last = chat && index === chat.messages.length - 1;
  if (last) {
    const rated = !!msg.thumb;
    const again = document.createElement('button'); again.type = 'button'; again.className = 'act';
    again.append(icon('i-retry'), document.createTextNode(rated ? 'Generate another reply' : 'Regenerate'));
    again.addEventListener('click', () => rated ? addAlternative(index) : regenerate());
    again.dataset.regenerate = '';
    again.disabled = !ready || running;
    meta.append(again);

    const compare = document.createElement('button');
    compare.type = 'button';
    compare.className = 'act';
    compare.textContent = 'Try with another model';
    compare.disabled = running;
    compare.addEventListener('click', () => {
      if (running) return;
      const dialog = $('[data-compare]');
      const picker = dialog.querySelector('select');
      const candidates = [newest || BASELINE, ...browserModels, apiModel].filter(
        model => model && model.id !== msg.modelId
      );
      picker.replaceChildren(...candidates.map(model => new Option(talkingToLabel(model), model.id)));
      dialog.showModal();
      dialog.querySelector('form').onsubmit = async event => {
        event.preventDefault();
        const id = picker.value;
        dialog.close();
        comparison = { id, chat, msg };
        await selectModel(id);
      };
    });
    meta.append(compare);
  }
  if (msg.stats) {
    const s = document.createElement('span'); s.className = msg.stopped ? 'stopped' : ''; s.textContent = msg.stats; meta.append(s);
  }
  if (isBloomReply(msg) && msg.thumb === 'down' && last && chat) {
    const { userIndex, bots } = botGroup(chat, index);
    const downs = bots.filter(i => chat.messages[i].thumb === 'down').length;
    const human = userIndex >= 0 ? (chat.messages[userIndex].humanAnswer || '') : '';
    const note = document.createElement('span'); note.className = 'rate-note';
    note.textContent = downs >= 2
      ? 'Both replies were poor. You can write a better answer for training.'
      : 'Want a better reply? Generate another reply, then rate that one too. Or write a better answer.';
    meta.append(note);
    const form = document.createElement('form'); form.className = 'better-answer';
    form.addEventListener('submit', e => { e.preventDefault(); saveBetterAnswer(chat, index, box.value); });
    const box = document.createElement('textarea');
    box.rows = 2;
    box.maxLength = 8000;
    box.placeholder = 'A better answer (optional, used for training)';
    box.setAttribute('aria-label', 'A better answer for training');
    box.value = human;
    const save = document.createElement('button'); save.type = 'submit'; save.className = 'text-btn';
    save.textContent = human ? 'Update better answer' : 'Save better answer';
    form.append(box, save);
    if (human) {
      const saved = document.createElement('span'); saved.className = 'rate-note'; saved.textContent = 'Saved a better answer for this question.';
      form.append(saved);
    }
    meta.append(form);
  }
}
function renderThread() {
  const chat = activeChat();
  els.messages.replaceChildren();
  const has = chat && chat.messages.length;
  els.empty.hidden = !!has;
  if (!has) return;
  chat.messages.forEach((m, i) => els.messages.append(messageNode(m, i, chat).wrap));
  scrollToBottom(true);
}
function renderAll() { renderHistory(); renderThread(); syncControls(); }

/* ---------- scrolling ---------- */
let stick = true;
let stopReply;
const nearBottom = () => els.thread.scrollHeight - els.thread.scrollTop - els.thread.clientHeight < 80;
function scrollToBottom(force) {
  if (force || stick) {
    els.thread.style.scrollBehavior = 'auto';
    els.thread.scrollTop = els.thread.scrollHeight;
    els.thread.style.scrollBehavior = '';
  }
  els.jump.hidden = nearBottom();
}
els.thread.addEventListener('scroll', () => { stick = nearBottom(); els.jump.hidden = stick; }, { passive: true });
els.jump.addEventListener('click', () => { stick = true; els.thread.scrollTo({ top: els.thread.scrollHeight, behavior: 'smooth' }); });

/* ---------- generation ---------- */
function buildPrompt(chat, upto, text) {
  if (!chatty(current.kind)) return text;
  let prompt = `User: ${text}\nAssistant:`;
  if (includeHistory()) {
    for (let i = upto - 1; i > 0; i--) {
      const bot = chat.messages[i], user = chat.messages[i - 1];
      if (bot.role !== 'bot' || user.role !== 'user' || bot.kind !== current.kind || !isBloomReply(bot) || bot.noReply || !bot.text) { i--; continue; }
      const pair = `User: ${user.text}\nAssistant: ${bot.text}\n`;
      if (pair.length + prompt.length > MEMORY_CHARS) break;
      prompt = pair + prompt; i--;
    }
  }
  return prompt;
}
function buildChatMessages(chat, botIndex, text) {
  const messages = [{ role: 'user', content: text }];
  if (!includeHistory()) return messages;

  const { userIndex } = botGroup(chat, botIndex);
  let remaining = MEMORY_CHARS;
  let reply;
  for (let i = userIndex - 1; i >= 0; i--) {
    const message = chat.messages[i];
    if (message.role === 'bot') {
      if (!reply && message.modelId === current.id && !message.noReply && message.text && !message.stats?.startsWith('Error:')) reply = message;
      continue;
    }
    if (!reply) continue;
    remaining -= message.text.length + reply.text.length;
    if (remaining < 0) break;
    messages.unshift({ role: 'user', content: message.text }, { role: 'assistant', content: reply.text });
    reply = null;
  }
  return messages;
}
function syncControls() {
  const hasText = els.input.value.trim().length > 0;
  els.send.classList.toggle('stop', running);
  els.send.replaceChildren(icon(running ? 'i-stop' : 'i-send'));
  els.send.setAttribute('aria-label', running ? 'Stop generating' : 'Send');
  els.send.disabled = running ? false : !(ready && hasText);
  els.modelButton.disabled = running || clearingCache;
  els.clearCache.disabled = loading || clearingCache;
  els.apiConnect.disabled = !families.length || running || clearingCache;
  els.apiDisconnect.disabled = running || clearingCache;
  document.querySelectorAll('[data-new-chat]').forEach(b => { b.disabled = running; });
  els.messages.querySelectorAll('[data-regenerate]').forEach(b => { b.disabled = !ready || running; });
}
function newChat() {
  if (running) return;
  store.activeId = null; saveStore(); renderAll(); closeDrawer();
  els.input.focus();
}
async function runGeneration(chat, botIndex, userText) {
  const msg = chat.messages[botIndex];
  const node = els.messages.children[botIndex];
  const p = node.querySelector('.text'), meta = node.querySelector('.meta');
  node.classList.add('generating');
  const progress = document.createElement('span');
  progress.className = 'reply-progress';
  progress.textContent = 'Waiting for the first word…';
  p.replaceChildren(progress);
  const slowReply = setTimeout(() => {
    progress.textContent = 'Still waiting for the first word. You can stop and try a smaller model.';
  }, 12000);
  const activeBackend = backend;
  let stopping = false;
  let stopTimeout;
  stopReply = () => {
    if (stopping) return;
    stopping = true;
    clearTimeout(slowReply);
    if (progress.isConnected) progress.textContent = 'Stopping…';
    activeBackend.stop();
    if (activeBackend !== apiBackend) {
      stopTimeout = setTimeout(() => {
        ready = false;
        loadError = 'Stopped';
        showLoad('Reply stopped. Load the model again to continue.', 0, true);
        els.retryLoad.hidden = false;
        renderModelButton();
        activeBackend.dispose();
      }, 2000);
    }
  };
  running = true; stick = true; syncControls();
  activeBackend.setHidden(document.hidden);
  const chatMode = chatty(current.kind);
  try {
    const input = current.runtime
      ? { messages: buildChatMessages(chat, botIndex, userText) }
      : { prompt: buildPrompt(chat, botIndex - 1, userText), chat: chatMode };
    const res = await activeBackend.generate({
      ...input, temp: Number(prefs.temp), economy: !!prefs.economy
    }, ev => {
      const t = chatMode ? ev.text.replace(/^\s+/, '') : ev.text;
      if (t && !stopping) { clearTimeout(slowReply); p.textContent = t; msg.text = t; }
      scrollToBottom();
    });
    msg.text = res.text || msg.text;
    msg.stopped = res.reason === 'Stopped';
    msg.noReply = !msg.text.trim() || res.reason.startsWith('Generation failed');
    if (!msg.text.trim()) msg.text = msg.stopped ? 'Stopped before the reply started.' : 'No reply. Try again.';

    msg.stats = res.count ? `${res.reason} · ${res.count} ${res.units} · ${res.rate.toFixed(1)}/s` : res.reason;
  } catch (err) {
    msg.stopped = stopping;
    msg.noReply = !stopping || !msg.text.trim();
    msg.text = msg.text || (stopping ? 'Stopped before the reply started.' : 'Generation failed.');
    msg.stats = stopping ? 'Stopped' : 'Error: ' + err.message;
  } finally {
    clearTimeout(slowReply);
    clearTimeout(stopTimeout);
    stopReply = undefined;
  }
  delete msg.pending;
  p.textContent = msg.text;
  node.classList.remove('generating');
  running = false;
  chat.updated = Date.now(); saveStore();
  fillMeta(meta, msg, botIndex, chat);
  renderHistory(); syncControls(); scrollToBottom();
}
async function submit() {
  const text = els.input.value.trim();
  if (!text || !ready || running) return;
  let chat = activeChat();
  if (!chat) {
    chat = { id: uid(), title: text.slice(0, 60), created: Date.now(), updated: Date.now(), messages: [] };
    store.chats.unshift(chat); store.activeId = chat.id;
  }
  els.input.value = ''; autosize();
  chat.messages.push({ role: 'user', text });
  chat.messages.push(botDraft());
  chat.updated = Date.now(); saveStore();
  renderHistory();
  els.empty.hidden = true;
  const len = chat.messages.length;
  els.messages.append(messageNode(chat.messages[len - 2], len - 2, chat).wrap, messageNode(chat.messages[len - 1], len - 1, chat).wrap);
  scrollToBottom(true);
  await runGeneration(chat, len - 1, text);
}
$('[data-compare-close]').addEventListener('click', () => $('[data-compare]').close());
$('[data-clear-chats]').addEventListener('click', () => {
  if (running || !store.chats.length || !confirm('Delete all chats saved in this browser?')) return;
  store.chats = [];
  store.activeId = null;
  saveStore();
  renderAll();
});

async function regenerate() {
  const chat = activeChat();
  if (!chat || running || !ready) return;
  const i = chat.messages.length - 1;
  if (i < 1 || chat.messages[i].role !== 'bot') return;
  if (chat.messages[i].thumb) { await addAlternative(i); return; }
  const { userIndex } = botGroup(chat, i);
  if (userIndex < 0) return;
  const userText = chat.messages[userIndex].text;
  chat.messages[i] = botDraft();
  const oldNode = els.messages.children[i];
  oldNode.replaceWith(messageNode(chat.messages[i], i, chat).wrap);
  await runGeneration(chat, i, userText);
}
async function runComparison() {
  if (!comparison || current.id !== comparison.id) return;
  const { chat, msg } = comparison;
  comparison = null;
  const index = chat.messages.indexOf(msg);
  if (activeChat() === chat && index === chat.messages.length - 1) await addAlternative(index);
}

async function addAlternative(fromIndex) {
  const chat = activeChat();
  if (!chat || running || !ready) return;
  const index = fromIndex == null ? chat.messages.length - 1 : fromIndex;
  if (index < 1 || chat.messages[index].role !== 'bot') return;
  const { userIndex, bots } = botGroup(chat, index);
  if (userIndex < 0) return;
  const userText = chat.messages[userIndex].text;
  const insertAt = bots[bots.length - 1] + 1;
  chat.messages.splice(insertAt, 0, botDraft());
  chat.updated = Date.now(); saveStore();
  const wrap = messageNode(chat.messages[insertAt], insertAt, chat).wrap;
  const ref = els.messages.children[insertAt];
  if (ref) els.messages.insertBefore(wrap, ref);
  else els.messages.append(wrap);
  scrollToBottom(true);
  await runGeneration(chat, insertAt, userText);
  renderThread();
}

/* ---------- composer ---------- */
function autosize() {
  els.input.style.height = 'auto';
  els.input.style.height = Math.min(els.input.scrollHeight, 192) + 'px';
  syncControls();
}
els.input.addEventListener('input', autosize);
els.input.addEventListener('keydown', e => {
  if (e.key !== 'Enter' || e.shiftKey || e.isComposing || e.keyCode === 229) return;
  e.preventDefault();
  submit();
});
els.form.addEventListener('submit', e => {
  e.preventDefault();
  if (running) { stopReply?.(); return; }
  submit();
});
document.querySelectorAll('[data-new-chat]').forEach(b => b.addEventListener('click', newChat));
if (els.downloadRatings) els.downloadRatings.addEventListener('click', downloadRatings);

/* ---------- menus, drawer, settings ---------- */
function closeMenus() {
  els.modelMenu.hidden = true; els.modelButton.setAttribute('aria-expanded', 'false');
  els.settings.hidden = true; els.settingsButton.setAttribute('aria-expanded', 'false');
}
els.modelButton.addEventListener('click', e => {
  e.stopPropagation();
  const open = els.modelMenu.hidden;
  closeMenus();
  if (open) {
    els.modelMenu.hidden = false; els.modelButton.setAttribute('aria-expanded', 'true');
    (els.modelMenu.querySelector('[aria-current="true"]') || els.modelMenu.querySelector('button'))?.focus();
  }
});
els.settingsButton.addEventListener('click', e => {
  e.stopPropagation();
  const open = els.settings.hidden;
  closeMenus();
  if (open) { els.settings.hidden = false; els.settingsButton.setAttribute('aria-expanded', 'true'); }
});
[els.modelMenu, els.settings].forEach(el => el.addEventListener('click', e => e.stopPropagation()));
document.addEventListener('click', closeMenus);
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') { closeMenus(); closeDrawer(); }
  if (!els.modelMenu.hidden && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
    const opts = [...els.modelMenu.querySelectorAll('.model-option:not([hidden] .model-option)')];
    const i = opts.indexOf(document.activeElement);
    const next = opts[(i + (e.key === 'ArrowDown' ? 1 : -1) + opts.length) % opts.length];
    if (next) { e.preventDefault(); next.focus(); }
  }
});
function openDrawer() { app.classList.add('drawer-open'); els.scrim.hidden = false; els.openSide.setAttribute('aria-expanded', 'true'); }
function closeDrawer() { app.classList.remove('drawer-open'); els.scrim.hidden = true; els.openSide.setAttribute('aria-expanded', 'false'); }
els.openSide.addEventListener('click', openDrawer);
els.closeSide.addEventListener('click', closeDrawer);
els.scrim.addEventListener('click', closeDrawer);

els.temp.value = prefs.temp; els.memory.checked = includeHistory(); els.economy.checked = !!prefs.economy;
els.temp.addEventListener('change', () => { prefs.temp = els.temp.value; savePrefs(); });
els.memory.addEventListener('change', () => {
  prefs.memory = els.memory.checked;
  if (!prefs.memoryById) prefs.memoryById = {};
  if (current) prefs.memoryById[current.id] = els.memory.checked;
  savePrefs();
});
els.economy.addEventListener('change', () => { prefs.economy = els.economy.checked; savePrefs(); });
els.clearCache.addEventListener('click', async () => {
  clearingCache = true;
  syncControls();
  const results = await Promise.allSettled(['bloom', 'webllm'].map(async runtime => {
    const worker = createBackend(runtime);
    try { await worker.clearCache(); }
    finally { worker.dispose(); }
  }));
  els.clearCache.textContent = results.every(result => result.status === 'fulfilled')
    ? 'Downloaded models removed' : 'Could not clear all downloads';
  clearingCache = false;
  syncControls();
  setTimeout(() => { els.clearCache.textContent = 'Remove downloaded models from this browser'; }, 2000);
});
$('[data-api-close]').addEventListener('click', () => $('[data-api-dialog]').close());
$('[data-api-dialog]').addEventListener('close', () => {
  els.apiKey.value = '';
  els.modelButton.focus();
});
els.apiForm.addEventListener('submit', event => {
  event.preventDefault();
  if (!families.length || running || clearingCache) return;
  const model = els.apiModel.value.trim();
  const key = els.apiKey.value.trim();
  if (!/^[\w.-]+\/[\w.:-]+$/.test(model) || !key || /\s/.test(key)) {
    els.apiStatus.textContent = 'Enter an OpenRouter key and a model ID in provider/model format.';
    return;
  }
  const previous = apiBackend;
  if (apiModel) models.delete(apiModel.id);
  apiBackend = createOpenRouterBackend(key, model);
  apiModel = { id: 'openrouter:' + model, name: model, runtime: 'api', kind: 'chat' };
  models.set(apiModel.id, apiModel);
  els.apiKey.value = '';
  els.apiStatus.textContent = 'Key loaded for this tab. Send a message to verify it.';
  els.apiDisconnect.hidden = false;
  previous?.dispose();
  selectModel(apiModel.id);
  $('[data-api-dialog]').close();
});
els.apiDisconnect.addEventListener('click', () => {
  if (!apiModel || running || clearingCache) return;
  const selected = current === apiModel;
  models.delete(apiModel.id);
  apiBackend.dispose();
  apiBackend = null;
  apiModel = null;
  els.apiKey.value = '';
  els.apiDisconnect.hidden = true;
  els.apiStatus.textContent = 'Disconnected.';
  if (selected) selectModel((newest || families[0]?.versions[0] || BASELINE).id);
  else renderModelMenu();
});
window.addEventListener('pagehide', () => apiBackend?.dispose());
window.addEventListener('pageshow', event => {
  if (event.persisted && apiModel) location.reload();
});
document.addEventListener('visibilitychange', () => { if (backend) backend.setHidden(document.hidden); });

/* ---------- start ---------- */
async function start() {
  renderAll();
  renderStarters();
  showLoad('Finding Bloom models on Hugging Face…', null);
  try { families = await discover(); }
  catch { families = [{ name: 'baseline-001', kind: 'text', size: '118.5K', desc: '', versions: [BASELINE] }]; }
  models.clear();
  families.forEach(f => f.versions.forEach(v => models.set(v.id, v)));
  newest = pickDefault([...models.values()]);
  browserModels.forEach(model => models.set(model.id, model));
  const params = new URLSearchParams(location.search);
  const wanted = params.get('model');
  const aliasId = wanted && (CHAT_MODELS.find(c => c.id === wanted || (c.aliases || []).includes(wanted)) || {}).id;
  const pick = (aliasId && models.get(aliasId))
    || (wanted && [...models.values()].find(m => m.id === wanted || m.name.toLowerCase().replace(/\s+/g, '-') === wanted.toLowerCase() || plainName(m).toLowerCase().replace(/\s+/g, '-') === wanted.toLowerCase()))
    || newest || families[0].versions[0] || BASELINE;
  // Newest chat is the default (then newest Text); ?model= picks another (for links).
  selectModel(pick.id);
}
start();
