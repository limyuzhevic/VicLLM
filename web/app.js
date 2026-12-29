/* Vic Studio - UI logic. Vanilla JS, no framework, no build step.
   Talks to the local Vic Studio server: /api/state, /api/models, /api/chats and
   the streaming /api/chat endpoint (server-sent events over a fetch stream). */

'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const els = {
  body: document.body,
  sidebar: $('#sidebar'),
  collapse: $('#collapseBtn'),
  brand: $('#brand'),
  newChat: $('#newChatBtn'),
  nav: $$('.nav-item'),
  chatList: $('#chatList'),
  chip: $('#modelChip'),
  chipName: $('#chipName'),
  chipSub: $('#chipSub'),
  engine: $('#engineLine'),
  agent: $('#agent'),
  orb: $('#orb'),
  transcript: $('#transcript'),
  composer: $('#composer'),
  input: $('#input'),
  send: $('#sendBtn'),
  stop: $('#stopBtn'),
  picker: $('#modelPicker'),
  pickerName: $('#pickerName'),
  hint: $('#hint'),
  models: $('#modelsEmpty'),
  grid: $('#modelGrid'),
  addBtn: $('#addModelBtn'),
  addBtn2: $('#addModelBtn2'),
  addDialog: $('#addDialog'),
  addForm: $('#addForm'),
  addCancel: $('#addCancel'),
  addError: $('#addError'),
  pathInput: $('#pathInput'),
  modelsDirHint: $('#modelsDirHint'),
  askDialog: $('#askDialog'),
  askTitle: $('#askTitle'),
  askBody: $('#askBody'),
  askCancel: $('#askCancel'),
  askConfirm: $('#askConfirm'),
  toasts: $('#toasts'),
  boxForm: $('#boxForm'),
  boxImage: $('#boxImage'),
  boxCmd: $('#boxCmd'),
  boxMem: $('#boxMem'),
  boxCpus: $('#boxCpus'),
  boxTimeout: $('#boxTimeout'),
  boxNet: $('#boxNet'),
  boxRunBtn: $('#boxRunBtn'),
  boxClear: $('#boxClear'),
  boxRefresh: $('#boxRefresh'),
  boxImageList: $('#boxImageList'),
  boxConsole: $('#boxConsole'),
  boxExit: $('#boxExit'),
  apiKeyBtn: $('#apiKeyBtn'),
  newKeyBtn: $('#newKeyBtn'),
  apiBase: $('#apiBase'),
  apiKeyRow: $('#apiKeyRow'),
  apiKeyValue: $('#apiKeyValue'),
  apiModelId: $('#apiModelId'),
  apiKeyList: $('#apiKeyList'),
  apiKeysEmpty: $('#apiKeysEmpty'),
  apiKeysPath: $('#apiKeysPath'),
  apiCurl: $('#apiCurl'),
  keyDialog: $('#keyDialog'),
  keyForm: $('#keyForm'),
  keyName: $('#keyName'),
  keyNameField: $('#keyNameField'),
  keyCreated: $('#keyCreated'),
  keyCreatedValue: $('#keyCreatedValue'),
  keyCreatedCopy: $('#keyCreatedCopy'),
  keyCancel: $('#keyCancel'),
  keyConfirm: $('#keyConfirm'),
  boxNote: $('#boxNote'),
  themeBtn: $('#themeBtn'),
  historyToggle: $('#historyToggle'),
  suggestions: $('#suggestions'),
  topTitle: $('#topTitle'),
  topCrumb: $('#topCrumb'),
  topLeaf: $('#topLeaf'),
};

const state = {
  models: [],
  chats: [],
  jobs: [],
  engine: {},
  activeModel: '',
  activeName: '',
  ready: false,
  api: null,
  modelsDir: 'models',
  chat: null, // {id, title, history: []}
  generating: false,
  controller: null,
  view: 'crew',
  lastStateJson: '',
  boxImages: [],
  boxIdle: true,
};

/* ------------------------------------------------------------------- theme */

const THEME_KEY = 'vic.theme';

function applyTheme(theme) {
  const dark = theme === 'dark';
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.content = dark ? 'dark' : 'light';
  if (els.themeBtn) {
    els.themeBtn.setAttribute('aria-pressed', String(dark));
    els.themeBtn.title = dark ? 'Use light theme' : 'Use dark theme';
  }
  try {
    localStorage.setItem(THEME_KEY, dark ? 'dark' : 'light');
  } catch (_) {}
}

function preferredTheme() {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    if (stored === 'dark' || stored === 'light') return stored;
  } catch (_) {}
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

/* --------------------------------------------------------------- top bar */

const VIEW_TITLES = { agent: 'Chat', crew: 'Agents', models: 'Models', mcp: 'MCP Servers', api: 'API Keys', sandbox: 'Sandbox' };

function renderTopbar() {
  if (!els.topTitle) return;
  els.topTitle.textContent = VIEW_TITLES[state.view] || 'VicLLM';
  const crumb = state.view === 'agent' && state.chat && state.chat.title ? state.chat.title : '';
  if (els.topCrumb) els.topCrumb.hidden = !crumb;
  if (els.topLeaf) els.topLeaf.textContent = crumb;
}

/* ------------------------------------------------------------------- utils */

const esc = (s) =>
  String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

/* Agent faces: a shape with eyes, drawn as SVG so they need no emoji font and
   stay inside the black-and-white palette. The shape and fill come from the
   seed, so an agent keeps the same face everywhere and across reloads. */
const FACE_SHAPES = ['circle', 'squircle', 'hex', 'capsule', 'diamond', 'triangle', 'arch', 'pentagon'];

function faceHash(seed) {
  let h = 2166136261;
  const text = String(seed || 'agent');
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function faceBody(shape) {
  switch (shape) {
    case 'circle': return '<circle cx="20" cy="20" r="15.5"/>';
    case 'squircle': return '<rect x="4.5" y="4.5" width="31" height="31" rx="10.5"/>';
    case 'hex': return '<path d="M20 4.5l13.4 7.75v15.5L20 35.5l-13.4-7.75v-15.5z"/>';
    case 'capsule': return '<rect x="10.5" y="4.5" width="19" height="31" rx="9.5"/>';
    case 'diamond': return '<path d="M20 4.5l15.5 15.5L20 35.5 4.5 20z"/>';
    case 'triangle': return '<path d="M20 5.5l15 26H5z"/>';
    case 'arch': return '<path d="M20 4.5c8.56 0 15.5 6.94 15.5 15.5v15.5h-31V20C4.5 11.44 11.44 4.5 20 4.5z"/>';
    default: return '<path d="M20 4.5l14.7 10.7-5.6 17.3H10.9L5.3 15.2z"/>';
  }
}

/* size in px; seed is the agent id, name or a stored "#n" */
function agentFace(seed, size) {
  const px = size || 34;
  const h = faceHash(seed);
  const shape = FACE_SHAPES[h % FACE_SHAPES.length];
  const dark = ((h >>> 9) & 7) > 1;
  const ink = '#0a0a0a';
  const eye = dark ? '#ffffff' : ink;
  // Shape, tilt, eye gap and eye size all come from the seed, so two agents
  // that draw the same outline still read as different faces.
  const dx = 4.9 + ((h >>> 21) % 5) * 0.42;
  const ey = 18.4 + ((h >>> 25) % 4) * 0.5;
  const r = 2.55 + ((h >>> 13) % 5) * 0.17;
  const tilt = (((h >>> 3) % 7) - 3) * 7;
  const delay = (((h >>> 17) % 600) / 100).toFixed(2);
  return `<svg class="face" viewBox="0 0 40 40" width="${px}" height="${px}" aria-hidden="true" focusable="false">` +
    `<g fill="${dark ? ink : '#ffffff'}" stroke="${ink}" stroke-width="${dark ? 3.4 : 1.7}" stroke-linejoin="round"` +
    ` transform="rotate(${tilt} 20 20)">${faceBody(shape)}</g>` +
    `<g class="face-eyes" fill="${eye}" style="animation-delay:${delay}s">` +
    `<circle cx="${(20 - dx).toFixed(2)}" cy="${ey.toFixed(2)}" r="${r.toFixed(2)}"/>` +
    `<circle cx="${(20 + dx).toFixed(2)}" cy="${ey.toFixed(2)}" r="${r.toFixed(2)}"/></g></svg>`;
}

/* A stored "#n" is a face the user picked; anything else (a legacy emoji)
   falls back to the agent's identity so every agent gets its own shape. */
function faceSeed(agent) {
  if (!agent) return 'shell';
  const stored = String(agent.emoji || '').trim();
  if (/^#\d+$/.test(stored)) return stored;
  return `${agent.name || 'agent'}|${String(agent.id || '').slice(-3)}`;
}

function agentName(agent) {
  return agent && agent.name ? agent.name : 'agent';
}

function bytes(n) {
  const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let v = Number(n) || 0;
  let i = 0;
  while (v >= 1024 && i < u.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v >= 100 ? v.toFixed(0) : v.toFixed(1)} ${u[i]}`;
}

async function api(path, opts = {}) {
  const init = { method: opts.method || 'GET', headers: {} };
  if (opts.body !== undefined) {
    init.headers['content-type'] = 'application/json';
    init.body = JSON.stringify(opts.body);
  }
  const res = await fetch(path, init);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch (_) {
    data = null;
  }
  if (!res.ok) {
    const msg = (data && data.error) || text || res.statusText;
    throw new Error(msg);
  }
  return data;
}

function toast(message, kind = 'ok', ttl = 4200) {
  const node = document.createElement('div');
  node.className = `toast ${kind}`;
  node.innerHTML = `<span class="bar"></span><span>${esc(message)}</span>`;
  els.toasts.appendChild(node);
  setTimeout(() => {
    node.classList.add('out');
    setTimeout(() => node.remove(), 320);
  }, ttl);
}

/* Minimal markdown: fenced code, inline code, bold, paragraphs. Input is
   escaped first, so the only tags in the output are the ones added here. */
function markdown(text) {
  const parts = esc(text).split('```');
  return parts
    .map((part, i) => {
      if (i % 2 === 1) {
        const nl = part.indexOf('\n');
        const code = nl >= 0 ? part.slice(nl + 1) : part;
        return `<pre><code>${code.replace(/\n$/, '')}</code></pre>`;
      }
      return part
        .split(/\n{2,}/)
        .map((par) => {
          const html = par.replace(/`([^`\n]+)`/g, '<code>$1</code>').replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
          return html.trim() ? `<p>${html.replace(/\n/g, '<br>')}</p>` : '';
        })
        .join('');
    })
    .join('');
}


/* -------------------------------------------------------------------- API */

function apiKeyBaseUrl() {
  return (state.api && state.api.base) || `${location.origin}/v1`;
}

async function refreshKeys() {
  try {
    const data = await api('/api/keys');
    state.api = {
      keys: (data && data.keys) || [],
      base: (data && data.server && data.server.base_url) || `${location.origin}/v1`,
      path: (data && data.path) || '',
    };
    renderKeys();
  } catch (err) {
    toast(`Could not load API keys: ${err.message}`, 'err');
  }
}

function keyAge(seconds) {
  if (!seconds) return 'never used';
  const delta = Math.max(0, Math.round(Date.now() / 1000 - seconds));
  if (delta < 60) return 'just now';
  if (delta < 3600) return `${Math.round(delta / 60)} min ago`;
  if (delta < 86400) return `${Math.round(delta / 3600)} h ago`;
  return `${Math.round(delta / 86400)} d ago`;
}

function renderKeys() {
  const info = state.api || { keys: [] };
  const keys = info.keys || [];
  els.apiBase.textContent = apiKeyBaseUrl();
  els.apiModelId.textContent = state.activeName || 'vic';
  els.apiKeysEmpty.hidden = keys.length > 0;
  els.apiKeysPath.textContent = info.path ? `Stored in ${info.path} (hashed).` : '';
  els.apiCurl.textContent =
    `curl ${apiKeyBaseUrl()}/chat/completions \\\n` +
    '  -H "Authorization: Bearer $VIC_API_KEY" \\\n' +
    '  -H "Content-Type: application/json" \\\n' +
    `  -d '{"model":"${state.activeName || 'vic'}","messages":[{"role":"user","content":"hello"}]}'`;
  els.apiKeyList.innerHTML = keys
    .map(
      (k) => `
      <div class="key-row" data-id="${esc(k.id)}">
        <span class="key-dot ${k.enabled ? 'on' : 'off'}" title="${k.enabled ? 'enabled' : 'disabled'}"></span>
        <input class="key-name" value="${esc(k.name)}" data-act="rename" spellcheck="false"
               aria-label="Key name" autocomplete="off">
        <code class="key-prefix">${esc(k.prefix)}&hellip;</code>
        <span class="key-meta">${k.uses} uses &middot; ${keyAge(k.last_used)}</span>
        <button type="button" class="ghost small" data-act="toggle">${k.enabled ? 'Disable' : 'Enable'}</button>
        <button type="button" class="ghost small" data-act="revoke">Revoke</button>
      </div>`
    )
    .join('');
}

async function copyFrom(id) {
  const node = document.getElementById(id);
  if (!node) return;
  const text = node.dataset.value || node.textContent || '';
  try {
    await navigator.clipboard.writeText(text);
    toast('Copied');
  } catch (_) {
    // Clipboard API needs a secure context; fall back to a selection.
    const range = document.createRange();
    range.selectNodeContents(node);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    toast('Select and copy: the clipboard is unavailable here', 'err');
  }
}

function openKeyDialog() {
  els.keyDialog.showModal();
  els.keyName.value = '';
  els.keyCreated.hidden = true;
  els.keyCreatedValue.textContent = '';
  els.keyNameField.hidden = false;
  els.keyConfirm.textContent = 'Create key';
  els.keyName.focus();
}

async function submitKeyDialog(ev) {
  ev.preventDefault();
  if (!els.keyCreated.hidden) {
    els.keyDialog.close();
    return;
  }
  try {
    const data = await api('/api/keys', { method: 'POST', body: { name: els.keyName.value.trim() } });
    els.keyCreatedValue.textContent = data.key;
    els.keyCreatedValue.dataset.value = data.key;
    els.keyCreated.hidden = false;
    els.keyNameField.hidden = true;
    // Keep the newest key in the copy block at the top of the tab.
    els.apiKeyRow.hidden = false;
    els.apiKeyValue.textContent = data.key;
    els.apiKeyValue.dataset.value = data.key;
    els.keyConfirm.textContent = 'Done';
    state.api = { ...(state.api || {}), keys: data.keys || [] };
    renderKeys();
    toast('Key created. Copy it now: it is not shown again.', 'ok', 7000);
  } catch (err) {
    toast(err.message, 'err');
  }
}

function wireApi() {
  els.apiKeyBtn.addEventListener('click', () => setView('api'));
  els.newKeyBtn.addEventListener('click', openKeyDialog);
  els.keyCancel.addEventListener('click', () => els.keyDialog.close());
  els.keyForm.addEventListener('submit', submitKeyDialog);
  els.keyCreatedCopy.addEventListener('click', () => copyFrom('keyCreatedValue'));
  $$('[data-copy]').forEach((btn) => btn.addEventListener('click', () => copyFrom(btn.dataset.copy)));

  els.apiKeyList.addEventListener('click', async (ev) => {
    const btn = ev.target.closest('button[data-act]');
    if (!btn) return;
    const row = btn.closest('.key-row');
    const id = row && row.dataset.id;
    if (!id) return;
    const key = ((state.api && state.api.keys) || []).find((k) => k.id === id);
    try {
      if (btn.dataset.act === 'toggle') {
        const data = await api(`/api/keys/${encodeURIComponent(id)}`, {
          method: 'PATCH',
          body: { enabled: !(key && key.enabled) },
        });
        state.api = { ...(state.api || {}), keys: data.keys || [] };
        renderKeys();
      } else if (btn.dataset.act === 'revoke') {
        els.askTitle.textContent = 'Revoke this key?';
        els.askBody.textContent = `Clients using "${(key && key.name) || id}" will stop working immediately.`;
        els.askConfirm.textContent = 'Revoke';
        els.askDialog.showModal();
        els.askConfirm.onclick = async () => {
          els.askDialog.close();
          try {
            const data = await api(`/api/keys/${encodeURIComponent(id)}`, { method: 'DELETE' });
            state.api = { ...(state.api || {}), keys: data.keys || [] };
            renderKeys();
            toast('Key revoked');
          } catch (err) {
            toast(err.message, 'err');
          }
        };
      }
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  els.apiKeyList.addEventListener('change', async (ev) => {
    const input = ev.target.closest('input[data-act="rename"]');
    if (!input) return;
    const row = input.closest('.key-row');
    const id = row && row.dataset.id;
    const name = input.value.trim();
    if (!id || !name) return;
    try {
      const data = await api(`/api/keys/${encodeURIComponent(id)}`, { method: 'PATCH', body: { name } });
      state.api = { ...(state.api || {}), keys: data.keys || [] };
      renderKeys();
      toast('Key renamed');
    } catch (err) {
      toast(err.message, 'err');
    }
  });
}

/* ------------------------------------------------------------------ views */

function syncUrl() {
  const params = new URLSearchParams(location.search);
  if (state.view === 'crew') params.set('view', 'crew');
  else if (state.view === 'models') params.set('view', 'models');
  else if (state.view === 'sandbox') params.set('view', 'sandbox');
  else if (state.view === 'api') params.set('view', 'api');
  else if (state.view === 'mcp') params.set('view', 'mcp');
  else params.delete('view');
  if (state.chat && state.chat.id) params.set('chat', state.chat.id);
  else params.delete('chat');
  const room = state.view === 'crew' ? state.crewRoom : '';
  if (room && room !== 'mika') params.set('room', room);
  else params.delete('room');
  const query = params.toString();
  history.replaceState(null, '', query ? `?${query}` : location.pathname);
}

function setView(view) {
  state.view = view;
  syncUrl();
  $$('.view').forEach((v) => v.classList.toggle('is-active', v.id === `view-${view}`));
  els.nav.forEach((n) => n.classList.toggle('is-active', n.dataset.view === view));
  if (view === 'agent') setTimeout(() => els.input.focus(), 60);
  if (view === 'models') refresh();
  if (view === 'sandbox') refreshBox();
  if (view === 'api') refreshKeys();
  renderTopbar();
  if (view === 'crew' && typeof crewRefresh === 'function') crewRefresh();
  if (view === 'models' && typeof refreshGallery === 'function') refreshGallery();
  if (view === 'mcp' && typeof mcpRefresh === 'function') mcpRefresh();
}

function setCollapsed(collapsed) {
  els.sidebar.classList.toggle('collapsed', collapsed);
  els.body.classList.toggle('side-collapsed', collapsed);
  try {
    localStorage.setItem('vic.collapsed', collapsed ? '1' : '0');
  } catch (_) {}
  $('#collapseBtn').setAttribute('aria-label', collapsed ? 'Expand sidebar' : 'Collapse sidebar');
}

/* ------------------------------------------------------------- state sync */

function applyState(s) {
  if (!s) return;
  const json = JSON.stringify({ m: s.models, c: s.chats, j: s.jobs, a: s.active_model, e: s.engine });
  state.models = s.models || [];
  state.chats = s.chats || [];
  state.jobs = s.jobs || [];
  state.engine = s.engine || {};
  state.activeModel = s.active_model || '';
  state.activeName = s.active_name || '';
  state.ready = !!s.ready;
  state.modelsDir = s.models_dir || 'models';

  if (json !== state.lastStateJson) {
    state.lastStateJson = json;
    renderChats();
    renderModels();
  }
  renderActive();
  renderEngine();
}

async function refresh() {
  try {
    applyState(await api('/api/state'));
  } catch (err) {
    // The server going away is worth surfacing once, not every poll.
    if (!state.offline) {
      state.offline = true;
      toast('Lost the Vic Studio server. Is `vic ui` still running?', 'err', 8000);
    }
    return;
  }
  state.offline = false;
}

function renderEngine() {
  const e = state.engine || {};
  if (!e.isa) {
    els.engine.textContent = '';
    return;
  }
  els.engine.textContent = `${e.isa} · ${e.precision} · ${e.threads} threads`;
}

function renderActive() {
  const ready = state.ready;
  els.chip.classList.toggle('is-ready', ready);
  els.chipName.textContent = ready ? state.activeName : 'No model';
  els.chipSub.textContent = ready ? 'local · ready' : 'open Models to load one';
  els.pickerName.textContent = ready ? state.activeName : 'no model';
  els.picker.classList.toggle('is-ready', ready);
  els.input.disabled = false;
  els.input.placeholder = ready ? 'Ask anything…' : 'Load a model in Models to start…';
}

/* -------------------------------------------------------------- sidebar UI */

function renderChats() {
  const list = els.chatList;
  list.innerHTML = '';
  if (!state.chats.length) {
    const empty = document.createElement('div');
    empty.className = 'side-label';
    empty.style.padding = '8px 12px';
    empty.textContent = 'no chats yet';
    list.appendChild(empty);
  }
  for (const chat of state.chats) {
    const row = document.createElement('div');
    row.className = 'chat-row';
    row.dataset.id = chat.id;
    row.tabIndex = 0;
    if (state.chat && state.chat.id === chat.id) row.classList.add('is-active');
    row.innerHTML = `
      <span class="title">${esc(chat.title || 'New chat')}</span>
      <span class="row-actions">
        <button class="row-btn" data-act="rename" title="Rename" aria-label="Rename chat">
          <svg viewBox="0 0 24 24"><path d="M4 20h4l10-10a2.5 2.5 0 0 0-3.5-3.5L4.5 16.5z"/><path d="M13.5 6.5 17.5 10.5"/></svg>
        </button>
        <button class="row-btn danger" data-act="delete" title="Delete" aria-label="Delete chat">
          <svg viewBox="0 0 24 24"><path d="M4 7h16M9 7V4.5h6V7M6.5 7l1 13h9l1-13"/></svg>
        </button>
      </span>`;
    row.addEventListener('click', (ev) => {
      const btn = ev.target.closest('[data-act]');
      if (btn) {
        ev.stopPropagation();
        if (btn.dataset.act === 'rename') startRename(row, chat);
        else confirmDelete(chat);
        return;
      }
      openChat(chat.id);
    });
    row.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') openChat(chat.id);
    });
    list.appendChild(row);
  }
}

function startRename(row, chat) {
  row.classList.add('renaming');
  const title = row.querySelector('.title');
  const input = document.createElement('input');
  input.className = 'rename';
  input.value = chat.title || '';
  title.replaceWith(input);
  input.focus();
  input.select();
  const finish = async (commit) => {
    input.removeEventListener('blur', onBlur);
    if (!commit) {
      renderChats();
      return;
    }
    const value = input.value.trim();
    if (!value || value === chat.title) {
      renderChats();
      return;
    }
    try {
      await api(`/api/chats/${chat.id}`, { method: 'PATCH', body: { title: value } });
      if (state.chat && state.chat.id === chat.id) state.chat.title = value;
      toast('Renamed');
      await refresh();
    } catch (err) {
      toast(err.message, 'err');
      renderChats();
    }
  };
  const onBlur = () => finish(true);
  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      input.blur();
    } else if (ev.key === 'Escape') {
      ev.preventDefault();
      finish(false);
    }
  });
  input.addEventListener('blur', onBlur);
}

function confirmDelete(chat) {
  els.askTitle.textContent = 'Delete this chat?';
  els.askBody.textContent = `"${chat.title || 'New chat'}" will be removed from this device.`;
  els.askConfirm.textContent = 'Delete';
  els.askDialog.showModal();
  els.askConfirm.onclick = async () => {
    els.askDialog.close();
    try {
      await api(`/api/chats/${chat.id}`, { method: 'DELETE' });
      if (state.chat && state.chat.id === chat.id) newChatLocal();
      toast('Chat deleted');
      await refresh();
    } catch (err) {
      toast(err.message, 'err');
    }
  };
}

/* --------------------------------------------------------------- transcript */

function clearTranscript() {
  els.transcript.innerHTML = '';
  els.agent.classList.remove('has-thread');
}

function addTurn(role, text) {
  const turn = document.createElement('div');
  turn.className = `turn ${role}`;
  const avatar =
    role === 'assistant'
      ? '<svg viewBox="0 0 48 48"><use href="#vicmark"/></svg>'
      : '<span>you</span>';
  turn.innerHTML = `
    <span class="avatar">${avatar}</span>
    <div class="bubble"><div class="content"></div><div class="meta" hidden></div></div>`;
  const content = turn.querySelector('.content');
  if (role === 'assistant') content.innerHTML = markdown(text);
  else content.textContent = text;
  els.transcript.appendChild(turn);
  els.agent.classList.add('has-thread');
  scrollToBottom();
  return turn;
}

function scrollToBottom(force = false) {
  const t = els.transcript;
  const nearBottom = t.scrollHeight - t.scrollTop - t.clientHeight < 80;
  if (force || nearBottom) t.scrollTop = t.scrollHeight;
}

function setMeta(turn, text) {
  const meta = turn.querySelector('.meta');
  meta.hidden = false;
  meta.innerHTML = `<span>${esc(text)}</span>`;
}

function renderTurns(history) {
  clearTranscript();
  for (const m of history) {
    if (!m.content) continue;
    addTurn(m.role === 'user' ? 'user' : 'assistant', m.content);
  }
  scrollToBottom(true);
}

/* -------------------------------------------------------------- chat flow */

function newChatLocal() {
  state.chat = null;
  clearTranscript();
  els.input.value = '';
  autoGrow();
  setView('agent');
  els.input.focus();
}

async function openChat(id) {
  if (state.generating) return;
  try {
    const chat = await api(`/api/chats/${id}`);
    state.chat = { id: chat.id, title: chat.title, history: chat.history || [] };
    renderTurns(state.chat.history);
    setView('agent');
    renderChats();
    renderTopbar();
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function createChat() {
  if (state.generating) return;
  try {
    const out = await api('/api/chats', { method: 'POST', body: { title: 'New chat' } });
    applyState(out.state);
    newChatLocal();
    state.chat = { id: out.id, title: 'New chat', history: [] };
    renderChats();
  } catch (err) {
    toast(err.message, 'err');
  }
}

function updateComposer() {
  const busy = state.generating;
  els.stop.hidden = !busy;
  els.send.disabled = busy;
  els.orb.classList.toggle('thinking', busy);
  els.hint.textContent = busy ? 'generating on this machine…' : 'Enter to send · Shift+Enter for a new line';
}

async function sendMessage() {
  const text = els.input.value.trim();
  if (!text || state.generating) return;
  if (!state.ready) {
    toast('Load a model first: Models → Run', 'err');
    setView('models');
    return;
  }

  const history = (state.chat ? state.chat.history.slice() : []).concat([{ role: 'user', content: text }]);
  if (!state.chat) state.chat = { id: '', title: '', history: [] };
  state.chat.history = history;

  els.input.value = '';
  autoGrow();
  addTurn('user', text);
  const bubble = addTurn('assistant', '');
  const content = bubble.querySelector('.content');
  content.classList.add('typing');

  state.generating = true;
  updateComposer();
  state.controller = new AbortController();
  let streamed = '';

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        chat_id: state.chat.id || '',
        messages: history,
        max_tokens: 512,
        temperature: 0.7,
      }),
      signal: state.controller.signal,
    });
    if (!res.ok || !res.body) throw new Error(`chat failed (${res.status})`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let done = null;

    for (;;) {
      const { value, done: finished } = await reader.read();
      if (finished) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf('\n\n')) >= 0) {
        const frame = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        const line = frame.split('\n').find((l) => l.startsWith('data: '));
        if (!line) continue;
        let ev;
        try {
          ev = JSON.parse(line.slice(6));
        } catch (_) {
          continue;
        }
        if (ev.type === 'token') {
          streamed += ev.text;
          content.innerHTML = markdown(streamed);
          scrollToBottom();
        } else if (ev.type === 'error') {
          throw new Error(ev.error || 'generation failed');
        } else if (ev.type === 'start') {
          setMeta(bubble, `prefill ${ev.prompt_tokens} tokens · ${esc(ev.model)}`);
        } else if (ev.type === 'done') {
          done = ev;
        }
      }
    }

    content.classList.remove('typing');
    if (done) {
      if (done.chat_id) state.chat.id = done.chat_id;
      if (!state.chat.title) state.chat.title = text.split('\n')[0].slice(0, 48);
      const st = done.stats || {};
      const speed = st.tokens_per_second ? `${Number(st.tokens_per_second).toFixed(1)} tok/s` : '';
      const tok = st.generated_tokens ? `${st.generated_tokens} tokens` : '';
      const meta = bubble.querySelector('.meta');
      meta.hidden = false;
      meta.innerHTML = `<span>${esc([tok, speed].filter(Boolean).join(' · '))}</span>
        <button class="copy" type="button">copy</button>`;
      meta.querySelector('.copy').addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(streamed);
          toast('Copied');
        } catch (_) {
          toast('Clipboard blocked by the browser', 'err');
        }
      });
      await refresh();
    }
  } catch (err) {
    content.classList.remove('typing');
    if (err.name === 'AbortError') {
      setMeta(bubble, 'stopped');
    } else {
      toast(err.message, 'err');
      if (!streamed) bubble.remove();
    }
  } finally {
    state.generating = false;
    state.controller = null;
    updateComposer();
    els.input.focus();
  }
}

async function stopGeneration() {
  try {
    await fetch('/api/chat/stop', { method: 'POST' });
  } catch (_) {}
  if (state.controller) state.controller.abort();
}

/* ------------------------------------------------------------------ models */

function liveJob(modelId) {
  return state.jobs.filter((j) => j.model === modelId && j.state === 'running').pop();
}

function renderModels() {
  els.grid.innerHTML = '';
  const models = state.models;
  els.models.hidden = models.length > 0;

  for (const m of models) {
    const card = document.createElement('div');
    const active = m.id === state.activeModel && state.ready;
    card.className = `model-card${active ? ' is-active' : ''}`;
    const job = liveJob(m.id);
    const kindBadge =
      m.kind === 'vic'
        ? '<span class="badge ready">ready</span>'
        : m.kind === 'hf'
        ? '<span class="badge warn">needs convert</span>'
        : '<span class="badge err">missing</span>';
    const dtype = m.dtype && m.dtype !== '?' ? `<span class="badge">${esc(m.dtype)}</span>` : '';
    const size = m.bytes ? `<span class="badge">${bytes(m.bytes)}</span>` : '';
    const params = m.params ? `<span class="badge">${(m.params / 1e6).toFixed(1)}M params</span>` : '';
    const runLabel = active ? 'Running' : 'Run';
    card.innerHTML = `
      <div class="mc-top">
        <span class="mc-mark"><svg viewBox="0 0 48 48"><use href="#vicmark"/></svg></span>
        <div class="mc-title">
          <div class="mc-name" title="${esc(m.name)}">${esc(m.name)}</div>
          <div class="mc-path" title="${esc(m.path)}">${esc(m.path)}</div>
        </div>
      </div>
      <div class="badges">${kindBadge}${dtype}${size}${params}</div>
      <div class="mc-detail">${esc(m.detail || '')}</div>
      ${job ? `<div class="progress"><i style="width:${job.percent}%"></i></div>
               <div class="job-line"><span>${esc(job.label)}</span><span>${job.percent}% · ${esc(job.message || '')}</span></div>` : ''}
      <div class="mc-actions">
        ${m.kind === 'hf'
          ? `<button class="primary sm" data-act="convert">Convert to .vic</button>`
          : m.kind === 'vic'
          ? `<button class="${active ? 'ghost' : 'primary'} sm" data-act="activate" ${active ? 'disabled' : ''}>${runLabel}</button>`
          : ''}
        <div class="grow"></div>
        <button class="ghost sm" data-act="remove" title="Remove from the list (keeps the file)">Remove</button>
      </div>`;

    const act = async (name) => {
      try {
        if (name === 'remove') {
          els.askTitle.textContent = 'Remove this model?';
          els.askBody.textContent = `${m.name} will be removed from Vic Studio. The file stays on disk.`;
          els.askConfirm.textContent = 'Remove';
          els.askDialog.showModal();
          els.askConfirm.onclick = async () => {
            els.askDialog.close();
            try {
              applyState(await api(`/api/models/${m.id}/remove`, { method: 'POST' }));
              toast('Model removed');
            } catch (err) {
              toast(err.message, 'err');
            }
          };
          return;
        }
        applyState(await api(`/api/models/${m.id}/${name === 'activate' ? 'activate' : 'convert'}`, { method: 'POST' }));
        toast(name === 'activate' ? 'Loading model…' : 'Converting…');
        setTimeout(refresh, 600);
      } catch (err) {
        toast(err.message, 'err');
      }
    };

    $$('[data-act]', card).forEach((btn) => btn.addEventListener('click', () => act(btn.dataset.act)));
    els.grid.appendChild(card);
  }
}

/* --------------------------------------------------------------- composer */

function autoGrow() {
  const t = els.input;
  t.style.height = 'auto';
  t.style.height = `${Math.min(t.scrollHeight, 220)}px`;
}


/* --------------------------------------------------------------- sandbox */

async function refreshBox() {
  try {
    const res = await fetch('/api/box/images');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.boxImages = data.images || [];
    if (!data.root) {
      els.boxNote.hidden = false;
      els.boxNote.textContent =
        'The sandbox runs containers, so it needs root: restart with `sudo vic ui` (the rest of the studio works unprivileged).';
    } else if (!state.boxImages.length) {
      els.boxNote.hidden = false;
      els.boxNote.innerHTML =
        'No images yet. Build one with <code>sudo vic box build DIR -t mybox</code>, or import a rootfs with <code>sudo vic box import NAME /path/to/rootfs</code>.';
    } else {
      els.boxNote.hidden = true;
    }
    els.boxImage.innerHTML = state.boxImages
      .map((img) => `<option value="${esc(img.name)}">${esc(img.name)} · ${bytes(img.bytes)}</option>`)
      .join('');
    els.boxImageList.innerHTML = state.boxImages
      .map(
        (img) =>
          `<button type="button" class="box-img" data-image="${esc(img.name)}" aria-pressed="${
            els.boxImage.value === img.name
          }"><b>${esc(img.name)}</b><span>${bytes(img.bytes)} · ${img.files} files</span></button>`
      )
      .join('');
    $$('.box-img').forEach((btn) =>
      btn.addEventListener('click', () => {
        els.boxImage.value = btn.dataset.image;
        $$('.box-img').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      })
    );
  } catch (err) {
    els.boxNote.hidden = false;
    els.boxNote.textContent = `Cannot read images: ${err.message}`;
  }
}

function boxAppend(text, kind = '') {
  const node = document.createElement('span');
  if (kind) node.className = kind;
  node.textContent = text;
  els.boxConsole.appendChild(node);
  els.boxConsole.scrollTop = els.boxConsole.scrollHeight;
}

async function runBox(ev) {
  ev.preventDefault();
  if (!state.boxIdle) return;
  const image = els.boxImage.value;
  if (!image) {
    toast('No image selected', 'bad');
    return;
  }
  const cmd = els.boxCmd.value.trim();
  state.boxIdle = false;
  els.boxRunBtn.disabled = true;
  els.boxExit.textContent = 'running…';
  els.boxExit.classList.remove('bad');
  els.boxConsole.textContent = '';

  const body = {
    image,
    memory_mb: Number(els.boxMem.value),
    cpus: Number(els.boxCpus.value),
    timeout_s: Number(els.boxTimeout.value),
    network: els.boxNet.checked,
  };
  if (cmd) body.cmd = cmd;

  try {
    const res = await fetch('/api/box/run', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf('\n\n')) >= 0) {
        const frame = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        const line = frame.split('\n').find((l) => l.startsWith('data: '));
        if (!line) continue;
        let msg;
        try {
          msg = JSON.parse(line.slice(6));
        } catch (_) {
          continue;
        }
        if (msg.type === 'output') {
          boxAppend(msg.text);
        } else if (msg.type === 'error') {
          boxAppend(`${msg.error}\n`, 'err');
          els.boxExit.textContent = 'failed';
          els.boxExit.classList.add('bad');
        } else if (msg.type === 'exit') {
          els.boxExit.textContent = `exit ${msg.code} · ${msg.id}`;
          els.boxExit.classList.toggle('bad', msg.code !== 0);
        }
      }
    }
  } catch (err) {
    boxAppend(`${err.message}\n`, 'err');
    els.boxExit.textContent = 'failed';
    els.boxExit.classList.add('bad');
  } finally {
    state.boxIdle = true;
    els.boxRunBtn.disabled = false;
  }
}

/* ------------------------------------------------------------------- wire */

function wire() {
  els.collapse.addEventListener('click', () => setCollapsed(!els.sidebar.classList.contains('collapsed')));
  els.brand.addEventListener('click', (ev) => {
    ev.preventDefault();
    newChatLocal();
  });
  els.newChat.addEventListener('click', createChat);
  if (els.themeBtn) {
    els.themeBtn.addEventListener('click', () => {
      applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
    });
  }
  if (els.historyToggle) {
    els.historyToggle.addEventListener('click', () => {
      const open = els.historyToggle.getAttribute('aria-expanded') !== 'false';
      els.historyToggle.setAttribute('aria-expanded', String(!open));
      if (els.chatList) els.chatList.hidden = open;
      try {
        localStorage.setItem('vic.history', open ? 'closed' : 'open');
      } catch (_) {}
    });
  }
  if (els.suggestions) {
    els.suggestions.addEventListener('click', (ev) => {
      const card = ev.target.closest('[data-prompt]');
      if (!card) return;
      els.input.value = card.dataset.prompt;
      els.input.focus();
      autoGrow();
    });
  }
  els.nav.forEach((n) =>
    n.addEventListener('click', () => {
      if (n.dataset.view === 'models') openModelsApp();
      else setView(n.dataset.view);
    })
  );
  wireApi();
  if (els.boxForm) els.boxForm.addEventListener('submit', runBox);
  if (els.boxRefresh) els.boxRefresh.addEventListener('click', refreshBox);
  if (els.boxClear) els.boxClear.addEventListener('click', () => (els.boxConsole.textContent = ''));
  els.orb.addEventListener('click', () => {
    els.orb.classList.remove('pulse');
    void els.orb.offsetWidth;
    els.orb.classList.add('pulse');
    if (!state.ready) {
      toast('Add a model to get started', 'ok');
      setView('models');
    } else {
      els.input.focus();
    }
  });
  els.chip.addEventListener('click', () => setView('models'));
  els.picker.addEventListener('click', () => setView('models'));

  els.composer.addEventListener('submit', (ev) => {
    ev.preventDefault();
    sendMessage();
  });
  els.input.addEventListener('input', autoGrow);
  els.input.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) {
      ev.preventDefault();
      sendMessage();
    }
  });
  els.stop.addEventListener('click', stopGeneration);

  const openAdd = () => {
    els.addError.hidden = true;
    els.pathInput.value = '';
    els.modelsDirHint.textContent = state.modelsDir;
    els.pathInput.placeholder = `${state.modelsDir}/smollm-135m-q8.vic`;
    els.addDialog.showModal();
    els.pathInput.focus();
  };
  els.addBtn.addEventListener('click', openAdd);
  els.addBtn2.addEventListener('click', openAdd);
  els.addCancel.addEventListener('click', () => els.addDialog.close());
  els.addForm.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const path = els.pathInput.value.trim();
    if (!path) return;
    els.addError.hidden = true;
    try {
      applyState(await api('/api/models', { method: 'POST', body: { path } }));
      els.addDialog.close();
      toast('Model added');
      setView('models');
    } catch (err) {
      els.addError.hidden = false;
      els.addError.textContent = err.message;
    }
  });
  els.askCancel.addEventListener('click', () => els.askDialog.close());

  document.addEventListener('keydown', (ev) => {
    const meta = ev.metaKey || ev.ctrlKey;
    if (meta && ev.key.toLowerCase() === 'b') {
      ev.preventDefault();
      setCollapsed(!els.sidebar.classList.contains('collapsed'));
    }
    if (ev.key === 'Escape') {
      if (els.addDialog.open) els.addDialog.close();
      if (els.askDialog.open) els.askDialog.close();
    }
    if (meta && ev.key.toLowerCase() === 'k') {
      ev.preventDefault();
      setView('agent');
      els.input.focus();
    }
  });

  // Small screens: the sidebar is a drawer.
  const opener = document.createElement('button');
  opener.className = 'icon-btn mobile-bar';
  opener.innerHTML = '<svg viewBox="0 0 24 24" class="chev"><path d="M4 7h16M4 12h16M4 17h16"/></svg>';
  opener.setAttribute('aria-label', 'Open sidebar');
  opener.addEventListener('click', () => els.body.classList.toggle('side-open'));
  els.body.appendChild(opener);
}

/* Models is its own window: a separate page that has the whole catalogue, so
   the studio stays a chat and the model list is something you open. */
function openModelsApp() {
  const url = `${location.pathname}?view=models&app=1`;
  const win = window.open(url, 'vic-models', 'width=1320,height=940');
  if (!win) location.href = url;   // a blocked popup should still get you there
  else win.focus();
}

async function boot() {
  applyTheme(preferredTheme());
  try {
    if (localStorage.getItem('vic.history') === 'closed' && els.historyToggle && els.chatList) {
      els.historyToggle.setAttribute('aria-expanded', 'false');
      els.chatList.hidden = true;
    }
  } catch (_) {}

  const params0 = new URLSearchParams(location.search);
  if (params0.get('app') === '1') {
    document.body.classList.add('app-mode');
    document.title = 'Vic Models';
    const rail = document.getElementById('sidebar');
    if (rail) rail.hidden = true;
  }
  wire();
  try {
    if (localStorage.getItem('vic.collapsed') === '1') setCollapsed(true);
  } catch (_) {}
  setCollapsed(els.sidebar.classList.contains('collapsed'));
  updateComposer();
  autoGrow();
  await refresh();
  const params = new URLSearchParams(location.search);
  const linkedChat = params.get('chat');
  if (state.view === 'crew' && !params.get('view')) setView('crew');  // land here, not on a bare chat
  if (params.get('view') === 'crew') {
    setView('crew');
    const room = params.get('room');
    if (room && typeof crewOpenWhenReady === 'function') crewOpenWhenReady(room);
  }
  else if (params.get('view') === 'models') setView('models');
  else if (params.get('view') === 'sandbox') setView('sandbox');
  else if (params.get('view') === 'api') setView('api');
  else if (params.get('view') === 'mcp') setView('mcp');
  if (linkedChat) openChat(linkedChat);
  if (params0.get('app') === '1') {
    const back = document.getElementById('appBack');
    if (back) {
      back.hidden = false;
      back.addEventListener('click', () => {
        if (window.opener) window.close();
        else location.href = location.pathname + '?view=agent';
      });
    }
  }
  if (document.body.classList.contains('app-mode') === false) els.input.focus();
  // Keep the sidebar, model list and job progress in sync with the server.
  setInterval(() => {
    if (!document.hidden) refresh();
  }, 2000);
}

document.addEventListener('DOMContentLoaded', boot);
