/* Vic Studio - the Crew page: agents, the Mika room, containers and workspaces.
   Loaded after app.js and uses its helpers (esc, markdown, toast, api, setView). */

'use strict';

const crew = {
  agents: [],
  root: false,
  room: 'mika', // 'mika' or an agent id
  messages: [],
  busy: false,
  controller: null,
  pending: null, // {agent, command} waiting for approval
  who: [], // agents that answered the last Mika message
};

const crewEls = {
  list: () => $('#crewList'),
  transcript: () => $('#roomTranscript'),
  input: () => $('#crewInput'),
  form: () => $('#crewComposer'),
  who: () => $('#crewWho'),
  note: () => $('#roomNote'),
  dm: () => $('#roomDm'),
  stop: () => $('#crewStop'),
  shell: () => $('#crewShell'),
  shellCmd: () => $('#crewShellCmd'),
  dialog: () => $('#crewDialog'),
  audit: () => $('#auditDialog'),
};

/* ---------------------------------------------------------------- helpers */

function crewAgent(id) {
  return crew.agents.find((a) => a.id === id) || null;
}

function crewTurn(message) {
  const node = document.createElement('div');
  node.className = 'turn crew-turn';
  const who = message.role === 'user' ? { name: 'you', emoji: '', color: '' } : message;
  const agent = message.agent ? crewAgent(message.agent) : null;
  const tool = message.role === 'tool';
  const face = who.name === 'you'
    ? '<span class="face-you">you</span>'
    : agentFace(agent ? faceSeed(agent) : faceSeed(who), 30);
  node.innerHTML = `
    <div class="avatar">${face}</div>
    <div class="bubble${tool ? ' tool' : ''}">
      <div class="turn-head">
        <span class="who">${esc(who.name || 'agent')}</span>
        ${tool ? `<span class="tool-cmd"><code>${esc(message.command || '')}</code></span>` : ''}
        ${tool ? `<span class="tool-exit ${message.ok ? 'ok' : 'bad'}">exit ${esc(String(message.exit_code))}</span>` : ''}
      </div>
      <div class="content">${tool ? `<pre>${esc(message.content || '')}</pre>` : markdown(message.content || '')}</div>
    </div>`;
  return node;
}

function crewRender() {
  const box = crewEls.transcript();
  box.innerHTML = '';
  if (!crew.messages.length) {
    const empty = document.createElement('div');
    empty.className = 'empty-inline crew-empty';
    empty.textContent =
      crew.room === 'mika'
        ? 'Nobody has said anything yet. Ask the crew something.'
        : 'This is a direct line to ' + (crewAgent(crew.room)?.name || 'the agent') + '.';
    box.appendChild(empty);
  }
  for (const message of crew.messages) box.appendChild(crewTurn(message));
  box.scrollTop = box.scrollHeight;
}

function crewRenderList() {
  const list = crewEls.list();
  list.innerHTML = '';
  for (const agent of crew.agents) {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = `crew-card${crew.room === agent.id ? ' is-active' : ''}${agent.enabled ? '' : ' is-off'}`;
    card.style.setProperty('--accent', '#0b0b0c');
    card.innerHTML = `
      <span class="crew-face">${agentFace(faceSeed(agent), 38)}</span>
      <span class="crew-body">
        <span class="crew-name">${esc(agent.name)}</span>
        <span class="crew-tag">${esc(agent.tagline || 'no tagline')}</span>
        <span class="crew-badges">
          ${agent.perms.container ? '<span class="badge">container</span>' : ''}
          ${agent.perms.network ? '<span class="badge net">net</span>' : ''}
          ${agent.perms.cross_fetch ? '<span class="badge">reads others</span>' : ''}
          ${agent.perms.approval ? '<span class="badge ask">asks first</span>' : ''}
        </span>
      </span>`;
    card.addEventListener('click', () => crewOpen(agent.id));
    list.appendChild(card);
  }
  if (!crew.agents.length) {
    list.innerHTML = '<div class="empty-inline">No agents yet.</div>';
  }
}

function crewSetRoom(room) {
  crew.room = room;
  crew.pending = null;
  state.crewRoom = crewAgent(room) ? room : '';
  if (typeof syncUrl === 'function') syncUrl();
  document.querySelectorAll('.room-tab').forEach((tab) => {
    tab.classList.toggle('is-active', room === 'mika');
  });
  const dm = crewEls.dm();
  const agent = crewAgent(room);
  if (agent) {
    dm.hidden = false;
    dm.innerHTML = `<span class="room-emoji">${agentFace(faceSeed(agent), 20)}</span> ${esc(agent.name)}`;
    dm.style.setProperty('--accent', '#0b0b0c');
    crewEls.note().innerHTML = agent.perms.container
      ? `Direct line. ${esc(agent.name)} can run commands in its own container${
          agent.perms.approval ? ' — you approve each one' : ''
        }. Workspace: <code>${esc(agent.workspace || '')}</code>`
      : `Direct line. ${esc(agent.name)} has no container; it can still write in its own workspace.`;
    crewEls.who().innerHTML = `${agentFace(faceSeed(agent), 18)} <span>${esc(agent.name)}</span>`;
    crewEls.input().placeholder = `Message ${agent.name}…`;
    crewEls.shell().hidden = !agent.perms.container;
    crewEls.shellCmd().placeholder = `run in ${agent.name}'s container…`;
  } else {
    dm.hidden = true;
    crewEls.note().textContent =
      'Mika is the shared room: every agent answers in turn, and they all share one machine.';
    crewEls.who().innerHTML = `${agentFace('mika', 18)} <span>Mika</span>`;
    crewEls.input().placeholder = 'Say something to the crew…';
    crewEls.shell().hidden = true;
  }
  crewRenderList();
  crewLoadTranscript();
}

// One refresh at a time: the boot path, a room click and a job tick all ask for
// the same list, and the last answer to arrive must not be an older one.
let crewRefreshInFlight = null;
function crewRefresh() {
  if (crewRefreshInFlight) return crewRefreshInFlight;
  crewRefreshInFlight = (async () => {
    try {
      const data = await api('/api/agents');
      crew.agents = data.agents || [];
      crew.root = !!data.root;
    } catch (err) {
      toast(err.message, 'err');
      return;
    }
    crewRenderList();
    crewSetRoom(crew.room === 'mika' || crewAgent(crew.room) ? crew.room : 'mika');
  })().finally(() => {
    crewRefreshInFlight = null;
  });
  return crewRefreshInFlight;
}

// Switching rooms twice in a row leaves two transcript requests in the air; the
// sequence number makes the late one a no-op instead of the wrong conversation.
let crewLoadSeq = 0;
async function crewLoadTranscript() {
  const seq = ++crewLoadSeq;
  const room = crew.room;
  let messages = [];
  try {
    const data = await api(room === 'mika' ? '/api/mika' : `/api/agents/${room}/transcript`);
    messages = data.messages || [];
  } catch (err) {
    toast(err.message, 'err');
  }
  if (seq !== crewLoadSeq || room !== crew.room) return;
  crew.messages = messages;
  crewRender();
}

// A link like ?view=crew&room=a_... opens that agent's direct line.
async function crewOpenWhenReady(room) {
  await crewRefresh();
  if (crewAgent(room)) crewOpen(room);
}

async function crewOpen(agentId) {
  crewSetRoom(agentId);
  setTimeout(() => crewEls.input().focus(), 40);
}

/* --------------------------------------------------------------- streaming */

function crewAppendTurn(message) {
  crew.messages.push(message);
  const box = crewEls.transcript();
  const empty = box.querySelector('.crew-empty');
  if (empty) empty.remove();
  box.appendChild(crewTurn(message));
  box.scrollTop = box.scrollHeight;
}

function crewBubble(agent, role) {
  const node = crewTurn({ role, agent: agent.id, name: agent.name, emoji: agent.emoji, content: '' });
  const box = crewEls.transcript();
  const empty = box.querySelector('.crew-empty');
  if (empty) empty.remove();
  box.appendChild(node);
  box.scrollTop = box.scrollHeight;
  return node;
}

async function crewSend(event) {
  if (event) event.preventDefault();
  const input = crewEls.input();
  const text = input.value.trim();
  if (!text || crew.busy) return;
  if (!state.ready) {
    toast('Load a model first: Models → Run', 'err');
    setView('models');
    return;
  }

  crew.busy = true;
  crewEls.stop().hidden = false;
  input.value = '';
  input.style.height = 'auto';
  crewAppendTurn({ role: 'user', content: text });

  const endpoint = crew.room === 'mika' ? '/api/mika/chat' : `/api/agents/${crew.room}/chat`;
  const body = { message: text, max_tokens: crew.room === 'mika' ? 160 : 256 };
  crew.controller = new AbortController();

  let current = null; // {agent, node, text}
  let pending = null;

  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
      signal: crew.controller.signal,
    });
    if (!res.ok || !res.body) throw new Error(`the crew endpoint said ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    const startSpeaker = (agent) => {
      current = { agent, node: crewBubble(agent, 'assistant'), text: '' };
    };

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
        let ev;
        try {
          ev = JSON.parse(line.slice(6));
        } catch (_) {
          continue;
        }

        if (ev.type === 'start' || ev.type === 'agent_start') {
          startSpeaker({ id: ev.agent, name: ev.name, emoji: ev.emoji, color: ev.color });
        } else if (ev.type === 'token') {
          if (!current || current.agent.id !== ev.agent) {
            startSpeaker(crewAgent(ev.agent) || { id: ev.agent, name: ev.name || 'agent', emoji: ev.emoji || '🤖' });
          }
          current.text += ev.text;
          current.node.querySelector('.content').innerHTML = markdown(current.text);
          crewEls.transcript().scrollTop = crewEls.transcript().scrollHeight;
        } else if (ev.type === 'tool') {
          const agent = crewAgent(ev.agent) || current?.agent;
          pending = crewToolCard(agent, ev.command, ev.status === 'pending', ev.reason);
        } else if (ev.type === 'tool_result') {
          if (pending && pending.card && pending.command === ev.command) {
            pending.card.querySelector('.tool-body').innerHTML = `<pre>${esc(
              ev.output || ev.error || '(no output)'
            )}</pre><span class="tool-wait">exit ${esc(String(ev.exit_code))}</span>`;
            pending = null;
          }
        } else if (ev.type === 'agent_done') {
          if (current) current.node.querySelector('.content').innerHTML = markdown(ev.reply || current.text);
          crew.messages.push({ role: 'assistant', agent: ev.agent, name: ev.name, content: ev.reply || '' });
          current = null;
        } else if (ev.type === 'done') {
          if (current) {
            const content = ev.reply || current.text;
            current.node.querySelector('.content').innerHTML = markdown(content);
            crew.messages.push({
              role: 'assistant',
              agent: current.agent.id,
              name: current.agent.name,
              content,
            });
            current = null;
          }
          if (ev.pending_tool) {
            crew.pending = { agent: crewAgent(ev.agent), command: ev.command };
          }
        } else if (ev.type === 'error') {
          throw new Error(ev.error || 'the crew failed');
        }
      }
    }
  } catch (err) {
    if (err.name === 'AbortError') {
      toast('Stopped', 'ok', 2000);
    } else {
      toast(err.message, 'err', 7000);
    }
  } finally {
    crew.busy = false;
    crew.controller = null;
    crewEls.stop().hidden = true;
    crewEls.transcript().scrollTop = crewEls.transcript().scrollHeight;
  }
}

// One tool card, whether the model asked for the command or you staged it.
function crewToolCard(agent, command, waiting, reason) {
  const card = document.createElement('div');
  card.className = 'tool-card';
  card.innerHTML = `
    <div class="tool-head">
      <span class="tool-emoji">${agentFace(faceSeed(agent), 18)}</span>
      <span class="tool-title">${esc(agent?.name || 'agent')} wants to run</span>
      <code class="tool-cmd">${esc(command)}</code>
    </div>
    <div class="tool-body">
      ${
        waiting
          ? `<span class="tool-wait">${esc(reason || 'waiting for you')}</span>
             <button class="ghost small allow" type="button">Allow</button>
             <button class="ghost small deny" type="button">Deny</button>`
          : `<span class="tool-wait">${esc(reason || 'not run')}</span>`
      }
    </div>`;
  const box = crewEls.transcript();
  const empty = box.querySelector('.crew-empty');
  if (empty) empty.remove();
  box.appendChild(card);
  box.scrollTop = box.scrollHeight;
  if (!waiting || !agent) return null;
  const request = { agent, command, card };
  card.querySelector('.allow').addEventListener('click', () => crewApprove(request));
  card.querySelector('.deny').addEventListener('click', () => {
    card.querySelector('.tool-body').innerHTML = '<span class="tool-wait">denied — not run</span>';
    crew.pending = null;
  });
  return request;
}

// The operator stages a command for the agent; nothing runs until Allow.
async function crewStageCommand(event) {
  if (event) event.preventDefault();
  const agent = crewAgent(crew.room);
  const input = crewEls.shellCmd();
  const command = input.value.trim();
  if (!agent || !command) return;
  input.value = '';
  crew.pending = crewToolCard(agent, command, true, 'staged by you — allow it to run');
}

async function crewApprove(pending) {
  if (!pending || !pending.agent) return;
  const { agent, command, card } = pending;
  if (card) card.querySelector('.tool-body').innerHTML = '<span class="tool-wait">running…</span>';
  try {
    const result = await api(`/api/agents/${agent.id}/run`, { method: 'POST', body: { command } });
    if (card) {
      card.querySelector('.tool-body').innerHTML = `<pre>${esc(
        result.output || result.error || '(no output)'
      )}</pre><span class="tool-wait">exit ${esc(String(result.exit_code))}</span>`;
    }
    crew.messages.push(result.message);
    crew.pending = null;
    if (!result.ok) toast(result.error || 'the command failed', 'err', 6000);
  } catch (err) {
    if (card) card.querySelector('.tool-body').innerHTML = `<span class="tool-wait">${esc(err.message)}</span>`;
    toast(err.message, 'err');
  }
}

async function crewClear() {
  try {
    if (crew.room === 'mika') await api('/api/mika', { method: 'DELETE' });
    else await api(`/api/agents/${crew.room}/transcript`, { method: 'DELETE' });
    crew.messages = [];
    crewRender();
    toast('Cleared');
  } catch (err) {
    toast(err.message, 'err');
  }
}

/* -------------------------------------------------------------- the extras */

async function crewParallel() {
  const command = window.prompt('Run on every agent\'s machine:', 'echo hello from $(hostname)');
  if (!command) return;
  try {
    const data = await api('/api/agents/parallel', { method: 'POST', body: { command } });
    const lines = (data.results || [])
      .map((r) => `${r.name}: ${r.ok ? 'ok' : 'failed'}${r.output ? ` — ${r.output.trim().split('\n')[0]}` : r.error ? ` — ${r.error}` : ''}`)
      .join('\n');
    window.alert(`Ran on ${data.results.length} machines in parallel:\n\n${lines}`);
  } catch (err) {
    toast(err.message, 'err', 7000);
  }
}

async function crewAudit() {
  try {
    const data = await api('/api/agents/audit');
    const list = $('#auditList');
    list.innerHTML = '';
    for (const entry of (data.entries || []).slice().reverse()) {
      const agent = crewAgent(entry.agent);
      const row = document.createElement('div');
      row.className = `audit-row ${entry.ok ? 'ok' : 'bad'}`;
      row.innerHTML = `
        <span class="audit-time">${esc((entry.at || '').replace('T', ' ').replace('Z', ''))}</span>
        <span class="audit-emoji">${agentFace(faceSeed(agent), 18)}</span>
        <span class="audit-agent">${esc(agent ? agent.name : entry.agent)}</span>
        <span class="audit-action">${esc(entry.action)}</span>
        <code class="audit-detail">${esc(entry.detail)}</code>
        <span class="audit-note">${esc(entry.note || '')}</span>`;
      list.appendChild(row);
    }
    if (!(data.entries || []).length) list.innerHTML = '<div class="empty-inline">Nothing recorded yet.</div>';
    $('#auditPath').textContent = data.path || '';
    crewEls.audit().showModal();
  } catch (err) {
    toast(err.message, 'err');
  }
}

function crewFaceSeed() {
  const typed = $('#crewEmoji').value.trim();
  return typed || $('#crewName').value.trim() || 'agent';
}

function crewFacePreview() {
  const box = $('#crewFacePreview');
  if (box) box.innerHTML = agentFace(crewFaceSeed(), 40);
}

function crewNewAgent() {
  $('#crewName').value = '';
  $('#crewEmoji').value = '';
  crewFacePreview();
  $('#crewTagline').value = '';
  $('#crewPersona').value = '';
  $('#permContainer').checked = false;
  $('#permNetwork').checked = false;
  $('#permFetch').checked = false;
  $('#permApproval').checked = true;
  $('#crewError').hidden = true;
  crewEls.dialog().showModal();
}

async function crewCreate(event) {
  event.preventDefault();
  const body = {
    name: $('#crewName').value.trim(),
    emoji: $('#crewEmoji').value.trim(),
    tagline: $('#crewTagline').value.trim(),
    persona: $('#crewPersona').value.trim() || `You are ${$('#crewName').value.trim()}. Answer briefly.`,
    perms: {
      container: $('#permContainer').checked,
      network: $('#permNetwork').checked,
      cross_fetch: $('#permFetch').checked,
      approval: $('#permApproval').checked,
      workspace: true,
    },
  };
  if (!body.name) return;
  try {
    await api('/api/agents', { method: 'POST', body });
    crewEls.dialog().close();
    toast(`${body.name} joined the crew`);
    await crewRefresh();
  } catch (err) {
    const box = $('#crewError');
    box.hidden = false;
    box.textContent = err.message;
  }
}

/* ------------------------------------------------------------------ wiring */

function crewAutoGrow() {
  const input = crewEls.input();
  input.style.height = 'auto';
  input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
}

function wireCrew() {
  crewEls.form().addEventListener('submit', crewSend);
  crewEls.shell().addEventListener('submit', crewStageCommand);
  crewEls.input().addEventListener('input', crewAutoGrow);
  crewEls.input().addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && !ev.shiftKey) {
      ev.preventDefault();
      crewSend(ev);
    }
  });
  crewEls.stop().addEventListener('click', () => {
    if (crew.controller) crew.controller.abort();
  });
  document.querySelectorAll('.room-tab').forEach((tab) => {
    tab.addEventListener('click', () => crewSetRoom('mika'));
  });
  $('#crewAddBtn').addEventListener('click', crewNewAgent);
  $('#crewName').addEventListener('input', crewFacePreview);
  $('#crewFaceShuffle').addEventListener('click', () => {
    const current = parseInt(($('#crewEmoji').value || '').replace(/^#/, ''), 10) || 0;
    $('#crewEmoji').value = `#${(current + 7) % 64}`;
    crewFacePreview();
  });
  const mika = $('#mikaFace');
  if (mika) mika.innerHTML = agentFace('mika', 18);
  crewEls.who().innerHTML = `${agentFace('mika', 18)} <span>Mika</span>`;
  $('#crewForm').addEventListener('submit', crewCreate);
  $('#crewCancel').addEventListener('click', () => crewEls.dialog().close());
  $('#crewNewChatBtn').addEventListener('click', () => {
    crewClear();
    const input = document.getElementById('crewInput');
    if (input) input.focus();
  });
  $('#crewParallelBtn').addEventListener('click', crewParallel);
  $('#crewAuditBtn').addEventListener('click', crewAudit);
  $('#auditClose').addEventListener('click', () => crewEls.audit().close());
  window.crewOpenView = () => crewRefresh();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', wireCrew);
} else {
  wireCrew();
}
