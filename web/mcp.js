/* MCP Servers: what this machine serves, and a Test that really starts it.
   The list comes from /api/mcp; a probe spawns the command and speaks the
   handshake, so what shows here is what a client would see. */

let mcpState = { servers: [], client: null, registry: '' };
const mcpProbes = new Map();

const mcpEl = (id) => document.getElementById(id);

function mcpCommandLine(server) {
  return [server.command].concat(server.args || []).join(' ');
}

function mcpSlug(name) {
  return (
    String(name || 'server')
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'server'
  );
}

function mcpClientConfig(server) {
  const entry = { command: server.builtin && mcpState.client ? mcpState.client.command : server.command, args: server.args || [] };
  return JSON.stringify({ mcpServers: { [mcpSlug(server.name)]: entry } }, null, 2);
}

function mcpToolChips(tools) {
  if (!tools.length) return '<span class="field-note">The server listed no tools.</span>';
  return `<div class="mcp-tools">${tools
    .map(
      (tool) =>
        `<span class="mcp-tool" title="${esc(tool.description || '')}"><code>${esc(tool.name)}</code>${
          tool.description ? `<em>${esc(tool.description)}</em>` : ''
        }</span>`,
    )
    .join('')}</div>`;
}

function mcpProbeHtml(probe) {
  if (!probe) return '';
  if (!probe.ok) {
    return `<div class="mcp-result is-bad"><span class="mcp-status bad">Failed</span><span>${esc(
      probe.error || 'no answer',
    )}</span></div>`;
  }
  const name = [probe.server && probe.server.name, probe.server && probe.server.version].filter(Boolean).join(' ');
  return `<div class="mcp-result">
      <span class="mcp-status good">Ready</span>
      <span>${esc(probe.protocol || '')}${name ? ` · ${esc(name)}` : ''} · ${probe.elapsed_ms} ms · ${
        (probe.tools || []).length
      } tool${(probe.tools || []).length === 1 ? '' : 's'}</span>
    </div>
    ${mcpToolChips(probe.tools || [])}`;
}

function renderMcp() {
  const list = mcpEl('mcpList');
  if (!list) return;
  const servers = mcpState.servers || [];
  list.innerHTML = servers
    .map((server) => {
      const probe = mcpProbes.get(server.id);
      return `<article class="mcp-card" data-id="${esc(server.id)}">
        <div class="mcp-head">
          <div class="mcp-title">
            <strong>${esc(server.name)}</strong>
            ${server.builtin ? '<span class="tag">built in</span>' : ''}
          </div>
          <div class="mcp-actions">
            <button class="ghost small" data-act="probe">Test</button>
            <button class="ghost small" data-act="copy">Copy config</button>
            ${server.builtin ? '' : '<button class="ghost small danger" data-act="remove">Remove</button>'}
          </div>
        </div>
        <code class="mcp-cmd">${esc(mcpCommandLine(server))}</code>
        ${probe === 'pending' ? '<div class="mcp-result"><span class="mcp-status">Starting…</span></div>' : mcpProbeHtml(probe)}
      </article>`;
    })
    .join('');
  mcpEl('mcpEmpty').hidden = servers.length > 0;
  const note = mcpEl('mcpSelf');
  if (note && mcpState.client && mcpState.client.command) {
    note.textContent = `${mcpState.client.command} mcp`;
  }
  const registry = mcpEl('mcpRegistry');
  if (registry && mcpState.registry) registry.textContent = `Servers are recorded in ${mcpState.registry}.`;
}

async function mcpRefresh() {
  try {
    const data = await api('/api/mcp');
    mcpState = { servers: data.servers || [], client: data.client || null, registry: data.registry || '' };
    renderMcp();
  } catch (err) {
    toast(`Could not read the MCP servers: ${err.message}`, 'err');
  }
}

async function mcpProbe(id, button) {
  mcpProbes.set(id, 'pending');
  renderMcp();
  if (button) button.disabled = true;
  try {
    const probe = await api(`/api/mcp/${encodeURIComponent(id)}/probe`, { method: 'POST' });
    mcpProbes.set(id, probe);
    if (!probe.ok) toast(`Server did not answer: ${probe.error}`, 'err', 6000);
  } catch (err) {
    mcpProbes.set(id, { ok: false, error: err.message, tools: [] });
    toast(err.message, 'err');
  }
  renderMcp();
}

async function mcpRemove(id) {
  try {
    const data = await api(`/api/mcp/${encodeURIComponent(id)}`, { method: 'DELETE' });
    mcpState.servers = data.servers || [];
    mcpProbes.delete(id);
    renderMcp();
    toast('Server removed');
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function mcpCopyConfig(server) {
  const text = mcpClientConfig(server);
  try {
    await navigator.clipboard.writeText(text);
    toast(`Config for ${server.name} copied`);
  } catch (_) {
    // Clipboard access needs a secure context; show the JSON instead.
    window.prompt('Copy this client config', text);
  }
}

(function mcpPage() {
  document.addEventListener('DOMContentLoaded', () => {
    const list = mcpEl('mcpList');
    if (list) {
      list.addEventListener('click', (event) => {
        const button = event.target.closest('button[data-act]');
        if (!button) return;
        const card = button.closest('.mcp-card');
        const server = mcpState.servers.find((item) => item.id === card.dataset.id);
        if (!server) return;
        if (button.dataset.act === 'probe') mcpProbe(server.id, button);
        if (button.dataset.act === 'copy') mcpCopyConfig(server);
        if (button.dataset.act === 'remove') mcpRemove(server.id);
      });
    }

    const dialog = mcpEl('mcpDialog');
    const form = mcpEl('mcpForm');
    const error = mcpEl('mcpError');
    mcpEl('newMcpBtn')?.addEventListener('click', () => {
      error.hidden = true;
      mcpEl('mcpName').value = '';
      mcpEl('mcpCommandInput').value = '';
      mcpEl('mcpArgs').value = '';
      dialog.showModal();
      mcpEl('mcpCommandInput').focus();
    });
    mcpEl('mcpCancel')?.addEventListener('click', () => dialog.close());
    form?.addEventListener('submit', async (event) => {
      event.preventDefault();
      const command = mcpEl('mcpCommandInput').value.trim();
      if (!command) return;
      try {
        const data = await api('/api/mcp', {
          method: 'POST',
          body: { name: mcpEl('mcpName').value.trim(), command, args: mcpEl('mcpArgs').value.trim() },
        });
        mcpState.servers = data.servers || [];
        dialog.close();
        renderMcp();
        toast('Server added');
      } catch (err) {
        error.hidden = false;
        error.textContent = err.message;
      }
    });
  });
  window.mcpRefresh = mcpRefresh;
})();
