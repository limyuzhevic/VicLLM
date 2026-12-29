// Model gallery: a curated list of real checkpoints this build can convert.
// The server does the download and the conversion; this file only presents it.
(function () {
  const galleryGrid = () => document.getElementById('galleryGrid');
  const galleryNote = () => document.getElementById('galleryNote');

  let models = [];
  let loaded = false;
  let busy = '';

  function card(model) {
    const node = document.createElement('div');
    node.className = 'gallery-card';
    const size = model.size_mb >= 1024 ? `${(model.size_mb / 1024).toFixed(1)} GB` : `${Math.round(model.size_mb)} MB`;
    const seen = new Set([model.params, model.license, 'gated'].map((t) => String(t).toLowerCase()));
    const tags = (model.tags || [])
      .filter((t) => !seen.has(t.toLowerCase()))
      .map((t) => `<span class="badge">${esc(t)}</span>`)
      .join('');
    const label = busy === model.id ? 'Starting…' : model.downloaded ? 'Download again' : 'Import';
    node.innerHTML = `
      <div class="gc-top">
        <span class="gc-glyph" aria-hidden="true">${esc((model.name || '?').trim().charAt(0))}</span>
        <div class="gc-title">
          <div class="gc-name">${esc(model.name)}</div>
          <div class="gc-repo">${esc(model.repo)}</div>
        </div>
      </div>
      <div class="badges">
        <span class="badge">${esc(model.params)}</span>
        <span class="badge">${esc(size)}</span>
        <span class="badge">${esc(model.license)}</span>
        ${model.downloaded ? '<span class="badge ready">on disk</span>' : ''}
        ${model.gated ? '<span class="badge warn">gated</span>' : ''}
        ${tags}
      </div>
      <p class="gc-notes">${esc(model.notes)}</p>
      <div class="gc-actions">
        <button class="primary sm" data-import="${esc(model.id)}" ${busy === model.id ? 'disabled' : ''}>${label}</button>
      </div>`;
    const button = node.querySelector('[data-import]');
    button.addEventListener('click', () => importModel(model, button));
    return node;
  }

  function render() {
    const grid = galleryGrid();
    if (!grid) return;
    grid.innerHTML = '';
    for (const model of models) grid.appendChild(card(model));
  }

  async function importModel(model, button) {
    if (busy) {
      toast('One import at a time', 'err', 3000);
      return;
    }
    busy = model.id;
    button.disabled = true;
    button.textContent = 'Starting…';
    try {
      await api('/api/gallery', { method: 'POST', body: { id: model.id } });
      toast(`Downloading ${model.name}: watch the job on its model card`, 'ok', 6000);
      if (typeof refresh === 'function') setTimeout(refresh, 800);
      setTimeout(refreshGallery, 4000);
    } catch (err) {
      toast(err.message, 'err', 7000);
    } finally {
      busy = '';
      button.textContent = model.downloaded ? 'Download again' : 'Import';
      button.disabled = false;
    }
  }

  /* ------------------------------------------------------------- the hub */

  function hubCard(model, index) {
    const node = document.createElement('div');
    node.className = 'gallery-card';
    const n = model.downloads || 0;
    const dots = n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : `${n}`;
    // Hub tags are mostly plumbing (pytorch, arxiv:..., base_model:...) and the
    // long ones overflow the card, so keep the few that say what it is.
    const noise = new Set(['pytorch', 'tf', 'jax', 'transformers', 'safetensors', 'text-generation', 'conversational',
      'autotrain', 'mlx', 'gguf', 'vllm', 'en', 'endpoints_compatible', 'region:us']);
    const tags = (model.tags || [])
      .filter((t) => !noise.has(t.toLowerCase()) && !t.includes(':') && t.length <= 22)
      .slice(0, 3)
      .map((t) => `<span class="badge">${esc(t)}</span>`)
      .join('');
    node.innerHTML = `
      <div class="gc-top">
        <span class="gc-glyph" aria-hidden="true">${esc((model.name || '?').trim().charAt(0))}</span>
        <div class="gc-title">
          <div class="gc-name">${esc(model.name)}</div>
          <div class="gc-repo">${esc(model.repo)}</div>
        </div>
      </div>
      <div class="badges">
        <span class="badge">${esc(dots)} downloads</span>
        <span class="badge">${esc(model.likes || 0)} likes</span>
        ${model.license ? `<span class="badge">${esc(model.license)}</span>` : ''}
        ${model.runnable ? '' : '<span class="badge off">unsupported</span>'}
        ${model.gated ? '<span class="badge warn">gated</span>' : ''}
        ${tags}
      </div>
      <p class="gc-notes">${esc(model.notes)}</p>
      <div class="gc-actions">
        <button class="primary sm" data-get="${index}" ${model.runnable ? '' : 'disabled'}>Get</button>
      </div>`;
    const button = node.querySelector('[data-get]');
    if (model.runnable) button.addEventListener('click', () => getFromHub(model, button));
    return node;
  }

  function renderHub(hits) {
    const grid = document.getElementById('hubGrid');
    const note = document.getElementById('hubNote');
    if (!grid) return;
    grid.innerHTML = '';
    hits.forEach((model, i) => grid.appendChild(hubCard(model, i)));
    if (note) {
      note.hidden = hits.length > 0;
      if (!hits.length) note.textContent = 'Nothing matched. Try another name.';
    }
  }

  async function searchHub(query) {
    const note = document.getElementById('hubNote');
    const grid = document.getElementById('hubGrid');
    if (note) {
      note.hidden = false;
      note.textContent = 'Asking huggingface.co…';
    }
    try {
      const data = await api(`/api/gallery/search?q=${encodeURIComponent(query || '')}`);
      if (data.error) toast(data.error, 'err', 6000);
      const hits = (data.models || []).filter((m) => m.source === 'hub');
      renderHub(hits);
      if (!hits.length && !data.error && note) {
        note.hidden = false;
        note.textContent = 'Nothing matched. Try another name.';
      }
    } catch (err) {
      if (note) {
        note.hidden = false;
        note.textContent = err.message;
      }
      if (grid) grid.innerHTML = '';
    }
  }

  async function getFromHub(model, button) {
    if (busy) {
      toast('One download at a time', 'err', 3000);
      return;
    }
    busy = model.id;
    button.disabled = true;
    button.textContent = 'Starting…';
    try {
      // Download, register, then convert: the server chains all three.
      await api('/api/gallery', { method: 'POST', body: { repo: model.repo } });
      toast(`${model.name}: downloading, then converting`, 'ok', 6000);
      if (typeof refresh === 'function') setTimeout(refresh, 800);
    } catch (err) {
      toast(err.message, 'err', 7000);
    } finally {
      busy = '';
      button.textContent = 'Get';
      button.disabled = false;
    }
  }

  window.hubSearch = searchHub;

  function wireHub() {
    const form = document.getElementById('hubSearch');
    if (!form) return;
    form.addEventListener('submit', (ev) => {
      ev.preventDefault();
      const input = document.getElementById('hubQuery');
      searchHub(input ? input.value.trim() : '');
    });
    // An empty box still shows what is popular, which is a better landing
    // state than an empty card grid.
    if (!loaded) searchHub('');
  }

  document.addEventListener('DOMContentLoaded', wireHub);

  async function refreshGallery() {
    try {
      const data = await api('/api/gallery');
      models = data.models || [];
      loaded = true;
      const note = galleryNote();
      if (note) {
        // Only worth saying when the hub is not the hub.
        const local = !/^https:\/\/huggingface\.co$/.test(data.base || '');
        note.hidden = !local;
        if (local) note.textContent = `Downloads come from ${data.base}.`;
      }
      render();
    } catch (err) {
      if (loaded) toast(err.message, 'err');
    }
  }

  window.refreshGallery = refreshGallery;
  document.addEventListener('DOMContentLoaded', refreshGallery);
})();
