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
