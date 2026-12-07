const $ = s => document.querySelector(s);
let history = [];

const esc = t => t.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

// tiny markdown: **bold**, - bullets, ## headings, [n] citations
function md(text, cite) {
  const inline = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
    .replace(/\[(\d+(?:,\s*\d+)*)\]/g, cite ? '<sup><a href="#">[$1]</a></sup>' : '[$1]');
  let html = '', inList = false;
  for (const line of text.split('\n')) {
    const l = line.trim();
    if (/^[-*•] /.test(l)) { if (!inList) { html += '<ul>'; inList = true; } html += '<li>' + inline(l.slice(2)) + '</li>'; continue; }
    if (inList) { html += '</ul>'; inList = false; }
    if (/^#{1,4} /.test(l)) html += '<h4>' + inline(l.replace(/^#+ /, '')) + '</h4>';
    else if (l) html += '<p>' + inline(l) + '</p>';
  }
  return html + (inList ? '</ul>' : '');
}

async function api(url, opts) {
  const r = await fetch(url, opts);
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || 'Something went wrong');
  return d;
}

function renderDocs(docs) {
  $('#docs').innerHTML = docs.length ? docs.map(d =>
    `<li><span title="${esc(d.name)}">${esc(d.name)}</span><button data-name="${esc(d.name)}" title="Remove">×</button></li>`).join('')
    : '<li class="small">No books yet</li>';
  $('#studyDoc').innerHTML = '<option value="__all__">All books</option>' +
    docs.map(d => `<option>${esc(d.name)}</option>`).join('');
}

async function refresh() {
  try {
    const s = await api('/api/status');
    renderDocs(s.docs);
    $('#aiState').textContent = s.ai.length ? '● ' + s.ai.join(' + ') : '○ not set';
    const e = s.embeddings;
    $('#embState').textContent = e.ready ? 'Semantic search: on (local embeddings)'
      : e.error ? 'Semantic search unavailable, using keyword search. ' + e.error
      : 'Loading semantic model (first run downloads ~90 MB)…';
    if (!e.ready && !e.error) setTimeout(refresh, 3000);
  } catch (_) {}
}

$('#docs').addEventListener('click', async e => {
  if (e.target.dataset.name) { renderDocs((await api('/api/doc/' + encodeURIComponent(e.target.dataset.name), {method: 'DELETE'})).docs); }
});

$('#file').addEventListener('change', async e => {
  const fd = new FormData();
  for (const f of e.target.files) fd.append('files', f);
  $('#uploadMsg').textContent = 'Reading and indexing… (first time can take a minute)';
  try {
    const d = await api('/api/upload', {method: 'POST', body: fd});
    renderDocs(d.docs);
    $('#uploadMsg').textContent = d.errors.length ? d.errors.join(' | ') : 'Added.';
  } catch (err) { $('#uploadMsg').textContent = err.message; }
  e.target.value = ''; refresh();
});

$('#sample').onclick = async () => {
  $('#uploadMsg').textContent = 'Loading…';
  renderDocs((await api('/api/sample', {method: 'POST'})).docs);
  $('#uploadMsg').textContent = ''; refresh();
};

$('#saveKey').onclick = async () => {
  $('#keyMsg').textContent = 'Testing…';
  try {
    const d = await api('/api/key', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({key: $('#key').value})});
    $('#keyMsg').textContent = d.message; $('#key').value = ''; refresh();
  } catch (err) { $('#keyMsg').textContent = err.message; }
};

document.querySelectorAll('.tab').forEach(t => t.onclick = () => {
  document.querySelectorAll('.tab,.pane').forEach(x => x.classList.remove('on'));
  t.classList.add('on'); $('#' + t.dataset.tab).classList.add('on');
});

function addUser(q) {
  $('#empty')?.remove();
  $('#chat').insertAdjacentHTML('beforeend', `<div class="msg user"><div>${esc(q)}</div></div>`);
}

function renderAnswer(d) {
  let h = '';
  (d.notes || []).forEach(n => h += `<div class="note">${esc(n)}</div>`);
  if (d.mode === 'web') {
    h += `<div class="webnote">Not from your textbook. Fetched from the web (<a href="${esc(d.web.url || '#')}" target="_blank" rel="noopener">${esc(d.web.site)}: ${esc(d.web.title)}</a>, ${d.web.retrieved}).</div>`;
  }
  h += md(d.answer, d.mode === 'textbook');
  if (d.sources?.length) {
    h += '<div class="srcs">Sources' + d.sources.map(s => {
      const where = [s.file, s.page ? 'page ' + s.page : '', s.heading].filter(Boolean).join(' · ');
      return `<details><summary>[${s.n}] ${esc(where)}</summary><p>${esc(s.text)}</p></details>`;
    }).join('') + '</div>';
  }
  h += `<div class="meta">${esc(d.engine)}</div>`;
  return h;
}

$('#form').addEventListener('submit', async e => {
  e.preventDefault();
  const q = $('#q').value.trim();
  if (!q) return;
  $('#q').value = '';
  addUser(q);
  const box = document.createElement('div');
  box.className = 'msg answer';
  box.innerHTML = '<span class="dots">Searching your textbook…</span>';
  $('#chat').appendChild(box); box.scrollIntoView();
  try {
    const d = await api('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: q, length: $('#length').value, web: $('#web').checked, history})});
    box.innerHTML = renderAnswer(d);
    history.push(q); history = history.slice(-4);
  } catch (err) { box.innerHTML = `<div class="note">${esc(err.message)}</div>`; }
  box.scrollIntoView({block: 'nearest'});
});

// citation numbers open the matching source
$('#chat').addEventListener('click', e => {
  const a = e.target.closest('sup a');
  if (!a) return;
  e.preventDefault();
  const nums = a.textContent.match(/\d+/g) || [];
  a.closest('.msg').querySelectorAll('details').forEach(d => {
    if (nums.some(n => d.querySelector('summary').textContent.startsWith('[' + n + ']'))) d.setAttribute('open', '');
  });
});

document.querySelectorAll('[data-mode]').forEach(b => b.onclick = async () => {
  const out = $('#studyOut');
  out.innerHTML = '<span class="dots">Working…</span>';
  try {
    const d = await api('/api/study', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({source: $('#studyDoc').value, mode: b.dataset.mode})});
    if (d.cards) {
      out.innerHTML = d.cards.map(c => `<div class="card"><b>${esc(c.q)}</b><div class="a">${esc(c.a)}</div></div>`).join('')
        + '<p class="small">Click a card to reveal the answer.</p>';
      out.querySelectorAll('.card').forEach(c => c.onclick = () => c.classList.toggle('open'));
    } else out.innerHTML = md(d.content, false) + `<div class="meta">${esc(d.engine)}</div>`;
  } catch (err) { out.innerHTML = `<div class="note">${esc(err.message)}</div>`; }
});

refresh();
