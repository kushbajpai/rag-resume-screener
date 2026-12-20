const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let last = null, must = [], nice = [], jdSkills = null;

async function api(path, opts) {
  const r = await fetch('/api' + path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

async function refresh() {
  const rs = await api('/resumes');
  $('#count').textContent = rs.length;
  $('#list').innerHTML = rs.map(r => `<li><span>${esc(r.name)} ${r.warnings.length ? `<span class="warn" title="${esc(r.warnings[0])}">⚠</span>` : ''}</span><span class="x" data-id="${r.id}">✕</span></li>`).join('');
}

async function upload(files) {
  const fd = new FormData();
  [...files].forEach(f => fd.append('files', f));
  await api('/resumes', { method: 'POST', body: fd });
  refresh();
}

const drop = $('#drop');
drop.onclick = () => $('#file').click();
$('#file').onchange = e => upload(e.target.files);
['dragover', 'dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => upload(e.dataTransfer.files));
$('#sample').onclick = async () => { await api('/samples/load', { method: 'POST' }); refresh(); };
$('#clear').onclick = async () => { await api('/resumes', { method: 'DELETE' }); refresh(); };
$('#list').onclick = async e => { if (e.target.dataset.id) { await api('/resumes/' + e.target.dataset.id, { method: 'DELETE' }); refresh(); } };

async function init() {
  const modes = await api('/modes');
  $('#mode').innerHTML = Object.entries(modes).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join('');
  $('#mode').value = 'hybrid';
  const jds = await api('/samples/jds');
  $('#jdPick').innerHTML += Object.keys(jds).map(k => `<option value="${k}">${k.replace(/_/g, ' ')}</option>`).join('');
  $('#jdPick').onchange = e => { if (e.target.value) { $('#jd').value = jds[e.target.value]; jdSkills = null; } };
  refresh();
}

function ring(score) {
  const r = 32, c = 2 * Math.PI * r, col = score >= 70 ? 'var(--ok)' : score >= 45 ? 'var(--warn)' : 'var(--bad)';
  return `<div class="ring"><svg width="76" height="76"><circle cx="38" cy="38" r="${r}" stroke="#ffffff18" stroke-width="7" fill="none"/>
  <circle cx="38" cy="38" r="${r}" stroke="${col}" stroke-width="7" fill="none" stroke-linecap="round" stroke-dasharray="${c}" stroke-dashoffset="${c * (1 - score / 100)}"/></svg><b>${Math.round(score)}</b></div>`;
}

function cites(text, i) {
  return esc(text).replace(/\[(c\d+)\]/g, (m, c) => `<a class="cite" href="#" onclick="hl('ev-${i}-${c}');return false">${c}</a>`);
}
function hl(id) {
  const el = document.getElementById(id); if (!el) return;
  el.classList.add('flash'); el.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); setTimeout(() => el.classList.remove('flash'), 1600);
}

function render() {
  if (!last) return;
  const blind = $('#blind').checked;
  $('#meta').textContent = `${last.results.length} candidates · ${$('#mode').selectedOptions[0].text}`;
  $('#results').innerHTML = last.results.map((c, i) => `
  <article class="card" style="animation-delay:${i * 40}ms">
    ${ring(c.score)}
    <div>
      <div class="rank">#${i + 1}${c.gated ? '<span class="cap">capped: missing must-haves</span>' : ''}</div>
      <h3>${blind ? 'Candidate ' + String.fromCharCode(65 + (i % 26)) + (i >= 26 ? i : '') : esc(c.name)}</h3>
      <div class="bars">${Object.entries(c.breakdown).map(([k, v]) => `<div class="bar"><span>${k.replaceAll('_', ' ')}</span><i><s style="width:${v * 100}%"></s></i><span>${Math.round(v * 100)}%</span></div>`).join('')}</div>
      <div>${c.matched.map(s => `<span class="chip ok">✓ ${esc(s)}</span>`).join('')}${c.missing.map(s => `<span class="chip miss">${esc(s)}</span>`).join('')}${c.nice_matched.map(s => `<span class="chip nice">+ ${esc(s)}</span>`).join('')}</div>
      <div class="why">${cites(c.explanation, i)}<span class="src">${esc(c.explanation_source)}</span></div>
      ${c.guardrail_notes.length ? `<div class="cap">🛡 guardrails blocked the LLM answer: ${esc(c.guardrail_notes[0])}</div>` : ''}
      ${c.evidence.map(e => `<div class="ev" id="ev-${i}-${e.cite}">${e.cite ? `<b>${e.cite}</b>` : ''}${e.section ? `<em>${esc(e.section)}</em> ` : ''}“${esc(e.text.replace(/^[A-Za-z ]+: /, ''))}”</div>`).join('')}
    </div>
  </article>`).join('') || '<div class="empty">No candidates yet. Load some resumes first.</div>';
}

function renderChips() {
  $('#skillsBox').hidden = false;
  $('#jdChips').innerHTML = must.map(s => `<span class="chip tog must" data-s="${esc(s)}" data-k="must">${esc(s)}</span>`).join('') +
    nice.map(s => `<span class="chip tog nice" data-s="${esc(s)}" data-k="nice">${esc(s)}</span>`).join('');
}
$('#jdChips').onclick = e => {
  const s = e.target.dataset.s; if (!s) return;
  if (e.target.dataset.k === 'must') { must = must.filter(x => x !== s); nice.push(s); } else { nice = nice.filter(x => x !== s); must.push(s); }
  jdSkills = { must, nice }; renderChips(); run(true);
};

async function run(keep) {
  const btn = $('#go'); btn.disabled = true; btn.textContent = 'Screening…';
  try {
    const body = { jd: $('#jd').value, mode: $('#mode').value };
    if (keep && jdSkills) { body.must = jdSkills.must; body.nice = jdSkills.nice; }
    last = await api('/screen', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    must = last.job.must; nice = last.job.nice; renderChips(); render();
  } catch (err) { $('#results').innerHTML = `<div class="empty">⚠ ${esc(err.message)}</div>`; }
  btn.disabled = false; btn.textContent = 'Screen candidates →';
}
$('#go').onclick = () => { jdSkills = null; run(false); };
$('#blind').onchange = render;
$('#mode').onchange = () => last && run(true);
init();

async function poll() {
  const h = await api('/health').catch(() => null);
  const pill = $('#pill');
  if (h && h.models_ready) { pill.textContent = '● models ready'; pill.className = 'pill ok'; return; }
  if (h && h.models_error) { pill.textContent = '● models unavailable - TF-IDF only'; pill.className = 'pill bad'; return; }
  setTimeout(poll, 3000);
}
poll();
