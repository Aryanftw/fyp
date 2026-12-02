/* Dashboard SPA — vanilla JS, no build. Talks to FastAPI backend. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const api = { token: localStorage.getItem('tv_token') || '' };

const NAV = [
  { id: 'live', label: 'Live', icon: '◉' },
  { id: 'violations', label: 'Violations', icon: '⚠' },
  { id: 'search', label: 'Search', icon: '⌕' },
  { id: 'challans', label: 'Challans', icon: '🧾' },
  { id: 'analytics', label: 'Analytics', icon: '📊' },
  { id: 'citizen', label: 'Citizen', icon: '✉' },
  { id: 'watchlist', label: 'Watchlist', icon: '👁' },
];
let state = { page: 'live', live: true, poll: null, charts: {}, lastIds: new Set(), ws: null, wsOk: false };

/* ── http ── */
async function req(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: { 'Content-Type': 'application/json', ...(api.token ? { Authorization: 'Bearer ' + api.token } : {}), ...(opts.headers || {}) },
  });
  if (res.status === 401) { logout(); throw new Error('Session expired — sign in again'); }
  if (!res.ok) { const t = await res.text(); throw new Error(t.slice(0, 160) || res.statusText); }
  const ct = res.headers.get('content-type') || '';
  return ct.includes('json') ? res.json() : res.blob();
}
const get = (p) => req(p);
const post = (p, b) => req(p, { method: 'POST', body: JSON.stringify(b || {}) });
const patch = (p, b) => req(p, { method: 'PATCH', body: JSON.stringify(b || {}) });
const delReq = (p) => req(p, { method: 'DELETE' });

function downloadChallanPdf(cid) {
  if (!api.token) { toast('Not signed in', 'err'); return; }
  window.open(`/api/challans/${cid}/pdf?token=${encodeURIComponent(api.token)}`, '_blank');
}

/* ── toast ── */
function toast(msg, kind = '') {
  const el = document.createElement('div');
  el.className = 'toast ' + kind;
  el.innerHTML = `<span>${kind === 'err' ? '✕' : kind === 'ok' ? '✓' : 'ℹ'}</span><span>${msg}</span>`;
  $('#toasts').appendChild(el);
  setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 320); }, 3400);
}

/* ── auth ── */
function setConn(ok, txt) {
  $('#connDot').className = 'dot ' + (ok === true ? 'ok' : ok === false ? 'bad' : '');
  $('#connText').textContent = txt;
}
async function login(u, p) {
  const fd = new FormData();
  fd.append('username', u); fd.append('password', p);
  const res = await fetch('/api/auth/login', { method: 'POST', body: fd, headers: api.token ? { Authorization: 'Bearer ' + api.token } : {} });
  if (!res.ok) throw new Error('Invalid credentials');
  const j = await res.json();
  api.token = j.access_token;
  localStorage.setItem('tv_token', api.token);
}
function logout() { api.token = ''; localStorage.removeItem('tv_token'); $('#loginGate').style.display = 'flex'; }
function me() {
  try { return JSON.parse(atob(api.token.split('.')[1])); } catch { return {}; }
}

/* ── nav ── */
function renderNav() {
  $('#sideNav').innerHTML = NAV.map(n => `<button class="nav-item ${state.page === n.id ? 'active' : ''}" data-nav="${n.id}"><span class="w-5 text-center">${n.icon}</span>${n.label}</button>`).join('');
  $('#bottomNav').innerHTML = NAV.map(n => `<button class="bnav-item ${state.page === n.id ? 'active' : ''}" data-nav="${n.id}"><span class="text-base leading-none">${n.icon}</span>${n.label}</button>`).join('');
  $$('[data-nav]').forEach(b => b.onclick = () => go(b.dataset.nav));
  $('#pageTitle').textContent = NAV.find(n => n.id === state.page).label;
  $$('.page').forEach(p => p.classList.add('hidden'));
  $('#page-' + state.page).classList.remove('hidden');
}
function go(id) { state.page = id; renderNav(); load({ silent: false }); if (id === 'analytics') drawAnalytics(); if (id === 'citizen') loadCitizen(); if (id === 'watchlist') { loadWatch(); } }

/* ── live websocket (D24) with polling fallback ── */
function connectLiveWS(camId = '') {
  try { state.ws?.close(); } catch { /* noop */ }
  const badge = $('#wsBadge');
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const url = `${proto}://${location.host}/api/ws/live/${camId || 0}`;
  try {
    const ws = new WebSocket(url);
    state.ws = ws;
    ws.onopen = () => { state.wsOk = true; if (badge) badge.textContent = 'ws: live'; };
    ws.onmessage = (ev) => {
      try {
        const m = JSON.parse(ev.data);
        if (m.event === 'violation' && state.page === 'live' && state.live && !document.hidden) loadLive();
        if (m.event === 'challan') toast(`Challan #${m.challan_id} issued`, 'ok');
        if (m.event === 'watchlist') toast('Watchlist hit', 'err');
        if (m.event === 'delete') { closeModal(); load({ silent: true }); }
      } catch { /* ping frames */ }
    };
    ws.onclose = () => { state.wsOk = false; if (badge) badge.textContent = 'ws: polling'; };
    ws.onerror = () => { try { ws.close(); } catch { /* noop */ } };
  } catch { if (badge) badge.textContent = 'ws: polling'; }
}

/* ── cards ── */
function chip(t) {
  const c = /No Helmet/.test(t) ? 'chip-red' : /Triple/.test(t) ? 'chip-amber' : /verif|confirmed|paid/.test(t) ? 'chip-green' : /false_positive|closed/.test(t) ? 'chip-slate' : 'chip-blue';
  return `<span class="chip ${c}">${t}</span>`;
}
function vcard(v) {
  const img = v.evidence_image ? `<div class="thumb-wrap"><img loading="lazy" src="/${v.evidence_image.replace(/^\/+/, '')}" onerror="this.parentElement.innerHTML='<div class=&quot;hero-empty&quot; style=&quot;min-height:140px;border:0&quot;>no image</div>'" class="w-full h-36 object-cover" alt="evidence"></div>` : `<div class="hero-empty" style="min-height:140px;border:0">no image</div>`;
  return `<article class="card vio-card overflow-hidden" data-vid="${v.id}" tabindex="0">
    ${img}
    <div class="p-3.5 space-y-2">
      <div class="flex flex-wrap gap-1.5">${(v.violation_type || '').split('|').map(s => chip(s.trim())).join('')}</div>
      <div class="flex items-center justify-between text-sm">
        <button class="font-mono font-bold text-white tracking-wide hover:text-sky-300 plate-copy" data-plate="${v.plate_text || ''}" title="Copy plate">${v.plate_text || '<span class="text-slate-500">unreadable</span>'}</button>
        <span class="text-[11px] text-slate-400">${(v.ts || '').slice(0, 16).replace('T', ' ')}</span>
      </div>
      <div class="flex items-center justify-between text-[11px] text-slate-400">
        <span>Cam ${v.camera_id ?? '—'} · track ${v.track_id ?? '—'}</span>${chip(v.status || 'detected')}
      </div>
    </div></article>`;
}
function skeleton(n = 6) { return Array(n).fill('<div class="skel"></div>').join(''); }
function bindCards(root) {
  $$('.vio-card', root).forEach(c => {
    c.onclick = (e) => { if (e.target.closest('.plate-copy')) return; openDetail(+c.dataset.vid); };
    c.onkeydown = (e) => { if (e.key === 'Enter') openDetail(+c.dataset.vid); };
  });
  $$('.plate-copy', root).forEach(b => b.onclick = async (e) => {
    e.stopPropagation();
    if (!b.dataset.plate) return toast('Plate unreadable — nothing to copy', 'err');
    try { await navigator.clipboard.writeText(b.dataset.plate); toast('Plate copied', 'ok'); }
    catch { toast(b.dataset.plate); }
  });
}

/* ── detail modal ── */
function openModal(html) {
  $('#modalCard').innerHTML = html;
  $('#modal').classList.remove('hidden');
  requestAnimationFrame(() => { $('#modalBg').style.opacity = 1; $('#modalCard').style.opacity = 1; $('#modalCard').style.transform = 'translateY(0)'; });
}
function closeModal() {
  $('#modalBg').style.opacity = 0; $('#modalCard').style.opacity = 0; $('#modalCard').style.transform = 'translateY(24px)';
  setTimeout(() => $('#modal').classList.add('hidden'), 200);
}
$('#modalBg').onclick = closeModal;

async function openDetail(id) {
  openModal('<div class="skel" style="min-height:300px"></div>');
  try {
    const v = await get('/api/violations/' + id);
    const img = (src, cap) => src ? `<figure><img src="/${src.replace(/^\/+/, '')}" class="w-full rounded-xl border border-white/10" alt="${cap}" onerror="this.outerHTML='<div class=&quot;empty-state&quot;>no image</div>'"><figcaption class="text-[11px] text-slate-500 mt-1">${cap}</figcaption></figure>` : `<div class="empty-state">${cap} unavailable</div>`;
    openModal(`<div class="space-y-4">
      <div class="flex items-start justify-between gap-3">
        <div><h3 class="text-base font-bold text-white">Violation #${v.id}</h3>
        <p class="text-xs text-slate-400">${(v.ts || '').replace('T', ' ').slice(0, 19)} · Cam ${v.camera_id ?? '—'} · track ${v.track_id ?? '—'}</p></div>
        <button class="icon-btn" onclick="document.querySelector('#modalBg').click()">✕</button>
      </div>
      <div class="flex flex-wrap gap-1.5">${(v.violation_type || '').split('|').map(s => chip(s.trim())).join('')} ${chip(v.status || 'detected')} ${chip(v.plate_status || 'unreadable')}</div>
      ${img(v.evidence_image, 'Full evidence frame')}
      ${img(v.plate_image, 'Plate crop')}
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center text-xs">
        ${[['Plate', v.plate_text || '—'], ['Helmets', `${v.helmet_count} (valid ${v.valid_helmet_count})`], ['Faces', `${v.face_count} (bare ${v.unhelmeted_count})`], ['Model', v.model_version || '—']].map(([k, x]) => `<div class="bg-black/30 rounded-xl p-2.5 border border-white/5"><p class="text-slate-500 text-[10px] uppercase tracking-wider">${k}</p><p class="font-bold text-white mt-0.5 break-words">${x}</p></div>`).join('')}
      </div>
      <label class="block"><span class="lbl">Correct plate (officer)</span>
        <div class="flex gap-2"><input id="fixPlate" class="inp font-mono" value="${v.plate_text || ''}" /><button id="savePlate" class="btn-ghost">Save</button></div></label>
      <div class="flex flex-wrap gap-2">
        <button id="btnVerify" class="btn-primary">✓ Verify</button>
        <button id="btnFP" class="btn-ghost">✕ False positive</button>
        <button id="btnChallan" class="btn-ghost">🧾 Issue challan</button>
        <button id="btnDel" class="btn-ghost btn-danger">Delete</button>
      </div></div>`);
    $('#savePlate').onclick = async () => { await patch(`/api/violations/${id}/verify`, { status: v.status === 'detected' ? 'verified' : v.status, plate_text: $('#fixPlate').value }); toast('Plate corrected', 'ok'); openDetail(id); load({ silent: true }); };
    $('#btnVerify').onclick = async () => { await patch(`/api/violations/${id}/verify`, { status: 'verified' }); toast('Verified', 'ok'); closeModal(); load({ silent: true }); };
    $('#btnFP').onclick = async () => { await patch(`/api/violations/${id}/verify`, { status: 'false_positive' }); toast('Marked false positive'); closeModal(); load({ silent: true }); };
    $('#btnDel').onclick = async () => {
      if (!confirm(`Delete violation #${id} (+ its challans and evidence files)?`)) return;
      try { await delReq(`/api/violations/${id}`); toast(`Violation #${id} deleted`, 'ok'); }
      catch (e) { toast(e.message, 'err'); return; }
      closeModal(); load({ silent: true });
    };
    $('#btnChallan').onclick = async () => {
      try { const c = await post('/api/challans', { violation_id: id }); toast(`Challan #${c.id} issued`, 'ok'); }
      catch (e) { toast(e.message.includes('verify') ? 'Verify first, then issue challan' : e.message, 'err'); }
    };
  } catch (e) { openModal(`<div class="empty-state">${e.message}</div>`); }
}

/* ── loaders ── */
async function loadKpis() {
  try {
    const a = await get('/api/analytics/summary');
    const sum = (re) => Object.entries(a.by_type).filter(([k]) => re.test(k)).reduce((s, [, v]) => s + v, 0);
    const k = [['Total', a.total], ['No Helmet', sum(/No Helmet/)], ['Triple', sum(/Triple/)], ['False +ve', a.by_status.false_positive || 0], ['Verified', a.by_status.verified || 0]];
    $('#kpis').innerHTML = k.map(([l, n]) => `<div class="card kpi p-3.5"><p class="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">${l}</p><p class="num" data-n="${n}">0</p></div>`).join('');
    const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
    $$('#kpis .num').forEach(el => {
      const target = +el.dataset.n || 0;
      if (reduceMotion || target <= 0) { el.textContent = target; return; }
      const t0 = performance.now(), dur = 750;
      const step = (t) => {
        const p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3);
        el.textContent = Math.round(target * e);
        if (p < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  } catch { /* backend down — kpis stay empty */ }
}
async function loadViolations(into, query = '') {
  const el = $(into);
  el.innerHTML = skeleton(6);
  try {
    const rows = await get('/api/violations?limit=60' + query);
    el.innerHTML = '';
    $('#vioEmpty')?.classList.toggle('hidden', rows.length > 0 || into !== '#vioGrid');
    if (!rows.length) { if (into === '#vioGrid') $('#vioEmpty').classList.remove('hidden'); return; }
    el.innerHTML = rows.map(vcard).join('');
    bindCards(el);
    return rows;
  } catch (e) { el.innerHTML = `<div class="empty-state">${e.message}</div>`; }
}
async function loadLive() {
  const rows = await loadViolations('#vioGrid');
  if (!rows?.length) return;
  const camF = $('#liveCamFilter').value;
  const vis = camF ? rows.filter(v => String(v.camera_id) === camF) : rows;
  if (!vis.length) return;
  const hero = vis[0];
  $('#liveHero').innerHTML = hero.evidence_image
    ? `<img src="/${hero.evidence_image.replace(/^\/+/, '')}" class="w-full max-h-72 object-contain rounded-xl bg-black/40" alt="latest">`
    : 'Waiting for violations…';
  $('#liveStrip').innerHTML = vis.slice(0, 12).map(v => `<img class="strip-thumb" data-vid="${v.id}" src="/${(v.evidence_image || '').replace(/^\/+/, '')}" title="#${v.id} ${v.plate_text || ''}" loading="lazy">`).join('');
  $$('#liveStrip .strip-thumb').forEach(t => t.onclick = () => openDetail(+t.dataset.vid));
  const fresh = rows.filter(v => !state.lastIds.has(v.id));
  if (state.lastIds.size && fresh.length && !document.hidden) toast(`${fresh.length} new violation${fresh.length > 1 ? 's' : ''}`, 'ok');
  state.lastIds = new Set(rows.map(v => v.id));
}
async function loadCams() {
  try {
    const cams = await get('/api/cameras');
    $('#camList').innerHTML = cams.length ? cams.map(c => `<div class="cam-row"><span class="dot ok"></span><span class="font-semibold text-white">${c.name}</span><span class="ml-auto text-slate-500">#${c.id} · ${c.source}</span></div>`).join('') : '<div class="empty-state">No cameras yet</div>';
    const sel = $('#liveCamFilter');
    sel.innerHTML = '<option value="">All cameras</option>' + cams.map(c => `<option value="${c.id}">${c.name}</option>`).join('');
  } catch { $('#camList').innerHTML = '<div class="empty-state">Backend offline</div>'; }
}
async function loadChallans() {
  const el = $('#chalList');
  el.innerHTML = skeleton(3);
  try {
    const rows = await get('/api/challans');
    el.innerHTML = rows.length ? rows.map(c => `<div class="card p-4 flex flex-wrap items-center gap-3">
      <div><p class="font-bold text-white">#${c.id} · ₹${c.amount}</p>
      <p class="text-xs text-slate-400">Violation #${c.violation_id} · ${c.violation_type} · <span class="font-mono">${c.plate_text || '—'}</span></p></div>
      <span class="ml-auto">${chip(c.status)}</span>
      <div class="flex gap-2 w-full sm:w-auto">
        <button class="btn-ghost !py-1.5 text-xs" onclick="downloadChallanPdf(${c.id})">PDF</button>
        ${c.status === 'issued' ? `<button class="btn-ghost !py-1.5 text-xs" data-pay="${c.id}">Mark paid</button><button class="btn-ghost !py-1.5 text-xs" data-cont="${c.id}">Contest</button>` : ''}
      </div></div>`).join('') : '<div class="empty-state">No challans — verify a violation, then issue one.</div>';
    $$('[data-pay]', el).forEach(b => b.onclick = async () => { await patch('/api/challans/' + b.dataset.pay + '?status=paid', {}); toast('Marked paid', 'ok'); loadChallans(); });
    $$('[data-cont]', el).forEach(b => b.onclick = async () => { await patch('/api/challans/' + b.dataset.cont + '?status=contested', {}); toast('Marked contested'); loadChallans(); });
  } catch (e) { el.innerHTML = `<div class="empty-state">${e.message}</div>`; }
}
let charts = {};
async function drawAnalytics() {
  try {
    const a = await get('/api/analytics/summary');
    const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v);
    Chart.defaults.color = '#62666D'; Chart.defaults.borderColor = 'rgba(20,20,22,.08)';
    Chart.defaults.font.family = "'Inter', sans-serif"; Chart.defaults.font.weight = '600';
    const mk = (id, cfg) => { charts[id]?.destroy(); charts[id] = new Chart($('#' + id), cfg); };
    mk('chType', { type: 'doughnut', data: { labels: Object.keys(a.by_type), datasets: [{ data: Object.values(a.by_type), backgroundColor: ['#D92D20', '#B25E00', '#2F4BFE', '#12805C', '#9BA0A8'], borderColor: '#FFFFFF', borderWidth: 3, hoverOffset: 8 }] }, options: { plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, boxHeight: 10, usePointStyle: true, pointStyle: 'circle', padding: 16 } } }, cutout: '64%', animation: { animateRotate: true, duration: 900 } } });
    mk('chStatus', { type: 'bar', data: { labels: Object.keys(a.by_status), datasets: [{ data: Object.values(a.by_status), backgroundColor: '#1B1B1E', hoverBackgroundColor: '#2F4BFE', borderRadius: 7, borderSkipped: false }] }, options: { plugins: { legend: { display: false } } } });
    mk('chHour', { type: 'line', data: { labels: Object.keys(a.by_hour), datasets: [{ data: Object.values(a.by_hour), borderColor: '#2F4BFE', borderWidth: 2.5, backgroundColor: 'rgba(47,75,254,.09)', fill: true, tension: .45, pointRadius: 0, pointHoverRadius: 5, pointHoverBackgroundColor: '#2F4BFE', pointHitRadius: 10 }] }, options: { plugins: { legend: { display: false } }, interaction: { mode: 'index', intersect: false } } });
  } catch { /* offline */ }
}
async function load({ silent } = {}) {
  setConn(null, 'Syncing…');
  try {
    await get('/health');
    const u = me();
    $('#userBadge').textContent = `${u.sub || ''} · ${u.role || ''}`;
    setConn(true, 'Backend live');
    loadKpis();
    if (state.page === 'live') { loadLive(); loadCams(); connectLiveWS($('#liveCamFilter')?.value || ''); }
    if (state.page === 'violations') loadViolations('#vioGrid');
    if (state.page === 'challans') loadChallans();
    if (state.page === 'analytics') drawAnalytics();
    if (state.page === 'citizen') loadCitizen();
    if (state.page === 'watchlist') loadWatch();
  } catch (e) { setConn(false, 'Offline — start API'); if (!silent) toast(e.message, 'err'); }
}

/* ── events ── */
$('#loginForm').onsubmit = async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector('button');
  btn.disabled = true; btn.querySelector('.spinner').classList.remove('hidden');
  $('#loginErr').classList.add('hidden');
  try { await login($('#loginUser').value, $('#loginPass').value); $('#loginGate').style.display = 'none'; toast('Welcome back', 'ok'); load({}); startPoll(); }
  catch (err) { const el = $('#loginErr'); el.textContent = err.message; el.classList.remove('hidden'); }
  finally { btn.disabled = false; btn.querySelector('.spinner').classList.add('hidden'); }
};
$('#logoutBtn').onclick = logout;
$('#refreshBtn').onclick = () => load({});
$('#searchForm').onsubmit = async (e) => {
  e.preventDefault();
  const fuzzy = $('#fFuzzy')?.checked ? '&fuzzy=true' : '';
  const q = `${$('#fPlate').value ? '&plate=' + encodeURIComponent($('#fPlate').value) : ''}${$('#fType').value ? '&type=' + encodeURIComponent($('#fType').value) : ''}${$('#fCam').value ? '&camera=' + $('#fCam').value : ''}${$('#fSince').value ? '&since=' + $('#fSince').value : ''}${$('#fUntil').value ? '&until=' + $('#fUntil').value + 'T23:59' : ''}${fuzzy}`;
  await loadViolations('#searchGrid', q);
};
$('#clearSearch').onclick = () => { $('#searchForm').reset(); $('#searchGrid').innerHTML = ''; };
$('#globalSearch').onkeydown = (e) => { if (e.key === 'Enter') { go('search'); $('#fPlate').value = e.target.value; $('#searchForm').requestSubmit(); } };
$('#camForm').onsubmit = async (e) => {
  e.preventDefault();
  try { await post(`/api/cameras?name=${encodeURIComponent($('#camName').value)}&source=${encodeURIComponent($('#camSrc').value)}`, {}); toast('Camera added', 'ok'); e.target.reset(); loadCams(); }
  catch (err) { toast(err.message, 'err'); }
};
$('#liveToggle').onclick = (e) => {
  state.live = !state.live;
  e.currentTarget.textContent = state.live ? '⏸' : '▶';
  e.currentTarget.classList.toggle('off', !state.live);
  state.live ? startPoll() : clearInterval(state.poll);
};
$('#liveCamFilter').onchange = () => { connectLiveWS($('#liveCamFilter').value); loadLive(); };
$('#inferForm').onsubmit = async (e) => {
  e.preventDefault();
  const f = $('#inferFile').files[0];
  if (!f) return toast('Pick a video file first', 'err');
  const btn = $('#inferBtn'), status = $('#inferStatus'), out = $('#inferOut');
  btn.disabled = true;
  status.innerHTML = '<span class="kbd">RUNNING</span> model is processing — request stays open, keep this tab alive…';
  out.innerHTML = '<div class="skel" style="min-height:120px"></div>';
  try {
    const fd = new FormData();
    fd.append('file', f);
    fd.append('camera_id', $('#inferCam').value || '1');
    fd.append('frame_skip', $('#inferSkip').value || '2');
    fd.append('max_frames', $('#inferMax').value || '1500');
    fd.append('low_merge', $('#inferLowMerge').checked ? 'true' : 'false');
    const res = await fetch('/api/infer/video', { method: 'POST', body: fd,
      headers: api.token ? { Authorization: 'Bearer ' + api.token } : {} });
    if (res.status === 401) { logout(); throw new Error('Session expired — sign in again'); }
    if (!res.ok) throw new Error((await res.text()).slice(0, 200));
    const s = await res.json();
    const types = Object.entries(s.by_type || {}).map(([k, v]) => `${k}: ${v}`).join(' · ') || 'none';
    status.innerHTML = `<span class="kbd">DONE</span> ${s.frames_processed} frames → <b>${s.violation_rows}</b> rows (${types}) in ${s.elapsed_s}s`;
    out.innerHTML = `${s.annotated_url ? `<figure><video src="${s.annotated_url}" controls class="w-full rounded-xl border border-white/10"></video><figcaption class="text-[11px] text-slate-500 mt-1">annotated output · cam ${s.camera_id}</figcaption></figure>` : '<div class="empty-state">no annotated video</div>'}
      <p class="text-xs text-slate-400 mt-2">Row ids: ${(s.violations || []).slice(0, 20).map(v => '#' + v.id).join(', ') || '—'}${(s.violations || []).length > 20 ? ' …' : ''}</p>`;
    toast(`Ingested ${s.violation_rows} rows (cam ${s.camera_id})`, 'ok');
    load({ silent: true });
  } catch (err) {
    status.innerHTML = '';
    out.innerHTML = `<div class="empty-state">${err.message}</div>`;
    toast(err.message.slice(0, 120), 'err');
  } finally { btn.disabled = false; }
};
document.addEventListener('keydown', (e) => {
  if (e.key === '/' && document.activeElement.tagName !== 'INPUT') { e.preventDefault(); go('search'); $('#fPlate').focus(); }
  if (e.key === 'Escape') closeModal();
  if ((e.key === 'r' || e.key === 'R') && document.activeElement.tagName !== 'INPUT') load({});
});
function startPoll() { clearInterval(state.poll); state.poll = setInterval(() => { if (state.live && state.page === 'live' && !document.hidden && !state.wsOk) loadLive(); }, 8000); }

/* ── P2: citizen + watchlist ── */
async function loadCitizen() {
  try {
    const rows = await get('/api/citizen/reports');
    $('#citizenList').innerHTML = rows.length ? rows.map(r => `<div class="card p-3.5 text-sm"><p class="font-bold text-white font-mono">${r.plate_text}</p><p class="text-xs text-slate-400">#${r.id} · ${r.location || '—'} · ${r.status} · ${(r.ts || '').slice(0, 16).replace('T', ' ')}</p></div>`).join('') : '<div class="empty-state">No citizen reports yet.</div>';
  } catch (e) { $('#citizenList').innerHTML = `<div class="empty-state">${e.message}</div>`; }
}
async function loadWatch() {
  try {
    const rows = await get('/api/watchlist');
    $('#watchList').innerHTML = rows.length ? rows.map(w => `<div class="card p-3 text-sm flex gap-2 items-center"><span class="font-mono font-bold text-white">${w.plate_text}</span><span class="text-xs text-slate-400">${w.note || ''}</span><button class="btn-ghost !py-1 !px-2 text-xs ml-auto" data-unwatch="${w.id}">Remove</button></div>`).join('') : '<div class="empty-state">Watchlist empty.</div>';
    $$('[data-unwatch]').forEach(b => b.onclick = async () => { await req('/api/watchlist/' + b.dataset.unwatch, { method: 'DELETE' }); toast('Removed', 'ok'); loadWatch(); });
  } catch (e) { $('#watchList').innerHTML = `<div class="empty-state">${e.message}</div>`; }
}
$('#citizenForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  try {
    const fd = new FormData();
    fd.append('plate_text', $('#cPlate').value);
    fd.append('location', $('#cLoc').value);
    if ($('#cFile').files[0]) fd.append('file', $('#cFile').files[0]);
    const res = await fetch('/api/citizen/report', { method: 'POST', body: fd, headers: api.token ? { Authorization: 'Bearer ' + api.token } : {} });
    if (!res.ok) throw new Error(await res.text());
    toast('Report submitted', 'ok'); e.target.reset(); loadCitizen();
  } catch (err) { toast(err.message.slice(0, 120), 'err'); }
});
$('#watchForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  try { await post(`/api/watchlist?plate_text=${encodeURIComponent($('#wPlate').value)}&note=${encodeURIComponent($('#wNote').value)}`, {}); toast('Watchlist added', 'ok'); e.target.reset(); loadWatch(); }
  catch (err) { toast(err.message.slice(0, 120), 'err'); }
});
$('#reidForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  try {
    const r = await get('/api/reid/trail?plate=' + encodeURIComponent($('#reidPlate').value));
    $('#reidOut').innerHTML = r.trail.length ? r.trail.map(t => `#${t.id} cam ${t.camera_id} · ${(t.ts || '').slice(0, 16).replace('T', ' ')} · ${t.violation_type}`).join('<br>') : 'No sightings.';
  } catch (err) { $('#reidOut').textContent = err.message; }
});

/* ── boot ── */
renderNav();
if (api.token) { $('#loginGate').style.display = 'none'; load({ silent: true }); startPoll(); }
else setConn(null, 'Sign in required');
