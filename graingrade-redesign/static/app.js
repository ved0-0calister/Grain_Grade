// All user data is written with textContent (never innerHTML), so names can't run as code.
const CATS = ['whole','broken','chalky','discolored','foreign'];
const COINS = [['10',27,''],['20',27,''],['5',25,'coin_new'],['5',23,'coin_old'],['2',23,'coin_new'],['2',25,'coin_old'],['1',20,'coin_new'],['1',22,'coin_old']];

const store = {
  get(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};
const state = {
  lang: store.get('lang', navigator.language.startsWith('hi') ? 'hi' : 'en'),
  view: 'grade', config: null,
  grain: store.get('grain', 'other'), coin: store.get('coin', '0'), customMm: 27,
  separation: 0.5, minArea: '',
  photo: null, photoUrl: null, result: null, error: null, busy: false,
  varName: '', varBase: 'other', varPhoto: null, varMsg: null,
};

const t = (key, vars = {}) => (STRINGS[state.lang][key] ?? key).replace(/\{(\w+)\}/g, (_, k) => vars[k]);

function h(tag, props = {}, ...kids) {
  const node = document.createElementNS(tag === 'svg' || props.svg ? 'http://www.w3.org/2000/svg' : 'http://www.w3.org/1999/xhtml', tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'svg' || v === undefined || v === null || v === false) continue;
    if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  node.append(...kids.flat(Infinity).filter(x => x !== null && x !== undefined && x !== false));
  return node;
}

async function api(url, options) {
  let res;
  try { res = await fetch(url, options); } catch { throw 'network'; }
  const data = await res.json().catch(() => null);
  if (!res.ok) throw typeof data?.detail === 'string' && STRINGS.en['e_' + data.detail] ? data.detail : 'generic';
  return data;
}

const grainName = id => {
  const g = state.config.grains.find(x => x.id === id);
  return g ? g[state.lang] : id === 'other' ? t('other') : id;
};
const coinMm = () => state.coin === 'custom' ? state.customMm : COINS[state.coin][1];

function select(value, onchange, children) {
  const el = h('select', { onchange: e => onchange(e.target.value) }, children);
  el.value = value;
  if (el.selectedIndex < 0) { el.selectedIndex = 0; onchange(el.value); }
  return el;
}
const builtinOptions = () => state.config.grains.map(g => h('option', { value: g.id }, g[state.lang]));

function coinField() {
  return [
    h('label', {}, t('coin'), select(state.coin, v => { state.coin = v; store.set('coin', v); render(); }, [
      ...COINS.map(([rs, mm, age], i) => h('option', { value: String(i) }, `₹${rs}${age ? ', ' + t(age) : ''} (${mm} mm)`)),
      h('option', { value: 'custom' }, t('coin_custom')),
    ])),
    state.coin === 'custom' && h('label', {}, t('coin_mm'), h('input', { type: 'number', min: 10, max: 50, step: 0.1, value: state.customMm, oninput: e => state.customMm = e.target.value })),
  ];
}

function photoField(file, onpick) {
  return h('label', { class: 'btn photo-in' }, file ? t('retake_photo') : t('take'),
    h('input', { type: 'file', accept: 'image/*', capture: 'environment', onchange: e => e.target.files[0] && onpick(e.target.files[0]) }));
}

function setPhoto(file) {
  if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
  state.photo = file; state.photoUrl = file && URL.createObjectURL(file);
  state.result = null; state.error = null;
  render();
}

// ---------- webcam (only offered where the browser allows it: localhost or https) ----------
let stream = null;
function stopCamera() { stream?.getTracks().forEach(tr => tr.stop()); stream = null; document.getElementById('cam')?.remove(); }
async function openCamera(host) {
  stopCamera();
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } } }); }
  catch { state.error = 'camera'; return render(); }
  const video = h('video', { autoplay: true, playsinline: true });
  video.srcObject = stream;
  host.append(h('div', { id: 'cam' }, video,
    h('button', { class: 'btn primary', type: 'button', onclick: () => {
      if (!video.videoWidth) return;
      const c = h('canvas', { width: video.videoWidth, height: video.videoHeight });
      c.getContext('2d').drawImage(video, 0, 0);
      c.toBlob(b => { stopCamera(); setPhoto(new File([b], 'webcam.jpg', { type: 'image/jpeg' })); }, 'image/jpeg', 0.92);
    } }, t('capture')),
    h('button', { class: 'btn', type: 'button', onclick: stopCamera }, t('cancel'))));
}

async function grade() {
  if (!state.photo) return;
  const form = new FormData();
  form.append('file', state.photo);
  form.append('grain', state.grain);
  form.append('coin_mm', coinMm());
  form.append('separation', state.separation);
  if (state.minArea) form.append('min_area', state.minArea);
  state.busy = true; state.error = null; state.result = null; render();
  try { state.result = await api('/api/analyze', { method: 'POST', body: form }); }
  catch (code) { state.error = code; }
  state.busy = false; render();
  document.getElementById('result')?.scrollIntoView({ block: 'start' });
}

function gradeView() {
  const saved = state.config.varieties;
  const webcamHost = h('div');
  const desktopCam = window.isSecureContext && navigator.mediaDevices && matchMedia('(pointer: fine)').matches;
  return h('div', { class: 'grid' },
    h('section', { class: 'sheet' },
      h('h1', {}, t('grade_title')),
      h('label', {}, t('grain'), select(state.grain, v => { state.grain = v; store.set('grain', v); state.result = null; render(); }, [
        h('option', { value: 'other' }, t('other')),
        saved.length > 0 && h('optgroup', { label: t('saved_group') }, saved.map(v => h('option', { value: 'saved:' + v.name }, v.name))),
        h('optgroup', { label: t('builtin_group') }, builtinOptions()),
      ])),
      coinField(),
      state.photoUrl && h('img', { class: 'preview', src: state.photoUrl, alt: '' }),
      photoField(state.photo, setPhoto),
      desktopCam && h('button', { class: 'btn', type: 'button', onclick: () => openCamera(webcamHost) }, t('webcam')),
      webcamHost,
      h('button', { class: 'btn primary', type: 'button', disabled: !state.photo || state.busy, onclick: grade }, state.busy ? t('running') : t('run')),
      state.error && h('p', { class: 'error', role: 'alert' }, t('e_' + state.error)),
      h('details', {}, h('summary', {}, t('tips')), h('ul', {}, [1,2,3,4].map(i => h('li', {}, t('tip' + i))))),
      h('details', {}, h('summary', {}, t('advanced')),
        h('label', {}, t('separation'), h('input', { type: 'range', min: 0.25, max: 0.75, step: 0.05, value: state.separation, style: 'width:100%', oninput: e => state.separation = e.target.value })),
        h('p', { class: 'note' }, t('sep_help')),
        h('label', {}, t('min_area'), h('input', { type: 'number', min: 0.1, max: 50, step: 0.1, placeholder: t('auto'), value: state.minArea, oninput: e => state.minArea = e.target.value }))),
    ),
    h('section', { id: 'result', 'aria-live': 'polite' }, state.result ? resultView(state.result) : h('div', { class: 'sheet empty' },
      h('img', { src: '/static/art/guide.svg', alt: '', width: 320, height: 210 }),
      h('ol', { class: 'steps' }, [1,2,3].map(i => h('li', {}, t('step' + i)))),
      h('p', {}, t('empty')))),
  );
}

function resultView(r) {
  const s = r.stats, m = r.mixing;
  const sorted = [...r.grains].sort((a, b) => CATS.indexOf(a.category) - CATS.indexOf(b.category));
  return h('div', { class: 'sheet' },
    h('div', { class: 'stamp ' + r.verdict }, t(r.verdict)),
    r.reasons.length
      ? h('ul', { class: 'reasons' }, r.reasons.map(x => h('li', { class: x.severity || 'check' }, t('r_' + x.code, x))))
      : h('p', {}, t('all_ok')),
    h('div', { class: 'tray', 'aria-hidden': 'true' }, sorted.map(g => h('span', { class: 'seed ' + g.category }))),
    h('table', {},
      h('thead', {}, h('tr', {}, h('th', {}, t('type')), h('th', { class: 'num' }, t('count')), h('th', { class: 'num' }, t('share')))),
      h('tbody', {}, CATS.map(c => h('tr', {},
        h('td', {}, h('span', { class: 'dot', style: `background:var(--${c})` }), t(c)),
        h('td', { class: 'num' }, s[c + '_pct'] === null ? '–' : s.counts[c]),
        h('td', { class: 'num' }, s[c + '_pct'] === null ? t('not_checked') : s[c + '_pct'] + '%'))),
        h('tr', {}, h('th', {}, t('total')), h('th', { class: 'num' }, s.total), h('th', {})))),
    h('p', { style: 'margin-top:12px' }, t('mix_' + m.status, { ...m, a: m.shares?.[0], b: m.shares?.[1] })),
    h('h2', {}, t('marked')),
    h('img', { class: 'marked', src: r.photo, alt: t('marked') }),
    h('p', { class: 'note' }, `${t('sample_id')}: ${r.photo_hash}`),
    h('details', {}, h('summary', {}, t('details')),
      h('h2', {}, t('chart')), scatter(r.grains),
      h('div', { class: 'scroll' }, h('table', {},
        h('thead', {}, h('tr', {}, ['#', t('type'), t('length'), t('width'), t('ratio'), t('area')].map(x => h('th', {}, x)))),
        h('tbody', {}, r.grains.map(g => h('tr', {}, [g.id, t(g.category), g.length_mm, g.width_mm, g.lw_ratio, g.area_mm2].map(x => h('td', {}, x))))))),
      h('button', { class: 'btn', type: 'button', style: 'margin-top:10px', onclick: () => downloadGrains(r) }, t('dl_grains'))),
    h('button', { class: 'btn primary', type: 'button', style: 'margin-top:14px', onclick: () => { setPhoto(null); scrollTo(0, 0); } }, t('next')),
  );
}

function scatter(grains) {
  const W = 400, H = 260, pad = 40;
  const range = key => { const v = grains.map(g => g[key]); const lo = Math.min(...v), hi = Math.max(...v), m = (hi - lo) * 0.1 || 0.5; return [lo - m, hi + m]; };
  const [x0, x1] = range('width_mm'), [y0, y1] = range('length_mm');
  const x = v => pad + (v - x0) / (x1 - x0) * (W - pad - 10), y = v => H - pad - (v - y0) / (y1 - y0) * (H - pad - 10);
  const text = (tx, ty, s, extra = {}) => h('text', { svg: true, x: tx, y: ty, 'font-size': 12, fill: 'currentColor', ...extra }, s);
  return h('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': t('chart') },
    h('path', { svg: true, d: `M${pad} 10V${H - pad}H${W - 10}`, fill: 'none', stroke: '#8d97b0' }),
    grains.map(g => h('circle', { svg: true, cx: x(g.width_mm), cy: y(g.length_mm), r: 4, fill: `var(--${g.category})`, opacity: .8 })),
    text(pad, H - pad + 15, x0.toFixed(1)), text(W - 10, H - pad + 15, x1.toFixed(1), { 'text-anchor': 'end' }),
    text(pad - 6, H - pad, y0.toFixed(1), { 'text-anchor': 'end' }), text(pad - 6, 18, y1.toFixed(1), { 'text-anchor': 'end' }),
    text(W / 2, H - 6, t('width'), { 'text-anchor': 'middle' }),
    text(12, H / 2, t('length'), { 'text-anchor': 'middle', transform: `rotate(-90 12 ${H / 2})` }));
}

function downloadGrains(r) {
  const cols = ['id', 'category', 'length_mm', 'width_mm', 'lw_ratio', 'area_mm2'];
  const csv = [cols.join(','), ...r.grains.map(g => cols.map(c => g[c]).join(','))].join('\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  h('a', { href: url, download: `grains_${r.photo_hash}.csv` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------- varieties ----------
async function saveVariety(event) {
  event.preventDefault();
  if (!state.varPhoto) { state.varMsg = { error: 'no_photo' }; return render(); }
  const form = new FormData();
  form.append('file', state.varPhoto);
  form.append('name', state.varName);
  form.append('base', state.varBase);
  form.append('coin_mm', coinMm());
  form.append('separation', state.separation);
  state.busy = true; state.varMsg = null; render();
  try {
    state.varMsg = { ok: await api('/api/varieties', { method: 'POST', body: form }) };
    state.config = await api('/api/config');
    state.varPhoto = null;
  } catch (code) { state.varMsg = { error: code }; }
  state.busy = false; render();
}

async function removeVariety(name) {
  if (!confirm(t('confirm_remove', { name }))) return;
  try {
    await api('/api/varieties/' + encodeURIComponent(name), { method: 'DELETE' });
    if (state.grain === 'saved:' + name) state.grain = 'other';
    state.config = await api('/api/config');
  } catch (code) { state.varMsg = { error: code }; }
  render();
}

function varietiesView() {
  const msg = state.varMsg, list = state.config.varieties;
  return h('div', { class: 'grid' },
    h('form', { class: 'sheet', onsubmit: saveVariety },
      h('h1', {}, t('var_title')), h('p', {}, t('var_intro')),
      h('label', {}, t('var_name'), h('input', { type: 'text', required: true, maxlength: 40, value: state.varName, oninput: e => state.varName = e.target.value })),
      h('label', {}, t('var_base'), select(state.varBase, v => state.varBase = v, [h('option', { value: 'other' }, t('other')), builtinOptions()])),
      coinField(),
      photoField(state.varPhoto, f => { state.varPhoto = f; state.varMsg = null; render(); }),
      state.varPhoto && h('p', { class: 'note' }, state.varPhoto.name),
      h('button', { class: 'btn primary', disabled: state.busy }, state.busy ? t('saving') : t('save')),
      msg?.ok && h('p', { role: 'status' }, t('saved_ok', msg.ok)),
      msg?.error && h('p', { class: 'error', role: 'alert' }, t('e_' + msg.error))),
    h('section', { class: 'sheet' },
      list.length ? list.map(v => h('div', { class: 'row' },
        h('div', {}, h('strong', {}, v.name), h('div', { class: 'note' }, grainName(v.base || 'other')),
          h('div', { class: 'note' }, t('var_info', { n: v.samples, l: v.length.toFixed(2), w: v.width.toFixed(2) }))),
        h('button', { type: 'button', onclick: () => removeVariety(v.name) }, t('remove'))))
      : h('div', { class: 'empty' }, h('img', { src: '/static/art/sheaf.svg', alt: '', width: 120, height: 112 }), h('p', {}, t('var_empty')))));
}

// ---------- history ----------
function historyView() {
  const host = h('section', { class: 'sheet' }, h('h1', {}, t('hist_title')));
  api('/api/history').then(rows => {
    if (!rows.length) return host.append(h('div', { class: 'empty' }, h('img', { src: '/static/art/sheaf.svg', alt: '', width: 120, height: 112 }), h('p', {}, t('hist_empty'))));
    host.append(h('a', { class: 'btn', href: '/api/history.csv' }, t('dl_history')), ...rows.map(r => h('div', { class: 'row' },
      h('div', {}, h('strong', {}, grainName(r.grain_name)),
        h('div', { class: 'note' }, t('hist_line', { total: r.total_grains, broken: r.broken_pct, foreign: r.foreign_pct })),
        h('div', { class: 'note' }, `${r.created_at} · ${r.photo_hash}`)),
      h('span', { class: 'badge ' + (r.verdict || '') }, r.verdict ? t(r.verdict) : '–'))));
  }).catch(code => host.append(h('p', { class: 'error' }, t('e_' + code))));
  return host;
}

function render() {
  stopCamera();
  document.documentElement.lang = state.lang;
  document.querySelectorAll('[data-t]').forEach(n => n.textContent = t(n.dataset.t));
  document.querySelectorAll('[data-lang]').forEach(n => n.setAttribute('aria-pressed', n.dataset.lang === state.lang));
  document.querySelectorAll('[data-view]').forEach(n => n.toggleAttribute('aria-current', false) || (n.dataset.view === state.view && n.setAttribute('aria-current', 'page')));
  if (!state.config) return;
  const views = { grade: gradeView, varieties: varietiesView, history: historyView };
  document.getElementById('main').replaceChildren(views[state.view]());
}

document.querySelectorAll('[data-lang]').forEach(b => b.addEventListener('click', () => { state.lang = b.dataset.lang; store.set('lang', state.lang); render(); }));
document.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => { state.view = b.dataset.view; render(); }));
render();
api('/api/config').then(c => { state.config = c; render(); })
  .catch(code => document.getElementById('main').replaceChildren(h('p', { class: 'error' }, t('e_' + code))));
