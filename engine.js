'use strict';
/* ML Lab engine: shell, router, stage API, shared ML helpers. */

/* ---------- basics ---------- */
const $ = (s, r = document) => r.querySelector(s);
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const k in (attrs || {})) { if (k === 'class') e.className = attrs[k]; else if (k === 'html') e.innerHTML = attrs[k]; else if (k.startsWith('on')) e.addEventListener(k.slice(2), attrs[k]); else e.setAttribute(k, attrs[k]); }
  for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid instanceof Node ? kid : document.createTextNode(kid));
  return e;
}
const store = { get(k, d) { try { const v = JSON.parse(localStorage.getItem('mlab.' + k)); return v == null ? d : v; } catch (e) { return d; } }, set(k, v) { try { localStorage.setItem('mlab.' + k, JSON.stringify(v)); } catch (e) { } } };
function mulberry(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
let R = mulberry(Date.now() & 0xffff);
const reseed = s => { R = mulberry(s); };
const gauss = () => { let u = 0; while (!u) u = R(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * R()); };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const sigm = z => 1 / (1 + Math.exp(-clamp(z, -30, 30)));
const fx = (v, d = 3) => (Math.abs(v) < 1e-9 ? 0 : v).toFixed(d);
const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);
const K0 = '#3b82f6', K1 = '#a3e635', KC = ['#3b82f6', '#a3e635', '#22d3ee', '#c084fc', '#fbbf24', '#f472b6', '#34d399', '#94a3b8'];
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const hex = c => [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)];
const probCol = p => { const a = hex(K0), b = hex(K1), w = clamp(p, 0, 1); return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w, 35 + Math.abs(w - .5) * 2 * 140]; };

let pal = {};
function readPal() { const s = getComputedStyle(document.body), g = n => s.getPropertyValue(n).trim(); pal = { bg: g('--stage'), box: g('--box'), grid: g('--grid'), text: g('--text'), mut: g('--mut'), acc: g('--acc'), line: g('--line') }; }

/* ---------- datasets in [-1,1]^2, l in {0,1} ---------- */
const DATA = {
  gaussian(n, sd = .17) { return Array.from({ length: n }, (_, i) => { const l = i % 2, c = l ? .42 : -.42; return { x: c + gauss() * sd, y: c + gauss() * sd, l }; }); },
  circle(n, noise = .05) { return Array.from({ length: n }, (_, i) => { const l = i % 2, a = R() * 6.283, r = l ? R() * .35 : .62 + R() * .28; return { x: r * Math.cos(a) + gauss() * noise, y: r * Math.sin(a) + gauss() * noise, l }; }); },
  xor(n, noise = .05) { return Array.from({ length: n }, () => { const x = R() * 1.7 - .85, y = R() * 1.7 - .85; return { x: x + gauss() * noise, y: y + gauss() * noise, l: x * y > 0 ? 1 : 0 }; }); },
  spiral(n, noise = .03) { return Array.from({ length: n }, (_, i) => { const l = i % 2, t = R(), r = t * .9, a = t * 9 + l * Math.PI; return { x: r * Math.cos(a) + gauss() * noise, y: r * Math.sin(a) + gauss() * noise, l }; }); },
  moons(n, noise = .06) { return Array.from({ length: n }, (_, i) => { const l = i % 2, t = R() * Math.PI, x = l ? 1 - Math.cos(t) : Math.cos(t), y = l ? .5 - Math.sin(t) : Math.sin(t); return { x: (x - .5) / 1.8 + gauss() * noise, y: (y - .25) / .9 + gauss() * noise, l }; }); },
  blobs(k, per, sd = .12) { const p = [], cs = []; for (let c = 0; c < k; c++) { const a = c / k * 6.283 + .6; cs.push([Math.cos(a) * .55 + gauss() * .06, Math.sin(a) * .55 + gauss() * .06]); } for (let c = 0; c < k; c++) for (let i = 0; i < per; i++) p.push({ x: cs[c][0] + gauss() * sd, y: cs[c][1] + gauss() * sd, l: c }); return p; },
  /* 1D regression: y = f(x)+noise, x in [-1,1] */
  curve(n, f, noise = .12) { return Array.from({ length: n }, () => { const x = R() * 2 - 1; return { x, y: f(x) + gauss() * noise }; }); }
};

/* ---------- small linear algebra ---------- */
function solve(A, b) { // gaussian elimination with partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < n; i++) { let p = i; for (let j = i + 1; j < n; j++) if (Math.abs(M[j][i]) > Math.abs(M[p][i])) p = j;[M[i], M[p]] = [M[p], M[i]]; const d = M[i][i] || 1e-12; for (let j = i; j <= n; j++) M[i][j] /= d; for (let k = 0; k < n; k++) if (k !== i) { const f = M[k][i]; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j]; } }
  return M.map(r => r[n]);
}
function polyFit(pts, deg, lam = 0) { const n = deg + 1, A = Array.from({ length: n }, () => new Array(n).fill(0)), b = new Array(n).fill(0); for (const p of pts) { const pw = Array.from({ length: n }, (_, i) => p.x ** i); for (let i = 0; i < n; i++) { b[i] += pw[i] * p.y; for (let j = 0; j < n; j++) A[i][j] += pw[i] * pw[j]; } } for (let i = 1; i < n; i++) A[i][i] += lam; A[0][0] += 1e-8; return solve(A, b); }
const polyEval = (w, x) => { let s = 0, p = 1; for (const c of w) { s += c * p; p *= x; } return s; };

/* ---------- decision tree (shared) ---------- */
function gini(ps) { if (!ps.length) return 0; const p = ps.filter(q => q.l === 1).length / ps.length; return 2 * p * (1 - p); }
function bestSplit(ps, axes = ['x', 'y']) {
  let best = null; const g0 = gini(ps);
  for (const ax of axes) { const s = ps.map(p => p[ax]).sort((a, b) => a - b); for (let i = 1; i < s.length; i++) { if (s[i] === s[i - 1]) continue; const t = (s[i] + s[i - 1]) / 2, L = ps.filter(p => p[ax] <= t), Rr = ps.filter(p => p[ax] > t); const g = (L.length * gini(L) + Rr.length * gini(Rr)) / ps.length; if (!best || g < best.g) best = { ax, t, g, gain: g0 - g }; } }
  return best;
}
function growTree(ps, maxDepth, axesFn) {
  const node = { n: ps.length, p1: ps.filter(q => q.l === 1).length / (ps.length || 1), g: gini(ps) };
  if (maxDepth === 0 || node.g < 1e-9 || ps.length < 2) return node;
  const sp = bestSplit(ps, axesFn ? axesFn() : undefined); if (!sp || sp.gain <= 1e-9) return node;
  node.ax = sp.ax; node.t = sp.t; node.L = growTree(ps.filter(p => p[sp.ax] <= sp.t), maxDepth - 1, axesFn); node.R = growTree(ps.filter(p => p[sp.ax] > sp.t), maxDepth - 1, axesFn); return node;
}
const treeP = (nd, x, y) => { while (nd.L) nd = (nd.ax === 'x' ? x : y) <= nd.t ? nd.L : nd.R; return nd.p1; };

/* ---------- tiny neural net ---------- */
const ACTS = { tanh: { f: Math.tanh, d: a => 1 - a * a }, relu: { f: z => z > 0 ? z : 0, d: a => a > 0 ? 1 : 0 }, sigmoid: { f: sigm, d: a => a * (1 - a) }, linear: { f: z => z, d: () => 1 } };
class Net {
  constructor(sizes, act) { this.sizes = sizes; this.act = ACTS[act]; this.W = []; this.B = []; for (let l = 1; l < sizes.length; l++) { const s = Math.sqrt(2 / (sizes[l - 1] + sizes[l])) * 1.4; this.W.push(Array.from({ length: sizes[l] }, () => Array.from({ length: sizes[l - 1] }, () => gauss() * s))); this.B.push(new Array(sizes[l]).fill(0)); } }
  forward(x) { this.A = [x]; let a = x; const L = this.W.length; for (let l = 0; l < L; l++) { const o = this.W[l].map((row, j) => { let s = this.B[l][j]; for (let i = 0; i < row.length; i++) s += row[i] * a[i]; return l === L - 1 ? sigm(s) : this.act.f(s); }); this.A.push(o); a = o; } return a[0]; }
  train(x, y, lr) { this.forward(x); const L = this.W.length; let d = [this.A[L][0] - y]; for (let l = L - 1; l >= 0; l--) { const prev = this.A[l], nd = new Array(prev.length).fill(0); for (let j = 0; j < d.length; j++) { const row = this.W[l][j]; for (let i = 0; i < row.length; i++) { nd[i] += row[i] * d[j]; row[i] -= lr * d[j] * prev[i]; } this.B[l][j] -= lr * d[j]; } if (l > 0) d = nd.map((v, i) => v * this.act.d(prev[i])); } }
}

/* ---------- canvas helpers ---------- */
class Cv {
  constructor(parent, aspect = 1.6) { this.el = h('canvas', { class: 'cv' }); this.el.style.aspectRatio = String(aspect); parent.append(this.el); this.g = this.el.getContext('2d'); this.w = 100; this.h = 60; this.fit(); this.ro = new ResizeObserver(() => this.fit()); this.ro.observe(this.el); this._off = {}; }
  fit() { const r = this.el.getBoundingClientRect(); if (!r.width) return; const d = devicePixelRatio || 1; this.w = r.width; this.h = r.height; this.el.width = Math.round(r.width * d); this.el.height = Math.round(r.height * d); this.g.setTransform(d, 0, 0, d, 0, 0); }
  clear() { this.g.fillStyle = pal.bg; this.g.fillRect(0, 0, this.w, this.h); }
  axes(x, y, w, hh, d) { return new Axes(this, x, y, w, hh, d); }
  off(N) { if (!this._off[N]) { const c = document.createElement('canvas'); c.width = c.height = N; this._off[N] = c; } return this._off[N]; }
  pt(e) { const r = this.el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  on(type, fn) { this.el.addEventListener('pointer' + type, e => fn(...this.pt(e), e)); }
  text(s, x, y, o = {}) { const g = this.g; g.fillStyle = o.col || pal.mut; g.font = (o.weight || 500) + ' ' + (o.size || 12) + 'px system-ui,sans-serif'; g.textAlign = o.align || 'left'; g.textBaseline = o.base || 'alphabetic'; g.fillText(s, x, y); }
  /* 4-corner "pill" label */
  pill(s, x, y, col, o = {}) { const g = this.g; g.font = '600 12px system-ui'; const w = g.measureText(s).width + 16; g.fillStyle = col; g.beginPath(); g.roundRect(x - (o.center ? w / 2 : 0), y - 11, w, 22, 8); g.fill(); g.fillStyle = o.fg || '#fff'; g.textAlign = o.center ? 'center' : 'left'; g.textBaseline = 'middle'; g.fillText(s, x + (o.center ? 0 : 8), y + 1); }
}
class Axes {
  constructor(cv, x, y, w, hh, d) { this.cv = cv; this.g = cv.g; this.x = x; this.y = y; this.w = w; this.h = hh; this.d = Object.assign({ x0: -1, x1: 1, y0: -1, y1: 1 }, d); }
  X(v) { return this.x + (v - this.d.x0) / (this.d.x1 - this.d.x0) * this.w; }
  Y(v) { return this.y + this.h - (v - this.d.y0) / (this.d.y1 - this.d.y0) * this.h; }
  ix(px) { return this.d.x0 + (px - this.x) / this.w * (this.d.x1 - this.d.x0); }
  iy(py) { return this.d.y0 + (this.y + this.h - py) / this.h * (this.d.y1 - this.d.y0); }
  inside(px, py) { return px >= this.x && px <= this.x + this.w && py >= this.y && py <= this.y + this.h; }
  begin(opt = {}) { const g = this.g; g.save(); g.fillStyle = pal.box; g.fillRect(this.x, this.y, this.w, this.h); g.beginPath(); g.rect(this.x, this.y, this.w, this.h); g.clip(); if (opt.grid !== false) { g.strokeStyle = pal.grid; g.lineWidth = 1; g.beginPath(); const nx = opt.nx || 8, ny = opt.ny || 8; for (let i = 0; i <= nx; i++) { const X = this.x + i / nx * this.w; g.moveTo(X, this.y); g.lineTo(X, this.y + this.h); } for (let i = 0; i <= ny; i++) { const Y = this.y + i / ny * this.h; g.moveTo(this.x, Y); g.lineTo(this.x + this.w, Y); } g.stroke(); } return this; }
  end(title) { const g = this.g; g.restore(); g.strokeStyle = pal.line; g.lineWidth = 1; g.strokeRect(this.x + .5, this.y + .5, this.w - 1, this.h - 1); if (title) this.cv.text(title, this.x + 8, this.y + 16, { size: 11, weight: 700 }); return this; }
  dot(x, y, col, r = 5, ring) { const g = this.g; g.beginPath(); g.arc(this.X(x), this.Y(y), r, 0, 6.283); g.fillStyle = col; g.fill(); if (ring) { g.lineWidth = 1.6; g.strokeStyle = ring; g.stroke(); } }
  line(x1, y1, x2, y2, col, w = 1.5, dash) { const g = this.g; g.beginPath(); g.setLineDash(dash || []); g.moveTo(this.X(x1), this.Y(y1)); g.lineTo(this.X(x2), this.Y(y2)); g.strokeStyle = col; g.lineWidth = w; g.stroke(); g.setLineDash([]); }
  poly(pts, col, w = 2, dash) { const g = this.g; g.beginPath(); g.setLineDash(dash || []); pts.forEach((p, i) => i ? g.lineTo(this.X(p[0]), this.Y(p[1])) : g.moveTo(this.X(p[0]), this.Y(p[1]))); g.strokeStyle = col; g.lineWidth = w; g.stroke(); g.setLineDash([]); }
  rect(x0, y0, x1, y1, fill, stroke) { const g = this.g, a = this.X(x0), b = this.Y(y1), w = this.X(x1) - a, hh = this.Y(y0) - b; if (fill) { g.fillStyle = fill; g.fillRect(a, b, w, hh); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = 1.5; g.strokeRect(a, b, w, hh); } }
  circle(x, y, rpx, col, w = 1.5, dash, fill) { const g = this.g; g.beginPath(); g.setLineDash(dash || []); g.arc(this.X(x), this.Y(y), rpx, 0, 6.283); if (fill) { g.fillStyle = fill; g.fill(); } if (col) { g.strokeStyle = col; g.lineWidth = w; g.stroke(); } g.setLineDash([]); }
  heat(f, N = 36) { const o = this.cv.off(N), gg = o.getContext('2d'), im = gg.createImageData(N, N); for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const x = this.d.x0 + (i + .5) / N * (this.d.x1 - this.d.x0), y = this.d.y1 - (j + .5) / N * (this.d.y1 - this.d.y0); im.data.set(f(x, y), (j * N + i) * 4); } gg.putImageData(im, 0, 0); this.g.imageSmoothingEnabled = true; this.g.drawImage(o, this.x, this.y, this.w, this.h); }
  text(s, x, y, o) { this.cv.text(s, this.X(x), this.Y(y), o); }
}

/* ---------- registry ---------- */
const MODULES = [
  { id: 'found', name: 'Foundations', color: '#22d3ee', desc: 'What ML is, how data looks, and the #1 problem: overfitting.' },
  { id: 'reg', name: 'Regression & Optimisation', color: '#3b82f6', desc: 'Fit models with gradient descent, regularise, predict probabilities.' },
  { id: 'cls', name: 'Classification', color: '#34d399', desc: 'Neighbours, probabilities, trees and margins.' },
  { id: 'ens', name: 'Ensembles', color: '#a3e635', desc: 'Many weak models beat one strong one.' },
  { id: 'unsup', name: 'Unsupervised Learning', color: '#60a5fa', desc: 'Find structure without labels: clusters and dimensions.' },
  { id: 'semi', name: 'Semi-Supervised Learning', color: '#2dd4bf', desc: 'A few labels plus lots of unlabelled data.' },
  { id: 'nn', name: 'Neural Networks', color: '#38bdf8', desc: 'Neurons, backpropagation and the playground.' },
  { id: 'eval', name: 'Evaluating Models', color: '#86efac', desc: 'Metrics, ROC and cross-validation.' },
  { id: 'rl', name: 'Reinforcement Learning', color: '#4ade80', desc: 'Learn by trial, error and reward.' }
];
const LESSONS = [];
const lesson = d => { d.mins = d.mins || 8; d.level = d.level || 'Beginner'; LESSONS.push(d); };
const byId = id => LESSONS.find(l => l.id === id);

/* ---------- shell ---------- */
let current = null; // current lesson runtime
const done = new Set(store.get('done', []));
const scores = store.get('scores', {});
const markDone = id => { if (!done.has(id)) { done.add(id); store.set('done', [...done]); refreshSide(); } };
const allQ = def => [...(def.quiz || []), ...(TESTS[def.id] || [])];
const allPassed = () => LESSONS.every(l => done.has(l.id));
const modOpen = new Set(store.get('open', ['found']));

function shell() {
  document.body.classList.toggle('light', store.get('theme', 'dark') === 'light'); readPal();
  const root = $('#root'); root.innerHTML = '';
  const inp = h('input', { placeholder: 'Search lessons & concepts…', oninput: () => doSearch(inp.value) }), res = h('div', { class: 'res' }); res.style.display = 'none';
  document.addEventListener('click', e => { if (!e.target.closest('.search')) res.style.display = 'none'; });
  function doSearch(q) { q = q.trim().toLowerCase(); if (!q) { res.style.display = 'none'; return; } const m = LESSONS.filter(l => (l.title + ' ' + (l.keys || '') + ' ' + l.learn.join(' ')).toLowerCase().includes(q)).slice(0, 8); res.innerHTML = ''; res.style.display = 'block'; if (!m.length) res.append(h('a', null, 'No lessons match')); m.forEach(l => res.append(h('a', { href: '#/learn/' + l.id, onclick: () => { res.style.display = 'none'; inp.value = ''; } }, l.title, h('small', null, MODULES.find(x => x.id === l.mod).name)))); }
  root.append(h('div', { class: 'strip' }, '💻 Developed by ', h('b', null, 'Suhaib Ahmad'), '  ·  ML Lab: learn machine learning step by step'));
  root.append(h('header', { class: 'bar' },
    h('a', { class: 'logo', href: '#/' }, h('div', { class: 'mk' }, '◐'), 'ML ', h('i', null, 'Lab')),
    h('nav', { class: 'tabs' }, h('a', { href: '#/learn', 'data-t': 'learn' }, '📖 ', h('span', null, 'Learn')), h('a', { href: '#/cheatsheets', 'data-t': 'cheatsheets' }, '📄 ', h('span', null, 'Cheatsheets')), h('a', { href: '#/progress', 'data-t': 'progress' }, '📊 ', h('span', null, 'Progress')), h('a', { href: '#/certificate', 'data-t': 'certificate' }, '🎓 ', h('span', null, 'Certificate'))),
    h('div', { class: 'sp' }), h('div', { class: 'search' }, inp, res),
    h('button', { class: 'iconbtn', title: 'Toggle theme', onclick: () => { document.body.classList.toggle('light'); store.set('theme', document.body.classList.contains('light') ? 'light' : 'dark'); readPal(); } }, '◐')));
  root.append(h('div', { id: 'body' }));
}

function side() {
  const s = h('aside', { class: 'side' }); s.append(h('h5', null, 'Course', h('span', null, LESSONS.length + ' lessons')));
  MODULES.forEach((m, mi) => {
    const ls = LESSONS.filter(l => l.mod === m.id); if (!ls.length) return;
    const box = h('div', { class: 'mod' + (modOpen.has(m.id) ? ' open' : ''), 'data-m': m.id });
    box.append(h('button', { onclick: () => { box.classList.toggle('open'); box.classList.contains('open') ? modOpen.add(m.id) : modOpen.delete(m.id); store.set('open', [...modOpen]); } }, h('span', { class: 'car' }, '▶'), String(mi + 1).padStart(2, '0') + '. ' + m.name, h('span', { class: 'n' }, ls.filter(l => done.has(l.id)).length + '/' + ls.length)));
    const list = h('div', { class: 'ls' }); ls.forEach(l => list.append(h('a', { href: '#/learn/' + l.id, 'data-l': l.id, class: (current && current.def.id === l.id ? 'on ' : '') + (done.has(l.id) ? 'done' : '') }, h('span', { class: 'ck' }, done.has(l.id) ? '✓' : ''), l.title))); box.append(list); s.append(box);
  });
  s.append(h('div', { class: 'prog' }, h('div', { style: 'display:flex;justify-content:space-between' }, 'PROGRESS', h('span', null, done.size + ' / ' + LESSONS.length)), h('div', { class: 'bar' }, h('i', { style: 'width:' + (done.size / LESSONS.length * 100) + '%' }))));
  return s;
}
function refreshSide() { const old = $('aside.side'); if (!old) return; const keep = old.scrollTop, n = side(); old.replaceWith(n); n.scrollTop = keep; }

/* ---------- lesson runtime ---------- */
/* ---------- code snippets ---------- */
function pyHL(src) {
  const esc = src.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const re = /(#[^\n]*)|("[^"\n]*"|'[^'\n]*')|\b(import|from|as|def|return|for|in|if|else|elif|while|break|continue|lambda|not|and|or|is|None|True|False|with|class|pass)\b|\b(\d+\.?\d*(?:e-?\d+)?)\b|\b([A-Za-z_]\w*)(?=\()/g;
  return esc.replace(re, (m, c, st, kw, num, fn) => c ? '<i class="c">' + c + '</i>' : st ? '<i class="s">' + st + '</i>' : kw ? '<i class="k">' + kw + '</i>' : num ? '<i class="n">' + num + '</i>' : '<i class="f">' + fn + '</i>');
}
function codeCard(id) {
  const tabs = (typeof CODE !== 'undefined' && CODE[id]) || null;
  if (!tabs) return '';
  const pre = h('pre', { class: 'code' }), bar = h('div', { class: 'ctabs' });
  let cur = 0;
  const copy = h('button', { class: 'btn sm', onclick: () => { navigator.clipboard && navigator.clipboard.writeText(tabs[cur].c).then(() => { copy.textContent = '✓ Copied'; setTimeout(() => copy.textContent = '📋 Copy', 1400); }); } }, '📋 Copy');
  const btns = tabs.map((t, i) => h('button', { class: 'ctab' + (i ? '' : ' on'), onclick: () => sel(i) }, t.t));
  function sel(i) { cur = i; pre.innerHTML = pyHL(tabs[i].c); btns.forEach((b, k) => b.classList.toggle('on', k === i)); }
  btns.forEach(b => bar.append(b)); bar.append(copy); sel(0);
  return h('div', { class: 'card' }, h('h4', null, '💻 Code'), bar, pre, h('div', { class: 'chint' }, 'Run it yourself: pip install numpy scikit-learn matplotlib (PyTorch snippets also need torch)'));
}

function openLesson(id, stepIdx) {
  const def = byId(id); if (!def) return home();
  const body = $('#body'); body.className = ''; body.innerHTML = '';
  const mod = MODULES.find(m => m.id === def.mod); modOpen.add(def.mod);
  const rt = { def, i: 0, seen: new Set(), loops: [], timers: [], stops: [], hlLines: [], logCount: 0 };
  current = rt;
  body.append(side());
  const chips = h('div', { class: 'chips' }), holder = h('div'), controls = h('div', { class: 'controls' });
  const track = h('div', { class: 'track' }), stepCount = h('span');
  const center = h('main', { class: 'center' },
    h('div', { class: 'crumb' }, String(MODULES.indexOf(mod) + 1).padStart(2, '0') + '. ' + mod.name + '  /  Lesson ' + (LESSONS.filter(l => l.mod === def.mod).indexOf(def) + 1) + ' of ' + LESSONS.filter(l => l.mod === def.mod).length),
    h('div', { class: 'title-row' }, h('h1', null, def.title), h('div', { class: 'badges' }, h('span', { class: 'badge' }, '⏱ ' + def.mins + ' min'), h('span', { class: 'badge lv-' + def.level }, def.level), h('span', { class: 'badge' }, def.steps.length + ' steps'))),
    h('div', { class: 'stagecard' }, chips, holder, controls),
    h('div', { class: 'stepper' }, h('div', { class: 'hd' }, 'In this lesson', stepCount), track));
  body.append(center);
  /* right column */
  const stTag = h('span', { class: 'tag' }), stNo = h('span'), stTitle = h('div', { class: 'step-title' }), stBody = h('div', { class: 'step-body' });
  const back = h('button', { class: 'btn', onclick: () => go(rt.i - 1) }, '← Back'), next = h('button', { class: 'btn pri', onclick: () => rt.i === def.steps.length - 1 ? finish() : go(rt.i + 1) });
  const pseudo = h('div', { class: 'pseudo' }), logBox = h('div', { class: 'log' }), logCard = h('div', { class: 'card', style: 'display:none' }, h('h4', null, '📋 Iteration log'), logBox);
  const right = h('section', { class: 'rightcol' },
    h('div', { class: 'card' }, h('div', { class: 'step-top' }, stNo, stTag), stTitle, stBody, h('div', { class: 'nav' }, back, next), h('div', { class: 'keys' }, '← → step · R replay step')),
    def.pseudo ? h('div', { class: 'card' }, h('h4', null, '☰ Pseudocode'), pseudo) : '', codeCard(def.id), logCard);
  const learn = h('ul', { class: 'learn' }, def.learn.map(t => h('li', null, t)));
  const qn = allQ(def).length, best = scores[def.id], testBtn = h('button', { class: 'btn pri', onclick: () => openTest(def) }, done.has(def.id) ? 'Retake test' : 'Start test');
  right.append(h('div', { class: 'card' }, h('h4', null, '📝 Lesson test'), h('div', { class: 'tstat' }, qn + ' questions · pass mark 60% · ' + (best != null ? 'best score ' + best + '%' + (done.has(def.id) ? ' ✓ passed' : '') : 'not taken yet')), testBtn));
  right.append(h('div', { class: 'card' }, h('h4', null, "You'll learn"), learn));
  body.append(right);
  (def.pseudo || []).forEach((ln, n) => pseudo.append(h('div', { 'data-n': n + 1, html: ln.replace(/\b(for|while|if|else|repeat|until|return|end|do|then|and|or|in|each)\b/g, '<b>$1</b>') || ' ' })));
  def.steps.forEach((s, k) => track.append(h('div', { class: 'pt', onclick: () => go(k) }, h('i', null, String(k + 1)), h('span', null, s.short || s.title))));

  /* stage API */
  const S = {
    chips(list) { chips.innerHTML = ''; list.forEach(([k, v]) => chips.append(h('div', { class: 'chip' }, h('small', null, k), h('b', null, String(v))))); },
    canvas(aspect) { const c = new Cv(holder, aspect); rt.loops.push(() => c.ro.disconnect()); return c; },
    btn(label, fn, cls) { const b = h('button', { class: 'btn ' + (cls || ''), onclick: fn }, label); controls.append(b); return b; },
    slider(label, min, max, step, val, fn) { const o = h('output', null, String(val)), i = h('input', { type: 'range', min, max, step, value: val }); i.oninput = () => { o.textContent = i.value; fn(+i.value); }; controls.append(h('label', { class: 'ctl' }, label, i, o)); return { get: () => +i.value, set: v => { i.value = v; o.textContent = v; } }; },
    select(label, opts, val, fn) { const s = h('select', null, opts.map(o => h('option', { value: o }, o))); s.value = val; s.onchange = () => fn(s.value); controls.append(h('label', { class: 'ctl' }, label, s)); return s; },
    toggle(label, val, fn) { const i = h('input', { type: 'checkbox' }); i.checked = val; i.onchange = () => fn(i.checked); controls.append(h('label', { class: 'ctl chk' }, i, label)); return i; },
    loop(fn) { let on = true, id; const t = () => { if (!on) return; fn(); id = requestAnimationFrame(t); }; id = requestAnimationFrame(t); rt.loops.push(() => { on = false; cancelAnimationFrame(id); }); },
    /* iterate / auto-run / reset trio. iter() returns false when finished */
    runner({ iter, reset, ms = 350, label = 'Iterate' }) {
      let timer = 0; const auto = S.btn('▶ Auto-run', () => { timer ? stop() : start(); });
      const it = S.btn('⏭ ' + label, () => { stop(); iter(); }, 'pri'); S.btn('↺ Reset', () => { stop(); reset(); });
      const sp = S.slider('Speed', 1, 10, 1, 5, v => { if (timer) { stop(); start(); } });
      const delay = () => ms * (1.15 - sp.get() / 10 * 1.05);
      function start() { auto.textContent = '⏸ Pause'; auto.classList.add('on'); const tick = () => { if (iter() === false) { stop(); return; } timer = setTimeout(tick, delay()); }; timer = setTimeout(tick, 0); }
      function stop() { clearTimeout(timer); timer = 0; auto.textContent = '▶ Auto-run'; auto.classList.remove('on'); }
      rt.stops.push(stop); rt.timers.push(() => clearTimeout(timer)); return { stop, start };
    },
    log(line) { logCard.style.display = ''; logBox.append(h('div', null, line)); while (logBox.children.length > 60) logBox.firstChild.remove(); logBox.scrollTop = logBox.scrollHeight; },
    clearLog() { logBox.innerHTML = ''; },
    hl(arr) { [...pseudo.children].forEach((d, k) => d.classList.toggle('on', arr.includes(k + 1))); const f = pseudo.children[(arr[0] || 1) - 1]; if (f) pseudo.scrollTop = Math.max(0, f.offsetTop - 60); },
    clearControls() { controls.innerHTML = ''; }
  };
  rt.S = S;
  rt.scene = def.scene(S) || {};
  const total = def.steps.length;
  function show(i, opts = {}) {
    rt.i = i; rt.seen.add(i); const st = def.steps[i];
    S.stopAll && 0; rt.stops.forEach(f => f());
    stNo.textContent = 'Step ' + (i + 1) + ' / ' + total; stTag.textContent = st.tag || 'CONCEPT'; stTitle.textContent = st.title;
    stBody.innerHTML = st.text + (st.notice ? '<div class="notice"><small>' + (st.nlabel || 'Notice') + '</small>' + st.notice + '</div>' : '');
    back.disabled = i === 0; back.style.opacity = i ? 1 : .4;
    next.textContent = i === total - 1 ? (done.has(def.id) ? 'Next lesson →' : 'Take the lesson test ✓') : 'Next: ' + (def.steps[i + 1].short || def.steps[i + 1].title) + '  →';
    stepCount.textContent = 'Step ' + (i + 1) + ' of ' + total;
    [...track.children].forEach((p, k) => { p.classList.toggle('on', k === i); p.classList.toggle('seen', rt.seen.has(k) && k !== i); });
    [...learn.children].forEach((li, k) => li.classList.toggle('ok', k <= Math.floor(i / (total - 1 || 1) * (learn.children.length - 1))));
    const act = track.children[i]; if (act) track.scrollLeft = act.offsetLeft - 120;
    S.hl(st.hl || []); if (rt.scene.step) rt.scene.step(i, opts);
    history.replaceState(null, '', '#/learn/' + def.id + '/' + (i + 1));
  }
  function go(i) { if (i < 0 || i >= total) return; show(i); }
  function finish() { if (!done.has(def.id)) { openTest(def); return; } const idx = LESSONS.indexOf(def), nx = LESSONS[idx + 1]; location.hash = nx ? '#/learn/' + nx.id : '#/certificate'; }
  rt.show = show; rt.go = go;
  readPal(); show(clamp((stepIdx || 1) - 1, 0, total - 1));
  const act = $('aside.side a.on'); if (act) act.scrollIntoView({ block: 'nearest' });
}
function stopRuntime() { if (!current) return; current.stops.forEach(f => f()); current.timers.forEach(f => f()); current.loops.forEach(f => f()); current = null; }


/* ---------- lesson test (modal) ---------- */
function openTest(def) {
  document.querySelectorAll('.ov').forEach(o => o.remove());
  const qs = allQ(def).map(q => ({ q: q.q, why: q.why, opts: shuffle(q.o.map((t, i) => ({ t, ok: i === q.a }))) }));
  let i = 0, score = 0; const ov = h('div', { class: 'ov' }), card = h('div', { class: 'tcard' }); ov.append(card); document.body.append(ov);
  const close = () => ov.remove(); ov.addEventListener('click', e => { if (e.target === ov) close(); });
  function render() {
    card.innerHTML = '';
    if (i >= qs.length) {
      const pct = Math.round(score / qs.length * 100), pass = pct >= 60; scores[def.id] = Math.max(scores[def.id] || 0, pct); store.set('scores', scores); if (pass) markDone(def.id);
      const idx = LESSONS.indexOf(def), nx = LESSONS[idx + 1];
      card.append(h('h2', null, pass ? '🎉 Test passed!' : 'Not quite yet'), h('div', { class: 'sub' }, def.title), h('div', { class: 'big' }, pct + '%'), h('p', null, score + ' of ' + qs.length + ' correct. ' + (pass ? 'This lesson is now complete.' : 'You need 60% to pass: review the steps and try again.')),
        h('div', { class: 'trow' }, h('button', { class: 'btn', onclick: () => openTest(def) }, '↺ Retake'),
          pass ? (allPassed() ? h('a', { class: 'btn pri', href: '#/certificate', onclick: close }, '🎓 Get your certificate') : nx ? h('a', { class: 'btn pri', href: '#/learn/' + nx.id, onclick: close }, 'Next lesson →') : '') : h('button', { class: 'btn pri', onclick: () => { close(); current && current.show(0); } }, 'Review the lesson'),
          h('button', { class: 'btn', onclick: () => { close(); route(); } }, 'Close')));
      return;
    }
    const q = qs[i]; card.append(h('div', { class: 'sub' }, '📝 ' + def.title + ' · question ' + (i + 1) + ' of ' + qs.length), h('div', { class: 'tbar' }, h('i', { style: 'width:' + (i / qs.length * 100) + '%' })), h('div', { class: 'tq' }, q.q));
    const why = h('div', { class: 'twhy' }), nextB = h('button', { class: 'btn pri', style: 'display:none', onclick: () => { i++; render(); } }, i === qs.length - 1 ? 'See result' : 'Next question →'); let answered = false;
    q.opts.forEach(o => { const b = h('button', { class: 'topt', onclick: () => { if (answered) return; answered = true; if (o.ok) score++; [...card.querySelectorAll('.topt')].forEach((x, k) => { x.disabled = true; x.classList.toggle('good', q.opts[k].ok); x.classList.toggle('bad', x === b && !o.ok); }); why.textContent = (o.ok ? '✓ Correct. ' : '✗ Not quite. ') + q.why; nextB.style.display = ''; } }, o.t); card.append(b); });
    card.append(why, nextB);
  }
  render();
}

/* ---------- certificate ---------- */
function certData() { const name = store.get('name', ''), date = store.get('certdate', null) || new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }); let hsh = 7; (name + date).split('').forEach(c => hsh = (hsh * 31 + c.charCodeAt(0)) >>> 0); const avg = Math.round(mean(LESSONS.map(l => scores[l.id] || 0))); return { name, date, id: 'MLLAB-' + hsh.toString(36).toUpperCase().padStart(7, '0').slice(0, 8), avg }; }
function drawCert(d) {
  const c = document.createElement('canvas'); c.width = 1600; c.height = 1131; const g = c.getContext('2d'), W = c.width, H = c.height;
  const bg = g.createRadialGradient(W * .2, H * .1, 50, W * .5, H * .5, W * .8); bg.addColorStop(0, '#0e2a3d'); bg.addColorStop(1, '#05080d'); g.fillStyle = bg; g.fillRect(0, 0, W, H);
  const gr = g.createLinearGradient(0, 0, W, H); gr.addColorStop(0, '#2dd4bf'); gr.addColorStop(1, '#3b82f6'); g.strokeStyle = gr; g.lineWidth = 10; g.strokeRect(40, 40, W - 80, H - 80); g.lineWidth = 2; g.strokeRect(62, 62, W - 124, H - 124);
  g.textAlign = 'center'; g.fillStyle = '#2dd4bf'; g.font = '700 26px system-ui,sans-serif'; if ('letterSpacing' in g) g.letterSpacing = '10px'; g.fillText('ML LAB', W / 2, 190); if ('letterSpacing' in g) g.letterSpacing = '0px';
  g.fillStyle = gr; g.font = '800 92px system-ui,sans-serif'; g.fillText('Certificate of Completion', W / 2, 330);
  g.fillStyle = '#9fb6c6'; g.font = '500 32px system-ui,sans-serif'; g.fillText('This certifies that', W / 2, 430);
  g.fillStyle = '#e9f2f8'; g.font = '800 100px system-ui,sans-serif'; g.fillText(d.name, W / 2, 570); g.strokeStyle = '#1b3a4f'; g.lineWidth = 3; g.beginPath(); g.moveTo(W * .25, 600); g.lineTo(W * .75, 600); g.stroke();
  g.fillStyle = '#9fb6c6'; g.font = '500 32px system-ui,sans-serif'; ['has successfully completed the ML Lab course: ' + LESSONS.length + ' interactive lessons on supervised,', 'unsupervised and semi-supervised learning, neural networks, model evaluation and', 'reinforcement learning, and passed every lesson test.'].forEach((t, i) => g.fillText(t, W / 2, 685 + i * 48));
  g.font = '500 26px system-ui,sans-serif'; g.fillStyle = '#8aa1b3'; [['AVERAGE SCORE', d.avg + '%', W * .27], ['DATE', d.date, W * .5], ['CERTIFICATE ID', d.id, W * .73]].forEach(([k, v, x]) => { g.fillStyle = '#8aa1b3'; g.font = '600 20px system-ui,sans-serif'; g.fillText(k, x, 905); g.fillStyle = '#e9f2f8'; g.font = '700 32px system-ui,sans-serif'; g.fillText(v, x, 948); });
  g.fillStyle = '#7a93a6'; g.font = '500 24px system-ui,sans-serif'; g.fillText('Course developed by', W / 2 - 80, 1030); g.fillStyle = '#2dd4bf'; g.font = '800 26px system-ui,sans-serif'; g.fillText('Suhaib Ahmad', W / 2 + 90, 1030);
  return c;
}
function certificate() {
  const body = $('#body'); body.className = 'wide'; body.innerHTML = '';
  const page = h('div', { class: 'page' }, h('h1', { style: 'margin-top:0' }, '🎓 Certificate of completion'));
  if (!allPassed()) {
    const left = LESSONS.filter(l => !done.has(l.id));
    page.append(h('div', { class: 'locked' }, h('h3', { style: 'margin:0 0 6px' }, '🔒 Not unlocked yet'), h('p', { style: 'color:var(--mut)' }, 'Pass the test (60%+) after every lesson to unlock your certificate. ' + done.size + ' of ' + LESSONS.length + ' lessons passed.'), h('div', { class: 'prog', style: 'max-width:420px;margin:10px auto' }, h('div', { class: 'bar' }, h('i', { style: 'width:' + done.size / LESSONS.length * 100 + '%' }))),
      h('details', { style: 'text-align:left;max-width:520px;margin:12px auto;color:var(--mut)' }, h('summary', null, left.length + ' lessons remaining'), left.map(l => h('a', { href: '#/learn/' + l.id, style: 'display:block;padding:3px 0' }, '○ ' + l.title))),
      h('a', { class: 'btn pri', href: '#/learn/' + (left[0] || LESSONS[0]).id }, 'Continue learning →')));
  } else {
    const nameIn = h('input', { placeholder: 'Your full name', value: store.get('name', '') }), wrap = h('div'); const render = () => { wrap.innerHTML = ''; const nm = store.get('name', ''); if (!nm) return; if (!store.get('certdate', null)) store.set('certdate', new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })); const d = certData();
      wrap.append(h('div', { class: 'cert' }, h('div', { class: 'k' }, 'ML LAB'), h('h1', null, 'Certificate of Completion'), h('p', null, 'This certifies that'), h('div', { class: 'nm' }, d.name), h('p', null, 'has successfully completed the ML Lab course: ' + LESSONS.length + ' interactive lessons on supervised, unsupervised and semi-supervised learning, neural networks, model evaluation and reinforcement learning, and passed every lesson test.'), h('div', { class: 'meta' }, h('div', null, 'AVERAGE SCORE', h('b', null, d.avg + '%')), h('div', null, 'DATE', h('b', null, d.date)), h('div', null, 'CERTIFICATE ID', h('b', null, d.id))), h('div', { class: 'by' }, 'Course developed by ', h('b', null, 'Suhaib Ahmad'))),
        h('div', { class: 'nameform' }, h('button', { class: 'btn pri', onclick: () => drawCert(d).toBlob(b => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = 'ML-Lab-Certificate-' + d.name.replace(/\s+/g, '-') + '.png'; a.click(); }) }, '⬇ Download PNG'), h('button', { class: 'btn', onclick: () => window.print() }, '🖨 Print / Save as PDF'))); };
    page.append(h('p', { style: 'color:var(--mut)' }, '🎉 Congratulations, you passed every lesson test! Enter your name to generate your certificate.'), h('div', { class: 'nameform' }, nameIn, h('button', { class: 'btn pri', onclick: () => { const v = nameIn.value.trim(); if (!v) return; store.set('name', v); render(); } }, 'Generate certificate')), wrap); render();
  }
  page.append(h('div', { class: 'foot' }, 'Developed by ', h('b', null, 'Suhaib Ahmad'))); body.append(page);
}

/* ---------- pages ---------- */
function home() {
  const body = $('#body'); body.className = 'wide'; body.innerHTML = '';
  const next = LESSONS.find(l => !done.has(l.id)) || LESSONS[0];
  const page = h('div', { class: 'page' }, h('div', { class: 'hero' }, h('div', { class: 'crumb' }, 'BEGINNER → INTERMEDIATE · ' + LESSONS.length + ' INTERACTIVE LESSONS'), h('h1', null, 'Learn machine learning, one iteration at a time.'), h('p', null, 'Every algorithm runs live in your browser. Step through the idea, then press Iterate and watch each update: gradients, splits, centroids, weights.'),
    h('a', { class: 'btn pri', href: '#/learn/' + next.id }, done.size ? 'Continue: ' + next.title : 'Start learning →'), h('a', { class: 'btn', href: '#/cheatsheets' }, 'Cheatsheets')));
  const grid = h('div', { class: 'mods' });
  MODULES.forEach((m, i) => { const ls = LESSONS.filter(l => l.mod === m.id); if (!ls.length) return; grid.append(h('div', { class: 'mcard' }, h('h3', null, h('i', { style: 'background:' + m.color }), String(i + 1).padStart(2, '0') + '. ' + m.name), h('p', null, m.desc), ls.map(l => h('a', { href: '#/learn/' + l.id }, (done.has(l.id) ? '✓ ' : '') + l.title, h('small', null, l.level))))); });
  page.append(grid, h('div', { class: 'card', style: 'margin-top:20px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap' }, h('div', null, h('b', null, '🎓 Earn your certificate'), h('div', { style: 'color:var(--mut);font-size:13.5px' }, 'Pass the short test after every lesson (60%) to unlock a personalised certificate of completion.')), h('a', { class: 'btn pri', href: '#/certificate' }, 'View certificate status')), h('div', { class: 'foot' }, 'Developed by ', h('b', null, 'Suhaib Ahmad'), '  ·  ML Lab'));
  body.append(page);
}
function cheats() {
  const body = $('#body'); body.className = 'wide'; body.innerHTML = '';
  const g = h('div', { class: 'cheats' }); LESSONS.forEach(l => g.append(h('div', { class: 'card' }, h('h4', null, l.title, h('a', { href: '#/learn/' + l.id, style: 'color:var(--acc);font-size:12px' }, 'open →')), h('div', { class: 'body', html: l.cheat || '' }))));
  body.append(h('div', { class: 'page' }, h('h1', { style: 'margin-top:0' }, 'Cheatsheets'), h('p', { style: 'color:var(--mut)' }, 'One card per lesson: the formula, the idea, when to use it.'), g));
}
function progressPage() {
  const body = $('#body'); body.className = 'wide'; body.innerHTML = '';
  const p = h('div', { class: 'page' }, h('h1', { style: 'margin-top:0' }, 'Your progress'), h('p', { style: 'color:var(--mut)' }, done.size + ' of ' + LESSONS.length + ' lessons completed (a lesson counts when you pass its test with 60% or more).'));
  MODULES.forEach(m => { const ls = LESSONS.filter(l => l.mod === m.id); if (!ls.length) return; const n = ls.filter(l => done.has(l.id)).length; p.append(h('div', { class: 'card' }, h('h4', null, m.name, h('span', { style: 'color:var(--mut);font-weight:400' }, n + '/' + ls.length)), h('div', { class: 'prog', style: 'margin:0 0 8px' }, h('div', { class: 'bar' }, h('i', { style: 'width:' + n / ls.length * 100 + '%;background:' + m.color }))), ls.map(l => h('a', { href: '#/learn/' + l.id, style: 'display:flex;justify-content:space-between;padding:3px 0;color:' + (done.has(l.id) ? 'var(--ok)' : 'var(--mut)') }, (done.has(l.id) ? '✓ ' : '○ ') + l.title, h('span', null, scores[l.id] != null ? scores[l.id] + '%' : ''))))); });
  p.append(h('a', { class: 'btn pri', href: '#/certificate', style: 'margin-right:8px' }, '🎓 Certificate'), h('button', { class: 'btn', onclick: () => { done.clear(); store.set('done', []); Object.keys(scores).forEach(k => delete scores[k]); store.set('scores', {}); progressPage(); } }, 'Reset progress')); body.append(p);
}

function route() {
  stopRuntime(); document.querySelectorAll('.ov').forEach(o => o.remove()); const parts = location.hash.replace(/^#\/?/, '').split('/');
  document.querySelectorAll('nav.tabs a').forEach(a => a.classList.toggle('on', a.dataset.t === (parts[0] || '')));
  if (parts[0] === 'learn') { const id = parts[1] || (LESSONS.find(l => !done.has(l.id)) || LESSONS[0]).id; document.title = (byId(id) ? byId(id).title + ' · ' : '') + 'ML Lab'; openLesson(id, +parts[2] || 1); }
  else if (parts[0] === 'cheatsheets') cheats(); else if (parts[0] === 'progress') progressPage(); else if (parts[0] === 'certificate') certificate(); else home();
}
addEventListener('keydown', e => { if (!current || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return; if (e.key === 'ArrowRight') current.go(current.i + 1); else if (e.key === 'ArrowLeft') current.go(current.i - 1); else if (e.key.toLowerCase() === 'r') current.show(current.i); });
addEventListener('hashchange', route);
function boot() { shell(); route(); }
