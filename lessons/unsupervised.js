/* Module 5: Unsupervised Learning */
function lloyd(pts, K, iters = 25) { let c = shuffle(pts.slice()).slice(0, K).map(p => ({ x: p.x, y: p.y })), a = []; for (let it = 0; it < iters; it++) { a = pts.map(p => { let b = 0, bd = 1e9; c.forEach((q, j) => { const d = dist(p, q); if (d < bd) { bd = d; b = j; } }); return b; }); c = c.map((q, j) => { const m = pts.filter((_, i) => a[i] === j); return m.length ? { x: mean(m.map(p => p.x)), y: mean(m.map(p => p.y)) } : q; }); } return pts.reduce((s, p, i) => s + dist(p, c[a[i]]) ** 2, 0); }

lesson({
  id: 'kmeans', mod: 'unsup', title: 'K-Means Clustering', level: 'Beginner', mins: 10, keys: 'kmeans clustering centroid elbow inertia lloyd',
  learn: ['Clustering without labels', 'Assign step and update step', 'Convergence', 'Choosing K with the elbow method'],
  cheat: '<b>K-means</b>: pick K centroids; repeat: (1) assign each point to nearest centroid, (2) move centroid to mean of its points; stop when nothing changes.<br>Inertia = Σ dist² to centroid. Elbow plot picks K. Sensitive to init & scale; assumes round clusters.',
  pseudo: ['pick K random points as centroids', 'repeat until assignments stop changing:', '  # assign step', '  for each point: label = nearest centroid', '  # update step', '  for each cluster: centroid = mean(points)', 'return centroids, labels'],
  quiz: [{ q: 'Which step moves the centroids?', o: ['Assign', 'Update', 'Initialisation only'], a: 1, why: 'The update step sets each centroid to the mean of its assigned points.' }, { q: 'K-means works best when clusters are…', o: ['Round and similar in size', 'Crescent-shaped', 'Overlapping completely'], a: 0, why: 'It uses distance to a centre, which favours compact spherical groups.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Groups without labels', short: 'The problem', text: '<p>These points have <b>no labels</b>. Are there natural groups? Unsupervised learning finds structure on its own. K-means is the classic algorithm.</p>' },
    { tag: 'CONCEPT', title: 'Choose K, drop centroids', short: 'Init', hl: [1], text: '<p>You choose <b>K</b>, the number of clusters. The algorithm drops K <b>centroids</b> (stars) on random data points.</p>' },
    { tag: 'CONCEPT', title: 'Assign: join the nearest centroid', short: 'Assign', hl: [3, 4], text: '<p>Every point joins its <b>nearest</b> centroid. The thin lines show the membership. This partitions the plane into regions.</p>' },
    { tag: 'CONCEPT', title: 'Update: move to the middle', short: 'Update', hl: [5, 6], text: '<p>Each centroid slides to the <b>mean</b> of its points. The centroids moved, so some points may now prefer a different centroid.</p>' },
    { tag: 'TRY IT', title: 'Iterate until it settles', short: 'Iterate', hl: [2, 3, 4, 5, 6], text: '<p>Each <b>Iterate</b> performs one full assign + update round. Inertia (sum of squared distances) falls every round. Stop when no point changes cluster.</p>', notice: 'Press Reset to re-seed: different random starts can give different results.' },
    { tag: 'TRY IT', title: 'How to choose K: the elbow', short: 'Elbow', text: '<p>Right plot: final inertia for K = 1…8. It drops sharply until the <b>true number of groups</b>, then flattens. The bend (“elbow”) suggests K.</p>' },
    { tag: 'RECAP', title: 'Limitations', short: 'Recap', text: '<p>K-means needs K up front, favours round clusters, is sensitive to initialisation and feature scale, and is thrown off by outliers. Next lessons: hierarchical clustering and DBSCAN handle other shapes.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, K = 3, cent, disp, assign, phase, it, conv, inertia, hist, elbow, st = 0;
    const gen = () => { pts = DATA.blobs(3, 45, .12); elbow = Array.from({ length: 8 }, (_, k) => Math.min(...[0, 1, 2, 3].map(() => lloyd(pts, k + 1)))); reset(); };
    function reset() { cent = shuffle(pts.slice()).slice(0, K).map(p => ({ x: p.x, y: p.y })); disp = cent.map(c => ({ ...c })); assign = pts.map(() => -1); phase = 'init'; it = 0; conv = false; inertia = 0; hist = []; S.clearLog(); }
    function doAssign() { let ch = 0; pts.forEach((p, i) => { let b = 0, bd = 1e9; cent.forEach((c, j) => { const d = dist(p, c); if (d < bd) { bd = d; b = j; } }); if (assign[i] !== b) ch++; assign[i] = b; }); inertia = pts.reduce((s, p, i) => s + dist(p, cent[assign[i]]) ** 2, 0); phase = 'assign'; return ch; }
    function doUpdate() { cent.forEach((c, j) => { const m = pts.filter((_, i) => assign[i] === j); if (m.length) { c.x = mean(m.map(p => p.x)); c.y = mean(m.map(p => p.y)); } }); phase = 'update'; }
    function iter() { if (conv) return false; if (phase === 'update' || phase === 'init') { const ch = doAssign(); it++; hist.push(inertia); S.log(`#${it} assign: ${ch} points changed cluster · inertia ${fx(inertia, 3)}`); if (!ch && it > 1) { conv = true; S.log('✓ converged'); return false; } } if (phase === 'assign') { doUpdate(); S.log(`   update: centroids → ` + cent.map(c => `(${fx(c.x, 2)},${fx(c.y, 2)})`).join(' ')); } return true; }
    S.runner({ iter, reset, ms: 700 }); S.slider('K', 1, 8, 1, K, v => { K = v; reset(); }); S.btn('New data', gen);
    S.loop(() => {
      disp.forEach((d, j) => { d.x += (cent[j].x - d.x) * .12; d.y += (cent[j].y - d.y) * .12; });
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, {}).begin();
      pts.forEach((p, i) => { if (assign[i] >= 0 && st >= 2) a.line(p.x, p.y, disp[assign[i]].x, disp[assign[i]].y, KC[assign[i]] + '55', 1); }); pts.forEach((p, i) => a.dot(p.x, p.y, assign[i] >= 0 && st >= 2 ? KC[assign[i]] : '#8a8a96', 4.8));
      if (st >= 1) disp.forEach((d, j) => { const g = cv.g, cx = a.X(d.x), cy = a.Y(d.y); g.beginPath(); for (let i = 0; i < 10; i++) { const r = i % 2 ? 6 : 13, an = i / 10 * 6.283 - 1.57; g.lineTo(cx + r * Math.cos(an), cy + r * Math.sin(an)); } g.closePath(); g.fillStyle = KC[j]; g.fill(); g.lineWidth = 2; g.strokeStyle = '#fff'; g.stroke(); });
      a.end(conv ? 'Converged!' : phase === 'assign' ? 'Assigned — next: update centroids' : phase === 'update' ? 'Centroids moved — next: re-assign' : 'K-means');
      const rx = a.x + a.w + 12, rw = W - rx - 8;
      const e = cv.axes(rx, 8, rw, H * .5 - 8, { x0: 1, x1: 8, y0: 0, y1: elbow[0] * 1.05 }).begin({ nx: 7, ny: 4 }); if (st >= 5) { e.poly(elbow.map((v, i) => [i + 1, v]), pal.acc, 2.5); elbow.forEach((v, i) => e.dot(i + 1, v, i + 1 === K ? '#fff' : pal.acc, 4)); } e.end('Elbow: final inertia vs K');
      const h = cv.axes(rx, H * .5 + 12, rw, H * .5 - 20, { x0: 0, x1: Math.max(8, hist.length), y0: 0, y1: Math.max(.1, hist[0] || 1) * 1.05 }).begin({ nx: 4, ny: 4 }); if (hist.length) h.poly(hist.map((v, i) => [i, v]), '#ff6b9a', 2.5); h.end('Inertia per iteration');
      S.chips([['ITERATION', it], ['K', K], ['PHASE', phase], ['INERTIA', inertia ? fx(inertia, 3) : '–']]);
    }); gen();
    return { step(i) { st = i; if (i <= 1) reset(); if (i === 2 && phase === 'init') doAssign(); if (i === 3 && phase === 'assign') doUpdate(); } };
  }
});

lesson({
  id: 'hierarchical', mod: 'unsup', title: 'Hierarchical Clustering', level: 'Intermediate', mins: 10, keys: 'agglomerative dendrogram linkage single complete average',
  learn: ['Bottom-up (agglomerative) merging', 'Linkage: how to measure cluster distance', 'Reading a dendrogram', 'Cutting the tree to get clusters'],
  cheat: '<b>Agglomerative</b>: start with every point as a cluster; repeatedly merge the two closest clusters.<br>Linkage: single = nearest pair, complete = farthest pair, average = mean pair distance.<br>Dendrogram height = merge distance. Cut at a height to choose K. No K needed in advance.',
  pseudo: ['clusters = each point alone', 'while more than 1 cluster:', '  find the two closest clusters (by linkage)', '  merge them; record distance', 'dendrogram = record of merges', 'cut the dendrogram at height h to get clusters'],
  quiz: [{ q: 'In a dendrogram, the height of a merge shows…', o: ['Cluster size', 'The distance at which clusters were joined', 'The number of features'], a: 1, why: 'Low merges = very similar; tall merges = dissimilar groups joined.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Groups inside groups', short: 'The problem', text: '<p>K-means needs K and gives one flat answer. <b>Hierarchical clustering</b> builds a whole <b>tree</b> of groupings, from every point alone to one big cluster, so you can look at any level.</p>' },
    { tag: 'CONCEPT', title: 'Start: every point is a cluster', short: 'Start', hl: [1], text: '<p>With 24 points we begin with 24 clusters. The right plot is the (empty) <b>dendrogram</b> with one leaf per point.</p>' },
    { tag: 'CONCEPT', title: 'Linkage: distance between clusters', short: 'Linkage', hl: [3], text: '<p>How far apart are two <i>groups</i>? <b>Single</b>: closest pair of points. <b>Complete</b>: farthest pair. <b>Average</b>: mean of all pair distances. Choose with the selector.</p>', notice: 'Single linkage can chain; complete gives compact clusters.' },
    { tag: 'TRY IT', title: 'Iterate: merge the closest pair', short: 'Iterate', hl: [2, 3, 4], text: '<p>Each iteration merges the two nearest clusters (joined by a line). A new U-shape appears in the dendrogram at height = their distance. Continue until one cluster remains.</p>' },
    { tag: 'TRY IT', title: 'Cut the tree', short: 'Cut', hl: [6], text: '<p>Once fully merged, draw a horizontal <b>cut</b>: every branch it crosses is a cluster. Move the slider to choose K. A big vertical gap in the dendrogram means a natural clustering.</p>' },
    { tag: 'RECAP', title: 'Trade-offs', short: 'Recap', text: '<p>✔ No K up front; the dendrogram is informative.<br>✘ O(n²) memory/time: only for up to a few thousand points; merges are never undone.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, merges, k, link = 'average', cutK = 3, st = 0, order, pos, maxD;
    const gen = () => { pts = DATA.blobs(3, 8, .1); compute(); };
    function compute() {
      const n = pts.length; let cl = pts.map((p, i) => ({ id: i, m: [i] })); merges = []; const D = (a, b) => { const ds = []; for (const i of a.m) for (const j of b.m) ds.push(dist(pts[i], pts[j])); return link === 'single' ? Math.min(...ds) : link === 'complete' ? Math.max(...ds) : mean(ds); };
      while (cl.length > 1) { let bi = 0, bj = 1, bd = 1e9; for (let i = 0; i < cl.length; i++) for (let j = i + 1; j < cl.length; j++) { const d = D(cl[i], cl[j]); if (d < bd) { bd = d; bi = i; bj = j; } } const nc = { id: n + merges.length, m: cl[bi].m.concat(cl[bj].m), a: cl[bi].id, b: cl[bj].id, d: bd }; merges.push({ a: cl[bi].id, b: cl[bj].id, d: bd, id: nc.id, m: nc.m }); cl = cl.filter((_, i) => i !== bi && i !== bj); cl.push(nc); }
      maxD = merges[merges.length - 1].d; const kids = {}; merges.forEach(m => kids[m.id] = m); order = []; const walk = id => { if (id < n) order.push(id); else { walk(kids[id].a); walk(kids[id].b); } }; walk(merges[merges.length - 1].id); pos = {}; order.forEach((id, i) => pos[id] = i); reset();
    }
    function reset() { k = 0; S.clearLog(); }
    function iter() { if (k >= merges.length) return false; const m = merges[k++]; S.log(`#${k} merge clusters of size ${m.m.length - 0} (joined at distance ${fx(m.d, 3)}) → ${pts.length - k} clusters left`); return k < merges.length; }
    S.runner({ iter, reset, ms: 260, label: 'Merge' }); S.btn('Run to end', () => { while (k < merges.length) iter(); }); S.select('Linkage', ['single', 'complete', 'average'], link, v => { link = v; compute(); }); S.slider('cut → K', 2, 6, 1, cutK, v => cutK = v); S.btn('New data', gen);
    const clusters = (upto) => { const par = pts.map((_, i) => i), find = x => par[x] === x ? x : par[x] = find(par[x]); const ids = {}; pts.forEach((_, i) => ids[i] = i); const rep = {}; pts.forEach((_, i) => rep[i] = i); for (let i = 0; i < upto; i++) { const m = merges[i]; const ra = find(rep[m.a]), rb = find(rep[m.b]); par[rb] = ra; rep[m.id] = ra; } return pts.map((_, i) => find(i)); };
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, {}).begin(); const useCut = st >= 4 && k >= merges.length, cutIdx = merges.length - (cutK - 1), lab = clusters(useCut ? cutIdx : k), counts = {}; lab.forEach(l => counts[l] = (counts[l] || 0) + 1); const big = Object.keys(counts).filter(l => counts[l] > 1 || useCut), cmap2 = {}; big.forEach((l, i) => cmap2[l] = KC[i % KC.length]);
      for (let i = 0; i < (useCut ? cutIdx : k); i++) { const m = merges[i]; if (m.m.length === 2 || !useCut) { } } for (let i = Math.max(0, k - 1); i < k; i++) { const m = merges[i]; const A = pts[m.m[0]], B = pts[m.m[m.m.length - 1]]; a.line(A.x, A.y, B.x, B.y, '#fff', 2, [5, 4]); }
      pts.forEach((p, i) => a.dot(p.x, p.y, cmap2[lab[i]] || '#8a8a96', 6, '#0005')); a.end('Points — colour = current cluster');
      const rx = a.x + a.w + 10, d = cv.axes(rx, 8, W - rx - 8, H - 16, { x0: 0, x1: pts.length, y0: 0, y1: 1.08 }).begin({ nx: 0, ny: 5 }); const X = id => d.X(pos[id] + .5);
      const yOf = {}; const nodeX = {}; pts.forEach((_, i) => { nodeX[i] = X(i); yOf[i] = 0; });
      for (let i = 0; i < k; i++) { const m = merges[i]; const hy = Math.sqrt(m.d / maxD); nodeX[m.id] = (nodeX[m.a] + nodeX[m.b]) / 2; yOf[m.id] = hy; const g = cv.g; g.strokeStyle = i === k - 1 ? pal.acc : K0; g.lineWidth = i === k - 1 ? 3 : 2; g.beginPath(); g.moveTo(nodeX[m.a], d.Y(yOf[m.a])); g.lineTo(nodeX[m.a], d.Y(hy)); g.lineTo(nodeX[m.b], d.Y(hy)); g.lineTo(nodeX[m.b], d.Y(yOf[m.b])); g.stroke(); }
      if (st >= 4 && k >= merges.length) { const cy = (merges[cutIdx - 1] ? (Math.sqrt(merges[cutIdx - 1].d / maxD) + (merges[cutIdx] ? Math.sqrt(merges[cutIdx].d / maxD) : 1.05)) / 2 : 0); cv.g.strokeStyle = '#fff'; cv.g.setLineDash([6, 5]); cv.g.lineWidth = 2; cv.g.beginPath(); cv.g.moveTo(d.x, d.Y(cy)); cv.g.lineTo(d.x + d.w, d.Y(cy)); cv.g.stroke(); cv.g.setLineDash([]); cv.text('cut → ' + cutK + ' clusters', d.x + 8, d.Y(cy) - 6, { col: '#fff', weight: 700 }); }
      d.end('Dendrogram (height ∝ √ merge distance)'); S.chips([['MERGES DONE', k + ' / ' + merges.length], ['CLUSTERS LEFT', pts.length - k], ['LINKAGE', link], ['LAST DISTANCE', k ? fx(merges[k - 1].d, 3) : '–']]);
    }); gen();
    return { step(i) { st = i; if (i <= 1) reset(); if (i === 4) { while (k < merges.length) k++; } } };
  }
});

lesson({
  id: 'dbscan', mod: 'unsup', title: 'DBSCAN: Density-Based Clustering', level: 'Intermediate', mins: 10, keys: 'dbscan density eps minpts noise outlier arbitrary shape',
  learn: ['Clusters as dense regions', 'Core, border and noise points', 'ε (eps) and minPts', 'Finding non-round clusters and outliers'],
  cheat: '<b>ε</b> = neighbourhood radius, <b>minPts</b> = density threshold.<br><b>Core</b>: ≥ minPts neighbours within ε. <b>Border</b>: near a core. <b>Noise</b>: neither.<br>Clusters grow by chaining core points. Finds any shape and flags outliers; no K needed. Struggles with varying density.',
  pseudo: ['for each unvisited point p:', '  N = points within eps of p', '  if |N| < minPts: mark p as noise; continue', '  start a new cluster with p', '  queue = N', '  while queue not empty:', '    q = next point', '    add q to cluster', '    if q is core: queue += its neighbours'],
  quiz: [{ q: 'A point with too few neighbours within ε, and not near any core point, is…', o: ['A core point', 'A border point', 'Noise'], a: 2, why: 'Noise points are in sparse regions: DBSCAN leaves them unassigned.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Crescents break K-means', short: 'The problem', text: '<p>These two crescents plus scattered noise are not round. K-means would cut straight through them. <b>DBSCAN</b> defines a cluster as a <b>dense region</b> and can follow any shape.</p>' },
    { tag: 'CONCEPT', title: 'The ε-neighbourhood', short: 'Neighbourhood', hl: [2], text: '<p><b>Click</b> a point: the circle has radius <b>ε</b>. Count how many points fall inside. That count decides what the point is.</p>' },
    { tag: 'CONCEPT', title: 'Core, border, noise', short: 'Point types', hl: [3], text: '<p>≥ <b>minPts</b> neighbours → <b>core</b> (dense). Not enough but inside a core’s circle → <b>border</b>. Neither → <b>noise</b>. Points are ringed by type.</p>' },
    { tag: 'TRY IT', title: 'Iterate: grow a cluster', short: 'Iterate', hl: [1, 4, 5, 6, 7, 8, 9], text: '<p>Each iteration visits one point: a core point starts or extends a cluster and pulls its neighbours in, chaining across the crescent. Grey = not visited yet.</p>' },
    { tag: 'TRY IT', title: 'Tune ε and minPts', short: 'Parameters', text: '<p>Tiny ε → everything is noise. Huge ε → both crescents merge. Increase minPts → more points become noise. Press <b>Run to end</b> after each change.</p>' },
    { tag: 'RECAP', title: 'When to use it', short: 'Recap', text: '<p>✔ Arbitrary shapes, finds outliers, no K.<br>✘ Sensitive to ε/minPts, struggles when clusters have very different densities.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, eps = .14, minPts = 4, events, e, st = 0, probe = { x: -.4, y: .35 }, lab, kind;
    const gen = () => { pts = DATA.moons(150, .05); for (let i = 0; i < 14; i++) pts.push({ x: R() * 1.8 - .9, y: R() * 1.8 - .9, l: -1 }); build(); };
    const nb = i => pts.map((_, j) => j).filter(j => dist(pts[i], pts[j]) <= eps);
    function build() { const n = pts.length, vis = new Array(n).fill(false), cl = new Array(n).fill(null); events = []; let c = -1;
      for (let i = 0; i < n; i++) { if (vis[i]) continue; vis[i] = true; const N = nb(i); if (N.length < minPts) { cl[i] = -1; events.push({ i, c: -1, t: 'noise' }); continue; }
        c++; cl[i] = c; events.push({ i, c, t: 'core' }); const q = [...N];
        while (q.length) { const j = q.shift(); if (cl[j] === null || cl[j] === -1) { const was = cl[j]; cl[j] = c; if (!vis[j]) { vis[j] = true; const Nj = nb(j); if (Nj.length >= minPts) { events.push({ i: j, c, t: 'core' }); q.push(...Nj); } else events.push({ i: j, c, t: 'border' }); } else if (was === -1) events.push({ i: j, c, t: 'border' }); } } }
      reset(); }
    function reset() { e = 0; S.clearLog(); }
    function iter() { if (e >= events.length) return false; const ev = events[e++]; S.log(`#${e} point ${ev.i}: ${ev.t}${ev.c >= 0 ? ' → cluster ' + (ev.c + 1) : ''}`); return e < events.length; }
    S.runner({ iter, reset, ms: 110 }); S.btn('Run to end', () => { while (e < events.length) iter(); });
    S.slider('ε', .05, .35, .01, eps, v => { eps = v; build(); }); S.slider('minPts', 2, 10, 1, minPts, v => { minPts = v; build(); }); S.btn('New data', gen);
    cv.on('down', (px, py) => { const a = cv.axes(8, 8, cv.h - 16, cv.h - 16, {}); if (a.inside(px, py)) probe = { x: a.ix(px), y: a.iy(py) }; });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, {}).begin(); lab = new Array(pts.length).fill(-3); kind = new Array(pts.length).fill('');
      const seen = st >= 3 ? e : 0; for (let k = 0; k < seen; k++) { const ev = events[k]; lab[ev.i] = ev.c; kind[ev.i] = ev.t; }
      const near = pts.map((p, i) => ({ i, d: dist(p, probe) })).filter(o => o.d <= eps); const isCore = near.length >= minPts;
      pts.forEach((p, i) => { const c = st >= 3 ? lab[i] : -3; const col = c >= 0 ? KC[c % KC.length] : c === -1 ? '#ff4d4d' : '#8a8a96'; a.dot(p.x, p.y, col, 5, kind[i] === 'core' ? '#fff' : null); if (st >= 1 && st < 3 && near.some(o => o.i === i)) a.dot(p.x, p.y, col, 7, '#fff'); });
      if (st >= 1 && st < 3) { a.circle(probe.x, probe.y, eps / 2 * a.w, '#fff', 2, [6, 5]); a.dot(probe.x, probe.y, pal.acc, 5, '#fff'); cv.pill(near.length + ' neighbours (minPts ' + minPts + ') → ' + (isCore ? 'CORE' : 'not core'), a.X(probe.x), a.Y(probe.y) - eps / 2 * a.w - 18, isCore ? '#2f9e5b' : '#c23', { center: true }); }
      if (st >= 3 && e > 0 && e <= events.length) { const ev = events[e - 1], p = pts[ev.i]; a.circle(p.x, p.y, eps / 2 * a.w, '#fff', 1.6, [5, 5]); }
      a.end('Points — colour = cluster, red = noise, white ring = core');
      const nc = new Set(events.slice(0, e).filter(v => v.c >= 0).map(v => v.c)).size, nn = events.slice(0, e).filter(v => v.t === 'noise').length;
      const rx = a.x + a.w + 14; cv.text('Legend', rx, 28, { weight: 700, col: pal.text }); [['core', '#fff'], ['border / cluster', KC[0]], ['noise', '#ff4d4d'], ['unvisited', '#8a8a96']].forEach(([t, c], i) => { cv.g.fillStyle = c; cv.g.beginPath(); cv.g.arc(rx + 6, 48 + i * 24, 6, 0, 6.283); cv.g.fill(); cv.text(t, rx + 20, 52 + i * 24, { col: pal.text, size: 13 }); });
      S.chips([['VISITED', e + ' / ' + events.length], ['CLUSTERS', st >= 3 ? nc : '–'], ['NOISE', st >= 3 ? nn : '–'], ['ε', eps], ['minPts', minPts]]);
    }); gen();
    return { step(i) { st = i; if (i <= 3) reset(); } };
  }
});

lesson({
  id: 'pca', mod: 'unsup', title: 'Principal Component Analysis', level: 'Intermediate', mins: 12, keys: 'pca dimensionality reduction variance eigenvector projection compression',
  learn: ['Projecting data onto a line', 'Variance = information', 'Principal components as the best axes', 'Dimensionality reduction'],
  cheat: '<b>PCA</b>: find orthogonal directions of maximum variance.<br>Steps: centre data → covariance matrix → eigenvectors (PCs) & eigenvalues (variance).<br>Keep top-k PCs to reduce dimensions. Scale features first. Linear only.',
  pseudo: ['centre the data: X = X - mean(X)', 'C = covariance(X)', 'eigenvectors, eigenvalues = eig(C)', 'sort by eigenvalue (descending)', 'PC1 = eigenvector with the largest eigenvalue', 'Z = X @ top_k_eigenvectors   # reduced data'],
  quiz: [{ q: 'PC1 is the direction that…', o: ['Has the least variance', 'Maximises the variance of projected data', 'Points to the nearest cluster'], a: 1, why: 'It captures as much information (spread) as possible in one dimension.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Too many dimensions', short: 'The problem', text: '<p>Real data can have hundreds of features, but these two are strongly correlated: most of the spread lies along <b>one diagonal</b>. Can we describe each point with one number instead of two?</p>' },
    { tag: 'CONCEPT', title: 'Project onto an axis', short: 'Projection', hl: [6], text: '<p>Pick a line through the data’s centre (use the <b>angle</b> slider). Dropping each point perpendicularly onto it gives a 1-D summary. Short grey lines = information lost.</p>' },
    { tag: 'CONCEPT', title: 'Good axis = big spread', short: 'Variance', text: '<p>A good summary keeps points <b>spread out</b> (high variance) and loses little. The right plot shows variance of the projection for every angle: one angle is best.</p>', notice: 'Max variance ⇔ minimum squared projection error.' },
    { tag: 'TRY IT', title: 'Iterate: sweep the angle', short: 'Sweep', hl: [3], text: '<p>Each iteration rotates the axis 6° and measures variance and reconstruction error. After 180° the peak reveals <b>PC1</b>.</p>' },
    { tag: 'CONCEPT', title: 'Eigenvectors = principal components', short: 'Eigenvectors', hl: [2, 3, 4, 5], text: '<p>The covariance matrix’s <b>eigenvectors</b> are the best axes directly, no sweeping needed. PC1 (largest eigenvalue) and PC2 (perpendicular) are drawn with the share of variance each explains.</p>' },
    { tag: 'RECAP', title: 'Use it to compress', short: 'Recap', hl: [6], text: '<p>Keeping only PC1 reduces 2-D to 1-D while keeping most of the variance. In practice PCA compresses images, speeds up models and enables 2-D visualisation of high-dimensional data.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, mx, my, theta = 20, st = 0, sweep = [], best = null, cov, pcs;
    const gen = () => { const a = .62; pts = Array.from({ length: 80 }, () => { const u = gauss() * .42, v = gauss() * .11; return { x: u * Math.cos(a) - v * Math.sin(a), y: u * Math.sin(a) + v * Math.cos(a) }; }); mx = mean(pts.map(p => p.x)); my = mean(pts.map(p => p.y)); pts.forEach(p => { p.x -= mx; p.y -= my; }); const sxx = mean(pts.map(p => p.x * p.x)), syy = mean(pts.map(p => p.y * p.y)), sxy = mean(pts.map(p => p.x * p.y)), tr = sxx + syy, det = sxx * syy - sxy * sxy, l1 = tr / 2 + Math.sqrt(tr * tr / 4 - det), l2 = tr / 2 - Math.sqrt(tr * tr / 4 - det), a1 = Math.atan2(l1 - sxx, sxy); pcs = { l1, l2, a1 }; reset(); };
    const ev = th => { const c = Math.cos(th * Math.PI / 180), s = Math.sin(th * Math.PI / 180), z = pts.map(p => p.x * c + p.y * s); const v = mean(z.map(t => t * t)), err = mean(pts.map((p, i) => (p.x - z[i] * c) ** 2 + (p.y - z[i] * s) ** 2)); return { z, v, err, c, s }; };
    function reset() { sweep = []; best = null; theta = 20; sl.set(20); S.clearLog(); }
    function iter() { theta += 6; if (theta > 200) return false; const e = ev(theta); sweep.push([theta, e.v, e.err]); if (!best || e.v > best.v) best = { th: theta, v: e.v }; sl.set(theta % 180); S.log(`θ=${theta % 180}° variance=${fx(e.v, 3)} error=${fx(e.err, 3)}${best.th === theta ? '  ← best so far' : ''}`); return theta < 200; }
    const sl = S.slider('angle θ°', 0, 180, 1, theta, v => { theta = v; }); S.runner({ iter, reset, ms: 140, label: 'Rotate +6°' });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, { x0: -1, x1: 1, y0: -1, y1: 1 }).begin(); const e = ev(theta), c = e.c, s = e.s;
      if (st >= 4) { const a1 = pcs.a1; for (const [ang, col, l, nm] of [[a1, '#5fd68a', pcs.l1, 'PC1'], [a1 + Math.PI / 2, '#ff6b9a', pcs.l2, 'PC2']]) { const L = Math.sqrt(l) * 2.4; a.line(-Math.cos(ang) * L, -Math.sin(ang) * L, Math.cos(ang) * L, Math.sin(ang) * L, col, 3.5); a.text(nm + ' · ' + fx(l / (pcs.l1 + pcs.l2) * 100, 0) + '%', Math.cos(ang) * L * .9, Math.sin(ang) * L * .9 + .05, { col, weight: 700, size: 13 }); } }
      else if (st >= 1) { a.line(-c * 1.5, -s * 1.5, c * 1.5, s * 1.5, '#fff', 3); pts.forEach((p, i) => { a.line(p.x, p.y, e.z[i] * c, e.z[i] * s, 'rgba(255,255,255,.28)', 1); a.dot(e.z[i] * c, e.z[i] * s, pal.acc, 3.2); }); }
      pts.forEach(p => a.dot(p.x, p.y, K0, 4.5)); a.end('Data & projection axis');
      const rx = a.x + a.w + 12, rw = W - rx - 8, g = cv.axes(rx, 8, rw, H * .55, { x0: 0, x1: 200, y0: 0, y1: .25 }).begin({ nx: 5, ny: 5 });
      if (st >= 2) { const vc = [], ec = []; for (let t = 0; t <= 180; t += 3) { const q = ev(t); vc.push([t, q.v]); ec.push([t, q.err]); } g.poly(vc, '#5fd68a', 2.5); g.poly(ec, '#ff6b9a', 2.5); g.line(theta % 180, 0, theta % 180, .25, '#fff', 1.5, [4, 4]); cv.pill('variance', g.x + 10, g.y + 34, '#2f9e5b'); cv.pill('error', g.x + 90, g.y + 34, '#c24'); if (sweep.length) sweep.forEach(sp => g.dot(sp[0] % 180, sp[1], '#fff', 2.5)); } g.end('Variance & error vs angle');
      const p1 = cv.axes(rx, H * .55 + 16, rw, H * .45 - 24, { x0: -1, x1: 1, y0: -1, y1: 1 }).begin({ grid: false, ny: 1 }); if (st >= 1) pts.forEach((p, i) => p1.dot(clamp(e.z[i], -1, 1), 0, pal.acc, 3.5)); p1.line(-1, 0, 1, 0, pal.mut, 1); p1.end('1-D projected values');
      S.chips([['ANGLE', Math.round(theta % 180) + '°'], ['VARIANCE KEPT', fx(e.v, 3)], ['ERROR LOST', fx(e.err, 3)], ['PC1 ANGLE', st >= 4 ? Math.round((pcs.a1 * 180 / Math.PI + 180) % 180) + '°' : '?'], ['PC1 EXPLAINS', st >= 4 ? fx(pcs.l1 / (pcs.l1 + pcs.l2) * 100, 0) + '%' : '?']]);
    }); gen();
    return { step(i) { st = i; if (i === 3) reset(); } };
  }
});
