/* Module 3: Classification */
lesson({
  id: 'knn', mod: 'cls', title: 'k-Nearest Neighbours', level: 'Beginner', mins: 8, keys: 'knn distance vote lazy instance-based classification',
  learn: ['Classification by similarity', 'Euclidean distance', 'The vote of k neighbours', 'How k changes the decision boundary'],
  cheat: '<b>Predict</b>: find the k closest training points, majority vote.<br>Distance d = √((x₁−x₂)² + (y₁−y₂)²)<br>Small k → jagged, overfit. Large k → smooth, underfit.<br>Scale features first. Slow on big data (no training, costly prediction).',
  pseudo: ['store all training points', 'for a new point q:', '  d = distance(q, every stored point)', '  nn = the k points with smallest d', '  return majority_label(nn)'],
  quiz: [{ q: 'k = 1 gives a boundary that is…', o: ['Very smooth', 'Very jagged and noise-sensitive', 'Always a straight line'], a: 1, why: 'With k=1 every single (possibly noisy) point carves out its own region.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Which class is the new point?', short: 'The problem', text: '<p>The white ring is a new, unlabelled point. Blue or green? <b>Click the canvas</b> to move it.</p><p>k-NN has no training phase. It just <b>remembers</b> all labelled points and decides when asked.</p>' },
    { tag: 'CONCEPT', title: 'Measure distance to everyone', short: 'Distances', hl: [3], text: '<p>Compute the straight-line (Euclidean) distance from the new point to <b>every</b> stored point. Brighter lines = closer.</p>' },
    { tag: 'CONCEPT', title: 'Keep the k nearest', short: 'k nearest', hl: [4], text: '<p>Sort by distance and keep only the <b>k</b> closest. The dashed circle just contains them.</p>' },
    { tag: 'CONCEPT', title: 'They vote', short: 'Vote', hl: [5], text: '<p>The majority label among the neighbours wins. The bars on the right show the vote and the sorted neighbour list.</p>' },
    { tag: 'TRY IT', title: 'Choose k: the decision map', short: 'Choose k', text: '<p>The background shows what k-NN would predict <b>everywhere</b>. Drag <b>k</b>: k=1 gives islands around noisy points (overfit); k=25 blurs everything (underfit).</p>', notice: 'k is a hyperparameter: pick it with validation data.' },
    { tag: 'RECAP', title: 'Pros & cons', short: 'Recap', text: '<p>✔ Simple, no training, works for any number of classes.<br>✘ Slow with lots of data, sensitive to feature scale and irrelevant features.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, q = { x: .1, y: .05 }, k = 5, st = 0, mapKey = '';
    const gen = () => { pts = DATA.gaussian(90, .26); mapKey = ''; };
    S.slider('k', 1, 25, 2, k, v => { k = v; }); S.btn('New data', gen); S.btn('Random point', () => { q = { x: R() * 1.4 - .7, y: R() * 1.4 - .7 }; });
    const sq = () => cv.h - 16;
    cv.on('down', (px, py) => { const a = cv.axes(8, 8, sq(), sq(), {}); if (a.inside(px, py)) q = { x: a.ix(px), y: a.iy(py) }; });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, sq(), sq(), {}).begin(); const all = pts.map(p => ({ p, d: dist(p, q) })).sort((x, y) => x.d - y.d), nn = all.slice(0, k), v = [0, 0]; nn.forEach(n => v[n.p.l]++); const far = all[all.length - 1].d;
      if (st >= 4) a.heat((x, y) => { const t = pts.map(p => ({ l: p.l, d: (p.x - x) ** 2 + (p.y - y) ** 2 })).sort((m, n) => m.d - n.d).slice(0, k); return probCol(mean(t.map(e => e.l))); }, 34);
      if (st === 1) all.forEach(n => a.line(q.x, q.y, n.p.x, n.p.y, `rgba(255,255,255,${.4 * (1 - n.d / far) ** 2})`, 1));
      if (st >= 2 && st < 5) { nn.forEach(n => a.line(q.x, q.y, n.p.x, n.p.y, 'rgba(255,255,255,.7)', 1.6)); a.circle(q.x, q.y, nn[k - 1].d / 2 * a.w, 'rgba(255,255,255,.6)', 1.5, [6, 5]); }
      pts.forEach(p => { const isN = st >= 2 && st < 5 && nn.some(n => n.p === p); a.dot(p.x, p.y, p.l ? K1 : K0, isN ? 7 : 4.8, isN ? '#fff' : '#0005'); });
      a.dot(q.x, q.y, st >= 3 ? (v[1] > v[0] ? K1 : K0) : '#111', 9, '#fff'); a.end('Click to move the new point');
      const rx = a.x + a.w + 14, rw = W - rx - 8; if (st >= 1) { cv.text(st >= 3 ? 'Nearest ' + k + ' neighbours (sorted)' : 'Closest points', rx, 24, { weight: 700, col: pal.text }); all.slice(0, Math.min(k, 9)).forEach((n, i) => { const y = 40 + i * 24, bw = (1 - n.d / far * .9) * (rw - 70); cv.g.fillStyle = n.p.l ? K1 : K0; cv.g.fillRect(rx + 56, y, bw, 16); cv.text('d=' + fx(n.d, 2), rx, y + 12, { size: 11 }); }); }
      if (st >= 3) { const y0 = 40 + Math.min(k, 9) * 24 + 24; cv.text('VOTE', rx, y0, { weight: 700, col: pal.text }); [[v[0], K0, 'blue'], [v[1], K1, 'green']].forEach(([n, c, name], i) => { cv.g.fillStyle = c; cv.g.fillRect(rx + 56, y0 + 12 + i * 28, n / k * (rw - 90), 20); cv.text(name + ' ' + n, rx, y0 + 27 + i * 28, { size: 12 }); }); cv.pill('→ ' + (v[1] > v[0] ? 'green' : 'blue'), rx + 56, y0 + 84, v[1] > v[0] ? K1 : K0); }
      S.chips([['k', k], ['BLUE VOTES', st >= 3 ? v[0] : '–'], ['ORANGE VOTES', st >= 3 ? v[1] : '–'], ['PREDICTION', st >= 3 ? (v[1] > v[0] ? 'green' : 'blue') : '–']]);
    }); gen();
    return { step(i) { st = i; } };
  }
});

lesson({
  id: 'naive-bayes', mod: 'cls', title: 'Naive Bayes & Probability', level: 'Intermediate', mins: 10, keys: 'bayes theorem prior likelihood posterior gaussian generative',
  learn: ['Bayes’ theorem: prior × likelihood', 'Class-conditional distributions', 'The posterior', 'How the prior moves the boundary'],
  cheat: '<b>Bayes</b>: P(c|x) = P(x|c)·P(c) / P(x)<br>Naive assumption: features independent given class, so P(x|c) = ΠP(xᵢ|c).<br>Fast, works with small data, great for text (spam).',
  pseudo: ['for each class c:', '  prior[c] = count(c) / n', '  mean[c], std[c] = stats of x in class c', 'for new x:', '  score[c] = prior[c] * pdf(x; mean[c], std[c])', '  posterior = score / sum(score)', '  return argmax(posterior)'],
  quiz: [{ q: 'The “naive” in Naive Bayes means…', o: ['The model is simple to code', 'Features are assumed independent given the class', 'It ignores the prior'], a: 1, why: 'That assumption lets us multiply per-feature likelihoods.' }],
  steps: [
    { tag: 'PROBLEM', title: 'A measurement, two possible classes', short: 'The problem', text: '<p>One feature, <code>x</code>, was measured for 200 items of two kinds. A new item has <code>x = 0.05</code> (click to move). Which kind is more probable?</p>' },
    { tag: 'CONCEPT', title: 'Prior: how common is each class?', short: 'Prior', hl: [2], text: '<p>Before looking at <code>x</code>, how likely is each class? The prior <b>P(class)</b> is just its share of the data. Use the slider to change the share of class B.</p>', notice: 'Rare diseases have tiny priors, which matters a lot.' },
    { tag: 'CONCEPT', title: 'Likelihood: how typical is x?', short: 'Likelihood', hl: [3], text: '<p>For each class, fit a bell curve (mean and standard deviation of its samples). <b>P(x | class)</b> is the curve height at our x.</p>' },
    { tag: 'CONCEPT', title: 'Posterior: combine them', short: 'Posterior', hl: [5, 6], text: '<p>Multiply: <code>prior × likelihood</code> for each class, then normalise so they sum to 1. That is <b>Bayes’ theorem</b>: the posterior P(class | x).</p>' },
    { tag: 'TRY IT', title: 'Priors move the boundary', short: 'Boundary', hl: [7], text: '<p>The line where the two weighted curves cross is the <b>decision boundary</b>. Slide the prior of B: the boundary shifts toward the rarer class.</p>' },
    { tag: 'RECAP', title: 'Why “naive”?', short: 'Recap', text: '<p>With many features we <b>multiply</b> one likelihood per feature, pretending they are independent. Often wrong, yet surprisingly effective for text classification and as a fast baseline.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let A, B, pB = .5, q = .05, st = 0;
    const gen = () => { A = Array.from({ length: 110 }, () => -.25 + gauss() * .2); B = Array.from({ length: 90 }, () => .3 + gauss() * .22); };
    const sd = a => Math.sqrt(mean(a.map(v => (v - mean(a)) ** 2))), pdf = (x, m, s) => Math.exp(-.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
    S.slider('prior P(B)', .05, .95, .05, pB, v => pB = v); S.btn('New samples', gen);
    cv.on('down', (px) => { const a = cv.axes(8, 8, cv.w * .64, cv.h - 16, { x0: -1, x1: 1 }); if (px < a.x + a.w) q = clamp(a.ix(px), -.95, .95); });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, mA = mean(A), sA = sd(A), mB = mean(B), sB = sd(B), pA = 1 - pB, hi = 2.6;
      const a = cv.axes(8, 8, W * .64, H - 16, { x0: -1, x1: 1, y0: 0, y1: hi }).begin({ ny: 5 });
      for (const [arr, c] of [[A, K0], [B, K1]]) { const bins = new Array(20).fill(0); arr.forEach(v => { const i = clamp(Math.floor((v + 1) / 2 * 20), 0, 19); bins[i]++; }); bins.forEach((n, i) => a.rect(-1 + i * .1 + .01, 0, -1 + (i + 1) * .1 - .01, n / (arr.length * .1) * (st >= 1 ? (c === K0 ? pA : pB) * 2 : 1), c + '44')); }
      const cA = [], cB = []; for (let x = -1; x <= 1.001; x += .01) { const wa = st >= 3 || st === 1 ? 1 : 1; cA.push([x, pdf(x, mA, sA) * (st >= 3 ? pA : 1)]); cB.push([x, pdf(x, mB, sB) * (st >= 3 ? pB : 1)]); }
      if (st >= 2) { a.poly(cA, K0, 3); a.poly(cB, K1, 3); }
      const lA = pdf(q, mA, sA), lB = pdf(q, mB, sB), jA = lA * pA, jB = lB * pB, Z = jA + jB, postB = jB / Z;
      a.line(q, 0, q, hi, '#fff', 2, [6, 5]); if (st >= 2) { a.dot(q, lA * (st >= 3 ? pA : 1), K0, 6, '#fff'); a.dot(q, lB * (st >= 3 ? pB : 1), K1, 6, '#fff'); }
      if (st >= 4) { let bx = null; for (let x = -.8; x < .8; x += .005) if ((pdf(x, mA, sA) * pA - pdf(x, mB, sB) * pB) * (pdf(x + .005, mA, sA) * pA - pdf(x + .005, mB, sB) * pB) < 0) bx = x; if (bx !== null) { a.line(bx, 0, bx, hi, pal.acc, 3); cv.pill('boundary', a.X(bx), a.y + 24, pal.acc, { center: true }); } }
      a.end(st >= 3 ? 'prior × likelihood  (histogram = data)' : 'Feature x — histograms of each class'); cv.text('x →', a.x + a.w - 24, a.y + a.h - 6, { size: 11 });
      const rx = a.x + a.w + 16, rw = W - rx - 8;
      if (st >= 1) { cv.text('PRIOR  P(class)', rx, 28, { weight: 700, col: pal.text }); [[pA, K0, 'A'], [pB, K1, 'B']].forEach(([p, c, n], i) => { cv.g.fillStyle = c; cv.g.fillRect(rx + 22, 38 + i * 24, p * (rw - 70), 16); cv.text(n, rx + 4, 51 + i * 24, { col: pal.text }); cv.text(fx(p, 2), rx + 26 + p * (rw - 70), 51 + i * 24, { size: 11 }); }); }
      if (st >= 2) { cv.text('LIKELIHOOD  P(x | class)', rx, 118, { weight: 700, col: pal.text }); cv.text('A: ' + fx(lA, 2) + '   B: ' + fx(lB, 2), rx, 138, { col: pal.text }); }
      if (st >= 3) { cv.text('POSTERIOR  P(class | x)', rx, 176, { weight: 700, col: pal.text }); [[1 - postB, K0, 'A'], [postB, K1, 'B']].forEach(([p, c, n], i) => { cv.g.fillStyle = c; cv.g.fillRect(rx + 22, 188 + i * 26, p * (rw - 70), 18); cv.text(n, rx + 4, 202 + i * 26, { col: pal.text }); cv.text(fx(p * 100, 0) + '%', rx + 26 + p * (rw - 70), 202 + i * 26, { size: 11 }); }); cv.pill('→ class ' + (postB > .5 ? 'B' : 'A'), rx + 22, 252, postB > .5 ? K1 : K0); cv.text('= ' + fx(jB, 3) + ' / (' + fx(jA, 3) + ' + ' + fx(jB, 3) + ')', rx, 282, { size: 11 }); }
      S.chips([['x', fx(q, 2)], ['PRIOR B', pB], ['P(B | x)', st >= 3 ? fx(postB, 3) : '–'], ['PREDICTION', st >= 3 ? (postB > .5 ? 'B' : 'A') : '–']]);
    }); gen();
    return { step(i) { st = i; } };
  }
});

lesson({
  id: 'decision-tree', mod: 'cls', title: 'Decision Trees', level: 'Intermediate', mins: 12, keys: 'tree gini impurity split entropy cart depth',
  learn: ['A tree is a chain of yes/no questions', 'Gini impurity measures how mixed a node is', 'Greedy search for the best split', 'Depth and overfitting'],
  cheat: '<b>Gini</b> = 2p(1−p) (0 = pure, 0.5 = fully mixed).<br>Split chosen to minimise weighted child Gini.<br>Greedy, recursive. Stop at max depth or pure leaves.<br>Deep trees overfit; limit depth or prune. No scaling needed.',
  pseudo: ['grow(node, depth):', '  if pure or depth == max: make leaf', '  for each feature f, threshold t:', '    score = weighted_gini(left, right)', '  pick (f, t) with lowest score', '  grow(left, depth+1)', '  grow(right, depth+1)'],
  quiz: [{ q: 'A leaf with Gini = 0 is…', o: ['Completely mixed', 'Pure (one class)', 'Empty'], a: 1, why: 'Gini is 0 only when all samples share one class.' }, { q: 'A very deep tree usually…', o: ['Overfits the training data', 'Underfits', 'Needs scaled features'], a: 0, why: 'It can carve a tiny region for every noisy point.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Separate the classes with questions', short: 'The problem', text: '<p>A decision tree classifies by asking simple questions about <b>one feature at a time</b>: “is x ≤ 0.1?” Each question cuts the plane with a vertical or horizontal line.</p><p>Right now there is one box containing everything.</p>' },
    { tag: 'CONCEPT', title: 'Impurity: how mixed is a box?', short: 'Gini impurity', hl: [4], text: '<p><b>Gini</b> = <code>2p(1−p)</code>. It is 0 for a pure box and 0.5 for a 50/50 mix. Our root starts near 0.5.</p>' },
    { tag: 'CONCEPT', title: 'Try every possible split', short: 'Scan splits', hl: [3, 4, 5], text: '<p>For each feature, try every threshold, compute the weighted Gini of the two resulting boxes, and keep the <b>lowest</b>. The chart (bottom right) shows that score along each axis: the dip is the winner.</p>' },
    { tag: 'TRY IT', title: 'Iterate: split a node', short: 'Iterate', hl: [3, 4, 5, 6, 7], text: '<p>Each iteration splits the next box in the tree (breadth-first). Watch lines appear on the left and the tree grow on the right. Boxes turn purer and the Gini in the log drops.</p>' },
    { tag: 'TRY IT', title: 'Depth controls overfitting', short: 'Depth', text: '<p>Raise <b>max depth</b> and iterate until done: the tree creates tiny boxes around single noisy points (overfit). Add noise to the data to see it clearly. Depth 2-4 is usually enough.</p>', notice: 'Training accuracy reaches 100% — but is the tree learning or memorising?' },
    { tag: 'RECAP', title: 'Strengths & weaknesses', short: 'Recap', text: '<p>✔ Easy to read, no scaling, mixes numeric/categorical.<br>✘ Unstable (small data change → very different tree) and prone to overfit. Next: combine many trees into a <b>forest</b>.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, root, order, depth = 3, st = 0, dsn = 'xor', noise = .08, last = null, it = 0;
    const gen = () => { pts = DATA[dsn](120, noise); reset(); };
    function mk(ps, d) { return { ps, d, n: ps.length, p1: ps.filter(q => q.l).length / (ps.length || 1), g: gini(ps) }; }
    function reset() { root = mk(pts, 0); order = [root]; last = null; it = 0; S.clearLog(); }
    function scan(nd) { const res = {}; for (const ax of ['x', 'y']) { const c = [], s = nd.ps.map(p => p[ax]).sort((a, b) => a - b); for (let i = 1; i < s.length; i++) { if (s[i] === s[i - 1]) continue; const t = (s[i] + s[i - 1]) / 2, L = nd.ps.filter(p => p[ax] <= t), Rr = nd.ps.filter(p => p[ax] > t); c.push([t, (L.length * gini(L) + Rr.length * gini(Rr)) / nd.ps.length]); } res[ax] = c; } return res; }
    function iter() { const nd = order.find(n => !n.L && n.d < depth && n.g > 1e-9 && n.n >= 2); if (!nd) { S.log('✓ no more splittable nodes'); return false; } const sp = bestSplit(nd.ps); if (!sp || sp.gain <= 1e-9) { nd.g = 0; return iter(); } last = { nd, sp, sc: scan(nd) }; nd.ax = sp.ax; nd.t = sp.t; nd.L = mk(nd.ps.filter(p => p[sp.ax] <= sp.t), nd.d + 1); nd.R = mk(nd.ps.filter(p => p[sp.ax] > sp.t), nd.d + 1); order.push(nd.L, nd.R); it++; S.log(`#${it} split ${sp.ax} ≤ ${fx(sp.t, 2)} (depth ${nd.d}): gini ${fx(nd.g, 3)} → ${fx(sp.g, 3)}  (n=${nd.n}→${nd.L.n}+${nd.R.n})`); return true; }
    S.runner({ iter, reset, ms: 600 }); S.slider('max depth', 1, 8, 1, depth, v => { depth = v; }); S.select('Data', ['xor', 'gaussian', 'moons', 'circle'], dsn, v => { dsn = v; gen(); }); S.slider('noise', 0, .25, .01, noise, v => { noise = v; gen(); });
    const leaves = (nd, out = []) => { nd.L ? (leaves(nd.L, out), leaves(nd.R, out)) : out.push(nd); return out; };
    function layout(nd, x0, x1, y, dy, out) { const m = (x0 + x1) / 2; out.set(nd, [m, y]); if (nd.L) { const lc = leaves(nd.L).length, rc = leaves(nd.R).length, mid = x0 + (x1 - x0) * lc / (lc + rc); layout(nd.L, x0, mid, y + dy, dy, out); layout(nd.R, mid, x1, y + dy, dy, out); } return out; }
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, sq = H - 16, a = cv.axes(8, 8, sq, sq, {}).begin();
      if (st >= 3) a.heat((x, y) => probCol(treeP(root, x, y)), 34);
      const lines = (nd, x0, x1, y0, y1) => { if (!nd.L || st < 3) return; if (nd.ax === 'x') { a.line(nd.t, y0, nd.t, y1, '#fff', 2); lines(nd.L, x0, nd.t, y0, y1); lines(nd.R, nd.t, x1, y0, y1); } else { a.line(x0, nd.t, x1, nd.t, '#fff', 2); lines(nd.L, x0, x1, y0, nd.t); lines(nd.R, x0, x1, nd.t, y1); } }; lines(root, -1, 1, -1, 1);
      pts.forEach(p => a.dot(p.x, p.y, p.l ? K1 : K0, 4.5, '#0005')); a.end('Feature space & splits');
      const rx = a.x + a.w + 10, rw = W - rx - 8;
      const th = cv.axes(rx, 8, rw, H * .56, {}).begin({ grid: false }); const pos = layout(root, th.x + 28, th.x + th.w - 28, th.y + 26, Math.min(46, (th.h - 50) / Math.max(1, depth)), new Map());
      for (const [nd, p] of pos) if (nd.L) { for (const c of [nd.L, nd.R]) { const q = pos.get(c); cv.g.strokeStyle = pal.mut; cv.g.lineWidth = 1.3; cv.g.beginPath(); cv.g.moveTo(...p); cv.g.lineTo(...q); cv.g.stroke(); } }
      for (const [nd, p] of pos) { const c = probCol(nd.p1), isLast = last && last.nd === nd; cv.g.fillStyle = `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`; cv.g.strokeStyle = isLast ? '#fff' : pal.line; cv.g.lineWidth = isLast ? 2.5 : 1; cv.g.beginPath(); cv.g.arc(p[0], p[1], nd.L ? 13 : 10, 0, 6.283); cv.g.fill(); cv.g.stroke(); if (nd.L) cv.text(nd.ax + '≤' + fx(nd.t, 2), p[0], p[1] - 17, { align: 'center', size: 10, col: pal.text }); else cv.text('n=' + nd.n, p[0], p[1] + 22, { align: 'center', size: 9 }); }
      th.end('Tree  (colour = class mix · white ring = last split)');
      const sc = cv.axes(rx, H * .56 + 16, rw, H * .44 - 24, { x0: -1, x1: 1, y0: 0, y1: .55 }).begin({ nx: 4, ny: 3 });
      const target = last ? last.nd : order.find(n => !n.L && n.g > 1e-9) || root, scn = last && last.nd === target ? last.sc : scan(target);
      if (st >= 2) { scn.x.length && sc.poly(scn.x.map(p => [p[0], p[1]]), K0, 2); scn.y.length && sc.poly(scn.y.map(p => [p[0], p[1]]), K1, 2); if (last) sc.dot(last.sp.t, last.sp.g, '#fff', 5, pal.acc); cv.text('— x', sc.x + 8, sc.y + sc.h - 8, { col: K0, size: 11 }); cv.text('— y', sc.x + 44, sc.y + sc.h - 8, { col: K1, size: 11 }); } sc.end('Weighted Gini for every threshold');
      const lv = leaves(root), acc = mean(pts.map(p => (treeP(root, p.x, p.y) > .5 ? 1 : 0) === p.l ? 1 : 0));
      S.chips([['SPLITS', it], ['LEAVES', lv.length], ['ROOT GINI', fx(root.g, 3)], ['TRAIN ACC', fx(acc * 100, 0) + '%'], ['MAX DEPTH', depth]]);
    }); gen();
    return { step(i) { st = i; if (i <= 1) reset(); } };
  }
});

lesson({
  id: 'svm', mod: 'cls', title: 'Perceptron & Support Vector Machines', level: 'Intermediate', mins: 12, keys: 'perceptron svm margin hinge support vectors linear classifier',
  learn: ['The perceptron update rule', 'Many separating lines exist', 'Maximum-margin idea (SVM)', 'Support vectors', 'Soft margin and C'],
  cheat: '<b>Perceptron</b>: if y·(w·x+b) ≤ 0: w += η·y·x, b += η·y.<br><b>SVM</b>: maximise margin 2/‖w‖; minimise ½‖w‖² + C·Σ hinge. Hinge = max(0, 1 − y(w·x+b)).<br>Only <b>support vectors</b> matter. Large C = hard margin; small C = softer, more tolerant.',
  pseudo: ['# perceptron', 'for each misclassified point (x, y):', '  w = w + lr * y * x', '  b = b + lr * y', '# svm: gradient step on', '#   0.5*|w|^2 + C * mean(max(0, 1 - y*(w.x+b)))', 'support vectors = points with margin <= 1'],
  quiz: [{ q: 'Which points define an SVM’s boundary?', o: ['All points equally', 'Only the support vectors', 'Only the outliers'], a: 1, why: 'Points far from the margin do not affect the solution.' }],
  steps: [
    { tag: 'CONCEPT', title: 'The perceptron: a mistake-driven line', short: 'Perceptron', hl: [2, 3, 4], text: '<p>A line <code>w·x + b = 0</code> separates the classes. Start with a random one. Whenever a point is on the <b>wrong side</b>, nudge the line toward it: <code>w ← w + η·y·x</code>.</p>' },
    { tag: 'TRY IT', title: 'Iterate: fix one mistake at a time', short: 'Iterate', hl: [2, 3, 4], text: '<p>Each iteration picks a misclassified point (white ring) and rotates the line. Stop when no point is wrong.</p>' },
    { tag: 'PROBLEM', title: 'But which line is best?', short: 'Many lines', text: '<p>Reset and run again: you get a <b>different</b> separating line each time, and some hug the data. A line close to one class is risky for new points.</p>' },
    { tag: 'CONCEPT', title: 'SVM: maximise the margin', short: 'Margin', hl: [5, 6], text: '<p>The SVM picks the line with the <b>widest empty street</b> (margin) between classes. Dashed lines are the street edges at <code>w·x + b = ±1</code>.</p>', notice: 'Width of the street = 2 / ‖w‖.' },
    { tag: 'TRY IT', title: 'Support vectors', short: 'Support vectors', hl: [7], text: '<p>Iterate until the line settles. The <b>ringed points</b> touching the street are the <b>support vectors</b>. Delete any other point and nothing changes.</p>' },
    { tag: 'TRY IT', title: 'Soft margin & C', short: 'Soft margin C', text: '<p>With overlapping classes no perfect line exists. <b>C</b> sets the trade-off: big C punishes every mistake (narrow street, overfit risk); small C tolerates some mistakes (wide street, smoother). Toggle <b>overlap</b> and change C.</p>' },
    { tag: 'RECAP', title: 'Beyond straight lines', short: 'Recap', text: '<p>Kernels let an SVM draw curved boundaries by implicitly mapping data to higher dimensions. A neural network learns such mappings itself, as you will see later.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, w, b, it, mode = 'perc', C = 50, overlap = false, st = 0, cur = null, lr = .1, lossH = [];
    const y = p => p.l ? 1 : -1, marg = p => y(p) * (w[0] * p.x + w[1] * p.y + b);
    const gen = () => { pts = DATA.gaussian(60, overlap ? .3 : .13); reset(); };
    function reset() { w = [gauss() * .5, gauss() * .5]; b = gauss() * .3; it = 0; cur = null; lossH = []; S.clearLog(); }
    function iter() {
      if (mode === 'perc') { const wr = pts.filter(p => marg(p) <= 0); if (!wr.length) { S.log('✓ no mistakes: converged'); cur = null; return false; } cur = wr[Math.floor(R() * wr.length)]; w[0] += lr * y(cur) * cur.x; w[1] += lr * y(cur) * cur.y; b += lr * y(cur); it++; S.log(`#${it} fix point (${fx(cur.x, 2)}, ${fx(cur.y, 2)}) → w=(${fx(w[0], 2)}, ${fx(w[1], 2)}) b=${fx(b, 2)}  mistakes left=${pts.filter(p => marg(p) <= 0).length}`); return it < 500; }
      for (let k = 0; k < 10; k++) { const g = [w[0], w[1], 0]; pts.forEach(p => { if (marg(p) < 1) { g[0] -= C * y(p) * p.x / pts.length; g[1] -= C * y(p) * p.y / pts.length; g[2] -= C * y(p) / pts.length; } }); w[0] -= .05 * g[0]; w[1] -= .05 * g[1]; b -= .05 * g[2]; }
      it++; const obj = .5 * (w[0] ** 2 + w[1] ** 2) + C * mean(pts.map(p => Math.max(0, 1 - marg(p)))); lossH.push(obj); S.log(`#${it} ‖w‖=${fx(Math.hypot(w[0], w[1]), 2)} margin=${fx(2 / Math.hypot(w[0], w[1]), 2)} objective=${fx(obj, 3)} SV=${pts.filter(p => marg(p) < 1.05).length}`); return it < 120;
    }
    S.runner({ iter, reset, ms: 350 }); S.slider('C', .1, 100, .1, C, v => C = v); S.toggle('overlap classes', false, v => { overlap = v; gen(); }); S.btn('New data', gen);
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, {}).begin(); const nrm = Math.hypot(w[0], w[1]) || 1e-6;
      const pl = (c, col, wd, dash) => { const ox = -c * w[0] / (nrm * nrm), oy = -c * w[1] / (nrm * nrm), dx = -w[1] / nrm, dy = w[0] / nrm; a.line(ox - dx * 4, oy - dy * 4, ox + dx * 4, oy + dy * 4, col, wd, dash); };
      if (st >= 3) { a.poly([[-4, -4]], '#0000'); const f = (c, col) => pl(c + b - b, col); const sh = (off) => { const ox = (off - b) * w[0] / (nrm * nrm), oy = (off - b) * w[1] / (nrm * nrm), dx = -w[1] / nrm, dy = w[0] / nrm; a.line(ox - dx * 4, oy - dy * 4, ox + dx * 4, oy + dy * 4, 'rgba(255,255,255,.55)', 1.5, [6, 5]); }; sh(1); sh(-1); }
      const ox = -b * w[0] / (nrm * nrm), oy = -b * w[1] / (nrm * nrm), dx = -w[1] / nrm, dy = w[0] / nrm; a.line(ox - dx * 4, oy - dy * 4, ox + dx * 4, oy + dy * 4, '#fff', 3);
      pts.forEach(p => { const sv = mode === 'svm' && st >= 4 && marg(p) < 1.05, bad = mode === 'perc' && marg(p) <= 0; a.dot(p.x, p.y, p.l ? K1 : K0, sv ? 7 : 5, sv ? '#fff' : bad ? '#ff4d4d' : '#0005'); }); if (cur) a.circle(cur.x, cur.y, 12, '#fff', 3); a.end(mode === 'perc' ? 'Perceptron — red ring = misclassified' : 'Linear SVM — dashed = margin');
      const a2 = cv.axes(a.x + a.w + 12, 8, W - a.x - a.w - 20, H * .5, { x0: 0, x1: 4, y0: -3, y1: 3 }).begin({ grid: false });
      a2.end(mode === 'svm' ? 'Margin (street width)' : 'Why the margin matters'); const mw = mode === 'svm' ? clamp(2 / nrm, 0, 5) : 0; if (mode === 'svm') { cv.g.fillStyle = 'rgba(255,255,255,.12)'; cv.g.fillRect(a2.x + 20, a2.y + a2.h / 2 - mw * 20, a2.w - 40, mw * 40); cv.text('width ' + fx(mw, 2), a2.x + a2.w / 2, a2.y + a2.h / 2 + 4, { align: 'center', col: pal.text, weight: 700 }); } else cv.text('Perceptron: any separating line', a2.x + a2.w / 2, a2.y + a2.h / 2, { align: 'center' });
      const a3 = cv.axes(a.x + a.w + 12, H * .5 + 16, W - a.x - a.w - 20, H * .5 - 24, { x0: 0, x1: Math.max(30, it), y0: 0, y1: Math.max(.5, ...lossH) }).begin({ nx: 4, ny: 3 }); if (mode === 'svm' && lossH.length > 1) a3.poly(lossH.map((v, i) => [i, v]), '#ff6b9a', 2.5); a3.end(mode === 'svm' ? 'SVM objective per iteration' : 'Mistakes: ' + pts.filter(p => marg(p) <= 0).length);
      S.chips([['MODE', mode === 'perc' ? 'perceptron' : 'SVM'], ['ITERATION', it], ['MISTAKES', pts.filter(p => marg(p) <= 0).length], ['SUPPORT VECTORS', mode === 'svm' ? pts.filter(p => marg(p) < 1.05).length : '–'], ['C', mode === 'svm' ? C : '–']]);
    }); gen();
    return { step(i) { st = i; const m = i <= 2 ? 'perc' : 'svm'; if (m !== mode) { mode = m; reset(); if (m === 'svm') { w = [.2, .2]; b = 0; } } if (i === 0) reset(); } };
  }
});
