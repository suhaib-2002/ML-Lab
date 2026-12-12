/* Module 6: Semi-Supervised Learning */
lesson({
  id: 'label-spreading', mod: 'semi', title: 'Label Spreading (Graph-Based)', level: 'Intermediate', mins: 10, keys: 'semi-supervised label propagation unlabelled manifold cluster assumption',
  learn: ['Why unlabelled data is useful', 'The cluster / smoothness assumption', 'Spreading labels through neighbours', 'Comparing with labels-only learning'],
  cheat: '<b>Semi-supervised</b>: few labelled + many unlabelled points.<br><b>Assumption</b>: points that are close (or in the same dense region) share a label.<br><b>Label spreading</b>: repeatedly give each unlabelled point the label of its nearest labelled neighbour, so labels flow along the data’s shape.',
  pseudo: ['labelled = a few seeds (with labels)', 'unlabelled = everything else', 'repeat until unlabelled is empty:', '  find unlabelled u closest to any labelled point l', '  label[u] = label[l]', '  move u into labelled', 'evaluate against hidden truth'],
  quiz: [{ q: 'Semi-supervised learning relies on the assumption that…', o: ['Labels are random', 'Nearby / same-cluster points share labels', 'More features are always better'], a: 1, why: 'That is the smoothness/cluster assumption that lets labels propagate.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Labels are expensive', short: 'The problem', text: '<p>Imagine two crescents of points. A doctor labelled just <b>one point per class</b> (big white rings). The other points are grey: <b>unlabelled</b>. Collecting labels is slow and costly; raw data is cheap.</p>' },
    { tag: 'CONCEPT', title: 'Labels-only baseline', short: 'Baseline', text: '<p>A supervised model sees only the 2 labelled points. Its prediction map (background, nearest-labelled-point rule) is a <b>straight cut</b> between them, ignoring the crescent shapes. Baseline accuracy is shown in the chips.</p>' },
    { tag: 'CONCEPT', title: 'Use the shape of the data', short: 'Assumption', text: '<p>Key assumption: <b>points close together, along a dense chain, share a label</b>. The faint graph connects nearby points. A label can hop from neighbour to neighbour along a crescent.</p>' },
    { tag: 'TRY IT', title: 'Iterate: spread the labels', short: 'Iterate', hl: [3, 4, 5, 6], text: '<p>Each iteration labels the unlabelled point nearest to any labelled one, copying its label. A line shows who it learnt from. Labels flow along each crescent.</p>', notice: 'Raise “points per iteration” for faster spreading.' },
    { tag: 'TRY IT', title: 'Compare accuracy', short: 'Compare', hl: [7], text: '<p>Tick <b>Reveal true labels</b> to check. The accuracy curve (right) rises well above the labels-only baseline (dashed): unlabelled data improved the model.</p>' },
    { tag: 'RECAP', title: 'When does it fail?', short: 'Recap', text: '<p>If classes overlap or a noisy bridge links two clusters, a wrong label can flow across. Quality depends on the assumption holding. More seeds make it robust (try 3 labels per class).</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, lab, par, seeds = 1, batch = 3, truth = false, st = 0, base, accH = [], accB = 0, base1;
    const gen = () => { pts = DATA.moons(200, .06); reset(); };
    function acc(lb) { const known = lb.map((v, i) => v >= 0 ? i : -1).filter(i => i >= 0); return mean(pts.map((p, i) => { let y = lb[i]; if (y < 0) { let bd = 1e9; known.forEach(j => { const d = dist(p, pts[j]); if (d < bd) { bd = d; y = lb[j]; } }); } return y === p.l ? 1 : 0; })); }
    function reset() { lab = pts.map(() => -1); par = pts.map(() => -1); for (const c of [0, 1]) shuffle(pts.map((_, i) => i).filter(i => pts[i].l === c)).slice(0, seeds).forEach(i => lab[i] = c); base = lab.slice(); accB = acc(base); accH = [accB]; S.clearLog(); }
    const unl = () => lab.filter(v => v < 0).length;
    function iter() { for (let s = 0; s < batch; s++) { let bi = -1, bj = -1, bd = 1e9; pts.forEach((p, i) => { if (lab[i] >= 0) return; pts.forEach((q, j) => { if (lab[j] < 0) return; const d = dist(p, q); if (d < bd) { bd = d; bi = i; bj = j; } }); }); if (bi < 0) break; lab[bi] = lab[bj]; par[bi] = bj; if (s === batch - 1 || !unl()) S.log(`point ${bi} ← label ${lab[bj] ? 'B' : 'A'} from point ${bj} (distance ${fx(bd, 3)}) · ${unl()} unlabelled left`); } accH.push(acc(lab)); return unl() > 0; }
    S.runner({ iter, reset, ms: 160, label: 'Spread' }); S.btn('Spread all', () => { while (unl()) iter(); }); S.slider('labels / class', 1, 5, 1, seeds, v => { seeds = v; reset(); }); S.slider('points / iteration', 1, 15, 1, batch, v => batch = v); S.toggle('Reveal true labels', false, v => truth = v); S.btn('New data', gen);
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, {}).begin();
      if (st === 1 || st === 2 && false) a.heat((x, y) => { let bd = 1e9, c = 0; base.forEach((l, i) => { if (l >= 0) { const d = (pts[i].x - x) ** 2 + (pts[i].y - y) ** 2; if (d < bd) { bd = d; c = l; } } }); return probCol(c); }, 40);
      if (st === 2) { cv.g.strokeStyle = 'rgba(255,255,255,.13)'; pts.forEach((p, i) => pts.forEach((q, j) => { if (j > i && dist(p, q) < .17) a.line(p.x, p.y, q.x, q.y, 'rgba(255,255,255,.13)', 1); })); }
      if (st >= 3) pts.forEach((p, i) => { if (par[i] >= 0) a.line(p.x, p.y, pts[par[i]].x, pts[par[i]].y, (lab[i] ? K1 : K0) + '88', 1.6); });
      pts.forEach((p, i) => { const l = truth ? p.l : (st >= 3 ? lab[i] : base[i]), seed = base[i] >= 0; a.dot(p.x, p.y, l < 0 ? '#8a8a96' : l ? K1 : K0, seed ? 9 : 4.6, seed ? '#fff' : null); }); a.end(truth ? 'True labels (hidden in real life)' : 'Labelled (rings) & unlabelled (grey) points');
      const rx = a.x + a.w + 12, rw = W - rx - 8, g = cv.axes(rx, 8, rw, H - 16, { x0: 0, x1: Math.max(20, accH.length), y0: .4, y1: 1 }).begin({ nx: 4, ny: 6 }); g.line(0, accB, Math.max(20, accH.length), accB, K1, 2, [6, 5]); if (st >= 3) g.poly(accH.map((v, i) => [i, clamp(v, .4, 1)]), '#5fd68a', 3); g.end('Accuracy vs iteration'); cv.pill('labels-only', g.x + 12, g.y + H * .55, '#4d7c0f'); cv.pill('with unlabelled data', g.x + 12, g.y + H * .55 + 28, '#2f9e5b');
      S.chips([['LABELLED', pts.length - unl()], ['UNLABELLED', unl()], ['LABELS-ONLY ACC', fx(accB * 100, 0) + '%'], ['SEMI-SUP ACC', st >= 3 ? fx(accH[accH.length - 1] * 100, 0) + '%' : '–']]);
    }); gen();
    return { step(i) { st = i; if (i <= 2) { lab = base.slice(); par = pts.map(() => -1); accH = [accB]; } } };
  }
});

lesson({
  id: 'self-training', mod: 'semi', title: 'Self-Training with Pseudo-Labels', level: 'Intermediate', mins: 10, keys: 'self-training pseudo label confidence semi-supervised logistic',
  learn: ['Training on a few labels first', 'Predicting unlabelled points', 'Keeping only confident pseudo-labels', 'Retraining and improving'],
  cheat: '<b>Self-training</b>: train on labelled → predict unlabelled → keep high-confidence predictions as pseudo-labels → retrain → repeat.<br>Risk: confirmation bias (wrong pseudo-labels reinforce themselves). Use a high confidence threshold.',
  pseudo: ['model = train(labelled)', 'repeat:', '  probs = model.predict_proba(unlabelled)', '  confident = probs where max(p) > threshold', '  labelled += confident with pseudo-labels', '  model = train(labelled)'],
  quiz: [{ q: 'The main risk of self-training is…', o: ['It uses too much labelled data', 'Wrong pseudo-labels get reinforced', 'It cannot use classifiers'], a: 1, why: 'Errors in pseudo-labels feed back into training (confirmation bias).' }],
  steps: [
    { tag: 'PROBLEM', title: '6 labels, 150 unknowns', short: 'The problem', text: '<p>Two overlapping groups. We only know the labels of <b>3 points per class</b> (white rings). Everything else is grey.</p>' },
    { tag: 'CONCEPT', title: 'Train on what we have', short: 'Initial model', hl: [1], text: '<p>Fit a logistic-regression classifier on the 6 labelled points. The boundary (white line) is rough because it saw so little data.</p>' },
    { tag: 'CONCEPT', title: 'Confident predictions become labels', short: 'Pseudo-labels', hl: [3, 4], text: '<p>Predict every grey point. Those far from the boundary have probability near 0 or 1: the model is <b>confident</b>. We trust them and adopt their predicted label as a <b>pseudo-label</b>.</p>' },
    { tag: 'TRY IT', title: 'Iterate: retrain and repeat', short: 'Iterate', hl: [2, 3, 4, 5, 6], text: '<p>Each iteration adds the most-confident pseudo-labels, retrains, and the boundary shifts. Compare accuracy (vs hidden truth) to the starting model.</p>' },
    { tag: 'TRY IT', title: 'Confidence threshold', short: 'Threshold', text: '<p>Lower the <b>points added per iteration</b> or raise the threshold to be careful; adding too many uncertain points can drag the boundary the wrong way. Try several New data draws and see when it helps or hurts.</p>', notice: 'Self-training can also make things worse: always validate.' },
    { tag: 'RECAP', title: 'Related ideas', short: 'Recap', text: '<p>Modern variants: consistency regularisation, FixMatch, co-training. They all use unlabelled data to make the model <b>predict consistently</b>.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, lab, isP, w, b, seeds = 3, add = 6, st = 0, acc0, accH, it;
    const gen = () => { pts = DATA.gaussian(160, .27); reset(); };
    function fit() { w = [0, 0]; b = 0; const L = pts.map((p, i) => ({ p, y: lab[i] })).filter(o => o.y >= 0); for (let k = 0; k < 300; k++) { let g0 = 0, g1 = 0, g2 = 0; L.forEach(o => { const e = sigm(w[0] * o.p.x + w[1] * o.p.y + b) - o.y; g0 += e * o.p.x; g1 += e * o.p.y; g2 += e; }); w[0] -= 1.2 * g0 / L.length; w[1] -= 1.2 * g1 / L.length; b -= 1.2 * g2 / L.length; } }
    const accF = () => mean(pts.map(p => (w[0] * p.x + w[1] * p.y + b > 0 ? 1 : 0) === p.l ? 1 : 0));
    function reset() { lab = pts.map(() => -1); isP = pts.map(() => false); for (const c of [0, 1]) shuffle(pts.map((_, i) => i).filter(i => pts[i].l === c)).slice(0, seeds).forEach(i => lab[i] = c); fit(); acc0 = accF(); accH = [acc0]; it = 0; S.clearLog(); }
    const unl = () => lab.filter(v => v < 0).length;
    function iter() { const cand = pts.map((p, i) => ({ i, p: sigm(w[0] * p.x + w[1] * p.y + b) })).filter(o => lab[o.i] < 0).sort((a, c) => Math.abs(c.p - .5) - Math.abs(a.p - .5)).slice(0, add); if (!cand.length) return false; cand.forEach(o => { lab[o.i] = o.p > .5 ? 1 : 0; isP[o.i] = true; }); fit(); it++; const a = accF(); accH.push(a); const wrong = cand.filter(o => (o.p > .5 ? 1 : 0) !== pts[o.i].l).length; S.log(`#${it} +${cand.length} pseudo-labels (conf ≥ ${fx(Math.abs(cand[cand.length - 1].p - .5) * 2 + 0, 2)}), ${wrong} wrong · accuracy ${fx(a * 100, 1)}%`); return unl() > 0; }
    S.runner({ iter, reset, ms: 420 }); S.slider('labels / class', 1, 6, 1, seeds, v => { seeds = v; reset(); }); S.slider('added / iteration', 1, 20, 1, add, v => add = v); S.btn('New data', gen);
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, {}).begin(); if (st >= 1) a.heat((x, y) => probCol(sigm(w[0] * x + w[1] * y + b)), 40);
      pts.forEach((p, i) => { const l = lab[i], seed = l >= 0 && !isP[i]; let col = l < 0 ? '#8a8a96' : l ? K1 : K0; if (st === 2 && l < 0) { const pr = sigm(w[0] * p.x + w[1] * p.y + b); if (Math.abs(pr - .5) > .4) col = pr > .5 ? K1 : K0; } a.dot(p.x, p.y, col, seed ? 9 : 4.8, seed ? '#fff' : isP[i] ? '#ffffff88' : null); });
      const nw = Math.hypot(w[0], w[1]); if (st >= 1 && nw > 1e-3) { const ox = -b * w[0] / (nw * nw), oy = -b * w[1] / (nw * nw), dx = -w[1] / nw, dy = w[0] / nw; a.line(ox - dx * 3, oy - dy * 3, ox + dx * 3, oy + dy * 3, '#fff', 3, [8, 6]); } a.end('Rings = true labels · faint ring = pseudo-label');
      const rx = a.x + a.w + 12, g = cv.axes(rx, 8, W - rx - 8, H - 16, { x0: 0, x1: Math.max(12, accH.length), y0: .5, y1: 1 }).begin({ nx: 4, ny: 5 }); g.line(0, acc0, Math.max(12, accH.length), acc0, K1, 2, [6, 5]); if (st >= 3) g.poly(accH.map((v, i) => [i, clamp(v, .5, 1)]), '#5fd68a', 3); g.end('Accuracy per iteration (dashed = start)');
      S.chips([['LABELLED', pts.length - unl()], ['PSEUDO-LABELS', isP.filter(Boolean).length], ['START ACC', fx(acc0 * 100, 0) + '%'], ['ACCURACY NOW', fx(accF() * 100, 0) + '%']]);
    }); gen();
    return { step(i) { st = i; if (i <= 2) { lab = lab.map((l, k) => isP[k] ? -1 : l); isP = pts.map(() => false); fit(); accH = [accF()]; acc0 = accH[0]; } } };
  }
});
