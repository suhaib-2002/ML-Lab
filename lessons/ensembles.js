/* Module 4: Ensembles */
lesson({
  id: 'random-forest', mod: 'ens', title: 'Random Forests (Bagging)', level: 'Intermediate', mins: 10, keys: 'bagging bootstrap forest ensemble variance voting',
  learn: ['Bootstrap sampling', 'Why one deep tree is unstable', 'Averaging many different trees', 'Out-of-sample accuracy improves with more trees'],
  cheat: '<b>Bagging</b>: train each model on a bootstrap sample (random rows with replacement), then average/vote.<br><b>Random forest</b> = bagging + random feature choice at each split.<br>Reduces variance, rarely overfits more with more trees.',
  pseudo: ['forest = []', 'repeat n_trees times:', '  sample = bootstrap(train)   # rows with replacement', '  tree   = grow_tree(sample, random features per split)', '  forest.append(tree)', 'predict(x) = majority_vote(tree(x) for tree in forest)'],
  quiz: [{ q: 'Why does averaging many different trees help?', o: ['It reduces variance (errors cancel out)', 'It makes each tree deeper', 'It removes the need for data'], a: 0, why: 'Each tree overfits differently; their average is smoother and more stable.' }],
  steps: [
    { tag: 'PROBLEM', title: 'One deep tree is unstable', short: 'The problem', text: '<p>A single deep decision tree fits the training data almost perfectly but its boundary is jagged and changes a lot with the data. It <b>overfits</b>: high variance.</p>' },
    { tag: 'CONCEPT', title: 'Bootstrap: resample the data', short: 'Bootstrap', hl: [3], text: '<p>Draw a new training set by sampling rows <b>with replacement</b>. About 63% of distinct points appear (white rings), some twice, others not at all. Each tree sees a slightly different world.</p>' },
    { tag: 'CONCEPT', title: 'Grow a tree on each sample', short: 'Many trees', hl: [4, 5], text: '<p>Train one tree per bootstrap sample, also choosing a random feature at each split. The small maps show each tree’s boundary: all different and individually noisy.</p>' },
    { tag: 'TRY IT', title: 'Iterate: add a tree, vote', short: 'Iterate', hl: [2, 3, 4, 5, 6], text: '<p>Each iteration adds one tree. The big map is the <b>average vote</b>: it gets smoother and more accurate. The curve shows accuracy on <b>fresh test points</b> improving as trees accumulate.</p>', notice: 'Compare against the single-tree accuracy (dashed line).' },
    { tag: 'RECAP', title: 'Wisdom of crowds', short: 'Recap', text: '<p>Many noisy but different models, averaged, beat one model. Random forests are a strong default for tabular data: little tuning, handle mixed features, resist overfitting.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let train, test, trees, ib, st = 0, depth = 6, accs, single, dsn = 'moons';
    const gen = () => { train = DATA[dsn](120, .2); test = DATA[dsn](200, .2); reset(); };
    function reset() { trees = []; ib = []; accs = []; single = growTree(train, depth); S.clearLog(); }
    const predict = (x, y) => trees.length ? mean(trees.map(t => treeP(t, x, y))) : .5, acc = (ds, f) => mean(ds.map(p => (f(p.x, p.y) > .5 ? 1 : 0) === p.l ? 1 : 0));
    function iter() { const n = train.length, bag = Array.from({ length: n }, () => train[Math.floor(R() * n)]); const tr = growTree(bag, depth, () => [R() < .5 ? 'x' : 'y']); trees.push(tr); ib.push(new Set(bag)); const a = acc(test, predict); accs.push(a); S.log(`#${trees.length} tree: ${new Set(bag).size}/${n} unique rows · forest test acc ${fx(a * 100, 1)}% · this tree alone ${fx(acc(test, (x, y) => treeP(tr, x, y)) * 100, 1)}%`); return trees.length < 40; }
    S.runner({ iter, reset, ms: 300, label: 'Add tree' }); S.slider('tree depth', 2, 10, 1, depth, v => { depth = v; reset(); }); S.select('Data', ['moons', 'circle', 'xor'], dsn, v => { dsn = v; gen(); }); S.btn('New data', gen);
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, {}).begin();
      if (st === 0) a.heat((x, y) => probCol(treeP(single, x, y)), 40); else if (trees.length) a.heat((x, y) => probCol(predict(x, y)), 40);
      train.forEach(p => a.dot(p.x, p.y, p.l ? K1 : K0, 4.5, st === 1 && trees.length && ib[ib.length - 1].has(p) ? '#fff' : '#0005')); a.end(st === 0 ? 'ONE deep tree' : 'Forest vote (' + trees.length + ' trees)');
      if (st === 1 && !trees.length) cv.text('Press “Add tree” to draw a bootstrap sample', a.x + a.w / 2, a.y + a.h - 12, { align: 'center', col: pal.text });
      const rx = a.x + a.w + 10, rw = W - rx - 8, cols = 4, tw = (rw - (cols - 1) * 6) / cols, th = Math.min(tw, (H * .5 - 10) / 2);
      for (let i = 0; i < 8; i++) { const c = i % cols, r = Math.floor(i / cols), ax = cv.axes(rx + c * (tw + 6), 8 + r * (th + 6), tw, th, {}).begin({ grid: false }); const t = trees[trees.length - 1 - i]; if (t && st >= 2) ax.heat((x, y) => probCol(treeP(t, x, y)), 16); ax.end(t && st >= 2 ? 'tree ' + (trees.length - i) : ''); }
      const ac = cv.axes(rx, 8 + 2 * (th + 6) + 8, rw, H - (8 + 2 * (th + 6) + 8) - 8, { x0: 1, x1: 40, y0: .6, y1: 1 }).begin({ nx: 4, ny: 4 }); const sa = acc(test, (x, y) => treeP(single, x, y)); ac.line(1, sa, 40, sa, K1, 2, [6, 5]); if (accs.length > 1) ac.poly(accs.map((v, i) => [i + 1, clamp(v, .6, 1)]), '#5fd68a', 2.5); ac.end('Test accuracy vs #trees  (dashed = single tree)');
      S.chips([['TREES', trees.length], ['SINGLE TREE TEST ACC', fx(sa * 100, 1) + '%'], ['FOREST TEST ACC', accs.length ? fx(accs[accs.length - 1] * 100, 1) + '%' : '–'], ['DEPTH', depth]]);
    }); gen();
    return { step(i) { st = i; } };
  }
});

lesson({
  id: 'gradient-boosting', mod: 'ens', title: 'Gradient Boosting', level: 'Intermediate', mins: 12, keys: 'boosting residual stump xgboost gradient boosted trees weak learner',
  learn: ['Weak learners (stumps)', 'Fitting the residuals', 'Learning rate (shrinkage)', 'Adding models sequentially'],
  cheat: '<b>Boosting</b>: models are added <i>sequentially</i>, each fixing the previous errors.<br>F₀ = mean(y). Repeat: r = y − F; fit weak tree h to r; F += η·h.<br>η small + many rounds = best accuracy. Too many rounds → overfit. (XGBoost, LightGBM)',
  pseudo: ['F = mean(y)                # start simple', 'repeat for m = 1..M:', '  residual = y - F(x)       # what is still wrong', '  h = fit_stump(x, residual)', '  F = F + lr * h(x)         # add a correction', 'predict(x) = F(x)'],
  quiz: [{ q: 'In gradient boosting each new tree is trained to predict…', o: ['The original labels', 'The current residual errors', 'Random noise'], a: 1, why: 'It targets what the ensemble still gets wrong.' }],
  steps: [
    { tag: 'PROBLEM', title: 'A weak model fits badly', short: 'The problem', hl: [1], text: '<p>The curve is smooth and nonlinear. We start with the simplest prediction: the <b>mean</b> of y, a flat line. The vertical bars show how wrong it is.</p>' },
    { tag: 'CONCEPT', title: 'A stump: one question', short: 'Stump', hl: [4], text: '<p>A <b>stump</b> is a tree with one split: “if x &lt; t predict a, else predict b”. On its own it is a terrible model, a <b>weak learner</b>.</p>' },
    { tag: 'CONCEPT', title: 'Fit the residuals', short: 'Residuals', hl: [3, 4], text: '<p>Bottom plot: the <b>residuals</b> (truth − current prediction). The next stump is fit to <i>these</i>, finding the split that explains the most remaining error.</p>' },
    { tag: 'TRY IT', title: 'Iterate: add a correction', short: 'Iterate', hl: [2, 3, 4, 5], text: '<p>Each iteration: compute residuals → fit a stump → add <code>η × stump</code> to the prediction. Watch the staircase approach the curve while the residuals shrink.</p>' },
    { tag: 'TRY IT', title: 'Learning rate & rounds', short: 'Learning rate', text: '<p>A small η takes smaller, safer steps (needs more rounds). A big η fits fast but can overfit noise. Run 60+ rounds on noisy data and watch the <b>test error</b> bottom out then creep up.</p>' },
    { tag: 'RECAP', title: 'Why it dominates tabular data', short: 'Recap', text: '<p>Boosting = a sequence of small corrections. Implementations like XGBoost, LightGBM and CatBoost win most tabular-data competitions.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95), f = x => Math.sin(3 * x) * .6 + .2 * x; let tr, te, F0, stumps, lr = .3, st = 0, mseTr, mseTe, last = null;
    const gen = () => { reseed(5); tr = DATA.curve(60, f, .14); te = DATA.curve(60, f, .14); R = mulberry(Date.now() & 0xffff); reset(); };
    const Fx = x => stumps.reduce((s, h) => s + lr * (x <= h.t ? h.a : h.b), F0);
    function reset() { F0 = mean(tr.map(p => p.y)); stumps = []; last = null; upd(); S.clearLog(); }
    function upd() { mseTr = mean(tr.map(p => (Fx(p.x) - p.y) ** 2)); mseTe = mean(te.map(p => (Fx(p.x) - p.y) ** 2)); hist.push([mseTr, mseTe]); }
    let hist = [];
    function bestStump(res) { const s = tr.map((p, i) => ({ x: p.x, r: res[i] })).sort((a, b) => a.x - b.x); let best = null, tot = s.reduce((a, b) => a + b.r, 0), sl = 0; for (let i = 0; i < s.length - 1; i++) { sl += s[i].r; const nl = i + 1, nr = s.length - nl, a = sl / nl, b = (tot - sl) / nr, sse = -(a * a * nl + b * b * nr); if (!best || sse < best.sse) best = { t: (s[i].x + s[i + 1].x) / 2, a, b, sse }; } return best; }
    function iter() { const res = tr.map(p => p.y - Fx(p.x)), h = bestStump(res); stumps.push(h); last = h; hist = hist.slice(0, stumps.length); upd(); S.log(`#${stumps.length} stump: x ≤ ${fx(h.t, 2)} → ${fx(h.a, 2)} else ${fx(h.b, 2)}  | train MSE ${fx(mseTr, 4)} test MSE ${fx(mseTe, 4)}`); return stumps.length < 150; }
    const rn = S.runner({ iter: () => { let r; for (let i = 0; i < turbo; i++) r = iter(); return r; }, reset: () => { hist = []; reset(); }, ms: 250, label: 'Add stump' }); let turbo = 1; S.slider('η', .05, 1, .05, lr, v => { lr = v; hist = []; reset(); }); S.btn('+10 rounds', () => { for (let i = 0; i < 10; i++) iter(); }); S.btn('New data', () => { hist = []; gen(); });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a1 = cv.axes(8, 8, W * .62 - 12, H * .58 - 10, { x0: -1, x1: 1, y0: -1.2, y1: 1.2 }).begin(); const p = []; for (let x = -1; x <= 1.001; x += .01) p.push([x, Fx(x)]);
      const tp = []; for (let x = -1; x <= 1.001; x += .02) tp.push([x, f(x)]); a1.poly(tp, 'rgba(95,214,138,.55)', 2, [6, 5]);
      if (st >= 0 && st <= 2) tr.forEach(q => a1.line(q.x, q.y, q.x, Fx(q.x), 'rgba(255,200,60,.55)', 1.5)); tr.forEach(q => a1.dot(q.x, q.y, K0, 4)); a1.poly(p, pal.acc, 3.2); if (last && st >= 2) a1.line(last.t, -1.2, last.t, 1.2, '#fff', 1.5, [5, 5]); a1.end('Prediction F(x) = mean + η·Σ stumps');
      const a2 = cv.axes(8, H * .58 + 8, W * .62 - 12, H * .42 - 16, { x0: -1, x1: 1, y0: -1, y1: 1 }).begin({ ny: 4 }); if (st >= 2) { tr.forEach(q => a2.dot(q.x, q.y - Fx(q.x), '#ffc83c', 3.5)); if (stumps.length) { const hh = bestStump(tr.map(q => q.y - Fx(q.x))); a2.poly([[-1, hh.a], [hh.t, hh.a], [hh.t, hh.b], [1, hh.b]], '#fff', 2.5); } } a2.end('Residuals  y − F(x)   (white = next stump)');
      const a3 = cv.axes(W * .62 + 4, 8, W * .38 - 12, H - 16, { x0: 0, x1: Math.max(20, hist.length), y0: 0, y1: .5 }).begin({ nx: 4, ny: 5 }); if (hist.length > 1) { a3.poly(hist.map((h, i) => [i, Math.min(.5, h[0])]), K0, 2.5); a3.poly(hist.map((h, i) => [i, Math.min(.5, h[1])]), K1, 2.5); cv.pill('train', a3.x + 10, a3.y + 34, K0); cv.pill('test', a3.x + 70, a3.y + 34, K1); } a3.end('MSE per round');
      S.chips([['ROUNDS', stumps.length], ['TRAIN MSE', fx(mseTr, 4)], ['TEST MSE', fx(mseTe, 4)], ['η', lr]]);
    }); gen();
    return { step(i) { st = i; if (i < 3) { hist = []; reset(); } } };
  }
});
