/* Module 1: Foundations */
lesson({
  id: 'what-is-ml', mod: 'found', title: 'What is Machine Learning?', level: 'Beginner', mins: 8, keys: 'supervised unsupervised semi reinforcement paradigm',
  learn: ['How ML differs from ordinary programming', 'Supervised learning', 'Unsupervised learning', 'Semi-supervised learning', 'Reinforcement learning'],
  cheat: '<b>ML</b> = learn rules from data instead of writing them.<br><b>Supervised</b>: inputs + answers. <b>Unsupervised</b>: inputs only. <b>Semi</b>: few answers + many inputs. <b>RL</b>: act, get reward.',
  pseudo: ['# Traditional programming', 'answers = rules(data)', '', '# Machine learning', 'rules = learn(data, answers)', 'answers = rules(new_data)'],
  quiz: [{ q: 'A spam filter is trained on emails already marked “spam / not spam”. This is…', o: ['Unsupervised', 'Supervised', 'Reinforcement'], a: 1, why: 'Every training email has a known label, which is the defining feature of supervised learning.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Rules are hard to write', short: 'Rules vs learning', hl: [2, 5], text: '<p>How would you write rules to spot spam, recognise a face, or predict house prices? There are too many cases to code by hand.</p><p>Machine learning flips the recipe: instead of <b>writing the rules</b>, you show the computer <b>examples</b> and it finds the rules itself.</p>', notice: 'Traditional: data + rules → answers.  ML: data + answers → rules.' },
    { tag: 'CONCEPT', title: 'Supervised: learn from answers', short: 'Supervised', hl: [4, 5], text: '<p>Every example comes with the correct answer (a <b>label</b>). The model learns a boundary that separates the classes, then labels new points.</p><p>Watch the line form, then the <b>?</b> point get classified.</p>', notice: 'Use it for: spam detection, price prediction, medical diagnosis.' },
    { tag: 'CONCEPT', title: 'Unsupervised: find structure', short: 'Unsupervised', text: '<p>No answers here, only raw points. The algorithm discovers that the data falls into natural groups (<b>clusters</b>) by itself.</p>', notice: 'Use it for: customer segments, grouping documents, compressing data.' },
    { tag: 'CONCEPT', title: 'Semi-supervised: a few labels', short: 'Semi-supervised', text: '<p>Labels are expensive (a doctor must annotate each scan). Often we have <b>2 labelled points and 200 unlabelled</b>. The unlabelled data still shows the shape of the groups, and the labels spread through it.</p>' },
    { tag: 'CONCEPT', title: 'Reinforcement: learn by doing', short: 'Reinforcement', text: '<p>No dataset at all. An <b>agent</b> acts in an environment and receives <b>rewards</b> (+1 goal, −1 pit). Over many tries it learns which actions pay off.</p>', notice: 'Use it for: games, robotics, recommendation policies.' },
    { tag: 'RECAP', title: 'Which paradigm?', short: 'Recap', text: '<p>Ask: <b>what do I have?</b></p><p>Labels for everything → supervised. No labels → unsupervised. Few labels → semi-supervised. Only a reward signal → reinforcement.</p><p>The next lessons build each of these from scratch.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.75); let mode = 0, t0 = performance.now();
    const sup = DATA.gaussian(80, .16), un = DATA.blobs(3, 28, .1), sm = DATA.gaussian(80, .2);
    const seeds = [sm.findIndex(p => p.l === 0), sm.findIndex(p => p.l === 1)];
    const order = sm.map((p, i) => i).sort((a, b) => Math.min(dist(sm[a], sm[seeds[0]]), dist(sm[a], sm[seeds[1]])) - Math.min(dist(sm[b], sm[seeds[0]]), dist(sm[b], sm[seeds[1]])));
    const path = [[0, 3], [1, 3], [2, 3], [2, 2], [3, 2], [4, 2], [4, 1], [5, 1], [5, 0]];
    S.btn('↺ Replay animation', () => t0 = performance.now());
    function box(x, y, w, hh, label, col, solid) { const g = cv.g; g.fillStyle = solid ? col : pal.box; g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); g.roundRect(x, y, w, hh, 12); g.fill(); g.stroke(); cv.text(label, x + w / 2, y + hh / 2 + 5, { align: 'center', col: solid ? '#fff' : pal.text, weight: 700, size: 14 }); }
    function arrow(x1, y1, x2, y2, col) { const g = cv.g; g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 2.5; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); const a = Math.atan2(y2 - y1, x2 - x1); g.beginPath(); g.moveTo(x2, y2); g.lineTo(x2 - 10 * Math.cos(a - .4), y2 - 10 * Math.sin(a - .4)); g.lineTo(x2 - 10 * Math.cos(a + .4), y2 - 10 * Math.sin(a + .4)); g.fill(); }
    S.loop(() => {
      const t = (performance.now() - t0) / 1000, w = cv.w, hh = cv.h; cv.clear(); const g = cv.g;
      if (mode === 0 || mode === 5) {
        const bw = w * .22, bh = 54, y1 = hh * .22, y2 = hh * .62, f = Math.min(1, t / 1.2);
        cv.text('TRADITIONAL PROGRAMMING', w * .06, y1 - 18, { weight: 700 }); box(w * .06, y1, bw, bh, 'Data', '#8a8a96'); box(w * .06 + bw * 1.35, y1, bw, bh, 'Rules (written by you)', '#8a8a96'); arrow(w * .06 + bw * 2.4, y1 + bh / 2, w * .06 + bw * 2.4 + 70 * f, y1 + bh / 2, '#8a8a96'); if (f > .8) box(w * .06 + bw * 2.4 + 80, y1, bw, bh, 'Answers', '#8a8a96');
        cv.text('MACHINE LEARNING', w * .06, y2 - 18, { weight: 700, col: pal.acc }); box(w * .06, y2, bw, bh, 'Data', pal.acc); box(w * .06 + bw * 1.35, y2, bw, bh, 'Answers', pal.acc); const f2 = clamp((t - 1) / 1.2, 0, 1); arrow(w * .06 + bw * 2.4, y2 + bh / 2, w * .06 + bw * 2.4 + 70 * f2, y2 + bh / 2, pal.acc); if (f2 > .8) box(w * .06 + bw * 2.4 + 80, y2, bw, bh, 'Rules (learned!)', pal.acc, true);
        if (mode === 5) { cv.text('Labels for all → Supervised   ·   No labels → Unsupervised   ·   Few labels → Semi-supervised   ·   Rewards → RL', w / 2, hh - 20, { align: 'center', col: pal.text, size: 13 }); }
        return;
      }
      if (mode === 4) {
        const ax = cv.axes(hh * .08, hh * .08, w - hh * .16, hh * .84, { x0: 0, x1: 6, y0: 0, y1: 4 }).begin({ nx: 6, ny: 4 });
        ax.rect(5, 0, 6, 1, 'rgba(95,214,138,.35)'); ax.text('+1 goal', 5.5, .5, { align: 'center', col: '#5fd68a', weight: 700, size: 13 }); ax.rect(3, 1, 4, 2, 'rgba(255,90,90,.3)'); ax.text('−1 pit', 3.5, 1.5, { align: 'center', col: '#ff6b6b', weight: 700, size: 13 });
        const k = Math.min(path.length - 1, Math.floor(t * 2)), p = path[k], q = path[Math.max(0, k - 1)], fr = (t * 2) % 1, ax1 = q[0] + (p[0] - q[0]) * (k ? Math.min(1, fr * 1.5) : 0), ay1 = q[1] + (p[1] - q[1]) * (k ? Math.min(1, fr * 1.5) : 0);
        for (let i = 0; i < k; i++) ax.line(path[i][0] + .5, path[i][1] + .5, path[i + 1][0] + .5, path[i + 1][1] + .5, 'rgba(255,255,255,.25)', 3, [4, 5]);
        ax.dot(ax1 + .5, ay1 + .5, pal.acc, 14, '#fff'); ax.end(); cv.text(k >= path.length - 1 ? 'Reached the goal! reward = +1' : 'agent tries a move…', w / 2, hh - 8, { align: 'center', col: pal.text, size: 13 }); return;
      }
      const later = [], pill = (...a) => later.push(a); const ax = cv.axes(hh * .06, hh * .06, w - hh * .12, hh * .88, { x0: -1, x1: 1, y0: -1, y1: 1 }).begin();
      if (mode === 1) {
        const f = clamp(t / 1.5, 0, 1); sup.forEach(p => ax.dot(p.x, p.y, p.l ? K1 : K0, 5)); ax.line(-.95, .95, -.95 + 1.9 * f, .95 - 1.9 * f, '#fff', 3, [8, 6]);
        if (t > 1.8) { const q = { x: .12, y: .35 }, c = (q.x + q.y > 0) ? K1 : K0; ax.dot(q.x, q.y, c, 10, '#fff'); ax.text('?', q.x + .06, q.y + .02, { col: '#fff', size: 18, weight: 800 }); pill('predicted: class ' + (q.x + q.y > 0 ? 'B' : 'A'), cv.w / 2, 24, c, { center: true }); }
        pill('labels given', 80, 24, '#555');
      } else if (mode === 2) {
        un.forEach((p, i) => { const f = clamp((t - p.l * .8) / 1, 0, 1); ax.dot(p.x, p.y, f > 0 ? KC[p.l] : '#8a8a96', 5); }); pill(t > 2.5 ? '3 clusters found — no labels used' : 'no labels', 120, 24, '#555');
      } else if (mode === 3) {
        const n = Math.floor(clamp(t - .8, 0, 6) / 6 * sm.length), rev = new Set(order.slice(0, n)); sm.forEach((p, i) => { const sd = seeds.includes(i), c = (sd || rev.has(i)) ? (p.l ? K1 : K0) : '#8a8a96'; ax.dot(p.x, p.y, c, sd ? 10 : 5, sd ? '#fff' : null); }); pill('2 labels → ' + n + ' points labelled', 150, 24, '#555');
      }
      ax.end(); later.forEach(a => cv.pill(...a));
    });
    return { step(i) { mode = i; t0 = performance.now(); S.chips([['PARADIGM', ['Rules vs learning', 'Supervised', 'Unsupervised', 'Semi-supervised', 'Reinforcement', 'Recap'][i]]]); } };
  }
});

lesson({
  id: 'data-features', mod: 'found', title: 'Data, Features & Labels', level: 'Beginner', mins: 6, keys: 'dataset table rows columns feature label target encoding',
  learn: ['Samples (rows) and features (columns)', 'What a label / target is', 'Numeric vs categorical features', 'Why each row is a point in space'],
  cheat: '<b>Sample</b> = row. <b>Feature</b> = input column (X). <b>Label/target</b> = what we predict (y).<br>Categorical → one-hot encode. Numeric → often scale.',
  quiz: [{ q: 'In a house-price dataset, “price” is the…', o: ['Feature', 'Label / target', 'Sample'], a: 1, why: 'It is the value we want to predict, so it is the label (y).' }],
  pseudo: ['X = table[features]      # inputs', 'y = table[target]        # answers', 'model.fit(X, y)', 'model.predict(new_row)'],
  steps: [
    { tag: 'CONCEPT', title: 'A dataset is a table', short: 'A table', hl: [1], text: '<p>Almost all ML starts with a table. Here is a tiny, classic flower dataset: measurements of petals and sepals.</p>' },
    { tag: 'CONCEPT', title: 'Rows are samples', short: 'Samples', hl: [1], text: '<p>Each <b>row</b> is one example (one flower). More rows = more experience for the model to learn from.</p>', notice: 'Real datasets have thousands to millions of rows.' },
    { tag: 'CONCEPT', title: 'Columns are features', short: 'Features', hl: [1], text: '<p>The measurement columns are <b>features</b> (also called inputs, predictors, <code>X</code>). Good features carry the signal.</p>' },
    { tag: 'CONCEPT', title: 'The label is the answer', short: 'Label', hl: [2], text: '<p>The last column, <b>species</b>, is the <b>label</b> (target, <code>y</code>). Supervised learning learns the mapping features → label. If this column didn’t exist, we’d be in unsupervised territory.</p>' },
    { tag: 'CONCEPT', title: 'Numbers only, please', short: 'Encoding', hl: [3], text: '<p>Models do maths, so text must become numbers. A category like <code>setosa</code> becomes a <b>one-hot</b> vector: <code>[1,0,0]</code>, <code>[0,1,0]</code>, <code>[0,0,1]</code>.</p>', notice: 'Never encode categories as 1,2,3 unless order really exists.' },
    { tag: 'TRY IT', title: 'Every row is a point in space', short: 'Feature space', hl: [3, 4], text: '<p>Pick two features as axes and each flower becomes a <b>point</b>. Species form visible groups. This geometric view powers k-NN, SVMs, clustering and neural networks.</p>', notice: 'Try switching the axes with the controls.' }
  ],
  scene(S) {
    const cv = S.canvas(1.7), sp = ['setosa', 'versicolor', 'virginica'], mu = [[5.0, 3.4, 1.5, .25], [5.9, 2.8, 4.3, 1.3], [6.6, 3.0, 5.5, 2.0]];
    const rows = Array.from({ length: 90 }, (_, i) => { const c = i % 3; return { c, v: mu[c].map((m, k) => +(m + gauss() * [.35, .3, .35, .15][k]).toFixed(1)) }; });
    const show = [0, 31, 62, 3, 34, 65, 6, 37]; const names = ['Sepal L', 'Sepal W', 'Petal L', 'Petal W'];
    let st = 0, ax1 = 2, ax2 = 3; const sel = [S.select('X axis', names, 'Petal L', v => ax1 = names.indexOf(v)), S.select('Y axis', names, 'Petal W', v => ax2 = names.indexOf(v))];
    S.loop(() => {
      cv.clear(); const w = cv.w, hh = cv.h, g = cv.g;
      if (st === 5) {
        const ax = cv.axes(hh * .08, hh * .08, w - hh * .16, hh * .84, { x0: Math.min(...rows.map(r => r.v[ax1])) - .3, x1: Math.max(...rows.map(r => r.v[ax1])) + .3, y0: Math.min(...rows.map(r => r.v[ax2])) - .2, y1: Math.max(...rows.map(r => r.v[ax2])) + .2 }).begin(); rows.forEach(r => ax.dot(r.v[ax1], r.v[ax2], KC[r.c], 5)); ax.end(); cv.text(names[ax1], w / 2, hh - 4, { align: 'center', col: pal.text }); cv.text(names[ax2], 8, 14, { col: pal.text });
        sp.forEach((s, i) => { cv.pill(s, w - 110, 28 + i * 28, KC[i]); }); return;
      }
      const cols = [...names, 'Species'], cw = (w - 30) / (st === 4 ? 8 : 5), x0 = 15, y0 = 40, rh = Math.min(34, (hh - 70) / (show.length + 1));
      const heads = st === 4 ? [...names, 'setosa', 'versicolor', 'virginica'] : cols;
      heads.forEach((c, k) => { const isF = k < 4, isL = k >= 4; g.fillStyle = (st === 2 && isF) ? 'rgba(59,156,255,.25)' : (st >= 3 && isL) ? 'rgba(163,230,53,.25)' : pal.box; g.fillRect(x0 + k * cw, y0 - rh, cw - 2, rh - 2); cv.text(c, x0 + k * cw + cw / 2, y0 - rh / 2 + 4, { align: 'center', col: pal.text, weight: 700, size: 12 }); });
      show.forEach((ri, r) => { const row = rows[ri], y = y0 + r * rh, hot = st === 1 && r === (Math.floor(performance.now() / 700) % show.length); g.fillStyle = hot ? 'rgba(255,106,77,.25)' : pal.box; g.fillRect(x0, y, w - 30, rh - 2);
        row.v.forEach((v, k) => { if (st === 2) { g.fillStyle = 'rgba(59,156,255,.15)'; if (k < 4) g.fillRect(x0 + k * cw, y, cw - 2, rh - 2); } cv.text(String(v), x0 + k * cw + cw / 2, y + rh / 2 + 4, { align: 'center', col: pal.text, size: 12 }); });
        if (st === 4) sp.forEach((s, k) => { cv.text(row.c === k ? '1' : '0', x0 + (4 + k) * cw + cw / 2, y + rh / 2 + 4, { align: 'center', col: row.c === k ? K1 : pal.mut, weight: row.c === k ? 800 : 500 }); });
        else { if (st >= 3) { g.fillStyle = 'rgba(163,230,53,.15)'; g.fillRect(x0 + 4 * cw, y, cw - 2, rh - 2); } cv.text(sp[row.c], x0 + 4 * cw + cw / 2, y + rh / 2 + 4, { align: 'center', col: KC[row.c], weight: 700, size: 12 }); } });
      if (st === 2) cv.text('◀ features (X) ▶', x0 + 2 * cw, y0 + show.length * rh + 18, { align: 'center', col: K0, weight: 700 }); if (st === 3) cv.text('◀ label (y)', x0 + 4.5 * cw, y0 + show.length * rh + 18, { align: 'center', col: K1, weight: 700 }); if (st === 1) cv.text('1 row = 1 sample (one flower)', w / 2, y0 + show.length * rh + 18, { align: 'center', col: pal.acc, weight: 700 });
    });
    return { step(i) { st = i; S.chips([['ROWS (samples)', rows.length], ['FEATURES', 4], ['LABEL', 'species (3 classes)']]); } };
  }
});

lesson({
  id: 'overfitting', mod: 'found', title: 'Train/Test Split & Overfitting', level: 'Beginner', mins: 10, keys: 'bias variance underfitting generalization polynomial test error',
  learn: ['Why we hold out test data', 'Underfitting (high bias)', 'Overfitting (high variance)', 'How to pick model complexity'],
  cheat: '<b>Train/test split</b>: fit on train, judge on unseen test.<br><b>Underfit</b>: both errors high. <b>Overfit</b>: train low, test high.<br>Fix overfit: more data, simpler model, regularisation, early stopping.',
  pseudo: ['split data → train, test', 'for degree in 1..12:', '  model = fit(train, degree)', '  train_err = error(model, train)', '  test_err  = error(model, test)', 'choose degree with lowest test_err'],
  quiz: [{ q: 'Train error is tiny but test error is huge. The model is…', o: ['Underfitting', 'Overfitting', 'Perfect'], a: 1, why: 'It memorised the training noise and fails to generalise.' }, { q: 'Which usually helps against overfitting?', o: ['More training data', 'A more complex model', 'Testing on the training set'], a: 0, why: 'More data makes it harder to memorise noise.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Fit a curve to noisy data', short: 'Noisy data', hl: [1], text: '<p>These points follow a smooth curve plus random noise. Our goal is to learn the <b>curve</b>, not the noise.</p><p>Our model: a polynomial of adjustable <b>degree</b>.</p>' },
    { tag: 'CONCEPT', title: 'Hold out a test set', short: 'Split', hl: [1], text: '<p>We <b>hide</b> some points (hollow rings) from the model. It trains only on the filled ones. The hidden <b>test</b> points tell us how well it will do on new data.</p>', notice: 'A model graded on its own training data can cheat by memorising.' },
    { tag: 'TRY IT', title: 'Too simple: underfitting', short: 'Underfit', hl: [3, 4, 5], text: '<p>Degree 1 is a straight line. It cannot bend, so it misses the pattern. <b>Both</b> train and test errors are high.</p>' },
    { tag: 'TRY IT', title: 'Just right', short: 'Good fit', hl: [3, 4, 5], text: '<p>Degree 3-4 bends enough to follow the true curve. Train and test errors are both low and close together.</p>' },
    { tag: 'TRY IT', title: 'Too flexible: overfitting', short: 'Overfit', hl: [3, 4, 5], text: '<p>Degree 11 passes through almost every training point, wiggling wildly between them. Train error ≈ 0, but <b>test error explodes</b>.</p>', notice: 'Perfect on training data tells you nothing about new data.' },
    { tag: 'CONCEPT', title: 'The U-shaped test curve', short: 'Error curves', hl: [2, 6], text: '<p>The right plot shows error vs complexity. <b>Train error</b> keeps falling; <b>test error</b> falls, then rises. The sweet spot is the minimum of the test curve.</p><p>Drag the degree slider, or press <b>More data</b> to see overfitting shrink.</p>' },
    { tag: 'RECAP', title: 'Remember', short: 'Recap', hl: [6], text: '<p>• Always evaluate on data the model never trained on.<br>• Underfit = too simple (bias). Overfit = too complex (variance).<br>• More data, simpler models and regularisation fight overfitting (next module).</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.9), f = x => .55 * Math.sin(2.4 * x) + .15 * x; let deg = 3, many = false, showTest = false, pts, tr, te, errs;
    const gen = () => { reseed(7); pts = DATA.curve(many ? 80 : 26, f, .13); tr = pts.filter((_, i) => i % 3), te = pts.filter((_, i) => i % 3 === 0); R = mulberry(Date.now() & 0xffff); calc(); };
    const mse = (w, a) => mean(a.map(p => (polyEval(w, p.x) - p.y) ** 2));
    function calc() { errs = []; for (let d = 1; d <= 12; d++) { const w = polyFit(tr, d, 1e-6); errs.push([mse(w, tr), mse(w, te)]); } }
    const sl = S.slider('Degree', 1, 12, 1, deg, v => deg = v);
    S.btn('New sample', gen); const mb = S.btn('More data', () => { many = !many; mb.classList.toggle('on', many); gen(); });
    let cap = 2; S.loop(() => {
      cv.clear(); const w = cv.w, hh = cv.h, a1 = cv.axes(10, 10, w * .6 - 14, hh - 20, { x0: -1, x1: 1, y0: -1.3, y1: 1.3 }).begin();
      const wv = polyFit(tr, deg, 1e-6), curve = []; for (let x = -1; x <= 1.001; x += .01) curve.push([x, clamp(polyEval(wv, x), -3, 3)]);
      const true_ = []; for (let x = -1; x <= 1.001; x += .02) true_.push([x, f(x)]); a1.poly(true_, 'rgba(95,214,138,.6)', 2, [6, 5]);
      if (stepNow >= 1) { te.forEach(p => a1.dot(p.x, p.y, 'rgba(0,0,0,0)', 5, K1)); tr.forEach(p => a1.dot(p.x, p.y, K0, 4.5)); } else pts.forEach(p => a1.dot(p.x, p.y, K0, 4.5));
      if (stepNow >= 2) a1.poly(curve, pal.acc, 3); a1.end(); cv.text('green dashed = true curve · blue = train · green ring = test', 18, hh - 4, { size: 11 });
      const a2 = cv.axes(w * .6 + 6, 10, w * .4 - 16, hh - 20, { x0: 1, x1: 12, y0: 0, y1: 0.35 }).begin({ nx: 11 });
      if (stepNow >= 5) { a2.poly(errs.map((e, i) => [i + 1, clamp(e[0], 0, .35)]), K0, 2.5); a2.poly(errs.map((e, i) => [i + 1, clamp(e[1], 0, .35)]), K1, 2.5); a2.line(deg, 0, deg, .35, pal.acc, 1.5, [4, 4]); }
      a2.end('Error vs degree'); if (stepNow >= 5) { cv.pill('train', w * .6 + 20, 38, K0); cv.pill('test', w * .6 + 80, 38, K1); }
      S.chips([['DEGREE', deg], ['TRAIN MSE', fx(errs[deg - 1][0], 4)], ['TEST MSE', stepNow >= 1 ? fx(errs[deg - 1][1], 4) : '—'], ['VERDICT', stepNow < 2 ? '—' : errs[deg - 1][1] > errs[deg - 1][0] * 3 + .01 ? 'overfit' : errs[deg - 1][0] > .05 ? 'underfit' : 'good']]);
    });
    let stepNow = 0; gen();
    return { step(i) { stepNow = i; if (i === 2) { deg = 1; sl.set(1); } if (i === 3) { deg = 4; sl.set(4); } if (i === 4) { deg = 11; sl.set(11); } } };
  }
});
