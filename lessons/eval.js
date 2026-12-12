/* Module 8: Evaluating Models, Module 9: Reinforcement Learning */
function scoreData(prev, sep) { // model scores in [0,1]: negatives ~ N(.5-sep/2), positives ~ N(.5+sep/2)
  const n = 400, np = Math.round(n * prev); const a = []; for (let i = 0; i < n; i++) { const pos = i < np; a.push({ pos, s: clamp(.5 + (pos ? sep / 2 : -sep / 2) + gauss() * .16, 0, 1) }); } return a;
}
const metrics = (d, t) => { let tp = 0, fp = 0, fn = 0, tn = 0; d.forEach(p => { const pr = p.s >= t; if (p.pos && pr) tp++; else if (p.pos) fn++; else if (pr) fp++; else tn++; }); const prec = tp / ((tp + fp) || 1), rec = tp / ((tp + fn) || 1); return { tp, fp, fn, tn, acc: (tp + tn) / d.length, prec, rec, f1: 2 * prec * rec / ((prec + rec) || 1), fpr: fp / ((fp + tn) || 1) }; };

lesson({
  id: 'confusion', mod: 'eval', title: 'Confusion Matrix, Precision & Recall', level: 'Beginner', mins: 10, keys: 'accuracy precision recall f1 confusion matrix threshold imbalance',
  learn: ['TP, FP, FN, TN', 'Accuracy and why it can mislead', 'Precision vs recall', 'Choosing a threshold'],
  cheat: '<b>Precision</b> = TP/(TP+FP): of predicted positives, how many are right.<br><b>Recall</b> = TP/(TP+FN): of real positives, how many found.<br><b>F1</b> = 2PR/(P+R). <b>Accuracy</b> = (TP+TN)/all (misleading when classes are imbalanced).<br>Raising the threshold ↑precision ↓recall.',
  pseudo: ['pred = score >= threshold', 'TP = pred & actual', 'FP = pred & not actual', 'FN = not pred & actual', 'TN = not pred & not actual', 'precision = TP / (TP + FP)', 'recall    = TP / (TP + FN)'],
  quiz: [{ q: '1% of emails are phishing. A model that always says “safe” has accuracy…', o: ['≈ 1%', '≈ 99% but is useless', '50%'], a: 1, why: 'Accuracy is dominated by the majority class; recall for phishing is 0.' }, { q: 'You need to catch as many sick patients as possible. Optimise…', o: ['Recall', 'Precision', 'Accuracy'], a: 0, why: 'Recall measures how many real positives are found.' }],
  steps: [
    { tag: 'PROBLEM', title: 'A classifier outputs scores', short: 'The problem', text: '<p>A trained model gives each item a <b>score</b> (0-1) for “positive”. Histogram: green = truly positive, blue = truly negative. They overlap, so any threshold makes mistakes. The white line is the <b>threshold</b>.</p>' },
    { tag: 'CONCEPT', title: 'Four outcomes', short: 'Confusion matrix', hl: [2, 3, 4, 5], text: '<p>Right of the line we predict positive: <b>TP</b> (really positive) or <b>FP</b> (false alarm). Left: <b>FN</b> (missed positive) or <b>TN</b>. The 2×2 table on the right is the <b>confusion matrix</b>.</p>' },
    { tag: 'CONCEPT', title: 'Precision and recall', short: 'Precision & recall', hl: [6, 7], text: '<p><b>Precision</b>: when I say positive, am I right? <b>Recall</b>: of all real positives, how many did I catch? Both are computed live under the matrix.</p>' },
    { tag: 'TRY IT', title: 'The threshold trade-off', short: 'Threshold', hl: [1], text: '<p>Drag the <b>threshold</b>: higher → fewer false alarms (precision ↑) but more misses (recall ↓). Lower does the opposite. The right choice depends on the cost of each error.</p>', notice: 'Cancer screening: favour recall. Spam filter: favour precision.' },
    { tag: 'TRY IT', title: 'The accuracy trap', short: 'Imbalance', text: '<p>Set <b>positive share</b> to 5%. Accuracy looks great (≈ 95%) even at a threshold of 1.0, where the model predicts <i>nothing</i> positive and recall is 0. Always look at precision, recall and F1 on imbalanced data.</p>' },
    { tag: 'RECAP', title: 'Which metric?', short: 'Recap', text: '<p>Balanced classes → accuracy is fine. Imbalanced → precision/recall/F1. Next: the ROC curve summarises <i>all</i> thresholds at once.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let d, t = .5, prev = .4, sep = .3, st = 0;
    const gen = () => { d = scoreData(prev, sep); }; S.slider('threshold', 0, 1, .01, t, v => t = v); S.slider('positive share', .03, .5, .01, prev, v => { prev = v; gen(); }); S.slider('class separation', .05, .7, .05, sep, v => { sep = v; gen(); }); S.btn('Resample', gen);
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, m = metrics(d, t), a = cv.axes(8, 8, W * .58, H - 16, { x0: 0, x1: 1, y0: 0, y1: 1 }).begin({ nx: 10, ny: 4 }), B = 20, hp = new Array(B).fill(0), hn = new Array(B).fill(0); d.forEach(p => (p.pos ? hp : hn)[Math.min(B - 1, Math.floor(p.s * B))]++); const mx = Math.max(...hp, ...hn);
      for (let i = 0; i < B; i++) { const x0 = i / B, x1 = (i + 1) / B, right = (x0 + x1) / 2 >= t; a.rect(x0 + .004, 0, x0 + .5 / B - .002, hn[i] / mx * .95, K0 + (right ? 'cc' : '88')); a.rect(x0 + .5 / B, 0, x1 - .004, hp[i] / mx * .95, K1 + (right ? 'ff' : '88')); }
      a.line(t, 0, t, 1, '#fff', 3); a.text('threshold ' + fx(t, 2), Math.min(.78, t + .02), .97, { col: '#fff', weight: 700 }); if (st >= 1) { a.text('predict negative', t / 2, .9, { col: pal.text, align: 'center', size: 12 }); a.text('predict positive', (1 + t) / 2, .9, { col: pal.text, align: 'center', size: 12 }); } a.end('Model score  (blue = actually negative · green = actually positive)');
      const rx = a.x + a.w + 16, rw = W - rx - 10, cw = Math.min(150, (rw - 40) / 2), ch = 70;
      cv.text('predicted →', rx + 40 + cw, 24, { align: 'center', weight: 700 }); cv.text('neg', rx + 40 + cw / 2, 44, { align: 'center' }); cv.text('pos', rx + 40 + cw * 1.5, 44, { align: 'center' }); cv.text('neg', rx + 30, 52 + ch / 2 + 4, { align: 'right' }); cv.text('pos', rx + 30, 52 + ch * 1.5 + 8, { align: 'right' }); cv.text('actual', rx - 4, 52, { align: 'left', size: 10 });
      const cells = [[0, 0, m.tn, 'TN', K0], [1, 0, m.fp, 'FP', '#ff4d4d'], [0, 1, m.fn, 'FN', '#ff4d4d'], [1, 1, m.tp, 'TP', K1]];
      cells.forEach(([c, r, n, nm, col]) => { cv.g.fillStyle = col + (st >= 1 ? '55' : '22'); cv.g.strokeStyle = col; cv.g.lineWidth = 2; cv.g.fillRect(rx + 40 + c * cw, 52 + r * ch, cw - 4, ch - 4); cv.g.strokeRect(rx + 40 + c * cw, 52 + r * ch, cw - 4, ch - 4); cv.text(String(n), rx + 40 + c * cw + cw / 2, 52 + r * ch + 36, { align: 'center', col: pal.text, size: 24, weight: 800 }); cv.text(nm, rx + 46 + c * cw, 52 + r * ch + 16, { col, weight: 700, size: 12 }); });
      const y0 = 52 + 2 * ch + 24; [['Accuracy', m.acc, st >= 4 ? 1 : 1, '#8a8a96'], ['Precision', m.prec, 2, '#5fd68a'], ['Recall', m.rec, 2, '#c78bff'], ['F1', m.f1, 2, '#ffd166']].forEach(([nm, v, vis, col], i) => { if (vis > 1 && st < 2) return; cv.text(nm, rx, y0 + i * 30 + 12, { col: pal.text, weight: 700, size: 13 }); cv.g.fillStyle = pal.line; cv.g.fillRect(rx + 84, y0 + i * 30, rw - 150, 16); cv.g.fillStyle = col; cv.g.fillRect(rx + 84, y0 + i * 30, (rw - 150) * v, 16); cv.text(fx(v * 100, 0) + '%', rx + rw - 56, y0 + i * 30 + 13, { col: pal.text, size: 13 }); });
      S.chips([['THRESHOLD', fx(t, 2)], ['TP / FP', m.tp + ' / ' + m.fp], ['FN / TN', m.fn + ' / ' + m.tn], ['ACCURACY', fx(m.acc * 100, 0) + '%'], ['PRECISION', st >= 2 ? fx(m.prec * 100, 0) + '%' : '–'], ['RECALL', st >= 2 ? fx(m.rec * 100, 0) + '%' : '–']]);
    }); gen();
    return { step(i) { st = i; if (i === 4) { prev = .05; gen(); } } };
  }
});

lesson({
  id: 'roc', mod: 'eval', title: 'ROC Curve & AUC', level: 'Intermediate', mins: 10, keys: 'roc auc tpr fpr threshold sweep curve',
  learn: ['True/false positive rate', 'Sweeping the threshold draws the ROC curve', 'AUC as a single-number summary', 'Comparing models'],
  cheat: '<b>TPR</b> (recall) = TP/(TP+FN). <b>FPR</b> = FP/(FP+TN).<br><b>ROC</b>: plot TPR vs FPR for every threshold. Diagonal = random guessing (AUC 0.5). Top-left corner = perfect (AUC 1).<br><b>AUC</b> = probability a random positive scores higher than a random negative.',
  pseudo: ['for threshold in sorted_scores (high → low):', '  predict positive if score >= threshold', '  TPR = TP / (TP + FN)', '  FPR = FP / (FP + TN)', '  add point (FPR, TPR) to curve', 'AUC = area under the curve'],
  quiz: [{ q: 'A ROC curve hugging the diagonal means the model is…', o: ['Excellent', 'No better than random guessing', 'Overfitted'], a: 1, why: 'On the diagonal TPR = FPR: scores carry no information.' }],
  steps: [
    { tag: 'PROBLEM', title: 'One threshold is one point', short: 'The problem', text: '<p>Every threshold gives a different (false-alarm rate, hit rate) pair. We want to judge the <b>model</b>, not one arbitrary threshold. Can we see all thresholds at once?</p>' },
    { tag: 'CONCEPT', title: 'Two rates', short: 'TPR & FPR', hl: [3, 4], text: '<p><b>TPR</b> = share of real positives caught. <b>FPR</b> = share of real negatives falsely flagged. Left plot: score distributions and the threshold. Right plot: ROC axes. The green dot is the current threshold.</p>' },
    { tag: 'TRY IT', title: 'Iterate: sweep the threshold', short: 'Sweep', hl: [1, 2, 3, 4, 5], text: '<p>Each iteration lowers the threshold. At threshold 1 nothing is positive (0, 0); at 0 everything is (1, 1). The path between traces the <b>ROC curve</b>.</p>' },
    { tag: 'CONCEPT', title: 'AUC: area under the curve', short: 'AUC', hl: [6], text: '<p>The shaded area is <b>AUC</b>. 0.5 = coin flip (diagonal), 1.0 = perfect separation. It also equals the probability that a random positive outscores a random negative.</p>' },
    { tag: 'TRY IT', title: 'Better or worse models', short: 'Compare', text: '<p>Change <b>class separation</b>: a stronger model pushes the curve toward the top-left and AUC toward 1. At separation 0 the curve lies on the diagonal.</p>' },
    { tag: 'RECAP', title: 'When to use ROC', short: 'Recap', text: '<p>ROC/AUC compare models independent of threshold. With heavy class imbalance, precision-recall curves can be more informative.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let d, sep = .3, t = 1.001, curve = [], st = 0;
    const gen = () => { d = scoreData(.5, sep); reset(); };
    function allCurve() { const c = []; for (let th = 1.001; th >= -.001; th -= .01) { const m = metrics(d, th); c.push([m.fpr, m.rec, th]); } return c; }
    function reset() { t = 1.001; curve = [[0, 0, t]]; S.clearLog(); }
    function iter() { t = Math.max(-.001, t - .04); const m = metrics(d, t); curve.push([m.fpr, m.rec, t]); S.log(`threshold ${fx(Math.max(0, t), 2)} → TPR ${fx(m.rec, 3)}  FPR ${fx(m.fpr, 3)}`); return t > 0; }
    S.runner({ iter, reset, ms: 220, label: 'Lower threshold' }); S.slider('class separation', 0, .8, .05, sep, v => { sep = v; gen(); if (st >= 4) { full(); } }); S.btn('Resample', gen);
    const full = () => { curve = allCurve(); t = -.001; };
    const auc = c => { let s = 0; for (let i = 1; i < c.length; i++) s += (c[i][0] - c[i - 1][0]) * (c[i][1] + c[i - 1][1]) / 2; return s; };
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, W * .5 - 12, H - 16, { x0: 0, x1: 1, y0: 0, y1: 1 }).begin({ nx: 10, ny: 4 }), B = 20, hp = new Array(B).fill(0), hn = new Array(B).fill(0); d.forEach(p => (p.pos ? hp : hn)[Math.min(B - 1, Math.floor(p.s * B))]++); const mx = Math.max(...hp, ...hn);
      for (let i = 0; i < B; i++) { a.rect(i / B + .004, 0, i / B + .5 / B - .002, hn[i] / mx * .95, K0 + '99'); a.rect(i / B + .5 / B, 0, (i + 1) / B - .004, hp[i] / mx * .95, K1 + 'cc'); } a.line(clamp(t, 0, 1), 0, clamp(t, 0, 1), 1, '#fff', 3); a.end('Scores & threshold');
      const r = cv.axes(W * .5 + 4, 8, H - 16, H - 16, { x0: 0, x1: 1, y0: 0, y1: 1 }).begin({ nx: 5, ny: 5 }); r.line(0, 0, 1, 1, pal.mut, 1.5, [6, 5]);
      if (curve.length > 1) { const poly = [[0, 0], ...curve.map(c => [c[0], c[1]]), [curve[curve.length - 1][0], 0]]; cv.g.beginPath(); poly.forEach((p, i) => i ? cv.g.lineTo(r.X(p[0]), r.Y(p[1])) : cv.g.moveTo(r.X(p[0]), r.Y(p[1]))); cv.g.fillStyle = st >= 3 ? 'rgba(95,214,138,.25)' : 'rgba(0,0,0,0)'; cv.g.fill(); r.poly(curve.map(c => [c[0], c[1]]), '#5fd68a', 3); }
      const m = metrics(d, clamp(t, 0, 1)); r.dot(m.fpr, m.rec, pal.acc, 7, '#fff'); r.end('ROC curve   (x: false positive rate · y: true positive rate)');
      cv.text('FPR →', r.x + r.w - 40, r.y + r.h - 8, { size: 11 }); cv.text('TPR ↑', r.x + 8, r.y + 30, { size: 11 }); const A = auc(curve); if (st >= 3 && curve.length > 5) cv.pill('AUC = ' + fx(A, 3), r.x + r.w - 70, r.y + r.h - 40, '#2f9e5b', { center: true });
      const tx = r.x + r.w + 12; if (tx < W - 100) { cv.text('At threshold ' + fx(clamp(t, 0, 1), 2), tx, 30, { weight: 700, col: pal.text }); cv.text('TPR ' + fx(m.rec, 2), tx, 54, { col: pal.text }); cv.text('FPR ' + fx(m.fpr, 2), tx, 74, { col: pal.text }); }
      S.chips([['THRESHOLD', fx(clamp(t, 0, 1), 2)], ['TPR', fx(m.rec, 3)], ['FPR', fx(m.fpr, 3)], ['AUC', curve.length > 5 ? fx(A, 3) : '–'], ['SEPARATION', sep]]);
    }); gen();
    return { step(i) { st = i; if (i <= 1) reset(); if (i === 3) { full(); } } };
  }
});

lesson({
  id: 'cross-validation', mod: 'eval', title: 'Cross-Validation', level: 'Intermediate', mins: 10, keys: 'k-fold cross validation hyperparameter tuning generalization variance of estimate',
  learn: ['Why one train/test split is noisy', 'K-fold: every point is tested once', 'Averaging fold scores', 'Choosing hyperparameters with CV'],
  cheat: '<b>K-fold CV</b>: split data into K folds. For each fold: train on K−1, test on the held-out one. Score = mean ± std over folds.<br>Use it to compare models and tune hyperparameters. Keep a final untouched test set. Stratify for imbalanced classes.',
  pseudo: ['split data into K folds', 'for each fold i:', '  train = all folds except i', '  test  = fold i', '  model = fit(train)', '  score[i] = evaluate(model, test)', 'cv_score = mean(score) ± std(score)'],
  quiz: [{ q: 'In 5-fold cross-validation each data point is used for testing…', o: ['Never', 'Exactly once', 'Five times'], a: 1, why: 'Each point sits in exactly one held-out fold.' }],
  steps: [
    { tag: 'PROBLEM', title: 'One split is a coin flip', short: 'The problem', text: '<p>A single train/test split depends on <i>which</i> points happened to land in the test set. A lucky split flatters the model; an unlucky one hides a good model. With little data, it is very noisy.</p>' },
    { tag: 'CONCEPT', title: 'Split into K folds', short: 'K folds', hl: [1], text: '<p>Shuffle the data and cut it into <b>K equal folds</b> (top strip). Each fold will take a turn as the test set.</p>' },
    { tag: 'TRY IT', title: 'Iterate: test each fold', short: 'Iterate', hl: [2, 3, 4, 5, 6], text: '<p>Each iteration holds out one fold (green), trains a k-NN on the rest (blue), and measures accuracy on the held-out points. Red rings are mistakes. Repeat for all K folds.</p>' },
    { tag: 'CONCEPT', title: 'Average the scores', short: 'Average', hl: [7], text: '<p>The bars are per-fold accuracies. Their <b>mean</b> is a more reliable estimate; their <b>spread</b> shows how uncertain it is.</p>' },
    { tag: 'TRY IT', title: 'Tune a hyperparameter', short: 'Tune k', text: '<p>Right-bottom chart: the CV accuracy of k-NN for different neighbour counts <code>k</code>. Pick the value with the best CV score, without ever touching the final test set.</p>', notice: 'This is exactly how hyperparameters (k, depth, λ…) should be chosen.' },
    { tag: 'RECAP', title: 'Practical tips', short: 'Recap', text: '<p>Use 5 or 10 folds. Stratify classes. Fit scalers inside each fold to avoid <b>data leakage</b>. Leave-one-out = K equals the number of samples.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, folds, K = 5, fold = -1, scores = [], err = new Set(), st = 0, knnK = 5, tune = [];
    const gen = () => { pts = DATA.gaussian(80, .3); mk(); };
    function mk() { const idx = shuffle(pts.map((_, i) => i)); folds = pts.map(() => 0); idx.forEach((v, n) => folds[v] = n % K); fold = -1; scores = []; err = new Set(); S.clearLog(); tune = []; for (let k = 1; k <= 25; k += 2) tune.push([k, cvScore(k)]); }
    function predict(trainIdx, p, k) { const nn = trainIdx.map(i => ({ l: pts[i].l, d: dist(pts[i], p) })).sort((a, b) => a.d - b.d).slice(0, k); return mean(nn.map(n => n.l)) > .5 ? 1 : 0; }
    function foldAcc(f, k) { const tr = pts.map((_, i) => i).filter(i => folds[i] !== f), te = pts.map((_, i) => i).filter(i => folds[i] === f), bad = te.filter(i => predict(tr, pts[i], k) !== pts[i].l); return { acc: 1 - bad.length / te.length, bad }; }
    function cvScore(k) { let s = 0; for (let f = 0; f < K; f++) s += foldAcc(f, k).acc; return s / K; }
    function iter() { fold++; if (fold >= K) { fold = K - 1; return false; } const r = foldAcc(fold, knnK); scores[fold] = r.acc; r.bad.forEach(i => err.add(i)); S.log(`fold ${fold + 1}: trained on ${pts.length - folds.filter(f => f === fold).length} points, tested on ${folds.filter(f => f === fold).length} → accuracy ${fx(r.acc * 100, 1)}%`); if (fold === K - 1) S.log(`mean ${fx(mean(scores) * 100, 1)}% ± ${fx(Math.sqrt(mean(scores.map(s => (s - mean(scores)) ** 2))) * 100, 1)}%`); return fold < K - 1; }
    S.runner({ iter, reset: () => { fold = -1; scores = []; err = new Set(); S.clearLog(); }, ms: 650, label: 'Next fold' }); S.slider('K folds', 3, 10, 1, K, v => { K = v; mk(); }); S.slider('k-NN neighbours', 1, 25, 2, knnK, v => { knnK = v; fold = -1; scores = []; err = new Set(); S.clearLog(); }); S.btn('Reshuffle', mk); S.btn('New data', gen);
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, g = cv.g, bw = (W - 16) / K;
      for (let f = 0; f < K; f++) { const isT = f === fold, x = 8 + f * bw; g.fillStyle = isT ? '#a3e635' : st >= 1 ? '#3b82f655' : '#8a8a9644'; g.strokeStyle = pal.line; g.fillRect(x, 10, bw - 4, 40); cv.text(isT ? 'TEST' : st >= 1 ? 'train' : '', x + bw / 2 - 2, 35, { align: 'center', col: isT ? '#fff' : pal.text, weight: 700 }); cv.text('fold ' + (f + 1), x + bw / 2 - 2, 64, { align: 'center', size: 11 }); if (scores[f] != null) cv.text(fx(scores[f] * 100, 0) + '%', x + bw / 2 - 2, 82, { align: 'center', col: '#5fd68a', weight: 700 }); }
      const top = 96, hh = H - top - 8, a = cv.axes(8, top, hh, hh, {}).begin();
      pts.forEach((p, i) => { const te = folds[i] === fold, bad = err.has(i) && te; a.dot(p.x, p.y, p.l ? K1 : K0, te ? 6 : 4.3, bad ? '#ff2d2d' : te ? '#fff' : '#0005'); }); a.end('Data (white ring = held-out, red = error)');
      const rx = a.x + a.w + 12, rw = W - rx - 8, b = cv.axes(rx, top, rw, hh * .5 - 6, { x0: .5, x1: K + .5, y0: 0, y1: 1 }).begin({ nx: K, ny: 4 }); if (st >= 2) scores.forEach((s, i) => b.rect(i + .65, 0, i + 1.35, s, '#5fd68a')); if (scores.length) { const m = mean(scores.filter(v => v != null)); b.line(.5, m, K + .5, m, '#fff', 2, [6, 5]); b.text('mean ' + fx(m * 100, 1) + '%', .6, Math.min(.95, m + .06), { col: '#fff', weight: 700 }); } b.end('Accuracy per fold');
      const t = cv.axes(rx, top + hh * .5 + 6, rw, hh * .5 - 6, { x0: 0, x1: 26, y0: .5, y1: 1 }).begin({ nx: 13, ny: 4 }); if (st >= 4) { t.poly(tune.map(v => [v[0], clamp(v[1], .5, 1)]), pal.acc, 2.5); tune.forEach(v => t.dot(v[0], clamp(v[1], .5, 1), v[0] === knnK ? '#fff' : pal.acc, 4)); const bt = tune.reduce((a, c) => c[1] > a[1] ? c : a); t.text('best k=' + bt[0], bt[0], bt[1] + .03, { col: '#fff', weight: 700 }); } t.end('CV accuracy vs k-NN k');
      const sc = scores.filter(v => v != null); S.chips([['FOLD', fold < 0 ? '–' : (fold + 1) + ' / ' + K], ['MEAN ACCURACY', sc.length ? fx(mean(sc) * 100, 1) + '%' : '–'], ['STD', sc.length > 1 ? fx(Math.sqrt(mean(sc.map(s => (s - mean(sc)) ** 2))) * 100, 1) + '%' : '–'], ['k-NN k', knnK]]);
    }); gen();
    return { step(i) { st = i; if (i <= 1) { fold = -1; scores = []; err = new Set(); S.clearLog(); } } };
  }
});

/* ---------- Module 9: Reinforcement learning ---------- */
lesson({
  id: 'qlearning', mod: 'rl', title: 'Q-Learning: Learning by Trial & Error', level: 'Intermediate', mins: 14, keys: 'reinforcement learning q-learning reward bellman epsilon greedy agent environment policy',
  learn: ['Agent, environment, state, action, reward', 'The Q-table', 'The Q-learning (Bellman) update', 'Exploration vs exploitation (ε-greedy)', 'A policy from Q-values'],
  cheat: '<b>RL loop</b>: state s → action a → reward r, next state s′.<br><b>Q(s,a)</b> = expected future reward.<br><b>Update</b>: Q(s,a) ← Q(s,a) + α[ r + γ·maxₐ′ Q(s′,a′) − Q(s,a) ].<br><b>ε-greedy</b>: explore randomly with prob ε else take the best action. <b>Policy</b> π(s) = argmax Q(s,·).',
  pseudo: ['Q[s][a] = 0 for all states and actions', 'for each episode:', '  s = start', '  while s is not terminal:', '    a = random action with prob eps, else argmax Q[s]', '    s2, r = environment.step(s, a)', '    target = r + gamma * max(Q[s2])', '    Q[s][a] += alpha * (target - Q[s][a])', '    s = s2'],
  quiz: [{ q: 'Why does Q-learning need some random exploration?', o: ['To go faster', 'Otherwise it may never discover better actions', 'To reduce memory'], a: 1, why: 'Without exploring, the agent keeps repeating whatever looked best early on.' }],
  steps: [
    { tag: 'PROBLEM', title: 'No dataset, only consequences', short: 'The problem', text: '<p>An <b>agent</b> (green dot) lives in a grid. It can move up, down, left, right. Reaching the green cell gives <b>+1</b>; the red cell gives <b>−1</b>; every step costs <b>−0.04</b> (so it should hurry). Grey cells are walls. Nobody tells it the route: it must <b>discover</b> it by trying.</p>' },
    { tag: 'CONCEPT', title: 'States, actions, rewards', short: 'The setup', text: '<p>Each cell is a <b>state</b>. In each state there are 4 <b>actions</b>. After an action the environment returns a <b>reward</b> and the next state. The goal: maximise the total reward.</p>' },
    { tag: 'CONCEPT', title: 'The Q-table', short: 'Q-table', hl: [1], text: '<p><code>Q(s, a)</code> estimates how good action <i>a</i> is in state <i>s</i>. Each cell shows four triangles (up, right, down, left) coloured by Q: green good, red bad. At first all are 0 (grey), the agent knows nothing.</p>' },
    { tag: 'CONCEPT', title: 'The update rule', short: 'Update rule', hl: [6, 7, 8], text: '<p>After each move: <code>Q(s,a) ← Q(s,a) + α·[ r + γ·max Q(s′,·) − Q(s,a) ]</code>. The bracket is the <b>surprise</b>: reward plus best future value minus what we expected. The log on the right shows the numbers for every step.</p>', notice: 'Reward information flows backwards from the goal, one step per update.' },
    { tag: 'TRY IT', title: 'Iterate: take one step', short: 'Iterate', hl: [4, 5, 6, 7, 8, 9], text: '<p>Each iteration = one agent step. Watch the Q colours light up near the goal first, then spread backwards. Use <b>+1 episode</b> or <b>+50 episodes</b> to speed up.</p>' },
    { tag: 'TRY IT', title: 'Exploration vs exploitation', short: 'ε-greedy', hl: [5], text: '<p>With probability <b>ε</b> the agent acts randomly (explore); otherwise it takes its best-known action (exploit). Set ε = 0 early: the agent may lock into a mediocre path. Too large ε wastes steps.</p>' },
    { tag: 'RECAP', title: 'The learned policy', short: 'Policy', hl: [1], text: '<p>The arrows are the <b>policy</b>: in each cell, the action with the highest Q. After enough episodes they trace the safest short route to +1. Deep RL (DQN, PPO) replaces the table with a neural network for huge state spaces.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95), C = 6, Rr = 4, walls = new Set(['1,1', '1,2', '3,2']), goal = '5,0', pit = '5,1', start = [0, 3], dirs = [[0, -1], [1, 0], [0, 1], [-1, 0]], dn = ['↑', '→', '↓', '←'];
    let Q, pos, eps = .3, alpha = .5, gamma = .9, ep = 0, steps = 0, totalR = 0, rewH = [], st = 0, lastU = null, epSteps = 0;
    const key = (c, r) => c + ',' + r;
    function reset() { Q = {}; for (let r = 0; r < Rr; r++) for (let c = 0; c < C; c++) Q[key(c, r)] = [0, 0, 0, 0]; pos = start.slice(); ep = 0; steps = 0; totalR = 0; rewH = []; lastU = null; epSteps = 0; S.clearLog(); }
    function stepEnv(p, a) { let c = p[0] + dirs[a][0], r = p[1] + dirs[a][1]; if (c < 0 || r < 0 || c >= C || r >= Rr || walls.has(key(c, r))) { c = p[0]; r = p[1]; } const k = key(c, r); return { p: [c, r], r: k === goal ? 1 : k === pit ? -1 : -.04, done: k === goal || k === pit }; }
    function iter(quiet) { const k = key(...pos), q = Q[k]; let a; const explore = R() < eps; if (explore) a = Math.floor(R() * 4); else { const mx = Math.max(...q), best = q.map((v, i) => v === mx ? i : -1).filter(i => i >= 0); a = best[Math.floor(R() * best.length)]; } const e = stepEnv(pos, a), k2 = key(...e.p), mx2 = e.done ? 0 : Math.max(...Q[k2]), target = e.r + gamma * mx2, old = q[a]; q[a] += alpha * (target - old); steps++; epSteps++; totalR += e.r; lastU = { s: pos.slice(), a, p: e.p, r: e.r }; if (!quiet) S.log(`${explore ? '🎲' : '★'} (${pos}) ${dn[a]} → (${e.p}) r=${fx(e.r, 2)}: Q ${fx(old, 3)} → ${fx(q[a], 3)}  [target ${fx(e.r, 2)}+${gamma}·${fx(mx2, 2)}=${fx(target, 3)}]`); pos = e.p; if (e.done || epSteps > 100) { ep++; rewH.push(totalR); if (!quiet) S.log(`— episode ${ep} ended: total reward ${fx(totalR, 2)} in ${epSteps} steps —`); pos = start.slice(); totalR = 0; epSteps = 0; } return true; }
    function episodes(n) { for (let i = 0; i < n; i++) { const e0 = ep; let g = 0; while (ep === e0 && g++ < 200) iter(true); } S.log(`ran ${n} episode(s) → total ${ep} · last reward ${fx(rewH[rewH.length - 1] || 0, 2)}`); }
    S.runner({ iter, reset, ms: 140, label: 'Step' }); S.btn('+1 episode', () => episodes(1)); S.btn('+50 episodes', () => episodes(50)); S.slider('ε explore', 0, 1, .05, eps, v => eps = v); S.slider('α learn rate', .05, 1, .05, alpha, v => alpha = v); S.slider('γ discount', 0, .99, .01, gamma, v => gamma = v);
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, g = cv.g, cs = Math.min((W * .62) / C, (H - 16) / Rr), ox = 8, oy = 8 + (H - 16 - cs * Rr) / 2;
      for (let r = 0; r < Rr; r++) for (let c = 0; c < C; c++) { const k = key(c, r), x = ox + c * cs, y = oy + r * cs; g.fillStyle = pal.box; g.fillRect(x, y, cs - 2, cs - 2);
        if (walls.has(k)) { g.fillStyle = '#666'; g.fillRect(x, y, cs - 2, cs - 2); continue; } if (k === goal || k === pit) { g.fillStyle = k === goal ? 'rgba(95,214,138,.5)' : 'rgba(255,90,90,.5)'; g.fillRect(x, y, cs - 2, cs - 2); cv.text(k === goal ? '+1' : '−1', x + cs / 2, y + cs / 2 + 6, { align: 'center', col: '#fff', weight: 800, size: 20 }); continue; }
        if (st >= 2) { const q = Q[k], tri = [[[x + cs / 2, y + cs / 2], [x, y], [x + cs - 2, y]], [[x + cs / 2, y + cs / 2], [x + cs - 2, y], [x + cs - 2, y + cs - 2]], [[x + cs / 2, y + cs / 2], [x + cs - 2, y + cs - 2], [x, y + cs - 2]], [[x + cs / 2, y + cs / 2], [x, y + cs - 2], [x, y]]]; q.forEach((v, a) => { g.beginPath(); tri[a].forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)); g.closePath(); const t = clamp(v, -1, 1); g.fillStyle = t >= 0 ? `rgba(95,214,138,${.08 + t * .8})` : `rgba(255,90,90,${.08 - t * .8})`; g.fill(); g.strokeStyle = pal.line; g.lineWidth = 1; g.stroke(); }); if (st >= 6 || ep > 0) { const mx = Math.max(...q); if (mx !== Math.min(...q)) { const a = q.indexOf(mx); cv.text(dn[a], x + cs / 2, y + cs / 2 + 8, { align: 'center', col: pal.text, size: 20, weight: 800 }); } } }
      }
      if (lastU && st >= 3) { const x = ox + lastU.s[0] * cs + cs / 2, y = oy + lastU.s[1] * cs + cs / 2, x2 = ox + lastU.p[0] * cs + cs / 2, y2 = oy + lastU.p[1] * cs + cs / 2; g.strokeStyle = '#fff'; g.lineWidth = 3; g.beginPath(); g.moveTo(x, y); g.lineTo(x2, y2); g.stroke(); }
      g.fillStyle = pal.acc; g.strokeStyle = '#fff'; g.lineWidth = 3; g.beginPath(); g.arc(ox + pos[0] * cs + cs / 2, oy + pos[1] * cs + cs / 2, cs * .22, 0, 6.283); g.fill(); g.stroke(); cv.text('START', ox + 4, oy + Rr * cs - 8, { size: 10, col: pal.mut });
      const rx = ox + C * cs + 12, rw = W - rx - 8, a = cv.axes(rx, 8, rw, H * .5, { x0: 0, x1: Math.max(20, rewH.length), y0: -1.3, y1: 1.1 }).begin({ nx: 4, ny: 4 }); if (rewH.length > 1) { a.poly(rewH.map((v, i) => [i, v]), 'rgba(95,214,138,.4)', 1); const sm = rewH.map((_, i) => mean(rewH.slice(Math.max(0, i - 9), i + 1))); a.poly(sm.map((v, i) => [i, v]), '#5fd68a', 3); } a.end('Total reward per episode');
      if (lastU && st >= 3) { const y0 = H * .5 + 30; cv.text('Last update', rx, y0, { weight: 700, col: pal.text }); cv.text(`state (${lastU.s})  action ${dn[lastU.a]}  reward ${fx(lastU.r, 2)}`, rx, y0 + 20, { col: pal.text, size: 12 }); cv.text(`Q(s,a) ← Q + α·(r + γ·maxQ(s′) − Q)`, rx, y0 + 40, { size: 12, col: pal.acc }); }
      S.chips([['EPISODE', ep], ['STEPS', steps], ['ε', eps], ['α', alpha], ['γ', gamma]]);
    }); reset();
    return { step(i) { st = i; if (i <= 1) reset(); } };
  }
});
