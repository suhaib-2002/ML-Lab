/* Module 2: Regression & Optimisation */
const cmap = t => { t = clamp(t, 0, 1); const st = [[6, 14, 34], [30, 90, 210], [20, 200, 160], [225, 255, 235]], k = t * 3, i = Math.min(2, Math.floor(k)), f = k - i; return [0, 1, 2].map(c => st[i][c] + (st[i + 1][c] - st[i][c]) * f).concat(255); };
function lossHeat(ax, lf, N = 40) { // cached log-scaled loss landscape
  let lo = 1e9, hi = -1e9; for (let i = 0; i < 18; i++) for (let j = 0; j < 18; j++) { const v = Math.log(lf(ax.d.x0 + (i + .5) / 18 * (ax.d.x1 - ax.d.x0), ax.d.y0 + (j + .5) / 18 * (ax.d.y1 - ax.d.y0)) + 1e-6); lo = Math.min(lo, v); hi = Math.max(hi, v); }
  ax.heat((x, y) => cmap(1 - (Math.log(lf(x, y) + 1e-6) - lo) / (hi - lo + 1e-9)).map((v, k) => k < 3 ? v : 255), N);
}

lesson({
  id: 'linreg', mod: 'reg', title: 'Linear Regression & Gradient Descent', level: 'Beginner', mins: 12, keys: 'gradient descent loss mse learning rate optimisation',
  learn: ['A model is a function with parameters', 'Loss measures how wrong it is', 'The gradient points uphill', 'Gradient descent: step downhill, repeat', 'Why the learning rate matters'],
  cheat: '<b>Model</b> ŷ = w·x + b<br><b>Loss</b> MSE = mean((ŷ−y)²)<br><b>Gradient</b> ∂L/∂w = 2·mean((ŷ−y)·x), ∂L/∂b = 2·mean(ŷ−y)<br><b>Update</b> w ← w − η·∂L/∂w<br>η too big → diverge; too small → slow.',
  pseudo: ['w, b = random start', 'repeat until loss stops shrinking:', '  pred  = w * x + b', '  loss  = mean((pred - y)^2)', '  dw    = 2 * mean((pred - y) * x)', '  db    = 2 * mean(pred - y)', '  w     = w - lr * dw', '  b     = b - lr * db'],
  quiz: [{ q: 'The gradient of the loss with respect to w is positive. To lower the loss, w should…', o: ['Increase', 'Decrease', 'Stay'], a: 1, why: 'Positive slope means loss rises as w rises, so we step the opposite way.' }, { q: 'Loss bounces and grows each step. Likely cause?', o: ['Learning rate too small', 'Learning rate too large', 'Too much data'], a: 1, why: 'Overshooting the valley each step makes the loss diverge.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Predict a number from data', short: 'The problem', text: '<p>We have points (x, y) and want to predict y for new x. This is <b>regression</b>: the target is a number.</p>' },
    { tag: 'CONCEPT', title: 'The model is a line', short: 'The model', hl: [1, 3], text: '<p>The model is <code>ŷ = w·x + b</code>. <b>w</b> (slope) and <b>b</b> (intercept) are the <b>parameters</b> we must learn. We start with a bad guess; the yellow bars are the errors.</p>' },
    { tag: 'CONCEPT', title: 'Loss: one number for “how wrong”', short: 'The loss', hl: [4], text: '<p>Square each error and average: <b>MSE</b>. The right plot is the <b>loss landscape</b>: every (w, b) pair is a point, brightness = lower loss. Our line is the dot. Training = <b>walk to the bright valley</b>.</p>' },
    { tag: 'CONCEPT', title: 'The gradient shows uphill', short: 'The gradient', hl: [5, 6], text: '<p>The <b>gradient</b> says how the loss changes if we nudge each parameter. The arrow on the landscape points <b>downhill</b> (negative gradient).</p>', notice: 'The gradient is computed from all the errors: dw uses error × x, db uses error.' },
    { tag: 'TRY IT', title: 'Iterate: step downhill', short: 'Iterate', hl: [3, 4, 5, 6, 7, 8], text: '<p>Press <b>Iterate</b>: compute errors → gradient → update <code>w ← w − η·dw</code>. Watch the line rotate, the dot slide, and the loss fall. Every iteration is logged on the right.</p>' },
    { tag: 'TRY IT', title: 'The learning rate η', short: 'Learning rate', hl: [7, 8], text: '<p>η is the step size. Too small: crawling. Too large: you overshoot the valley and the loss <b>explodes</b>. Try 0.02, then 0.9, then 1.1, and Reset between.</p>', notice: 'Picking η is the most common tuning job in ML.' },
    { tag: 'RECAP', title: 'The recipe behind all of ML', short: 'Recap', text: '<p>Model → loss → gradient → update, repeated. Neural networks use exactly this loop with millions of parameters.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, w, b, hist, it = 0, lr = .15, stepNow = 0, trail, dw = 0, db = 0, dispW = 0, dispB = 0;
    const L = (a, c) => mean(pts.map(p => (a * p.x + c - p.y) ** 2));
    const gen = () => { pts = DATA.curve(32, x => .6 * x + .15, .1); reset(); };
    function reset() { w = -.9; b = .75; dispW = w; dispB = b; it = 0; hist = [L(w, b)]; trail = [[w, b]]; grads(); S.clearLog(); }
    function grads() { dw = 2 * mean(pts.map(p => (w * p.x + b - p.y) * p.x)); db = 2 * mean(pts.map(p => w * p.x + b - p.y)); }
    function iter() { grads(); const ow = w, ob = b; w -= lr * dw; b -= lr * db; it++; const l = L(w, b); hist.push(l); trail.push([w, b]); S.log(`#${it} dw=${fx(dw)} db=${fx(db)} → w=${fx(w)} b=${fx(b)} loss=${fx(l, 4)}`); if (!isFinite(l) || l > 1e3) { S.log('✗ diverged: learning rate too large'); return false; } grads(); return it < 300 && Math.abs(dw) + Math.abs(db) > 1e-4; }
    const rn = S.runner({ iter, reset, ms: 380 }); S.slider('η', .01, 1.1, .01, lr, v => lr = v);
     
    S.loop(() => {
      dispW += (w - dispW) * .25; dispB += (b - dispB) * .25; cv.clear(); const W = cv.w, H = cv.h;
      const a1 = cv.axes(8, 8, W * .5 - 12, H - 16, { x0: -1, x1: 1, y0: -1, y1: 1 }).begin();
      if (stepNow >= 1) pts.forEach(p => a1.line(p.x, p.y, p.x, dispW * p.x + dispB, 'rgba(255,200,60,.8)', 2));
      pts.forEach(p => a1.dot(p.x, p.y, K0, 4.5)); if (stepNow >= 1) a1.line(-1, -dispW + dispB, 1, dispW + dispB, '#5fd68a', 3.5); a1.end('Data & model  ŷ = w·x + b');
      const a2 = cv.axes(W * .5 + 4, 8, W * .5 - 12, H - 16, { x0: -1.6, x1: 1.6, y0: -.6, y1: 1.2 }); a2.begin({ grid: false });
      if (stepNow >= 2) lossHeat(a2, L); a2.poly([[.6, -.6], [.6, 1.2]], 'rgba(255,255,255,.0)', 1);
      if (stepNow >= 2) { a2.dot(.6, .15, 'rgba(0,0,0,0)', 9, '#fff'); a2.text('best', .66, .15, { col: '#fff', size: 11 }); if (trail.length > 1) a2.poly(trail, '#fff', 2); a2.dot(dispW, dispB, pal.acc, 7, '#fff'); }
      if (stepNow === 3 || stepNow === 4) { const n = Math.hypot(dw, db) || 1, k = .45; a2.line(dispW, dispB, dispW - dw / n * k, dispB - db / n * k, '#5fd68a', 3); a2.dot(dispW - dw / n * k, dispB - db / n * k, '#5fd68a', 4); }
      a2.end('Loss landscape (w, b) — bright = low loss'); cv.text('w →', a2.x + a2.w - 28, a2.y + a2.h - 6, { size: 11 }); cv.text('b ↑', a2.x + 6, a2.y + 30, { size: 11 });
      S.chips([['ITERATION', it], ['w', fx(w)], ['b', fx(b)], ['MSE', fx(hist[hist.length - 1], 4)], ['η', lr]]);
    });
    gen();
    return { step(i) { stepNow = i; if (i <= 1) reset(); } };
  }
});

lesson({
  id: 'logreg', mod: 'reg', title: 'Logistic Regression', level: 'Beginner', mins: 10, keys: 'sigmoid probability classification log loss cross entropy',
  learn: ['Why a straight line is wrong for classes', 'The sigmoid squashes scores into probabilities', 'Log loss', 'Training a classifier with gradient descent'],
  cheat: '<b>z</b> = w·x + b &nbsp; <b>p</b> = σ(z) = 1/(1+e<sup>−z</sup>)<br><b>Log loss</b> = −mean(y·log p + (1−y)·log(1−p))<br>Gradient: ∂L/∂w = mean((p−y)·x)<br>Decision boundary: p = 0.5 ⇔ z = 0.',
  pseudo: ['w1, w2, b = 0', 'repeat:', '  z    = w1*x1 + w2*x2 + b', '  p    = sigmoid(z)', '  loss = -mean(y*log(p) + (1-y)*log(1-p))', '  w   -= lr * mean((p - y) * x)', '  b   -= lr * mean(p - y)'],
  quiz: [{ q: 'Logistic regression outputs…', o: ['A class directly', 'A probability between 0 and 1', 'A cluster id'], a: 1, why: 'σ(z) is a probability; we threshold it (often at 0.5) to get a class.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Predict a class, not a number', short: 'The problem', text: '<p>Blue vs green. We want <b>P(green)</b> for any point. A plain line could output −3 or 12, which are not probabilities.</p>' },
    { tag: 'CONCEPT', title: 'Score, then squash', short: 'Sigmoid', hl: [3, 4], text: '<p>Compute a linear score <code>z = w·x + b</code>, then squash it with the <b>sigmoid</b> into (0, 1). The right plot shows every point placed by its score <code>z</code> on the S-curve.</p>' },
    { tag: 'CONCEPT', title: 'The probability map & boundary', short: 'Boundary', text: '<p>The background shows <b>p</b> everywhere. Where <code>p = 0.5</code> (<code>z = 0</code>) is the <b>decision boundary</b>, a straight line.</p>' },
    { tag: 'CONCEPT', title: 'Log loss punishes confident mistakes', short: 'Log loss', hl: [5], text: '<p>If the truth is green and we say p=0.99, loss is tiny. If we say p=0.01, loss is huge (−log 0.01 ≈ 4.6). This loss is smooth, so gradient descent works.</p>' },
    { tag: 'TRY IT', title: 'Iterate', short: 'Iterate', hl: [3, 4, 5, 6, 7], text: '<p>Each iteration nudges <b>w</b> and <b>b</b> to reduce log loss. Watch the line rotate into place and points slide to the correct side of the S-curve.</p>' },
    { tag: 'RECAP', title: 'Remember', short: 'Recap', text: '<p>Logistic regression = linear model + sigmoid + log loss. Despite the name, it is a <b>classifier</b>. It is the building block of neural-network outputs.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let pts, w1, w2, b, it, lr = .8, st = 0, losses;
    const lossF = () => -mean(pts.map(p => { const q = clamp(sigm(w1 * p.x + w2 * p.y + b), 1e-6, 1 - 1e-6); return p.l ? Math.log(q) : Math.log(1 - q); }));
    const acc = () => mean(pts.map(p => (w1 * p.x + w2 * p.y + b > 0 ? 1 : 0) === p.l ? 1 : 0));
    const gen = () => { pts = DATA.gaussian(70, .3); reset(); };
    function reset() { w1 = w2 = b = 0; it = 0; losses = [lossF()]; S.clearLog(); }
    function iter() { const g = [0, 0, 0]; pts.forEach(p => { const e = sigm(w1 * p.x + w2 * p.y + b) - p.l; g[0] += e * p.x; g[1] += e * p.y; g[2] += e; }); w1 -= lr * g[0] / pts.length; w2 -= lr * g[1] / pts.length; b -= lr * g[2] / pts.length; it++; const l = lossF(); losses.push(l); S.log(`#${it} w=(${fx(w1, 2)}, ${fx(w2, 2)}) b=${fx(b, 2)} loss=${fx(l, 4)} acc=${fx(acc() * 100, 0)}%`); return it < 400 && Math.abs(losses[it - 1] - l) > 1e-6; }
    S.runner({ iter, reset, ms: 250 }); S.slider('η', .05, 3, .05, lr, v => lr = v); S.btn('New data', gen);
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a1 = cv.axes(8, 8, W * .55 - 12, H - 16, {}).begin();
      if (st >= 2) a1.heat((x, y) => probCol(sigm(w1 * x + w2 * y + b)), 40); pts.forEach(p => a1.dot(p.x, p.y, p.l ? K1 : K0, 5, '#0006'));
      if (st >= 2 && (Math.abs(w1) + Math.abs(w2)) > 1e-3) { const n = Math.hypot(w1, w2), cx = -b * w1 / (n * n), cy = -b * w2 / (n * n), dx = -w2 / n, dy = w1 / n; a1.line(cx - dx * 3, cy - dy * 3, cx + dx * 3, cy + dy * 3, '#fff', 3, [8, 6]); }
      a1.end('Feature space');
      const a2 = cv.axes(W * .55 + 4, 8, W * .45 - 12, H * .62, { x0: -6, x1: 6, y0: -.05, y1: 1.05 }).begin({ nx: 6 });
      if (st >= 1) { const c = []; for (let z = -6; z <= 6.01; z += .2) c.push([z, sigm(z)]); a2.poly(c, pal.acc, 3); a2.line(-6, .5, 6, .5, pal.mut, 1, [4, 4]); a2.line(0, -.05, 0, 1.05, pal.mut, 1, [4, 4]); pts.forEach(p => a2.dot(clamp(w1 * p.x + w2 * p.y + b, -5.9, 5.9), p.l, p.l ? K1 : K0, 4)); } a2.end('Score z → probability σ(z)');
      const a3 = cv.axes(W * .55 + 4, H * .62 + 16, W * .45 - 12, H * .38 - 24, { x0: 0, x1: Math.max(20, it), y0: 0, y1: .8 }).begin({ nx: 4, ny: 4 }); if (st >= 3) a3.poly(losses.map((l, i) => [i, Math.min(.8, l)]), '#ff6b9a', 2.5); a3.end('Log loss per iteration');
      S.chips([['ITERATION', it], ['LOG LOSS', fx(losses[losses.length - 1], 4)], ['ACCURACY', fx(acc() * 100, 0) + '%'], ['η', lr]]);
    }); gen();
    return { step(i) { st = i; } };
  }
});

lesson({
  id: 'regularization', mod: 'reg', title: 'Regularisation: Ridge & Lasso', level: 'Intermediate', mins: 10, keys: 'ridge lasso l1 l2 penalty shrinkage sparse overfitting',
  learn: ['Why big weights cause overfitting', 'L2 (ridge) shrinks all weights', 'L1 (lasso) zeros out weights', 'Choosing the penalty strength λ'],
  cheat: '<b>Ridge (L2)</b>: loss + λ·Σw² → shrinks weights smoothly.<br><b>Lasso (L1)</b>: loss + λ·Σ|w| → drives some weights to exactly 0 (feature selection).<br>λ=0 no penalty; large λ → underfit.',
  pseudo: ['loss = MSE(pred, y) + penalty', 'ridge: penalty = lam * sum(w^2)', 'lasso: penalty = lam * sum(|w|)', 'larger lam → smaller weights → simpler curve', 'choose lam with validation error'],
  quiz: [{ q: 'Which method can set some weights exactly to zero?', o: ['Ridge', 'Lasso', 'Neither'], a: 1, why: 'The L1 penalty has a corner at zero, producing sparse solutions.' }],
  steps: [
    { tag: 'PROBLEM', title: 'A degree-10 model overfits', short: 'The problem', text: '<p>Same noisy curve as before, but with a flexible degree-10 polynomial and <b>no penalty</b> (λ at minimum). It wiggles. Look at the bars: coefficients are huge.</p>', notice: 'Wild curves need big alternating weights.' },
    { tag: 'CONCEPT', title: 'Penalise big weights', short: 'The penalty', hl: [1, 2], text: '<p>Add a price for large weights to the loss: <code>loss = error + λ · Σw²</code>. The model now trades fit against simplicity. This is <b>Ridge</b> (L2).</p>' },
    { tag: 'TRY IT', title: 'Turn up λ', short: 'Raise λ', hl: [4], text: '<p>Drag <b>λ</b> up: the curve calms down and the bars shrink. Too far and it flattens into a line (underfit).</p>' },
    { tag: 'TRY IT', title: 'Lasso: sparse weights', short: 'Lasso', hl: [3], text: '<p>Switch to <b>Lasso</b> (L1, <code>λ·Σ|w|</code>). As λ grows, weights hit <b>exactly zero</b> one by one: the model picks its own features.</p>', notice: 'Watch “non-zero weights” in the chips.' },
    { tag: 'RECAP', title: 'Choosing λ', short: 'Recap', hl: [5], text: '<p>λ is a <b>hyperparameter</b>: pick the value that minimises error on validation data. Ridge for many small effects; Lasso when you suspect only a few features matter.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95), f = x => .55 * Math.sin(2.4 * x) + .15 * x, D = 10; let tr, te, lam = -6, method = 'Ridge', st = 0, wv, tr1, te1;
    const feat = x => Array.from({ length: D }, (_, i) => x ** (i + 1));
    const gen = () => { reseed(21); const a = DATA.curve(30, f, .14); R = mulberry(Date.now() & 0xffff); tr = a.filter((_, i) => i % 3); te = a.filter((_, i) => i % 3 === 0); fit(); };
    function fit() { const l = lam <= -6 ? 0 : 10 ** lam; if (method === 'Ridge') { wv = polyFit(tr, D, l * tr.length); } else { const my = mean(tr.map(p => p.y)); const w = new Array(D).fill(0), X = tr.map(p => feat(p.x)), res = tr.map(p => p.y - my); const thr = l * tr.length * .5; for (let k = 0; k < 400; k++) for (let j = 0; j < D; j++) { let rho = 0, zz = 0; for (let i = 0; i < X.length; i++) { rho += X[i][j] * (res[i] + w[j] * X[i][j]); zz += X[i][j] ** 2; } const nw = (rho > thr ? rho - thr : rho < -thr ? rho + thr : 0) / (zz || 1); for (let i = 0; i < X.length; i++) res[i] -= (nw - w[j]) * X[i][j]; w[j] = nw; } wv = [my, ...w]; } tr1 = mean(tr.map(p => (polyEval(wv, p.x) - p.y) ** 2)); te1 = mean(te.map(p => (polyEval(wv, p.x) - p.y) ** 2)); }
    const sl = S.slider('log10 λ', -6, 1, .25, lam, v => { lam = v; fit(); }); const msel = S.select('Penalty', ['Ridge', 'Lasso'], method, v => { method = v; fit(); }); S.btn('New sample', gen);
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a1 = cv.axes(8, 8, W * .56 - 12, H - 16, { x0: -1, x1: 1, y0: -1.3, y1: 1.3 }).begin(); const c = [], t = []; for (let x = -1; x <= 1.001; x += .01) { c.push([x, clamp(polyEval(wv, x), -3, 3)]); t.push([x, f(x)]); } a1.poly(t, 'rgba(95,214,138,.6)', 2, [6, 5]); tr.forEach(p => a1.dot(p.x, p.y, K0, 4.5)); te.forEach(p => a1.dot(p.x, p.y, 'rgba(0,0,0,0)', 5, K1)); a1.poly(c, pal.acc, 3); a1.end('Degree-10 fit');
      const a2 = cv.axes(W * .56 + 4, 8, W * .44 - 12, H - 16, { x0: 0, x1: D + 1, y0: 0, y1: 1 }).begin({ grid: false }); const mx = Math.max(1, ...wv.slice(1).map(Math.abs)); a2.rect(0, 0, 0, 0);
      wv.slice(1).forEach((v, i) => { const bw = a2.w / (D + 1) * .7, x = a2.X(i + 1) - bw / 2, hh = Math.min(a2.h * .85, Math.abs(v) / mx * a2.h * .85); cv.g.fillStyle = Math.abs(v) < 1e-6 ? pal.line : (v > 0 ? K1 : K0); cv.g.fillRect(x, a2.y + a2.h - hh - 18, bw, Math.max(hh, 2)); cv.text('w' + (i + 1), x + bw / 2, a2.y + a2.h - 5, { align: 'center', size: 10 }); }); a2.end('Size of each weight |w|  (max ' + fx(mx, 1) + ')');
      S.chips([['λ', lam <= -6 ? '0' : (10 ** lam).toExponential(1)], ['TRAIN MSE', fx(tr1, 4)], ['TEST MSE', fx(te1, 4)], ['NON-ZERO WEIGHTS', wv.slice(1).filter(v => Math.abs(v) > 1e-6).length + ' / ' + D]]);
    }); gen();
    return { step(i) { st = i; if (i === 0) { lam = -6; sl.set(-6); } if (i === 2) { method = 'Ridge'; msel.value = 'Ridge'; lam = -2.5; sl.set(-2.5); } if (i === 3) { method = 'Lasso'; msel.value = 'Lasso'; lam = -3; sl.set(-3); } fit(); } };
  }
});

lesson({
  id: 'scaling', mod: 'reg', title: 'Feature Scaling & Optimisation', level: 'Intermediate', mins: 8, keys: 'standardisation normalisation zscore conditioning gradient descent zigzag',
  learn: ['Why features with different ranges slow training', 'Standardisation (z-score)', 'How scaling reshapes the loss landscape'],
  cheat: '<b>Standardise</b>: x\' = (x − mean) / std.<br><b>Min-max</b>: x\' = (x − min)/(max − min).<br>Needed for gradient descent, k-NN, SVM, PCA, k-means. Not needed for trees.',
  pseudo: ['mean, std = stats(train)', 'x_scaled = (x - mean) / std', '# fit stats on TRAIN only, reuse on test', 'gradient descent on x_scaled'],
  quiz: [{ q: 'Which model does NOT need feature scaling?', o: ['k-NN', 'Decision tree', 'Gradient descent regression'], a: 1, why: 'Trees split on one feature at a time, so scale is irrelevant.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Features on different scales', short: 'The problem', text: '<p>Imagine predicting a price from <b>rooms (0-3)</b> and <b>area (0-24)</b>. The loss reacts 64× more strongly to a change in the area weight, so the loss landscape is a long, narrow canyon.</p>' },
    { tag: 'TRY IT', title: 'Gradient descent in a canyon', short: 'Raw features', hl: [4], text: '<p>Press Iterate with <b>raw</b> features. The path zig-zags across the canyon walls and creeps along the floor. A larger η would diverge.</p>', notice: 'The step size must suit the steepest direction, which makes the flat direction crawl.' },
    { tag: 'TRY IT', title: 'Standardise', short: 'Scale it', hl: [1, 2], text: '<p>Tick <b>Standardise</b>. Each feature now has mean 0 and std 1. The canyon becomes a round bowl and the same algorithm walks straight to the minimum in a few steps.</p>' },
    { tag: 'RECAP', title: 'Rule of thumb', short: 'Recap', hl: [3], text: '<p>Always scale for gradient-based and distance-based models. Compute the mean/std on <b>training data only</b> and reuse them on test data to avoid leakage.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); const SC = 8; let pts, scaled = false, w, it, trail, lr = .012;
    const gen = () => { pts = Array.from({ length: 40 }, () => { const a = gauss(), c = gauss() * SC; return { a, c, y: 1.5 * a + .12 * c + gauss() * .1 }; }); reset(); };
    const feat = p => scaled ? [p.a, p.c / SC] : [p.a, p.c], truth = scaled ? [1.5, .96] : [1.5, .12];
    const L = (x, y) => mean(pts.map(p => { const f = feat(p); return (x * f[0] + y * f[1] - p.y) ** 2; }));
    function reset() { w = scaled ? [-1.2, -1.5] : [-1.2, -.45]; it = 0; trail = [w.slice()]; S.clearLog(); }
    function iter() { const g = [0, 0]; pts.forEach(p => { const f = feat(p), e = w[0] * f[0] + w[1] * f[1] - p.y; g[0] += 2 * e * f[0] / pts.length; g[1] += 2 * e * f[1] / pts.length; }); w[0] -= lr * g[0]; w[1] -= lr * g[1]; it++; trail.push(w.slice()); const l = L(w[0], w[1]); S.log(`#${it} w=(${fx(w[0], 3)}, ${fx(w[1], 3)}) loss=${fx(l, 3)}`); return it < 300 && l > .012 && isFinite(l) && l < 1e4; }
    S.runner({ iter, reset, ms: 120 }); S.toggle('Standardise features', false, v => { scaled = v; lr = v ? .25 : .012; reset(); }); S.btn('New data', gen);
    let st = 0; S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, W - 16, H - 16, scaled ? { x0: -2, x1: 3.5, y0: -2, y1: 2.5 } : { x0: -2, x1: 3.5, y0: -.5, y1: .5 }).begin({ grid: false });
      lossHeat(a, L, 44); a.dot(truth[0], truth[1], 'rgba(0,0,0,0)', 9, '#fff'); a.text('minimum', truth[0] + .1, truth[1], { col: '#fff', size: 11 }); a.poly(trail.map(t => [clamp(t[0], -9, 9), clamp(t[1], -9, 9)]), '#fff', 2); trail.forEach(t => a.dot(clamp(t[0], -9, 9), clamp(t[1], -9, 9), 'rgba(255,255,255,.6)', 2.5)); a.dot(clamp(w[0], -9, 9), clamp(w[1], -9, 9), pal.acc, 7, '#fff'); a.end(scaled ? 'Loss landscape — standardised features (round bowl)' : 'Loss landscape — raw features (narrow canyon)');
      cv.text('w₁ →', W - 50, H - 14, { col: '#fff' }); cv.text('w₂ ↑', 14, 34, { col: '#fff' });
      S.chips([['ITERATION', it], ['FEATURES', scaled ? 'standardised' : 'raw'], ['η', lr], ['LOSS', fx(L(w[0], w[1]), 3)]]);
    }); gen();
    return { step(i) { st = i; } };
  }
});
