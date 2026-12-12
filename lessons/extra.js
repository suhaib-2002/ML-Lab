/* Extra lessons: bias-variance, optimisers, convolution */
lesson({
  id: 'bias-variance', mod: 'found', title: 'Bias–Variance Trade-off', level: 'Intermediate', mins: 12, keys: 'bias variance tradeoff underfitting overfitting decomposition error',
  learn: ['What bias means (systematic error)', 'What variance means (sensitivity to the sample)', 'Why error is U-shaped', 'Picking model complexity'],
  cheat: '<b>Expected error</b> = Bias² + Variance + Noise.<br><b>Bias</b>: the average model misses the truth (too simple).<br><b>Variance</b>: models change a lot between training samples (too flexible).<br>Complexity ↑ → bias ↓, variance ↑. Pick the minimum of the sum.',
  pseudo: ['repeat M times:', '  sample = draw_noisy_dataset()', '  fit_m = train(sample, complexity)', 'avg_fit(x) = mean over m of fit_m(x)', 'bias2     = mean((avg_fit - truth)^2)', 'variance  = mean(var over m of fit_m(x))', 'error = bias2 + variance + noise'],
  quiz: [{ q: 'A very flexible model trained on different samples gives wildly different curves. That is…', o: ['High bias', 'High variance', 'Low noise'], a: 1, why: 'Sensitivity to the particular training sample is variance.' }],
  steps: [
    { tag: 'PROBLEM', title: 'Same model, different data', short: 'The problem', text: '<p>Imagine collecting the data again and again. Each fresh noisy sample (20 points) gives a slightly different fitted curve. Bias–variance asks: <b>how good is the model on average, and how stable is it?</b></p>' },
    { tag: 'TRY IT', title: 'Iterate: fit on a new sample', short: 'Many fits', hl: [1, 2, 3], text: '<p>Each iteration draws a new dataset and fits a polynomial of the chosen <b>degree</b>. The faint green curves pile up. Press <b>+10 fits</b> to speed up. The green dashed curve is the truth.</p>' },
    { tag: 'CONCEPT', title: 'Bias: the average is off', short: 'Bias', hl: [4, 5], text: '<p>The thick white curve is the <b>average fit</b>. With degree 1 it is a straight line that can never bend like the truth: a large, systematic gap. That gap is <b>bias</b>. Try degree 1.</p>' },
    { tag: 'CONCEPT', title: 'Variance: the fits scatter', short: 'Variance', hl: [6], text: '<p>Now try degree 9. The average fit is close to the truth (low bias) but individual curves fly everywhere: they chase the noise of each sample. That scatter is <b>variance</b>.</p>' },
    { tag: 'CONCEPT', title: 'The trade-off curve', short: 'Trade-off', hl: [7], text: '<p>Right plot: bias² (falling) and variance (rising) for every degree, and their sum, the expected test error. The best model sits at the <b>minimum of the sum</b>.</p>' },
    { tag: 'RECAP', title: 'Fixing each problem', short: 'Recap', text: '<p>High bias → more flexible model, better features. High variance → more data, regularisation, simpler model, bagging (random forests). This is why ensembles of trees work.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95), f = x => .55 * Math.sin(2.4 * x) + .1 * x, N = 20, noise = .2; let deg = 3, fits = [], dec = [], st = 0;
    const xs = Array.from({ length: 41 }, (_, i) => -1 + i / 20);
    const sample = () => Array.from({ length: N }, () => { const x = R() * 2 - 1; return { x, y: f(x) + gauss() * noise }; });
    function decomp() { dec = []; for (let d = 1; d <= 9; d++) { const F = Array.from({ length: 40 }, () => { const w = polyFit(sample(), d, 1e-6); return xs.map(x => polyEval(w, x)); }), avg = xs.map((_, i) => mean(F.map(r => r[i]))); const b2 = mean(xs.map((x, i) => (avg[i] - f(x)) ** 2)), v = mean(xs.map((_, i) => mean(F.map(r => (r[i] - avg[i]) ** 2)))); dec.push([b2, v]); } }
    function reset() { fits = []; S.clearLog(); }
    function add() { const w = polyFit(sample(), deg, 1e-6); fits.push(xs.map(x => clamp(polyEval(w, x), -3, 3))); const avg = xs.map((_, i) => mean(fits.map(r => r[i]))); S.log(`fit #${fits.length}: avg bias² so far ${fx(mean(xs.map((x, i) => (avg[i] - f(x)) ** 2)), 4)} · variance ${fx(mean(xs.map((_, i) => mean(fits.map(r => (r[i] - avg[i]) ** 2)))), 4)}`); return fits.length < 60; }
    S.runner({ iter: add, reset, ms: 220, label: 'New fit' }); S.btn('+10 fits', () => { for (let i = 0; i < 10; i++) add(); }); const sl = S.slider('degree', 1, 9, 1, deg, v => { deg = v; reset(); });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, W * .56 - 12, H - 16, { x0: -1, x1: 1, y0: -1.3, y1: 1.3 }).begin();
      fits.forEach(r => a.poly(r.map((v, i) => [xs[i], v]), 'rgba(163,230,53,.22)', 1.5)); const tp = xs.map(x => [x, f(x)]); a.poly(tp, '#5fd68a', 2.5, [6, 5]);
      const avg = fits.length ? xs.map((_, i) => mean(fits.map(r => r[i]))) : null; if (avg && st >= 2) a.poly(avg.map((v, i) => [xs[i], v]), '#fff', 3.5); a.end('Fits on different samples · white = average · green = truth');
      const g = cv.axes(W * .56 + 4, 8, W * .44 - 12, H - 16, { x0: 1, x1: 9, y0: 0, y1: .12 }).begin({ nx: 8, ny: 6 });
      if (st >= 4) { g.poly(dec.map((d, i) => [i + 1, Math.min(.12, d[0])]), K0, 2.5); g.poly(dec.map((d, i) => [i + 1, Math.min(.12, d[1])]), K1, 2.5); g.poly(dec.map((d, i) => [i + 1, Math.min(.12, d[0] + d[1])]), '#fff', 3); g.line(deg, 0, deg, .12, pal.acc, 1.5, [4, 4]); const bi = dec.reduce((b, d, i) => d[0] + d[1] < dec[b][0] + dec[b][1] ? i : b, 0); g.dot(bi + 1, dec[bi][0] + dec[bi][1], '#5fd68a', 6, '#fff'); cv.pill('bias²', g.x + 10, g.y + 34, '#2d7fd0'); cv.pill('variance', g.x + 72, g.y + 34, '#4d7c0f'); cv.pill('sum', g.x + 150, g.y + 34, '#555'); } g.end('Error vs model complexity');
      const b2 = avg ? mean(xs.map((x, i) => (avg[i] - f(x)) ** 2)) : 0, v = avg ? mean(xs.map((_, i) => mean(fits.map(r => (r[i] - avg[i]) ** 2)))) : 0;
      S.chips([['DEGREE', deg], ['FITS', fits.length], ['BIAS²', avg ? fx(b2, 4) : '–'], ['VARIANCE', avg ? fx(v, 4) : '–']]);
    }); decomp();
    return { step(i) { st = i; if (i === 2) { deg = 1; sl.set(1); reset(); for (let k = 0; k < 25; k++) add(); } if (i === 3) { deg = 9; sl.set(9); reset(); for (let k = 0; k < 25; k++) add(); } if (i === 1) { deg = 3; sl.set(3); reset(); } } };
  }
});

lesson({
  id: 'optimizers', mod: 'reg', title: 'Optimisers: SGD, Momentum & Adam', level: 'Intermediate', mins: 10, keys: 'optimizer momentum adam sgd rmsprop learning rate ravine local minimum',
  learn: ['Why plain gradient descent zig-zags in ravines', 'Momentum builds speed in consistent directions', 'Adam adapts the step per parameter', 'How to choose an optimiser'],
  cheat: '<b>SGD</b>: θ ← θ − η·g.<br><b>Momentum</b>: v ← βv + g ; θ ← θ − η·v.<br><b>Adam</b>: m ← β₁m + (1−β₁)g ; v ← β₂v + (1−β₂)g² ; θ ← θ − η·m̂/(√v̂ + ε).<br>Adam is a robust default for deep nets; SGD+momentum often generalises best with tuning.',
  pseudo: ['g = gradient(loss, theta)', '# SGD', 'theta = theta - lr * g', '# Momentum', 'v = beta * v + g ; theta = theta - lr * v', '# Adam', 'm = b1*m + (1-b1)*g ; v = b2*v + (1-b2)*g*g', 'theta = theta - lr * m_hat / (sqrt(v_hat) + eps)'],
  quiz: [{ q: 'Momentum helps most when the loss surface is…', o: ['A perfectly round bowl', 'A narrow ravine with a consistent downhill direction', 'Flat everywhere'], a: 1, why: 'It cancels the zig-zag across the ravine and accumulates speed along it.' }],
  steps: [
    { tag: 'PROBLEM', title: 'A narrow ravine', short: 'The problem', text: '<p>The loss surface is a long, narrow valley: steep across, gentle along. All three optimisers start at the same point (white dot) and try to reach the minimum (centre).</p>' },
    { tag: 'TRY IT', title: 'Plain SGD zig-zags', short: 'SGD', hl: [3], text: '<p>Press Iterate. <b style="color:#3b82f6">SGD</b> bounces between the valley walls while creeping along the floor. A bigger η would make it diverge, a smaller one makes it even slower.</p>' },
    { tag: 'CONCEPT', title: 'Momentum: keep rolling', short: 'Momentum', hl: [5], text: '<p><b style="color:#a3e635">Momentum</b> keeps a running velocity: the sideways bounces cancel out, the steady downhill component accumulates. It reaches the minimum faster (sometimes overshooting a bit).</p>' },
    { tag: 'CONCEPT', title: 'Adam: per-parameter steps', short: 'Adam', hl: [7, 8], text: '<p><b style="color:#5fd68a">Adam</b> keeps a running mean of gradients (like momentum) <i>and</i> of squared gradients, dividing each parameter’s step by its recent size. Steep directions get small steps, flat ones big steps.</p>' },
    { tag: 'TRY IT', title: 'Bumpy surface & learning rate', short: 'Experiment', text: '<p>Switch <b>surface</b> to “bumpy”: local dips trap plain SGD while momentum and Adam often roll through. Try different η and β and press Reset. Optimiser choice is a practical hyperparameter.</p>' },
    { tag: 'RECAP', title: 'Rules of thumb', short: 'Recap', text: '<p>Start with Adam (η≈0.001 for nets). Try SGD + momentum (β≈0.9) when you want best final accuracy. Always tune the learning rate first.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let surf = 'ravine', lr = .05, beta = .9, it = 0, st = 0, P;
    const L = (x, y) => surf === 'ravine' ? .5 * (x * x + 12 * y * y) : .5 * x * x + 6 * y * y + .35 * Math.sin(5 * x) * Math.sin(5 * y) + .35;
    const G = (x, y) => surf === 'ravine' ? [x, 12 * y] : [x + .35 * 5 * Math.cos(5 * x) * Math.sin(5 * y), 12 * y + .35 * 5 * Math.sin(5 * x) * Math.cos(5 * y)];
    const names = [['SGD', K0], ['Momentum', K1], ['Adam', '#5fd68a']];
    function reset() { P = names.map(() => ({ x: -1.7, y: .85, vx: 0, vy: 0, m: [0, 0], v: [0, 0], path: [[-1.7, .85]] })); it = 0; S.clearLog(); }
    function iter() { it++; P.forEach((p, k) => { const g = G(p.x, p.y); if (k === 0) { p.x -= lr * g[0]; p.y -= lr * g[1]; } else if (k === 1) { p.vx = beta * p.vx + g[0]; p.vy = beta * p.vy + g[1]; p.x -= lr * p.vx; p.y -= lr * p.vy; } else { const b1 = .9, b2 = .999; p.m = [b1 * p.m[0] + (1 - b1) * g[0], b1 * p.m[1] + (1 - b1) * g[1]]; p.v = [b2 * p.v[0] + (1 - b2) * g[0] ** 2, b2 * p.v[1] + (1 - b2) * g[1] ** 2]; const c1 = 1 - b1 ** it, c2 = 1 - b2 ** it; p.x -= lr * 2 * (p.m[0] / c1) / (Math.sqrt(p.v[0] / c2) + 1e-8); p.y -= lr * 2 * (p.m[1] / c1) / (Math.sqrt(p.v[1] / c2) + 1e-8); } p.x = clamp(p.x, -3, 3); p.y = clamp(p.y, -3, 3); p.path.push([p.x, p.y]); }); S.log(`#${it} loss  SGD ${fx(L(P[0].x, P[0].y), 4)} · Momentum ${fx(L(P[1].x, P[1].y), 4)} · Adam ${fx(L(P[2].x, P[2].y), 4)}`); return it < 300; }
    S.runner({ iter, reset, ms: 110 }); S.btn('+20 iterations', () => { for (let i = 0; i < 20; i++) iter(); }); S.slider('η', .005, .2, .005, lr, v => { lr = v; reset(); }); S.slider('β (momentum)', 0, .99, .01, beta, v => { beta = v; reset(); }); S.select('surface', ['ravine', 'bumpy'], surf, v => { surf = v; reset(); });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, W - 16, H - 16, { x0: -2, x1: 2, y0: -1.1, y1: 1.1 }).begin({ grid: false }); lossHeat(a, L, 48);
      a.dot(0, 0, 'rgba(0,0,0,0)', 9, '#fff'); a.text('minimum', .1, .08, { col: '#fff', size: 11 });
      P.forEach((p, k) => { if (st < 1 + (k ? k : 0) - (k ? 0 : 0) && false) return; const show = st >= [1, 1, 2, 3][k + 0] || true; a.poly(p.path, names[k][1], 2.5); p.path.forEach(q => a.dot(q[0], q[1], names[k][1], 2.3)); a.dot(p.x, p.y, names[k][1], 7, '#fff'); });
      a.dot(-1.7, .85, '#fff', 5); a.end('Loss surface (bright = low) · paths of the three optimisers'); names.forEach(([n, c], i) => cv.pill(n, 20 + i * 96, H - 24, c));
      S.chips([['ITERATION', it], ['SGD LOSS', fx(L(P[0].x, P[0].y), 4)], ['MOMENTUM LOSS', fx(L(P[1].x, P[1].y), 4)], ['ADAM LOSS', fx(L(P[2].x, P[2].y), 4)]]);
    }); reset();
    return { step(i) { st = i; if (i === 0) reset(); } };
  }
});

lesson({
  id: 'convolution', mod: 'nn', title: 'Convolutions: How CNNs See', level: 'Intermediate', mins: 12, keys: 'cnn convolution kernel filter feature map pooling relu image edge detection',
  learn: ['Images are grids of numbers', 'A kernel slides over the image', 'Different kernels detect different features', 'ReLU and pooling', 'Stacking layers into a CNN'],
  cheat: '<b>Convolution</b>: slide a small kernel over the image; at each position multiply element-wise and sum.<br>Output = <b>feature map</b>. Edge kernels respond to edges.<br><b>ReLU</b> keeps positives. <b>Max-pool</b> keeps the strongest response in each block (shrinks the map, adds tolerance to shifts).<br>CNN = learned kernels + pooling, stacked.',
  pseudo: ['for each position (r, c) of the kernel:', '  patch = image[r:r+3, c:c+3]', '  out[r][c] = sum(patch * kernel)', 'out = relu(out)            # keep positives', 'pooled = max_pool(out, 2x2) # shrink', '# a CNN learns the kernel values by backprop'],
  quiz: [{ q: 'Why is a convolution better than a fully-connected layer for images?', o: ['It shares the same small kernel across positions', 'It uses more parameters', 'It ignores pixel values'], a: 0, why: 'Weight sharing makes it cheap and detects a pattern anywhere in the image.' }],
  steps: [
    { tag: 'PROBLEM', title: 'An image is a grid of numbers', short: 'The problem', text: '<p>Left: an 8×8 grayscale image (0 = black, 1 = white): a white square with a dark hole. A plain neural network would flatten it to 64 unrelated numbers, losing the fact that <b>neighbouring pixels belong together</b>. We want to detect local patterns such as edges.</p>' },
    { tag: 'CONCEPT', title: 'The kernel: a tiny pattern detector', short: 'Kernel', hl: [1], text: '<p>A <b>kernel</b> (filter) is a small grid of weights, here 3×3. The preset <b>vertical edge</b> has negative numbers on the left and positive on the right: it reacts when dark meets bright from left to right.</p>' },
    { tag: 'TRY IT', title: 'Iterate: slide and multiply', short: 'Slide', hl: [1, 2, 3], text: '<p>Each iteration moves the kernel to the next position: the 3×3 patch is multiplied element-by-element with the kernel and summed to one number, written into the <b>feature map</b>. The log shows the arithmetic.</p>', notice: 'The same 9 weights are reused at every position.' },
    { tag: 'TRY IT', title: 'Different kernels, different features', short: 'Kernels', text: '<p>Press <b>Run to end</b>, then change the kernel: <b>vertical edge</b> lights up left/right borders, <b>horizontal edge</b> top/bottom, <b>blur</b> averages, <b>sharpen</b> exaggerates detail. A CNN <b>learns</b> its kernels from data.</p>' },
    { tag: 'CONCEPT', title: 'ReLU and max-pooling', short: 'ReLU & pool', hl: [4, 5], text: '<p><b>ReLU</b> zeroes negative responses. <b>Max-pooling</b> then keeps the strongest value in each 2×2 block, shrinking the map (right) and making detection tolerant to small shifts.</p>' },
    { tag: 'RECAP', title: 'From kernels to CNNs', short: 'Recap', hl: [6], text: '<p>A CNN stacks many learned kernels: early layers find edges, later layers combine them into textures, parts and objects. Training uses the same backpropagation you saw earlier.</p>' }
  ],
  scene(S) {
    const IMG = [[0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 0, 0, 1, 1, 0], [0, 1, 1, 0, 0, 1, 1, 0], [0, 1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0]];
    const KS = { 'vertical edge': [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 'horizontal edge': [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 'blur': [[1, 1, 1], [1, 1, 1], [1, 1, 1]].map(r => r.map(v => v / 9)), 'sharpen': [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] };
    const cv = S.canvas(1.95); let kn = 'vertical edge', k = 0, st = 0, out;
    const conv = () => { const K = KS[kn]; out = Array.from({ length: 6 }, (_, r) => Array.from({ length: 6 }, (_, c) => { let s = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += IMG[r + i][c + j] * K[i][j]; return s; })); };
    const sel = S.select('kernel', Object.keys(KS), kn, v => { kn = v; conv(); reset(); if (st >= 3) k = 36; });
    function reset() { k = 0; S.clearLog(); } conv();
    function iter() { if (k >= 36) return false; const r = Math.floor(k / 6), c = k % 6, K = KS[kn], terms = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (IMG[r + i][c + j] * K[i][j] !== 0) terms.push(fx(IMG[r + i][c + j] * K[i][j], 1)); S.log(`pos (${r},${c}): ${terms.slice(0, 6).join(' + ') || '0'}${terms.length > 6 ? ' …' : ''} = ${fx(out[r][c], 2)}`); k++; return k < 36; }
    S.runner({ iter, reset, ms: 160, label: 'Next position' }); S.btn('Run to end', () => { while (k < 36) iter(); });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, g = cv.g, cs = Math.min((H - 70) / 8, (W - 80) / 17), y0 = 46, xI = 14, xK = xI + 8 * cs + 22, xO = xK + 3 * cs + 22, pos = Math.min(k, 35), pr = Math.floor(pos / 6), pc = pos % 6, K = KS[kn];
      const cell = (x, y, v, lo, hi, txt, ring) => { const t = clamp((v - lo) / (hi - lo || 1), 0, 1), c = Math.round(255 * t); g.fillStyle = `rgb(${c},${c},${c})`; g.fillRect(x, y, cs - 2, cs - 2); if (ring) { g.strokeStyle = pal.acc; g.lineWidth = 2; g.strokeRect(x, y, cs - 2, cs - 2); } if (txt != null && cs > 30) cv.text(txt, x + cs / 2 - 1, y + cs / 2 + 4, { align: 'center', size: Math.min(12, cs / 3.2), col: t > .5 ? '#111' : '#eee', weight: 600 }); };
      cv.text('INPUT IMAGE 8×8', xI, y0 - 12, { weight: 700, col: pal.text }); for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) cell(xI + c * cs, y0 + r * cs, IMG[r][c], 0, 1, IMG[r][c]);
      if (st >= 1) { cv.text('KERNEL 3×3', xK, y0 - 12, { weight: 700, col: pal.text }); const mx = Math.max(...K.flat().map(Math.abs)); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { const v = K[i][j]; g.fillStyle = v > 0 ? `rgba(163,230,53,${.25 + Math.abs(v) / mx * .7})` : v < 0 ? `rgba(59,156,255,${.25 + Math.abs(v) / mx * .7})` : pal.box; g.fillRect(xK + j * cs, y0 + i * cs, cs - 2, cs - 2); cv.text(fx(v, v % 1 ? 2 : 0), xK + j * cs + cs / 2, y0 + i * cs + cs / 2 + 4, { align: 'center', col: '#fff', size: 12, weight: 700 }); } }
      if (st >= 2 && k < 36 || st >= 2 && k > 0) { g.strokeStyle = pal.acc; g.lineWidth = 3; g.strokeRect(xI + pc * cs - 1, y0 + pr * cs - 1, 3 * cs, 3 * cs); }
      if (st >= 2) { const flat = out.flat(), lo = Math.min(...flat), hi = Math.max(...flat); cv.text('FEATURE MAP 6×6', xO, y0 - 12, { weight: 700, col: pal.text }); for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) { const idx = r * 6 + c; if (idx < k) cell(xO + c * cs, y0 + r * cs, st >= 4 ? Math.max(0, out[r][c]) : out[r][c], st >= 4 ? 0 : lo, st >= 4 ? Math.max(.01, hi) : hi, fx(st >= 4 ? Math.max(0, out[r][c]) : out[r][c], 1), idx === k - 1); else { g.fillStyle = pal.box; g.fillRect(xO + c * cs, y0 + r * cs, cs - 2, cs - 2); } } if (k < 36 && k >= 0 && st < 4) { g.strokeStyle = pal.acc; g.lineWidth = 2; g.strokeRect(xO + pc * cs, y0 + pr * cs, cs - 2, cs - 2); } }
      if (st >= 4 && k >= 36) { const xP = xO + 6 * cs + 22; if (xP + 3 * cs < W) { cv.text('MAX-POOL 3×3', xP, y0 - 12, { weight: 700, col: pal.text }); const hi = Math.max(.01, ...out.flat().map(v => Math.max(0, v))); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) { let m = 0; for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) m = Math.max(m, out[r * 2 + i][c * 2 + j]); cell(xP + c * cs, y0 + r * cs, m, 0, hi, fx(m, 1)); } } else cv.text('(max-pool 3×3 appears with a wider window)', xO, y0 + 6 * cs + 18, { size: 11 }); }
      if (st >= 2 && k < 36 && k > 0) cv.text(`window (${pr},${pc}) · Σ patch×kernel = ${fx(out[pr][pc], 2)}`, xI, H - 12, { col: pal.text, size: 13 });
      S.chips([['KERNEL', kn], ['POSITIONS DONE', k + ' / 36'], ['OUTPUT SIZE', '6 × 6'], ['PARAMETERS', '9 (shared)']]);
    });
    return { step(i) { st = i; if (i <= 2) { reset(); } if (i === 3) { k = 36; } if (i === 4) { k = 36; } } };
  }
});
