/* Module 7: Neural Networks */
lesson({
  id: 'neuron', mod: 'nn', title: 'The Neuron & Activation Functions', level: 'Beginner', mins: 8, keys: 'neuron weights bias activation relu sigmoid tanh perceptron',
  learn: ['Weighted sum of inputs', 'The role of the bias', 'Activation functions add non-linearity', 'One neuron = one linear boundary'],
  cheat: '<b>Neuron</b>: z = w₁x₁ + w₂x₂ + b, output a = f(z).<br><b>Sigmoid</b> σ(z) ∈ (0,1) · <b>tanh</b> ∈ (−1,1) · <b>ReLU</b> max(0,z) · <b>linear</b> z.<br>Without non-linear f, stacked layers collapse into one linear map.',
  pseudo: ['z = w1*x1 + w2*x2 + b     # weighted sum', 'a = activation(z)           # non-linearity', '# decision boundary: z = 0', '# training: adjust w1, w2, b to reduce loss'],
  quiz: [{ q: 'Why do networks need non-linear activations?', o: ['To make numbers positive', 'Otherwise many layers equal a single linear layer', 'To speed up the GPU'], a: 1, why: 'A composition of linear functions is still linear; non-linearity gives expressive power.' }],
  steps: [
    { tag: 'CONCEPT', title: 'A neuron is a tiny function', short: 'The neuron', hl: [1], text: '<p>It takes inputs <code>x₁, x₂</code>, multiplies each by a <b>weight</b>, adds them with a <b>bias</b>: <code>z = w₁x₁ + w₂x₂ + b</code>. The map shows <code>z</code> over the plane; click anywhere to choose an input point.</p>' },
    { tag: 'TRY IT', title: 'Weights set the direction', short: 'Weights', hl: [1], text: '<p>Drag <b>w₁</b> and <b>w₂</b>: the zero-line rotates. A big weight means that input matters more. Positive side = green, negative = blue.</p>' },
    { tag: 'TRY IT', title: 'The bias shifts the line', short: 'Bias', hl: [1, 3], text: '<p>Drag <b>b</b>: the boundary <code>z = 0</code> slides without rotating. Without a bias every boundary would be forced through the origin.</p>' },
    { tag: 'CONCEPT', title: 'Activation: squash the score', short: 'Activation', hl: [2], text: '<p>The score <code>z</code> goes through an <b>activation function</b>. Right plot: each curve, with the current <code>z</code> marked. Switch activation to see the output map change.</p>', notice: 'ReLU is the default for hidden layers; sigmoid for probabilities.' },
    { tag: 'TRY IT', title: 'Let it learn', short: 'Training', hl: [4], text: '<p>With <b>sigmoid</b> selected, press Iterate: gradient descent adjusts <code>w₁, w₂, b</code> to separate the two classes. One neuron is exactly <b>logistic regression</b>. A network stacks many of them.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let w1 = 1.5, w2 = 1, b = 0, act = 'sigmoid', probe = { x: .3, y: .4 }, st = 0, pts, it = 0, lr = 1;
    const F = ACTS;
    const gen = () => { pts = DATA.gaussian(60, .22); };
    const sw = [S.slider('w₁', -4, 4, .1, w1, v => w1 = v), S.slider('w₂', -4, 4, .1, w2, v => w2 = v), S.slider('b', -3, 3, .1, b, v => b = v)];
    S.select('Activation', ['sigmoid', 'tanh', 'relu', 'linear'], act, v => act = v);
    const rn = S.runner({ iter: () => { if (act !== 'sigmoid') { S.log('switch Activation to sigmoid to train'); return false; } const g = [0, 0, 0]; pts.forEach(p => { const e = sigm(w1 * p.x + w2 * p.y + b) - p.l; g[0] += e * p.x; g[1] += e * p.y; g[2] += e; }); w1 -= lr * g[0] / pts.length; w2 -= lr * g[1] / pts.length; b -= lr * g[2] / pts.length; it++; sw[0].set(+w1.toFixed(2)); sw[1].set(+w2.toFixed(2)); sw[2].set(+b.toFixed(2)); S.log(`#${it} w=(${fx(w1, 2)}, ${fx(w2, 2)}) b=${fx(b, 2)}`); return it < 300; }, reset: () => { w1 = 1.5; w2 = 1; b = 0; it = 0; sw[0].set(w1); sw[1].set(w2); sw[2].set(b); S.clearLog(); }, ms: 150, label: 'Train step' });
    cv.on('down', (px, py) => { const a = cv.axes(8, 8, cv.h - 16, cv.h - 16, {}); if (a.inside(px, py)) probe = { x: a.ix(px), y: a.iy(py) }; });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, {}).begin(); const f = F[act].f;
      a.heat((x, y) => { const o = f(w1 * x + w2 * y + b); const t = act === 'relu' ? clamp(o / 3, 0, 1) : act === 'linear' ? clamp(.5 + o / 6, 0, 1) : act === 'tanh' ? (o + 1) / 2 : o; return probCol(t); }, 40);
      const n = Math.hypot(w1, w2) || 1e-6, ox = -b * w1 / (n * n), oy = -b * w2 / (n * n); a.line(ox + w2 / n * 4, oy - w1 / n * 4, ox - w2 / n * 4, oy + w1 / n * 4, '#fff', 3, [8, 6]);
      if (st >= 4) pts.forEach(p => a.dot(p.x, p.y, p.l ? K1 : K0, 5, '#fff6')); a.dot(probe.x, probe.y, '#111', 8, '#fff'); a.end('Neuron output over input space (dashed: z = 0)');
      const z = w1 * probe.x + w2 * probe.y + b, rx = a.x + a.w + 12, rw = W - rx - 8, g = cv.axes(rx, 8, rw, H * .5, { x0: -4, x1: 4, y0: -1.5, y1: 3 }).begin({ nx: 8, ny: 6 });
      const cs = { sigmoid: '#a3e635', tanh: '#c78bff', relu: '#5fd68a', linear: '#3b82f6' }; for (const k of ['sigmoid', 'tanh', 'relu', 'linear']) { const c = []; for (let t = -4; t <= 4.01; t += .1) c.push([t, F[k].f(t)]); g.poly(c, cs[k], k === act ? 4 : 1.5); } g.line(z, -1.5, z, 3, '#fff', 1.5, [4, 4]); g.dot(clamp(z, -4, 4), f(clamp(z, -4, 4)), '#fff', 6, pal.acc); g.end('Activation functions f(z)'); let yy = 0; for (const k of ['sigmoid', 'tanh', 'relu', 'linear']) cv.pill(k, g.x + 10 + yy, g.y + g.h + 18, cs[k]), yy += 82;
      const ty = H * .5 + 50; cv.text('For the probe point:', rx, ty, { weight: 700, col: pal.text }); cv.text(`z = ${fx(w1, 1)}·${fx(probe.x, 2)} + ${fx(w2, 1)}·${fx(probe.y, 2)} + ${fx(b, 1)} = ${fx(z, 3)}`, rx, ty + 22, { col: pal.text, size: 13 }); cv.text(`a = ${act}(${fx(z, 2)}) = ${fx(f(z), 3)}`, rx, ty + 44, { col: pal.acc, size: 14, weight: 700 });
      S.chips([['w₁', fx(w1, 1)], ['w₂', fx(w2, 1)], ['b', fx(b, 1)], ['z', fx(z, 2)], ['OUTPUT a', fx(f(z), 3)]]);
    }); gen();
    return { step(i) { st = i; } };
  }
});

lesson({
  id: 'backprop', mod: 'nn', title: 'Backpropagation, Step by Step', level: 'Intermediate', mins: 14, keys: 'backprop chain rule forward backward gradient xor tiny network',
  learn: ['Forward pass computes the prediction', 'Loss compares prediction and truth', 'Backward pass assigns blame with the chain rule', 'Update: every weight steps downhill'],
  cheat: '<b>Forward</b>: z = Σw·a + b, a = σ(z).<br><b>Loss</b> L = ½(o − y)².<br><b>Output δ</b> = (o − y)·σ′(z) with σ′ = a(1−a).<br><b>Hidden δ</b>ⱼ = δ_out·w_j·aⱼ(1−aⱼ).<br><b>Gradient</b> ∂L/∂w = δ · (input to that weight).<br><b>Update</b>: w ← w − η·∂L/∂w.',
  pseudo: ['# forward', 'h = sigmoid(W1 @ x + b1)', 'o = sigmoid(W2 @ h + b2)', 'loss = 0.5 * (o - y)^2', '# backward (chain rule)', 'd_out = (o - y) * o * (1 - o)', 'd_hid = d_out * W2 * h * (1 - h)', '# update', 'W2 -= lr * d_out * h ; W1 -= lr * d_hid * x'],
  quiz: [{ q: 'Backpropagation efficiently computes…', o: ['The gradient of the loss w.r.t. every weight', 'The best learning rate', 'The number of layers'], a: 0, why: 'It reuses intermediate results via the chain rule to get all gradients in one backward sweep.' }],
  steps: [
    { tag: 'PROBLEM', title: 'A tiny network learns XOR', short: 'The network', text: '<p>2 inputs → 2 hidden neurons → 1 output, all sigmoid. XOR is a classic problem no single neuron can solve. Nodes show activations, edge labels show <b>weights</b>. We will train on one example at a time (cycling through the four XOR rows).</p>' },
    { tag: 'CONCEPT', title: 'Forward pass: hidden layer', short: 'Forward 1', hl: [1, 2], text: '<p>Each hidden neuron computes <code>z = w·x + b</code> then <code>σ(z)</code>. Press <b>Next phase</b> until the hidden values appear.</p>' },
    { tag: 'CONCEPT', title: 'Forward pass: output & loss', short: 'Forward 2', hl: [3, 4], text: '<p>The output neuron combines the hidden values, giving prediction <code>o</code>. The loss <code>½(o − y)²</code> tells us how wrong we are for this example.</p>' },
    { tag: 'CONCEPT', title: 'Backward pass: blame', short: 'Backward', hl: [5, 6, 7], text: '<p>The chain rule walks <b>backwards</b>. First the output’s error signal <code>δ</code>; then each hidden neuron’s share of the blame, δ times the weight connecting it. Pink labels show gradients/δ.</p>', notice: 'A weight with a big gradient is responsible for a big part of the error.' },
    { tag: 'CONCEPT', title: 'Update the weights', short: 'Update', hl: [8, 9], text: '<p>Finally every weight moves against its gradient: <code>w ← w − η·∂L/∂w</code> (green labels show the new values). That is <b>one training step</b>.</p>' },
    { tag: 'TRY IT', title: 'Repeat thousands of times', short: 'Iterate', text: '<p>Use <b>Next phase</b> to see every detail, or <b>+1 / +100 / +1000 cycles</b> to fast-forward. The loss curve (right) falls and the XOR map separates into the correct pattern.</p>', notice: 'If it plateaus, press Reset: with only 2 hidden neurons, some random starts get stuck.' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); const X = [[0, 0], [0, 1], [1, 0], [1, 1]], Y = [0, 1, 1, 0]; let W1, b1, W2, b2, ph = 0, k = 0, cyc = 0, hist = [], lr = 1.2, st = 0, V = {}, G = {}, lossAll = 1;
    const sg = sigm;
    function init(seed) { reseed(seed); W1 = [[gauss() * 1.5, gauss() * 1.5], [gauss() * 1.5, gauss() * 1.5]]; b1 = [gauss() * .5, gauss() * .5]; W2 = [gauss() * 1.5, gauss() * 1.5]; b2 = gauss() * .5; R = mulberry(Date.now() & 0xffff); ph = 0; k = 0; cyc = 0; hist = []; S.clearLog(); calc(); lossAll = totalLoss(); }
    let seedN = 3;
    function fwd(x) { const z1 = W1.map((r, j) => r[0] * x[0] + r[1] * x[1] + b1[j]), a1 = z1.map(sg), z2 = W2[0] * a1[0] + W2[1] * a1[1] + b2, o = sg(z2); return { z1, a1, z2, o }; }
    const totalLoss = () => mean(X.map((x, i) => .5 * (fwd(x).o - Y[i]) ** 2));
    function calc() { const x = X[k], f = fwd(x), y = Y[k], d2 = (f.o - y) * f.o * (1 - f.o), d1 = [0, 1].map(j => d2 * W2[j] * f.a1[j] * (1 - f.a1[j])); V = { x, y, ...f, loss: .5 * (f.o - y) ** 2 }; G = { d2, d1, gW2: [d2 * f.a1[0], d2 * f.a1[1]], gb2: d2, gW1: [[d1[0] * x[0], d1[0] * x[1]], [d1[1] * x[0], d1[1] * x[1]]], gb1: d1 }; }
    function apply() { W2 = W2.map((w, j) => w - lr * G.gW2[j]); b2 -= lr * G.gb2; W1 = W1.map((r, j) => r.map((w, i) => w - lr * G.gW1[j][i])); b1 = b1.map((b, j) => b - lr * G.gb1[j]); }
    const names = ['inputs', 'forward: hidden layer', 'forward: output', 'loss', 'backward: output δ', 'backward: hidden δ', 'update weights'];
    function next() { if (ph === 6) { apply(); S.log(`epoch ${cyc} · sample ${X[k]} → y=${Y[k]}: o=${fx(V.o, 3)} loss=${fx(V.loss, 4)} · weights updated`); k = (k + 1) % 4; if (k === 0) { cyc++; lossAll = totalLoss(); hist.push(lossAll); } ph = 0; calc(); return; } ph++; }
    function cycle(n) { for (let i = 0; i < n; i++) { calc(); apply(); k = (k + 1) % 4; if (k === 0) { cyc++; if (cyc % 1 === 0) hist.push(totalLoss()); } } ph = 0; calc(); lossAll = totalLoss(); S.log(`→ ${cyc} epochs · loss over all 4 samples ${fx(lossAll, 5)}`); }
    S.btn('Next phase ▶', next, 'pri'); S.btn('+1 full step', () => { do next(); while (ph !== 0); }); S.btn('+4 (1 epoch)', () => cycle(4)); S.btn('+400 (100 epochs)', () => cycle(400)); S.btn('+4000', () => cycle(4000)); S.btn('↺ Reset', () => { seedN++; init(seedN); }); S.slider('η', .1, 4, .1, lr, v => lr = v);
    const nodes = (w, h) => ({ i: [[w * .08, h * .3], [w * .08, h * .7]], h: [[w * .38, h * .3], [w * .38, h * .7]], o: [w * .66, h * .5] });
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, N = nodes(W * .68, H), g = cv.g;
      const edge = (p, q, label, col, w = 2) => { g.strokeStyle = col; g.lineWidth = w; g.beginPath(); g.moveTo(...p); g.lineTo(...q); g.stroke(); const mx = p[0] * .45 + q[0] * .55, my = p[1] * .45 + q[1] * .55; cv.pill(label, mx, my, col === pal.line ? '#555' : col, { center: true, fg: '#fff' }); };
      const fwdShow = ph >= 1 || st === 0; // values visible
      for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) { const w = W1[j][i], lab = ph === 5 ? '∂' + fx(G.gW1[j][i], 3) : ph === 6 ? '→' + fx(w - lr * G.gW1[j][i], 2) : fx(w, 2); edge(N.i[i], N.h[j], lab, ph === 5 ? '#ff6b9a' : ph === 6 ? '#5fd68a' : w > 0 ? K1 : K0, clamp(Math.abs(w) * 1.5, .8, 5)); }
      for (let j = 0; j < 2; j++) edge(N.h[j], N.o, ph === 4 || ph === 5 ? '∂' + fx(G.gW2[j], 3) : ph === 6 ? '→' + fx(W2[j] - lr * G.gW2[j], 2) : fx(W2[j], 2), ph === 4 || ph === 5 ? '#ff6b9a' : ph === 6 ? '#5fd68a' : W2[j] > 0 ? K1 : K0, clamp(Math.abs(W2[j]) * 1.5, .8, 5));
      const node = (p, r, txt, sub, col) => { g.fillStyle = col; g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.arc(p[0], p[1], r, 0, 6.283); g.fill(); g.stroke(); cv.text(txt, p[0], p[1] + 4, { align: 'center', col: '#fff', weight: 800, size: 13 }); if (sub) cv.text(sub, p[0], p[1] + r + 15, { align: 'center', col: sub[0] === 'δ' ? '#ff6b9a' : pal.mut, size: 11, weight: 700 }); };
      const rgb = p => `rgb(${probCol(p).slice(0, 3).map(v => v | 0)})`; N.i.forEach((p, i) => node(p, 22, fx(V.x[i], 0), 'x' + (i + 1), '#555'));
      N.h.forEach((p, j) => node(p, 26, ph >= 1 ? fx(V.a1[j], 2) : '?', ph >= 5 ? 'δ=' + fx(G.d1[j], 3) : 'h' + (j + 1), ph >= 1 ? rgb(V.a1[j]) : '#555'));
      node(N.o, 30, ph >= 2 ? fx(V.o, 3) : '?', ph >= 4 ? 'δ=' + fx(G.d2, 3) : 'output', ph >= 2 ? rgb(V.o) : '#555');
      cv.text('target y = ' + V.y, N.o[0] + 40, N.o[1] - 6, { col: pal.text, weight: 700 }); if (ph >= 3) cv.text('loss ½(o−y)² = ' + fx(V.loss, 4), N.o[0] + 40, N.o[1] + 14, { col: '#ff6b9a', weight: 700, size: 13 });
      cv.pill('Phase ' + (ph + 1) + '/7: ' + names[ph], 14, 20, pal.acc);
      cv.text('sample ' + (k + 1) + '/4: x=(' + X[k] + ') → y=' + Y[k], 14, H - 12, { col: pal.text });
      const rx = W * .7, rw = W - rx - 8, l = cv.axes(rx, 8, rw, H * .42, { x0: 0, x1: Math.max(50, hist.length), y0: 0, y1: .15 }).begin({ nx: 4, ny: 3 }); if (hist.length > 1) l.poly(hist.map((v, i) => [i, Math.min(.15, v)]), '#ff6b9a', 2); l.end('Loss per epoch (all 4 samples)');
      const m = cv.axes(rx, H * .42 + 18, rw, H * .56 - 26, { x0: 0, x1: 1, y0: 0, y1: 1 }).begin({ grid: false }); m.heat((x, y) => { const f = fwd([x, y]); return probCol(f.o); }, 24); X.forEach((p, i) => m.dot(p[0] * .9 + .05, p[1] * .9 + .05, Y[i] ? K1 : K0, 7, '#fff')); m.end('Network output on XOR');
      S.chips([['PHASE', names[ph]], ['EPOCH', cyc], ['LOSS (all)', fx(lossAll, 4)], ['o', fx(V.o, 3)]]);
    }); init(seedN);
    return { step(i) { st = i; ph = [0, 1, 3, 5, 6, 0][i]; calc(); } };
  }
});

lesson({
  id: 'playground', mod: 'nn', title: 'Neural Network Playground', level: 'Intermediate', mins: 15, keys: 'neural network deep learning hidden layers decision boundary training epochs features overfitting',
  learn: ['Hidden layers learn useful features', 'More neurons/layers = more flexible', 'Input features can help a small network', 'Overfitting with noisy data'],
  cheat: '<b>Hidden layers</b> transform inputs into new features so a final linear unit can separate classes.<br>Wider/deeper = more capacity (and more overfit risk).<br>Tune: learning rate, layers, activation, epochs, regularisation, data size.<br>Output sigmoid + log loss for binary classification.',
  pseudo: ['init weights randomly', 'repeat for each epoch:', '  for each training sample:', '    o = forward(x)', '    gradients = backward(o, y)', '    weights -= lr * gradients', '  measure train & test loss'],
  quiz: [{ q: 'A network with no hidden layers can separate circular data.', o: ['True', 'False'], a: 1, why: 'With no hidden layer it is a linear classifier; circles need non-linear features or hidden units.' }],
  steps: [
    { tag: 'PROBLEM', title: 'A line cannot split a circle', short: 'The problem', text: '<p>Blue points sit inside an green ring. With <b>no hidden layer</b> the network is a single neuron: a straight boundary. Press Auto-run: it can never succeed.</p>' },
    { tag: 'CONCEPT', title: 'Hidden neurons build new features', short: 'Hidden layer', hl: [2, 4, 5, 6], text: '<p>Set architecture <b>4</b> (one hidden layer of 4 neurons). Each hidden neuron draws its own line; the output combines them into a curved region. Press Auto-run and watch the boundary bend.</p>' },
    { tag: 'CONCEPT', title: 'The training loop', short: 'Training', hl: [1, 2, 3, 4, 5, 6, 7], text: '<p>Each <b>epoch</b> shows every training point once: forward pass, loss, backprop, update (the previous lesson, repeated). Train loss falls; test loss tells you if it generalises. Filled dots are train, ringed dots are test.</p>' },
    { tag: 'TRY IT', title: 'Harder data: spiral', short: 'Spiral', text: '<p>Switch to <b>spiral</b>. It needs more capacity: try architecture <b>8-8</b> and add features like <code>sin X₁</code>, <code>sin X₂</code>. Hand-made features can replace depth.</p>' },
    { tag: 'TRY IT', title: 'Noise and overfitting', short: 'Overfitting', text: '<p>Raise <b>noise</b> and use a big network (<b>8-8-4</b>) with many epochs: the boundary becomes jagged around noisy points, train loss ≪ test loss. Smaller network or fewer epochs generalise better.</p>', notice: 'Overfitting again, same story as lesson 3, now for neural networks.' },
    { tag: 'RECAP', title: 'What you built', short: 'Recap', text: '<p>You trained a neural network with backpropagation and gradient descent. Real deep learning scales this same loop to millions of parameters, with tricks like mini-batches, dropout, batch-norm and better optimisers.</p>' }
  ],
  scene(S) {
    const cv = S.canvas(1.95); let ds = 'circle', noise = .06, arch = 'none', act = 'tanh', lr = .03, train, test, net, epoch = 0, trH = [], teH = [], st = 0;
    const allF = ['X₁', 'X₂', 'X₁²', 'X₂²', 'X₁X₂', 'sin X₁', 'sin X₂'], FE = { 'X₁': (x, y) => x, 'X₂': (x, y) => y, 'X₁²': (x, y) => x * x, 'X₂²': (x, y) => y * y, 'X₁X₂': (x, y) => x * y, 'sin X₁': (x, y) => Math.sin(3 * x), 'sin X₂': (x, y) => Math.sin(3 * y) }, on = { 'X₁': true, 'X₂': true };
    const fv = (x, y) => allF.filter(f => on[f]).map(f => FE[f](x, y)), nf = () => allF.filter(f => on[f]).length;
    const hidden = () => arch === 'none' ? [] : arch.split('-').map(Number);
    function newData() { const all = DATA[ds](260, noise); train = all.filter((_, i) => i % 4); test = all.filter((_, i) => i % 4 === 0); reset(); }
    function reset() { if (!nf()) on['X₁'] = true; net = new Net([nf(), ...hidden(), 1], act); epoch = 0; trH = []; teH = []; evalL(); S.clearLog && S.clearLog(); }
    const loss = a => mean(a.map(p => { const o = clamp(net.forward(fv(p.x, p.y)), 1e-6, 1 - 1e-6); return -(p.l ? Math.log(o) : Math.log(1 - o)); }));
    function evalL() { trH.push(loss(train)); teH.push(loss(test)); }
    function runEpoch() { const o = shuffle(train.map((_, i) => i)); for (const i of o) net.train(fv(train[i].x, train[i].y), train[i].l, lr); epoch++; evalL(); if (epoch % 10 === 0) S.log(`epoch ${epoch}: train loss ${fx(trH[trH.length - 1], 4)} · test loss ${fx(teH[teH.length - 1], 4)}`); }
    const sels = {}; sels.ds = S.select('Data', ['circle', 'xor', 'gaussian', 'spiral', 'moons'], ds, v => { ds = v; newData(); }); sels.arch = S.select('Hidden layers', ['none', '4', '8', '4-4', '6-6', '8-8', '8-8-4'], arch, v => { arch = v; reset(); }); sels.act = S.select('Activation', ['tanh', 'relu', 'sigmoid', 'linear'], act, v => { act = v; reset(); });
    const sl = S.slider('noise', 0, .3, .01, noise, v => { noise = v; newData(); }); S.slider('η', .003, .3, .003, lr, v => lr = v);
    allF.forEach(f => { const t = S.toggle(f, !!on[f], v => { on[f] = v; reset(); }); sels[f] = t; });
    S.runner({ iter: () => { runEpoch(); runEpoch(); return epoch < 4000; }, reset, ms: 70, label: 'Train 2 epochs' }); S.btn('+50 epochs', () => { for (let i = 0; i < 50; i++) runEpoch(); });
    function cfg(c) { if (c.ds) { ds = c.ds; sels.ds.value = ds; } if (c.arch) { arch = c.arch; sels.arch.value = arch; } if (c.noise != null) { noise = c.noise; sl.set(noise); } if (c.feats) { allF.forEach(f => { on[f] = c.feats.includes(f); sels[f].checked = on[f]; }); } newData(); }
    S.loop(() => {
      cv.clear(); const W = cv.w, H = cv.h, a = cv.axes(8, 8, H - 16, H - 16, {}).begin(); a.heat((x, y) => probCol(net.forward(fv(x, y))), 40); train.forEach(p => a.dot(p.x, p.y, p.l ? K1 : K0, 4, '#0007')); test.forEach(p => a.dot(p.x, p.y, p.l ? K1 : K0, 4, '#fff')); a.end('Prediction map · filled = train · ringed = test');
      const rx = a.x + a.w + 12, rw = W - rx - 8, d = cv.axes(rx, 8, rw, H * .42, {}).begin({ grid: false }), sz = net.sizes, cols = sz.length, g = cv.g;
      const pos = sz.map((n, c) => Array.from({ length: n }, (_, i) => [d.x + 18 + c / (cols - 1) * (d.w - 36), d.y + d.h / 2 + (i - (n - 1) / 2) * Math.min(20, (d.h - 24) / n)]));
      for (let l = 0; l < net.W.length; l++) net.W[l].forEach((row, j) => row.forEach((wt, i) => { g.beginPath(); g.moveTo(...pos[l][i]); g.lineTo(...pos[l + 1][j]); g.strokeStyle = wt > 0 ? K1 : K0; g.globalAlpha = clamp(Math.abs(wt) / 2, .1, .9); g.lineWidth = clamp(Math.abs(wt) * 1.4, .4, 4); g.stroke(); })); g.globalAlpha = 1; pos.forEach(col => col.forEach(([x, y]) => { g.beginPath(); g.arc(x, y, 5, 0, 6.283); g.fillStyle = pal.text; g.fill(); })); d.end('Network (blue/green = ± weights)');
      const mx = Math.max(.8, ...trH.slice(0, 1), ...teH.slice(0, 1)), l = cv.axes(rx, H * .42 + 18, rw, H * .58 - 26, { x0: 0, x1: Math.max(50, epoch), y0: 0, y1: mx }).begin({ nx: 5, ny: 4 }); if (trH.length > 1) { l.poly(trH.map((v, i) => [i, Math.min(mx, v)]), K0, 2); l.poly(teH.map((v, i) => [i, Math.min(mx, v)]), K1, 2); } l.end('Loss  (blue = train, green = test)');
      S.chips([['EPOCH', epoch], ['TRAIN LOSS', fx(trH[trH.length - 1], 3)], ['TEST LOSS', fx(teH[teH.length - 1], 3)], ['PARAMS', net.W.reduce((s, m) => s + m.length * m[0].length + m.length, 0)]]);
    }); newData();
    return { step(i) { st = i; if (i === 0) cfg({ ds: 'circle', arch: 'none', noise: .06, feats: ['X₁', 'X₂'] }); if (i === 1) cfg({ ds: 'circle', arch: '4', noise: .06, feats: ['X₁', 'X₂'] }); if (i === 3) cfg({ ds: 'spiral', arch: '8-8', noise: .03, feats: ['X₁', 'X₂', 'sin X₁', 'sin X₂'] }); if (i === 4) cfg({ ds: 'moons', arch: '8-8-4', noise: .22, feats: ['X₁', 'X₂'] }); } };
  }
});
