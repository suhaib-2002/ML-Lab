// End-to-end and attack tests in a real browser. Needs: npm i playwright (or set NODE_PATH) and Edge or Chrome.
const http = require('http'), fs = require('fs'), path = require('path');
const { chromium } = require('playwright');
const ROOT = path.join(__dirname, '..');
const headers = {};
try { for (const r of JSON.parse(fs.readFileSync(path.join(ROOT, 'vercel.json'))).headers || []) for (const h of r.headers) headers[h.key] = h.value; } catch (e) { }
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' };
const server = http.createServer((q, s) => {
  const p = path.join(ROOT, decodeURIComponent(q.url.split('?')[0]).replace(/\/$/, '/index.html'));
  if (!p.startsWith(ROOT) || /[\\/]\./.test(p.slice(ROOT.length)) || !fs.existsSync(p)) { s.writeHead(404); return s.end(); }
  s.writeHead(200, Object.assign({ 'Content-Type': MIME[path.extname(p)] || 'application/octet-stream' }, headers));
  fs.createReadStream(p).pipe(s);
});
const X = '"><img src=x onerror="window.__pwn=1">';
let fails = 0;
const ok = (c, m) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };

(async () => {
  await new Promise((r) => server.listen(0, r));
  const U = 'http://localhost:' + server.address().port + '/';
  const b = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || 'msedge' });
  const p = await b.newPage(); const errs = [];
  p.on('pageerror', (e) => errs.push(e.message));
  p.on('console', (m) => { if (m.type() === 'error' && !/favicon|404/.test(m.text())) errs.push(m.text()); });
  const go = async (hash) => { await p.goto(U + hash); await p.waitForTimeout(150); };
  const safe = () => p.evaluate(() => !window.__pwn);
  await go('');
  const lessons = await p.evaluate(() => LESSONS.map((l) => l.id));
  ok(lessons.length === 29, '29 lessons registered (' + lessons.length + ')');

  // ---- every lesson, every step ----
  const broken = [];
  for (const id of lessons) {
    const before = errs.length;
    await go('#/learn/' + id);
    for (let i = 0; i < 12; i++) await p.keyboard.press('ArrowRight');
    await p.waitForTimeout(100);
    const drawn = await p.evaluate(() => document.querySelectorAll('#body canvas, #body svg').length);
    if (!drawn || errs.length > before) broken.push(id);
  }
  ok(broken.length === 0, 'every lesson loads and steps through without errors ' + broken.join(' '));

  // ---- every lesson test can be passed, then the certificate unlocks ----
  await go('#/certificate'); ok(await p.locator('.locked').count() === 1, 'certificate is locked before the tests');
  const unpassed = [];
  for (const id of lessons) {
    await go('#/learn/' + id);
    await p.evaluate(() => [...document.querySelectorAll('button')].find((x) => /Start test|Take .*test|Retake/i.test(x.textContent)).click());
    await p.evaluate(() => {
      const def = byId(location.hash.split('/')[2]), right = allQ(def).map((q) => ({ q: q.q, a: q.o[q.a] }));
      for (let n = 0; n < right.length; n++) {
        const q = document.querySelector('.tcard .tq').textContent, a = right.find((x) => x.q === q).a;
        [...document.querySelectorAll('.tcard .topt')].find((x) => x.textContent.includes(a)).click();
        [...document.querySelectorAll('.tcard .btn.pri')].pop().click();
      }
    });
    if (!/Test passed/.test(await p.locator('.tcard h2').textContent())) unpassed.push(id);
  }
  ok(unpassed.length === 0, 'all 29 lesson tests can be passed ' + unpassed.join(' '));

  // ---- attacks ----
  await go('#/certificate'); await p.fill('.nameform input', X); await p.click('.nameform .btn.pri'); await p.waitForTimeout(400);
  ok(await safe() && (await p.locator('.cert .nm').textContent()) === X, 'XSS in certificate name is shown as plain text');
  await go('#/'); await p.fill('.search input', X); await p.waitForTimeout(300); ok(await safe(), 'XSS in search box');
  await p.fill('.search input', "' OR 1=1 --"); ok(/No lessons match/.test(await p.locator('.res').textContent()), 'SQL-injection string is just a search with no results');
  for (const h of ['#/learn/' + encodeURIComponent(X), '#/' + encodeURIComponent(X), '#/learn/__proto__', '#/learn/constructor', '#/learn/knn/999999', '#/learn/knn/-5']) {
    const before = errs.length; await go(h); ok(await safe() && errs.length === before, 'hostile URL ' + decodeURIComponent(h).slice(0, 40));
  }
  await p.evaluate((X) => { localStorage.setItem('mlab.name', JSON.stringify(X)); localStorage.setItem('mlab.scores', '{broken'); localStorage.setItem('mlab.theme', JSON.stringify(X)); }, X);
  await go('#/certificate'); await p.reload(); await p.waitForTimeout(300); ok(await safe(), 'XSS / broken JSON in browser storage');
  ok(errs.length === 0, 'no page or security-policy errors ' + errs.slice(0, 3).join(' | '));

  await b.close(); server.close();
  console.log(fails ? fails + ' FAILED' : 'ALL PASSED'); process.exit(fails ? 1 : 0);
})();
