// Runs every Python snippet shown in the lessons. Needs Python with numpy, scikit-learn and torch.
const fs = require('fs'), os = require('os'), path = require('path'), { spawnSync } = require('child_process');
const src = fs.readFileSync(path.join(__dirname, '..', 'lessons', 'code.js'), 'utf8');
const CODE = new Function(src + '\nreturn CODE;')();
const file = path.join(os.tmpdir(), 'mllab_snippet.py');
let n = 0, fails = 0;
for (const [id, tabs] of Object.entries(CODE)) {
  for (const t of tabs) {
    n++;
    fs.writeFileSync(file, t.c);
    const r = spawnSync(process.env.PYTHON || 'python', [file], { encoding: 'utf8', timeout: 240000, env: Object.assign({}, process.env, { PYTHONIOENCODING: 'utf-8', MPLBACKEND: 'Agg' }) });
    if (r.status !== 0) { fails++; console.log('FAIL ' + id + ' / ' + t.t + ': ' + String(r.stderr || r.error).trim().split('\n').pop()); }
    else console.log('PASS ' + id + ' / ' + t.t);
  }
}
console.log(n + ' snippets, ' + fails + ' failed');
process.exit(fails ? 1 : 0);
