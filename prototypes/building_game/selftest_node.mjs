// Runs game.html's inline script under Node with a stubbed THREE + DOM and reads the #selftest result.
import fs from 'fs'; import vm from 'vm';
const html = fs.readFileSync(new URL('./game.html', import.meta.url), 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
const code = scripts[scripts.length - 1];
const stub = () => { const f = function () {}; return new Proxy(f, { get: (t, k) => (k === Symbol.toPrimitive ? () => 0 : k === 'length' ? 0 : stub()), apply: () => stub(), construct: () => stub(), set: () => true }); };
const els = {}; const appended = [];
const el = () => ({ style: {}, className: '', textContent: '', innerHTML: '', disabled: false, appendChild(c) { appended.push(c); }, getBoundingClientRect: () => ({ left: 0, top: 0, width: 1, height: 1 }), addEventListener() {} });
const ctx = { THREE: stub(), location: { hash: '#selftest' }, innerWidth: 1440, innerHeight: 900, devicePixelRatio: 1, addEventListener() {}, requestAnimationFrame() {},
  document: { getElementById: (id) => (els[id] ??= el()), createElement: () => el(), body: { appendChild: (c) => appended.push(c) } }, URL: { createObjectURL: () => '' }, Blob: function () {}, console };
ctx.window = ctx; vm.createContext(ctx); vm.runInContext(code, ctx);
const pre = appended.find((c) => c.id === 'selftest'); const r = JSON.parse(pre.textContent); console.log(r);
const expect = { 'floating rejected': r.floating[0] === false, 'first block placed': r.pieces_after_place === 1, 'blocked until judged': r.blocked_until_judged,
  'supported on top ok': r.on_top[0] === true, 'overlap rejected': r.overlap[0] === false, 'outside rejected': r.outside[0] === false, 'off-footprint rejected': !!r.footprint_reject,
  'split gives 8 + 1 top': r.alive_after_split === 9, 'placed beside': r.placed_beside, 'blocked after Not-a-building': r.blocked_after_no,
  'undo removes last piece': r.after_undo_alive === 9 };
let bad = 0; for (const [k, v] of Object.entries(expect)) { console.log(v ? 'PASS' : 'FAIL', k); if (!v) bad++; }
process.exit(bad ? 1 : 0);
