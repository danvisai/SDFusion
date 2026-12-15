// Pure geometry for the demo. Mirrors methods/town_service/town_generate_service.py and
// train_height_map_generator.py; methods/height_field/test_demo_parity.py checks that it still does.
export const RES = 64;
export const SPACING = 2 / (RES - 1);
export const MARGIN = 1.05;
export const LEVELS = 64;

// numpy rounds halves to even; Math.round does not.
function rint(v) {
  const f = Math.floor(v), d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}
const clampIdx = (v) => Math.min(RES - 1, Math.max(0, rint(v)));

export function frame(points, height) {
  const xs = points.map((p) => p[0]), zs = points.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), z0 = Math.min(...zs), z1 = Math.max(...zs);
  const s = (Math.max(x1 - x0, z1 - z0, height) / 2) * MARGIN;
  return { s, cx: (x0 + x1) / 2, cz: (z0 + z1) / 2 };
}

export function heightRange(height, s) {
  const half = height / (2 * s);
  const y0 = clampIdx((-half + 1) / SPACING);
  let y1 = clampIdx((half + 1) / SPACING);
  if (y1 <= y0) y1 = Math.min(y0 + 1, RES - 1);
  return { y0, y1, extent: y1 - y0 + 1 };
}

function onSegment(px, py, ax, ay, bx, by) {
  if (Math.abs((bx - ax) * (py - ay) - (by - ay) * (px - ax)) > 1e-9) return false;
  return px >= Math.min(ax, bx) && px <= Math.max(ax, bx) && py >= Math.min(ay, by) && py <= Math.max(ay, by);
}

// Row is z, column is x. Cells on the polygon boundary count as inside.
export function rasterize(points, { s, cx, cz }) {
  const poly = points.map(([x, z]) => [clampIdx(((x - cx) / s + 1) / SPACING), clampIdx(((z - cz) / s + 1) / SPACING)]);
  const mask = new Uint8Array(RES * RES);
  for (let r = 0; r < RES; r++) {
    for (let c = 0; c < RES; c++) {
      let inside = false;
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const [ax, ay] = poly[i], [bx, by] = poly[j];
        if (onSegment(c, r, ax, ay, bx, by)) { inside = true; break; }
        if ((ay > r) !== (by > r) && c < ((bx - ax) * (r - ay)) / (by - ay) + ax) inside = !inside;
      }
      mask[r * RES + c] = inside ? 1 : 0;
    }
  }
  return mask;
}

// Euclidean distance from each footprint cell to the nearest non-footprint cell.
export function distanceToEdge(mask) {
  const out = [];
  for (let i = 0; i < mask.length; i++) if (!mask[i]) out.push(i);
  const d = new Float32Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const r = (i / RES) | 0, c = i % RES;
    let best = Infinity;
    for (const j of out) {
      const dr = ((j / RES) | 0) - r, dc = (j % RES) - c, q = dr * dr + dc * dc;
      if (q < best) best = q;
    }
    d[i] = Math.sqrt(best);
  }
  return d;
}

export function conditioning(mask, extent, heightM, region) {
  const n = RES * RES, x = new Float32Array(7 * n), edt = distanceToEdge(mask);
  for (let i = 0; i < n; i++) {
    x[i] = mask[i];
    x[n + i] = extent / RES;
    x[2 * n + i] = Math.log1p(Math.max(heightM, 0)) / 4;
    x[3 * n + i] = Math.min(4, Math.max(0, edt[i] / 8));
    x[(4 + region) * n + i] = 1;
  }
  return x;
}

// logits: [LEVELS, RES, RES] carve depth. "mode" is the most probable depth, "median" the 0.5 quantile.
export function decode(logits, mask, extent, how) {
  const n = RES * RES, h = new Int16Array(n), col = new Float64Array(LEVELS);
  for (let i = 0; i < n; i++) {
    if (!mask[i]) continue;
    let top = -Infinity, arg = 0;
    for (let k = 0; k < LEVELS; k++) {
      col[k] = logits[k * n + i];
      if (col[k] > top) { top = col[k]; arg = k; }
    }
    let depth = arg;
    if (how === "median") {
      let sum = 0;
      for (let k = 0; k < LEVELS; k++) { col[k] = Math.exp(col[k] - top); sum += col[k]; }
      let acc = 0;
      for (let k = 0; k < LEVELS; k++) { acc += col[k] / sum; if (acc >= 0.5) { depth = k; break; } }
    }
    h[i] = Math.min(Math.max(extent - depth, 1), Math.max(extent, 1));
  }
  return h;
}

export const extrusion = (mask, extent) => Int16Array.from(mask, (m) => (m ? extent : 0));

// ---- program operations: every one only lowers the height field, and never below one voxel ----
function lower(h, mask, f) {
  const out = Int16Array.from(h);
  for (let i = 0; i < h.length; i++) {
    if (!mask[i]) continue;
    const v = f((i / RES) | 0, i % RES, i);
    if (v !== null) out[i] = Math.max(1, Math.min(h[i], rint(v)));
  }
  return out;
}

const within = (b, r, c) => r >= b.r0 && r <= b.r1 && c >= b.c0 && c <= b.c1;

// Cells to the nearest footprint edge along one axis (0 = along rows, 1 = along columns).
function axisDistance(mask, axis) {
  const d = new Float32Array(mask.length);
  for (let a = 0; a < RES; a++) {
    for (const step of [1, -1]) {
      let run = 0;
      for (let k = 0; k < RES; k++) {
        const b = step === 1 ? k : RES - 1 - k;
        const i = axis === 0 ? b * RES + a : a * RES + b;
        run = mask[i] ? run + 1 : 0;
        d[i] = step === 1 ? run : Math.min(d[i], run);
      }
    }
  }
  return d;
}

export function applyOp(h, mask, op) {
  if (op.op === "Layer") return lower(h, mask, (r, c) => (within(op.box, r, c) ? op.height : null));
  if (op.op === "Ramp") {
    const { box } = op;
    const across = op.direction === "+x" || op.direction === "-x";
    const lo = across ? box.c0 : box.r0, span = Math.max(1, (across ? box.c1 : box.r1) - lo);
    let high = 0;
    for (let i = 0; i < h.length; i++) if (mask[i] && within(box, (i / RES) | 0, i % RES)) high = Math.max(high, h[i]);
    return lower(h, mask, (r, c) => {
      if (!within(box, r, c)) return null;
      let t = ((across ? c : r) - lo) / span;
      if (op.direction.startsWith("-")) t = 1 - t;
      return high + (op.height - high) * t; // falls towards `direction`
    });
  }
  if (op.op === "CutRoof") {
    const d = op.kind === "hip" ? distanceToEdge(mask) : axisDistance(mask, op.kind === "gable_x" ? 0 : 1);
    return lower(h, mask, (r, c, i) => op.eave + op.pitch * Math.max(0, d[i] - 1));
  }
  throw new Error(`unknown operation ${op.op}`);
}

export const volume = (h) => h.reduce((a, v) => a + v, 0);

// Quads of the voxel solid: one top per column, walls where a neighbour is lower.
export function quads(h, cell) {
  const q = [], at = (r, c) => (r < 0 || c < 0 || r >= RES || c >= RES ? 0 : h[r * RES + c]);
  for (let r = 0; r < RES; r++) {
    for (let c = 0; c < RES; c++) {
      const v = at(r, c);
      if (!v) continue;
      const x0 = (c - RES / 2) * cell, x1 = x0 + cell, z0 = (r - RES / 2) * cell, z1 = z0 + cell, y = v * cell;
      q.push([[x0, y, z0], [x0, y, z1], [x1, y, z1], [x1, y, z0]]);
      q.push([[x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1]]);
      const wall = (n, a, b) => {
        if (n < v) q.push([[a[0], n * cell, a[1]], [b[0], n * cell, b[1]], [b[0], y, b[1]], [a[0], y, a[1]]]);
      };
      wall(at(r, c - 1), [x0, z0], [x0, z1]);
      wall(at(r, c + 1), [x1, z1], [x1, z0]);
      wall(at(r - 1, c), [x1, z0], [x0, z0]);
      wall(at(r + 1, c), [x0, z1], [x1, z1]);
    }
  }
  return q;
}
