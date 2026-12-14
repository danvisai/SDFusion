import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RES, SPACING, LEVELS, frame, heightRange, rasterize, conditioning, decode, extrusion, applyOp, volume, quads } from "./core.js";

const $ = (id) => document.getElementById(id);
const PLAN_M = 32; // the plan canvas is 32 x 32 metres
const PRESETS = {
  rect: [[8, 7], [23, 7], [23, 25], [8, 25]],
  L: [[7, 6], [25, 6], [25, 15], [16, 15], [16, 26], [7, 26]],
  T: [[5, 6], [27, 6], [27, 14], [20, 14], [20, 27], [12, 27], [12, 14], [5, 14]],
  U: [[6, 7], [26, 7], [26, 25], [19, 25], [19, 14], [13, 14], [13, 25], [6, 25]],
};
const state = { points: PRESETS.L, drawing: null, how: "median", tool: null, ops: [], drag: null };
let session, grid; // grid = {mask, extent, cell, base: {extrusion, mode, median}}

// ---- 3D view ----
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x8b9bb0);
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 500);
const controls = new OrbitControls(camera, renderer.domElement);
camera.position.set(28, 26, 34);
controls.target.set(0, 3, 0);
scene.add(new THREE.HemisphereLight(0xffffff, 0x556070, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(20, 40, 10);
scene.add(sun);
const ground = new THREE.GridHelper(48, 24, 0x6c7a8c, 0x7b899b);
scene.add(ground);
const material = new THREE.MeshStandardMaterial({ color: 0xf1ece2, flatShading: true, side: THREE.DoubleSide });
const mesh = new THREE.Mesh(new THREE.BufferGeometry(), material);
scene.add(mesh);

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.zoom = Math.min(1, camera.aspect / 1.4); // keep the whole building in a narrow view
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });

// ---- model ----
const current = () => state.ops.reduce((h, op) => applyOp(h, grid.mask, op), grid.base[state.how]);

async function generate() {
  if (!session || state.drawing) return;
  const height = Number($("height").value), region = Number($("region").value);
  const f = frame(state.points, height), r = heightRange(height, f.s), mask = rasterize(state.points, f);
  if (!mask.some((v) => v)) { $("status").textContent = "That footprint is too thin. Try a larger one."; return; }
  const input = new ort.Tensor("float32", conditioning(mask, r.extent, height, region), [1, 7, RES, RES]);
  const t0 = performance.now();
  const logits = (await session.run({ x: input })).logits.data;
  console.assert(logits.length === LEVELS * RES * RES);
  grid = {
    mask, extent: r.extent, cell: f.s * SPACING, frame: f,
    base: { extrusion: extrusion(mask, r.extent), mode: decode(logits, mask, r.extent, "mode"), median: decode(logits, mask, r.extent, "median") },
  };
  $("status").textContent = `Predicted in ${Math.round(performance.now() - t0)} ms.`;
  state.ops = [];
  refresh();
}

function refresh() {
  if (!grid) return;
  const h = current();
  const pos = [];
  for (const [a, b, c, d] of quads(h, grid.cell)) pos.push(...a, ...b, ...c, ...a, ...c, ...d);
  mesh.geometry.dispose();
  mesh.geometry = new THREE.BufferGeometry();
  mesh.geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  mesh.geometry.computeVertexNormals();
  const carved = 1 - volume(h) / volume(grid.base.extrusion);
  $("stats").textContent = `${(carved * 100).toFixed(1)}% of the extruded block removed. 1 voxel = ${grid.cell.toFixed(2)} m.`;
  $("ops").replaceChildren(...state.ops.map((op) => Object.assign(document.createElement("li"), { textContent: describe(op) })));
  $("undo").disabled = $("clear").disabled = state.ops.length === 0;
  drawPlan(h);
}

const TOWARDS = { "+x": "right", "-x": "left", "+z": "down", "-z": "up" };
const metresUp = (levels) => `${(levels * grid.cell).toFixed(1)} m`;
const describe = (op) => {
  if (op.op === "CutRoof") return `CutRoof (${op.kind.replace("_", " ")}), eave at ${metresUp(op.eave)}`;
  if (op.op === "Ramp") return `Ramp down to ${metresUp(op.height)}, towards ${TOWARDS[op.direction]}`;
  return `Layer at ${metresUp(op.height)}`;
};

// ---- plan canvas ----
const plan = $("plan"), ctx = plan.getContext("2d");
const px = (m) => (m / PLAN_M) * plan.width;

function drawPlan(h) {
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  ctx.clearRect(0, 0, plan.width, plan.height);
  ctx.strokeStyle = dark ? "#2c333d" : "#e3e6ea";
  ctx.lineWidth = 1;
  for (let m = 0; m <= PLAN_M; m += 4) {
    ctx.beginPath(); ctx.moveTo(px(m), 0); ctx.lineTo(px(m), plan.height);
    ctx.moveTo(0, px(m)); ctx.lineTo(plan.width, px(m)); ctx.stroke();
  }
  if (h && grid && !state.drawing) {
    const { s, cx, cz } = grid.frame;
    ctx.save(); // boundary cells straddle the outline; keep the colour inside it
    ctx.beginPath();
    state.points.forEach(([x, z], i) => (i ? ctx.lineTo(px(x), px(z)) : ctx.moveTo(px(x), px(z))));
    ctx.closePath();
    ctx.clip();
    for (let i = 0; i < h.length; i++) {
      if (!h[i]) continue;
      const x = (((i % RES) * SPACING - 1) * s) + cx, z = ((((i / RES) | 0) * SPACING - 1) * s) + cz;
      const t = h[i] / grid.extent;
      ctx.fillStyle = `hsl(${220 - 200 * t} 70% ${35 + 25 * t}%)`;
      const w = px(s * SPACING);
      ctx.fillRect(px(x) - w / 2, px(z) - w / 2, w + 0.5, w + 0.5);
    }
    ctx.restore();
  }
  const pts = state.drawing ?? state.points;
  if (pts.length) {
    ctx.strokeStyle = dark ? "#fff" : "#111";
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach(([x, z], i) => (i ? ctx.lineTo(px(x), px(z)) : ctx.moveTo(px(x), px(z))));
    if (!state.drawing) ctx.closePath();
    ctx.stroke();
    if (state.drawing) for (const [x, z] of pts) { ctx.fillStyle = ctx.strokeStyle; ctx.fillRect(px(x) - 4, px(z) - 4, 8, 8); }
  }
  if (state.drag) {
    const [a, b] = state.drag;
    ctx.setLineDash([8, 6]);
    ctx.strokeRect(px(a[0]), px(a[1]), px(b[0] - a[0]), px(b[1] - a[1]));
    ctx.setLineDash([]);
  }
}

const metres = (e) => {
  const r = plan.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * PLAN_M, ((e.clientY - r.top) / r.height) * PLAN_M];
};

function finishDrawing() {
  state.points = state.drawing;
  state.drawing = null;
  $("draw").setAttribute("aria-pressed", "false");
  $("draw").textContent = "Draw my own";
  generate();
}

plan.addEventListener("pointerdown", (e) => {
  const p = metres(e);
  if (state.drawing) {
    const first = state.drawing[0];
    if (state.drawing.length >= 3 && Math.hypot(p[0] - first[0], p[1] - first[1]) < 1.2) return finishDrawing();
    state.drawing.push(p.map((v) => Math.round(v * 2) / 2));
    return drawPlan();
  }
  if (state.tool === "Layer" || state.tool === "Ramp") {
    state.drag = [p, p];
    plan.setPointerCapture(e.pointerId);
  }
});
plan.addEventListener("pointermove", (e) => {
  if (!state.drag) return;
  state.drag[1] = metres(e);
  drawPlan(current());
});
plan.addEventListener("pointercancel", () => { state.drag = null; refresh(); });
plan.addEventListener("pointerup", () => {
  if (!state.drag) return;
  const [a, b] = state.drag;
  state.drag = null;
  const { s, cx, cz } = grid.frame;
  const cell = (m, c) => Math.round(((m - c) / s + 1) / SPACING);
  const box = {
    c0: cell(Math.min(a[0], b[0]), cx), c1: cell(Math.max(a[0], b[0]), cx),
    r0: cell(Math.min(a[1], b[1]), cz), r1: cell(Math.max(a[1], b[1]), cz),
  };
  const op = { op: state.tool, box, height: Math.max(1, Math.round(Number($("level").value) * grid.extent)) };
  if (state.tool === "Ramp") op.direction = $("dir").value;
  push(op);
});

// An operation that changes nothing is not part of the program.
function push(op) {
  const before = current(), after = applyOp(before, grid.mask, op);
  if (after.every((v, i) => v === before[i])) {
    $("status").textContent = "That operation removes nothing here: operations only carve downwards.";
    return drawPlan(before);
  }
  state.ops.push(op);
  $("status").textContent = "Edit applied.";
  refresh();
}

// ---- controls ----
const press = (selector, el) => document.querySelectorAll(selector).forEach((b) => b.setAttribute("aria-pressed", String(b === el)));

document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => {
  if (state.drawing) { state.drawing = null; $("draw").textContent = "Draw my own"; $("draw").setAttribute("aria-pressed", "false"); }
  state.points = PRESETS[b.dataset.preset];
  generate();
}));
$("draw").addEventListener("click", () => {
  if (state.drawing) {
    if (state.drawing.length >= 3) return finishDrawing();
    state.drawing = null;
    $("draw").textContent = "Draw my own";
    $("draw").setAttribute("aria-pressed", "false");
    return refresh();
  }
  state.drawing = [];
  $("draw").textContent = "Finish shape";
  $("draw").setAttribute("aria-pressed", "true");
  $("status").textContent = "Click to add corners. Click the first corner or Finish shape to close.";
  drawPlan();
});
document.querySelectorAll("[data-how]").forEach((b) => b.addEventListener("click", () => {
  state.how = b.dataset.how;
  press("[data-how]", b);
  refresh();
}));
document.querySelectorAll("[data-tool]").forEach((b) => b.addEventListener("click", () => {
  const tool = b.dataset.tool;
  if (tool === "Layer" || tool === "Ramp") {
    state.tool = tool;
    press("[data-tool]", b);
    $("status").textContent = `${tool}: drag a box on the plan.`;
  } else if (grid) {
    state.tool = null;
    press("[data-tool]", null);
    push({ op: "CutRoof", kind: tool, eave: Math.max(1, Math.round(Number($("level").value) * grid.extent)), pitch: 1 });
  }
}));
$("undo").addEventListener("click", () => { state.ops.pop(); refresh(); });
$("clear").addEventListener("click", () => { state.ops = []; refresh(); });
$("height").addEventListener("input", () => { $("hv").value = `${$("height").value} m`; });
$("height").addEventListener("change", generate);
$("region").addEventListener("change", generate);
$("level").addEventListener("input", () => { $("lv").value = `${Math.round($("level").value * 100)}%`; });

function download(name, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$("obj").addEventListener("click", () => {
  if (!grid) return;
  const out = [];
  let n = 0;
  for (const q of quads(current(), grid.cell)) {
    for (const v of q) out.push(`v ${v.map((c) => c.toFixed(4)).join(" ")}`);
    out.push(`f ${n + 1} ${n + 2} ${n + 3} ${n + 4}`);
    n += 4;
  }
  download("building.obj", out.join("\n") + "\n");
});
$("json").addEventListener("click", () => {
  if (!grid) return;
  download("program.json", JSON.stringify({
    footprint_m: state.points, height_m: Number($("height").value), region: Number($("region").value),
    start: state.how, levels: grid.extent, voxel_m: grid.cell, ops: state.ops,
  }, null, 2));
});

drawPlan();
resize();
try {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
  ort.env.wasm.numThreads = 1; // static hosts such as GitHub Pages cannot enable threaded wasm
  session = await ort.InferenceSession.create("model.onnx");
  await generate();
} catch (e) {
  console.error(e);
  $("status").textContent = "The model could not be loaded. Check your connection and reload.";
}
