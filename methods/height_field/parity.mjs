// Reads cases as JSON on stdin, runs site/demo/core.js, writes what it computed.
import { frame, heightRange, rasterize, conditioning, decode } from "../../site/demo/core.js";
import { readFileSync } from "node:fs";
const cases = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map((k) => {
  const f = frame(k.points, k.height), r = heightRange(k.height, f.s), m = rasterize(k.points, f);
  const x = conditioning(m, r.extent, k.height, k.region);
  const logits = Float32Array.from(k.logits);
  return { y0: r.y0, y1: r.y1, mask: Array.from(m), x: Array.from(x),
           mode: Array.from(decode(logits, m, r.extent, "mode")), median: Array.from(decode(logits, m, r.extent, "median")) };
})));
