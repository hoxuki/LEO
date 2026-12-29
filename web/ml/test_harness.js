/* Node harness for tests/run_tests.py ("webml:" tests). Not shipped to the browser.
 *   node test_harness.js tensor <name> <in.f32> <n> <out.f32>   run n raw CHW inputs, write outputs (output keys in manifest order)
 *   node test_harness.js speed  <name> <iters>                  ms per inference on a random input
 *   node test_harness.js simd                                WebAssembly SIMD against the plain JavaScript fallback: nets, image ops
 *   node test_harness.js e2e    <dir> <out.json>                dir/index.json = [{file,w,h}], file = raw RGBA; run the full pipelines
 */
"use strict";
const fs = require("fs");
const path = require("path");
const LeoNN = require("./nn.js");

function model(name) {
  const man = JSON.parse(fs.readFileSync(path.join(__dirname, name + ".json"), "utf8"));
  const bin = fs.readFileSync(path.join(__dirname, name + ".bin"));
  return LeoNN.load(man, new Uint8Array(bin.buffer, bin.byteOffset, bin.length));
}

const [mode, a, b, c, d] = process.argv.slice(2);

if (mode === "tensor") {
  const m = model(a);
  const raw = fs.readFileSync(b);
  const all = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  const n = +c, len = all.length / n, outs = [];
  for (let i = 0; i < n; i++) {
    const r = m.run(all.subarray(i * len, (i + 1) * len));
    for (const k of Object.keys(m.man.outputs)) outs.push(r[k]);
  }
  const total = outs.reduce((s, o) => s + o.length, 0), flat = new Float32Array(total);
  let off = 0;
  for (const o of outs) { flat.set(o, off); off += o.length; }
  fs.writeFileSync(d, Buffer.from(flat.buffer));
} else if (mode === "speed") {
  const m = model(a), iters = +b || 5;
  const x = new Float32Array(m.shapes[m.man.input.name].reduce((p, q) => p * q, 1));
  for (let i = 0; i < x.length; i++) x[i] = Math.random() - 0.5;
  m.run(x);                                           // warm-up (allocation + JIT)
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < iters; i++) m.run(x);
  console.log(JSON.stringify({ name: a, ms: Number(process.hrtime.bigint() - t0) / 1e6 / iters }));
} else if (mode === "simd") {
  const CV = require("../analyze/cvkit.js"), out = { available: !!LeoNN.simd(), nets: {}, differ: [], checks: 0 };
  let s = 99;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (const n of ["grader", "segmenter", "inverse"]) {
    const m = model(n), j = LeoNN.load(m.man, new Uint8Array(fs.readFileSync(path.join(__dirname, n + ".bin"))), { wasm: false });
    const x = Float32Array.from({ length: m.shapes[m.man.input.name].reduce((p, q) => p * q, 1) }, () => 4 * rnd() - 2), a = m.run(x), b = j.run(x);
    let d = 0, top = 0;
    for (const k in b) b[k].forEach((v, i) => { d = Math.max(d, Math.abs(v - a[k][i])); top = Math.max(top, Math.abs(v)); });
    out.nets[n] = { simd: !!m.x, fallback: !j.x, rel: d / top };
  }
  const both = (name, f) => {                         // cvkit looks LeoNN up on every call
    globalThis.LeoNN = null; const a = f(); globalThis.LeoNN = LeoNN; const b = f();
    out.checks++;
    if (a.length !== b.length || a.some((v, i) => v !== b[i])) out.differ.push(name);
  };
  for (let t = 0; t < 20; t++) {
    const w = 20 + (rnd() * 90 | 0), h = 20 + (rnd() * 90 | 0), g = Uint8Array.from({ length: w * h }, () => rnd() * 256), f = Float32Array.from(g, (v) => v * rnd());
    for (const k of [3, 5, 9, 15]) { both("erode", () => CV.erode(g, w, h, k)); both("dilate", () => CV.dilate(g, w, h, k)); both("boxBlurF", () => CV.boxBlurF(f, w, h, k)); }
    both("median5", () => CV.median5(g, w, h)); both("median5 box", () => CV.median5(g, w, h, { x0: 3, x1: w - 2, y0: 1, y1: h - 5 }));
  }
  const w = 320, h = 240, disc = Uint8Array.from({ length: w * h }, (_, i) => (Math.hypot(i % w - 150, (i / w | 0) - 118) < 84 ? 200 : 60) + rnd() * 12), blurred = CV.gaussianBlur8(disc, w, h, 9, 2);
  both("houghCircles", () => { const c = CV.houghCircles(blurred, w, h, 1.2, 120, 50, 15, 43, 132).flat(); out.circles = Math.max(out.circles || 0, c.length / 3); return c; });
  console.log(JSON.stringify(out));
} else if (mode === "e2e") {
  const Pre = require("./preprocess.js");
  const G = model("grader"), S = model("segmenter"), I = model("inverse");
  const cal = JSON.parse(fs.readFileSync(path.join(__dirname, "calibration.json"), "utf8"));
  const idx = JSON.parse(fs.readFileSync(path.join(a, "index.json"), "utf8"));
  const res = idx.map((e) => {
    const raw = fs.readFileSync(path.join(a, e.file));
    const img = { data: new Uint8ClampedArray(raw.buffer, raw.byteOffset, raw.length), width: e.w, height: e.h };
    const out = { file: e.file };
    out.grade = Pre.grade(G, img, cal);
    const seg = Pre.segment(S, img);
    out.seg = { ok: seg.ok, label_b64: Buffer.from(seg.label).toString("base64"), ellipse: seg.ellipse,
      confidence: seg.confidence, coverage: seg.coverage, cup_center: seg.cup_center, cup_radius: seg.cup_radius };
    const inp = Pre.inverseInput(seg);
    out.inv_input_b64 = inp ? Buffer.from(inp.x).toString("base64") : null;
    out.inverse = inp ? Pre.inverse(I, inp.x) : null;
    return out;
  });
  fs.writeFileSync(b, JSON.stringify(res));
} else if (mode === "pre") {      // preprocessing only: raw RGBA dir -> tensors, for tensor-level preprocessing parity
  const Pre = require("./preprocess.js");
  const idx = JSON.parse(fs.readFileSync(path.join(a, "index.json"), "utf8"));
  const parts = idx.map((e) => {
    const raw = fs.readFileSync(path.join(a, e.file));
    const img = { data: new Uint8ClampedArray(raw.buffer, raw.byteOffset, raw.length), width: e.w, height: e.h };
    return [Pre.resizePIL(img, 224), Pre.letterbox(img, 192).rgb];
  });
  fs.writeFileSync(b, Buffer.concat(parts.flat().map((u) => Buffer.from(u.buffer, u.byteOffset, u.length))));
} else {
  console.error("usage: see header"); process.exit(2);
}
