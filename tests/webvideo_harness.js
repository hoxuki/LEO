/* Node harness for the `webvideo:` parity tests: runs web/video's PourVideoCoach / SpoutTrainer / cvkit ops on raw RGB frames
 * written by tests/run_tests.py (no browser video decoding involved) and writes the results as JSON.
 *   node webvideo_harness.js pour  meta.json frames.rgb out.json
 *   node webvideo_harness.js spout meta.json frames.rgb out.json
 *   node webvideo_harness.js prims meta.json in.rgb out.json */
"use strict";
const fs = require("fs"), path = require("path");
const WEB = path.join(__dirname, "..", "web");
require(path.join(WEB, "ml", "nn.js"));                          // sets global.LeoNN: cvkit runs its SIMD loops, as on the page
const CV = require(path.join(WEB, "analyze", "cvkit.js"));
global.LeoCV = CV;
global.LeoOsc = require(path.join(WEB, "video", "oscillation.js"));
const LV = require(path.join(WEB, "video", "coach.js"));
require(path.join(WEB, "video", "spout.js"));

const [, , cmd, metaPath, binPath, outPath] = process.argv;
const meta = JSON.parse(fs.readFileSync(metaPath, "utf8")), bin = fs.readFileSync(binPath);
const W = meta.w, H = meta.h, FS = W * H * 3;

function frameAt(i) {                                           // RGB bytes -> an ImageData-like RGBA
  const rgb = bin.subarray(i * FS, (i + 1) * FS), data = new Uint8ClampedArray(W * H * 4);
  for (let p = 0, q = 0, r = 0; p < W * H; p++, q += 4, r += 3) { data[q] = rgb[r]; data[q + 1] = rgb[r + 1]; data[q + 2] = rgb[r + 2]; data[q + 3] = 255; }
  return { width: W, height: H, data };
}
const out = {};
if (cmd === "pour") {
  const coach = new LV.PourVideoCoach(meta.design, meta.target_hz), recs = [], cups = [], ms = [];
  for (let i = 0; i < meta.n; i++) {
    const img = frameAt(i), t0 = performance.now();
    recs.push(coach.processFrame(img, meta.ts[i]));
    ms.push(performance.now() - t0); cups.push(coach.cup.slice());
  }
  const rep = coach.sessionReport();
  Object.assign(out, { recs, cups, ms, events: rep.events, tips: rep.tips, wiggle_summary: rep.wiggle_summary, warnings: rep.warnings, duration: rep.duration, final_t: coach.finalFrameTime() });
} else if (cmd === "spout") {
  const tracker = new LV.SpoutTracker(meta.mode, meta.preset), tr = new LV.SpoutTrainer(meta.steps, { title: meta.title, tracker, tempo: meta.tempo }), recs = [], cups = [], ms = [];
  if (meta.calibrate) tr.requestCalibration(meta.calibrate_box || null);
  for (let i = 0; i < meta.n; i++) {
    const img = frameAt(i), t0 = performance.now();
    recs.push(tr.processFrame(img, meta.ts[i]));
    ms.push(performance.now() - t0); cups.push(tr.cup.slice());
  }
  const rep = tr.report();
  Object.assign(out, { recs, cups, ms, report: { design: rep.design, mode: rep.mode, duration: rep.duration, finished: rep.finished, overall: rep.overall, tracked: rep.tracked, steps: rep.steps, tips: rep.tips, warnings: rep.warnings },
    ranges: tracker.ranges, calibrated: tracker.calibrated, preset: tracker.preset });
} else if (cmd === "prims") {
  const n = W * H, rgb = new Uint8Array(bin.subarray(0, FS)), hsv = CV.hsv8(rgb, n), g = CV.gray(rgb, n);
  const b7 = CV.gaussianBlur8(g, W, H, 7, 0), b9 = CV.gaussianBlur8(g, W, H, 9, 2);
  const mask = CV.thresholdBinary(b7, meta.thr || 128), cc = CV.componentStats(mask, W, H);
  Object.assign(out, { H: Array.from(hsv.H), S: Array.from(hsv.S), V: Array.from(hsv.V), gray: Array.from(g), b7: Array.from(b7), b9: Array.from(b9), n_cc: cc.n,
    stats: Array.from(cc.stats), cents: Array.from(cc.cents), open3: Array.from(CV.opening(mask, W, H, 3)), close5: Array.from(CV.closing(mask, W, H, 5)),
    circle: Array.from(CV.fillCircle(W, H, meta.circle[0], meta.circle[1], meta.circle[2], 255)) });
}
fs.writeFileSync(outPath, JSON.stringify(out));
