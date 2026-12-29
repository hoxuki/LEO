/* reverse.js — how this cup was poured (window.LeoReverse): names the design, counts its tiers, has redraw.js draw a pour after it,
 * and puts all of that into words.
 *
 *   LeoReverse.reverseEngineer({x: Uint8Array 3*112*112, A, pred, letterbox, pattern, hints, policy, coverage})
 *       -> recipe {family, count, fit (redraw.js's), steps (route_json, only when the drawing is good enough to show), milestones,
 *                  verdict, declined, route_note, frame, design_name, structure {coverage}}
 *   S, integrate, stop, draw, pull, finalize and routeJson make route steps the way latte_coach/spout.py does.
 */
(function (root) {
  "use strict";
  const rint = (v) => { const f = Math.floor(v), d = v - f; return d < 0.5 ? f : d > 0.5 ? f + 1 : (f % 2 === 0 ? f : f + 1); };
  const round = (v, k) => { const m = Math.pow(10, k); return rint(v * m) / m; };

  // ---------------------------------------------------------------- constants
  const DISC = 0.46, IN = 112, SIM_CUP = 0.42;                        // cup radius in the 112 px picture, its side, and cup radius in the shown pictures
  const FAMILY_UNITS = { Tulip: "tier", Rosetta: "leaf row", Swan: "wing leaf row", Heart: "element", "Monk's Head": "element", Other: "element" };
  const DECLINE_CONFIDENCE = 0.6, DECLINE_OTHER = 0.9;
  const PATTERN_TO_KIND = { "Monk's Head": "circle", Heart: "notched_circle", Tulip: "stack", Rosetta: "fern", Swan: "fern_composite" };
  const ROUTE_NOTE = "This pour is drawn after your cup: where it sits, which way it points and its size come from your foam, while flow, spout height and seconds are suggested (simulator seconds, not a stopwatch target).";

  // ---------------------------------------------------------------- spout.py: steps and routes
  const SPEC = {
    integrate: ["INTEGRATE", "HIGH", "THIN", "~5 cm high, thin steady stream, small circles"],
    flood_drop: ["DROP & FLOOD", "LOW", "OPEN", "spout touches the crema, open the flow, hold still"],
    push_drop: ["PUSHED DROP", "LOW", "PUSH", "re-drop behind the last element, short burst forward"],
    wiggle: ["WIGGLE", "LOW", "OPEN", "wrist only, ~1 cm side to side, drift with the ghost"],
    draw_line: ["DRAW", "HIGH", "THIN", "lift 2-3 cm, thread-thin stream, whole-arm stroke"],
    pull_through: ["PULL THROUGH", "HIGH", "THIN", "lift, thin the stream, one straight stroke"],
    dot: ["DOT", "LOW", "PULSE", "one brief pulse of flow, then lift"],
    stop: ["STOP THE FLOW", "LIFT", "STOP", "flow fully off - tilt the pitcher back"],
  };
  const S = (prim, path, seconds, tip, amp) => {
    const sp = SPEC[prim];
    return { name: sp[0], primitive: prim, path: path ? path.map((p) => [p[0], p[1]]) : [], seconds, tip: tip || sp[3], height: sp[1], flow: sp[2], wiggle: prim === "wiggle", amp: amp || 0 };
  };
  const loops = (c, r, n, k) => { const out = []; const m = n * k; for (let i = 0; i <= m; i++) { const a = 2 * Math.PI * k * i / m; out.push([c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)]); } return out; };
  const integrate = () => S("integrate", loops([0, 0], 0.22, 24, 2), 4.0);
  const draw = (pts, secs, tip) => S("draw_line", pts, secs, tip);
  const pull = (x0, y0, x1, y1, secs, tip) => S("pull_through", [[x0, y0], [x1, y1]], secs, tip);
  const stop = (secs) => S("stop", null, secs);
  function finalize(steps) {
    let last = [0, 0];
    for (const s of steps) { if (!s.path.length) s.path = [last]; last = s.path[s.path.length - 1]; }
    return steps;
  }
  /** spout.route_json: plain data for the trainer / studio */
  function routeJson(steps) {
    return steps.map((s) => {
      const osc = s.wiggle ? Math.trunc((s.path.length - 1) / 2) : 0;
      return { name: s.name, primitive: s.primitive, path: s.path.map((p) => [round(p[0], 4), round(p[1], 4)]), seconds: s.seconds, tip: s.tip, height: s.height,
        flow: s.flow, wiggle: s.wiggle, amp: round(s.amp, 4), osc, target_hz: s.wiggle && s.seconds > 0 ? round(osc / s.seconds, 3) : 0.0 };
    });
  }

  // ---------------------------------------------------------------- texts: how a design is usually poured, and this route in words
  const PRIM = {
    integrate: "Integration: pour from ~5 cm above the surface with a thin, steady stream, circling gently, until the cup is ~55% full.",
    flood_drop: "Drop & flood: lower the spout to touch the crema and open the flow — a white circle blooms where the stream lands.",
    push_drop: "Pushed drop: stop the flow fully, re-drop slightly behind the last element, and push forward with a short burst so it nests into the previous shape.",
    wiggle: "Wiggle: hold the spout low and oscillate the wrist side-to-side (~1 cm, steady rhythm) while drifting slowly backward — leaves stack symmetrically as you go.",
    draw_line: "Drawn line: lift 2-3 cm, thin the stream to a thread, and draw the line with your whole arm, lifting cleanly to end it.",
    pull_through: "Pull-through: lift 2-3 cm, thin the stream, and draw straight through the pattern to the near rim, then cut the flow.",
    dot: "Dot: from low height, give one brief pulse of flow to leave a small clean circle, then lift immediately.",
  };
  const stepsText = (...parts) => parts.map((p, i) => `${i + 1}. ${PRIM[p]}`);
  function recipeForStructure(kind, n, coverage) {
    if (kind === "circle") return { design_name: "Monk's Head (as poured)", milestones: stepsText("integrate", "flood_drop").concat([`3. Hold the spout perfectly still while the circle grows to about ${Math.trunc(coverage * 100)}% of the surface, then lift cleanly to cut the flow.`]) };
    if (kind === "notched_circle") return { design_name: "Heart (as poured)", milestones: stepsText("integrate", "flood_drop", "pull_through") };
    if (kind === "stack") return { design_name: `${n}-Tier Tulip (as poured)`, milestones: stepsText("integrate", "flood_drop").concat([`3. Repeat the pushed drop ${Math.max(n - 1, 1)} more time(s): ${PRIM.push_drop}`, `4. ${PRIM.pull_through}`]) };
    if (kind === "fern") return { design_name: "Rosetta (as poured)", milestones: stepsText("integrate").concat([`2. Drop at the back third of the cup and start the wiggle: ${PRIM.wiggle}`, `3. ${PRIM.pull_through}`]) };
    if (kind === "fern_composite") return { design_name: "Swan-family composite (as poured)", milestones: stepsText("integrate").concat([`2. Wing: pour a compact rosetta on one half of the cup: ${PRIM.wiggle}`, `3. Neck: without stopping, thin the stream and ${PRIM.draw_line}`, `4. Head: finish with a small heart or dot at the end of the curve: ${PRIM.dot}`]) };
    return { design_name: "Freeform pour (as poured)", milestones: stepsText("integrate", "flood_drop").concat(["3. Practice holding one element steady before combining movements — a clean monk's head is the foundation."]) };
  }
  const recipeOther = (cov) => ({ design_name: "Custom design (as poured)", milestones: stepsText("integrate").concat([
    "2. Pour the largest, wettest element first (it floats furthest), then the smaller ones behind it — the layout below shows where each sits.",
    "3. Cut the flow completely between elements; finish with any drawn lines or dots while the milk is still wet.",
    `4. Aim for about ${Math.trunc(cov * 100)}% of the surface in foam.`]) });

  const where = (x, y) => {
    const pct = (v) => `${rint(Math.abs(v) * 100)}%`;
    const along = Math.abs(y) < 0.06 ? "the centre" : `${pct(y)} toward the ${y < 0 ? "far" : "near"} rim`;
    const side = Math.abs(x) < 0.06 ? "" : ` (${pct(x)} ${x < 0 ? "left" : "right"})`;
    return along + side;
  };
  const title = (s) => s.replace(/[A-Za-z]+/g, (w) => w[0].toUpperCase() + w.slice(1).toLowerCase());
  function routeMilestones(steps) {
    return steps.filter((s) => s.primitive !== "stop").map((s, k) => {
      const [a, b] = [s.path[0], s.path[s.path.length - 1]], mid = s.path.reduce((q, p) => [q[0] + p[0] / s.path.length, q[1] + p[1] / s.path.length], [0, 0]);
      const spot = where(...mid), goes = s.primitive === "pull_through" || s.primitive === "draw_line" || (s.path.length > 1 && Math.hypot(b[0] - a[0], b[1] - a[1]) > 0.25);
      const at = s.primitive === "integrate" ? "" : goes ? ` from ${where(...a)} to ${where(...b)}` : (spot.startsWith("the centre") ? " at " : " ") + spot;
      const swings = s.wiggle ? `, ${Math.trunc((s.path.length - 1) / 2)} swings` : "";
      return `${k + 1}. ${title(s.name)}${at} — spout ${s.height.toLowerCase()}, flow ${s.flow.toLowerCase()}${swings}, ~${s.seconds.toFixed(1)} s (suggested). ${s.tip[0].toUpperCase() + s.tip.slice(1)}`;
    });
  }

  // ---------------------------------------------------------------- family, count, verdict
  function countFor(family, pred, hints, policy) {
    if (family === "Heart" || family === "Monk's Head") return { value: 1, range: [1, 1], unit: "element", exact_ok: true, source: "family" };
    const pol = (policy && policy[family]) || {}, src = pol.source || (pred ? "inverse" : "calibrated_v3"), unit = FAMILY_UNITS[family] || "element";
    if (src === "inverse" && pred) return { value: Math.trunc(pred.count), range: pred.count_range.slice(), unit, exact_ok: !!pol.exact_ok, source: "inverse" };
    if ((src === "calibrated_v3" || src === "inverse") && hints && hints.elements_calibrated != null) {
      return { value: rint(+hints.elements_calibrated), range: (hints.count_range || [1, 16]).slice(), unit, exact_ok: !!pol.exact_ok && !!hints.count_reliable, source: "calibrated_v3" };
    }
    if (pol.constant != null) { const c = Math.trunc(pol.constant); return { value: c, range: (pol.range || [c, c]).slice(), unit, exact_ok: false, source: "constant" }; }
    if (pred) return { value: Math.trunc(pred.count), range: pred.count_range.slice(), unit, exact_ok: false, source: "inverse" };
    return null;
  }
  function verdict(family, count, fit, declined) {
    if (!family) return "Couldn't name the design family.";
    if (family === "Other") return "A custom design outside the five classic families — layered slow pours, multi-pitcher and etched pieces are beyond the pour grammar, so no step-by-step route is invented for it.";
    if (family === "Failed") return "No clean structure to reconstruct — start from a steady monk's head.";
    const unit = (count && count.unit) || "element";
    let what = family;
    if (count && count.value > 1) what = `${family}, ` + (count.exact_ok ? `${count.value} ${unit}s` : `~${count.value} ${unit}s (${count.range[0]}-${count.range[1]})`);
    if (declined) return `Closest to a ${family.toLowerCase()}, but ${declined} — it may be a free-pour, layered, multi-pitcher or etched piece beyond the pour grammar, so no step-by-step route is invented for it.`;
    if (!fit) return `${what}.`;
    if (!fit.passed) return `${what} — can't reconstruct this one exactly: ${fit.why}.${family === "Swan" ? " LEO reads swans best with the head at the top of the photo." : ""}`;
    return `${what} — reconstructed: ${fit.plain ? "" : "the stripes of LEO's re-pour run the way yours do, and "}the outlines overlap ${rint(fit.iou * 100)}%.`;
  }

  /** photo px -> rectified cup frame (letterbox, then the rectifier) */
  function photoFrame(A, lb) {
    const sc = lb.scale, L = [A[0] * sc, A[1] * sc, A[3] * sc, A[4] * sc], tx = A[0] * sc * lb.x0 + A[1] * sc * lb.y0 + A[2], ty = A[3] * sc * lb.x0 + A[4] * sc * lb.y0 + A[5];
    return { affine: [[L[0], L[1], tx], [L[2], L[3], ty]], size: IN, disc: DISC };
  }

  function reverseEngineer({ x, A, pred, letterbox, pattern, hints = {}, policy, coverage = 0 }) {
    const kind = PATTERN_TO_KIND[pattern];
    let family = null, source = "structure", count = null, declined = null, fit = null;
    if (kind || pattern === "Failed" || pattern === "Other") { family = pattern; source = "pattern"; }
    else if (pred) { family = pred.family; source = "inverse"; }
    if (FAMILY_UNITS[family] && family !== "Other") count = countFor(family, pred, hints, policy);
    if (kind) {
      const conf = hints.pattern_confidence;
      if (conf != null && conf < DECLINE_CONFIDENCE) declined = `the pattern call is unsure (${Math.round(conf * 100)}%)`;
      else if (pred && (pred.family_probs.Other || 0) >= DECLINE_OTHER) declined = "its layout matches none of the five classic families";
    }
    if (pred && !declined && PATTERN_TO_KIND[family]) {
      fit = (root.LeoRedraw || require("./redraw.js")).redraw(family, x);          // looked up here: redraw.js loads after this file
      if (fit.passed && fit.count) count = { value: fit.count, range: [Math.max(fit.count - 1, 2), fit.count + 1], unit: FAMILY_UNITS[family], exact_ok: false, source: "photo" };
    }
    const recipe = family === "Other" ? recipeOther(coverage) : recipeForStructure(PATTERN_TO_KIND[family] || "freeform", count ? Math.trunc(count.value) : 3, coverage);
    if (declined) recipe.design_name = `Custom design, closest to a ${family.toLowerCase()} (as poured)`;
    const shown = fit && fit.passed;
    return { ...recipe, ...(shown ? { milestones: routeMilestones(fit.steps) } : {}), steps: shown ? routeJson(fit.steps) : null, fit, count, declined, family: family ? { name: family, source } : null,
      structure: { coverage: Math.round(coverage * 1000) / 1000 }, route_note: ROUTE_NOTE, frame: A ? photoFrame(A, letterbox) : null, verdict: verdict(family, count, fit, declined) };
  }

  // ---------------------------------------------------------------- the picture side
  /** the RGBA photo in the fit's rectified cup frame, the cup at SIM_CUP x the side -> {data, width, height} */
  function rectifiedPhoto(img, frame, size) {
    const M = frame.affine, k = (SIM_CUP * size) / (frame.disc * frame.size), shift = size / 2 - k * frame.size / 2;
    const m = [k * M[0][0], k * M[0][1], k * M[0][2] + shift, k * M[1][0], k * M[1][1], k * M[1][2] + shift];
    return warpBilinear(img, m, size, size);
  }
  /** inverse-map warp: dst(x,y) = src(M^-1 (x,y)) with bilinear sampling; the photo's edge repeats outside it */
  function warpBilinear(img, M, w, h) {
    const det = M[0] * M[4] - M[1] * M[3], D = 1 / det, a11 = M[4] * D, a22 = M[0] * D, a12 = -M[1] * D, a21 = -M[3] * D;
    const b1 = -a11 * M[2] - a12 * M[5], b2 = -a21 * M[2] - a22 * M[5], sw = img.width, sh = img.height, src = img.data, out = new Uint8ClampedArray(w * h * 4);
    const at = (x, y, c) => src[(Math.min(Math.max(y, 0), sh - 1) * sw + Math.min(Math.max(x, 0), sw - 1)) * 4 + c];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const fx = a11 * x + a12 * y + b1, fy = a21 * x + a22 * y + b2, x0 = Math.floor(fx), y0 = Math.floor(fy), ax = fx - x0, ay = fy - y0, o = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) out[o + c] = (1 - ay) * ((1 - ax) * at(x0, y0, c) + ax * at(x0 + 1, y0, c)) + ay * ((1 - ax) * at(x0, y0 + 1, c) + ax * at(x0 + 1, y0 + 1, c));
      out[o + 3] = 255;
    }
    return { data: out, width: w, height: h };
  }

  root.LeoReverse = { reverseEngineer, routeMilestones, countFor, verdict, rectifiedPhoto, warpBilinear, FAMILY_UNITS, DISC, IN, SIM_CUP, S, integrate, stop, draw, pull, finalize, routeJson };
  if (typeof module !== "undefined" && module.exports) module.exports = root.LeoReverse;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
