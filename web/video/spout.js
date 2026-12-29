/* spout.js — port of latte_coach/spout.py SpoutTracker (marker / pitcher) and SpoutTrainer (the camera drill) (window.LeoVideo.SpoutTracker / .SpoutTrainer).
 * A route is a list of steps {name, primitive, path, seconds, tip, height, flow, wiggle, amp} in cup units (x right, y down, 1.0 = cup radius). */
(function (root) {
  "use strict";
  const CV = root.LeoCV || (typeof require !== "undefined" ? require("../analyze/cvkit.js") : null);
  const O = root.LeoOsc || (typeof require !== "undefined" ? require("./oscillation.js") : null);
  const LV = root.LeoVideo || (typeof require !== "undefined" ? require("./coach.js") : null);
  const K = LV.core, C = K.C, pyFixed = O.pyFixed;
  const PATH_TOL = 0.14, GATE_TOL = 0.18, GATE_MAX_WAIT = 5.0, HOLD_DRIFT_MAX = 0.08, TRACK_MIN = 0.5, FIDELITY_FREE = 0.06, FIDELITY_SPAN = 0.40, RHYTHM_MIN = 45.0, LEAVES_MIN = 0.6;

  // HSV ranges (OpenCV: H 0-179) for common tape colours. Pink/red wraps hue 0.
  const PRESETS = {
    "blue tape": [[[95, 90, 70], [130, 255, 255]]],
    "green tape": [[[40, 80, 60], [85, 255, 255]]],
    "pink tape": [[[150, 80, 80], [179, 255, 255]], [[0, 80, 80], [8, 255, 255]]],
    "orange tape": [[[8, 110, 110], [25, 255, 255]]]
  };
  const MARKER_PRESETS = Object.keys(PRESETS);

  class SpoutTracker {
    constructor(mode, preset, hold) {
      this.mode = mode === "pitcher" ? "pitcher" : "marker";
      this.preset = PRESETS[preset] ? preset : "blue tape";
      this.ranges = PRESETS[this.preset].map((r) => [r[0].slice(), r[1].slice()]);
      this.hold = hold == null ? 0.4 : hold;
      this.calibrated = false; this._smooth = null; this._last = null; this._last_t = -10.0; this._outlier = false;
    }
    /** learn the marker colour from box = [x0, y0, x1, y1] pixels of an RGB frame {w, h, rgb}; false (ranges kept) if the patch is too grey */
    calibrate(f, box) {
      let [x0, y0, x1, y1] = box;
      x0 = Math.max(x0, 0); y0 = Math.max(y0, 0); x1 = Math.min(Math.max(x1, 0), f.w); y1 = Math.min(Math.max(y1, 0), f.h);
      if (x1 <= x0 || y1 <= y0) return false;
      const pw = x1 - x0, ph = y1 - y0, patch = new Uint8Array(pw * ph * 3);
      for (let y = 0; y < ph; y++) patch.set(f.rgb.subarray(((y0 + y) * f.w + x0) * 3, ((y0 + y) * f.w + x1) * 3), y * pw * 3);
      const hsv = CV.hsv8(patch, pw * ph), total = pw * ph, cand = [];
      for (let i = 0; i < total; i++) if (hsv.S[i] >= 40 && hsv.V[i] >= 40) cand.push([hsv.H[i], hsv.S[i], hsv.V[i]]);
      const minPx = Math.max(10, Math.trunc(total * 0.015));
      if (cand.length < minPx) return false;
      const hist = new Float64Array(180);
      for (const c of cand) hist[c[0]]++;
      let best = null;
      for (let it = 0; it < 4; it++) {
        const wrapped = new Float64Array(192);
        for (let i = 0; i < 6; i++) wrapped[i] = hist[174 + i];
        wrapped.set(hist, 6);
        for (let i = 0; i < 6; i++) wrapped[186 + i] = hist[i];
        let h = 0, bv = -1;
        for (let i = 0; i < 180; i++) { let s = 0; for (let k = 0; k < 13; k++) s += wrapped[i + k]; if (s > bv) { bv = s; h = i; } }
        if (bv < minPx) break;
        const cluster = cand.filter((c) => { const dh = Math.abs(c[0] - h); return Math.min(dh, 180 - dh) <= 12; });
        if (cluster.length >= minPx) {
          const sMed = O.median(cluster.map((c) => c[1]));
          if (best === null || sMed > best[0]) best = [sMed, h, cluster];
        }
        for (let i = 0; i < 180; i++) { const d = Math.abs(i - h); if (Math.min(d, 180 - d) <= 12) hist[i] = 0.0; }
      }
      if (best === null) return false;
      const [, h, cluster] = best, s = Math.trunc(O.median(cluster.map((c) => c[1]))), v = Math.trunc(O.median(cluster.map((c) => c[2])));
      const loH = h - 10, hiH = h + 10, sLo = Math.max(35, s - 70), vLo = Math.max(35, v - 90);
      if (loH < 0) this.ranges = [[[0, sLo, vLo], [hiH, 255, 255]], [[180 + loH, sLo, vLo], [179, 255, 255]]];
      else if (hiH > 179) this.ranges = [[[loH, sLo, vLo], [179, 255, 255]], [[0, sLo, vLo], [hiH - 180, 255, 255]]];
      else this.ranges = [[[loH, sLo, vLo], [hiH, 255, 255]]];
      this.mode = "marker"; this.preset = "custom"; this.calibrated = true;
      return true;
    }
    /** raw [x, y, confidence] for this frame {w, h, rgb}, or null. No smoothing. */
    detect(f, cup) {
      const w = f.w, h = f.h, hsv = CV.hsv8(f.rgb, w * h), [cx, cy, r] = cup;
      if (this.mode === "marker") {
        let mask = null;
        for (const [lo, hi] of this.ranges) {
          const m = CV.inRangeHSV(hsv, lo, hi);
          if (mask === null) mask = m; else for (let i = 0; i < m.length; i++) mask[i] |= m[i];
        }
        mask = CV.closing(CV.opening(mask, w, h, 3), w, h, 5);
        const cc = CV.componentStats(mask, w, h);
        if (cc.n <= 1) return null;
        const minArea = Math.max(12, Math.trunc(h * w * 0.00004)), maxArea = Math.trunc(h * w * 0.05);
        let best = null;
        for (let i = 1; i < cc.n; i++) {
          const area = cc.stats[i * 5 + 4];
          if (area < minArea || area > maxArea) continue;
          const x = cc.cents[i * 2], y = cc.cents[i * 2 + 1];
          let score = area;
          if (this._smooth !== null) { const d = Math.hypot(x - this._smooth[0], y - this._smooth[1]); score = area / (1.0 + d / Math.max(r, 1)); }
          if (best === null || score > best[0]) best = [score, x, y, area];
        }
        if (best === null) return null;
        return [CV.rint(best[1]), CV.rint(best[2]), Math.min(1.0, best[3] / (minArea * 6.0))];
      }
      // pitcher mode: bright + grey + touching a frame edge
      let mask = new Uint8Array(w * h);
      for (let i = 0; i < mask.length; i++) mask[i] = (hsv.S[i] <= 60 && hsv.V[i] >= 150) ? 255 : 0;
      mask = CV.opening(mask, w, h, 5);
      const cc = CV.componentStats(mask, w, h), minArea = Math.trunc(h * w * 0.015);
      let best = null;
      for (let i = 1; i < cc.n; i++) {
        const x0 = cc.stats[i * 5], y0 = cc.stats[i * 5 + 1], bw = cc.stats[i * 5 + 2], bh = cc.stats[i * 5 + 3], area = cc.stats[i * 5 + 4];
        if (area < minArea) continue;
        if (!(x0 === 0 || y0 === 0 || x0 + bw >= w || y0 + bh >= h)) continue;
        if (best === null || area > cc.stats[best * 5 + 4]) best = i;
      }
      if (best === null) return null;
      let bd = Infinity, bx = 0, by = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        if (cc.labels[y * w + x] !== best) continue;
        const d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
        if (d2 < bd) { bd = d2; bx = x; by = y; }
      }
      return [bx, by, Math.sqrt(bd) < 1.3 * r ? 0.6 : 0.3];
    }
    /** smoothed fix {x, y, confidence, fresh} (held briefly across dropouts) or null */
    update(f, t, cup) {
      const raw = this.detect(f, cup), r = Math.max(cup[2], 1);
      if (raw === null) return this._held(t);
      const [x, y, conf] = raw;
      if (this._smooth === null || t - this._last_t > this.hold) this._smooth = [x, y];
      else {
        const jump = Math.hypot(x - this._smooth[0], y - this._smooth[1]);
        if (jump > 1.2 * r && !this._outlier) { this._outlier = true; return this._held(t); }
        const a = conf >= 0.5 ? 0.55 : 0.35;
        this._smooth = [this._smooth[0] + a * (x - this._smooth[0]), this._smooth[1] + a * (y - this._smooth[1])];
      }
      this._outlier = false; this._last_t = t;
      this._last = { x: CV.rint(this._smooth[0]), y: CV.rint(this._smooth[1]), confidence: conf, fresh: true };
      return this._last;
    }
    _held(t) {
      if (this._last !== null && t - this._last_t <= this.hold) return { x: this._last.x, y: this._last.y, confidence: this._last.confidence * 0.5, fresh: false };
      return null;
    }
  }

  // ───────────────────────── steps ─────────────────────────
  const stepHold = (s) => s.path.length === 1;
  const isBreak = (s) => s.primitive === "stop" || s.primitive === "lift";
  const stepOsc = (s) => (s.wiggle ? Math.floor((s.path.length - 1) / 2) : 0);
  const stepTargetHz = (s, tempo) => (s.wiggle ? O.targetHzFor(stepOsc(s), s.seconds, tempo) : 0.0);
  function stepAxis(s) {
    const a = s.path[0], b = s.path[s.path.length - 1], dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
    if (len < 1e-6) return [[0.0, 1.0], [1.0, 0.0]];
    return [[dx / len, dy / len], [-dy / len, dx / len]];
  }
  function pointAt(s, p) {
    if (stepHold(s)) return s.path[0];
    if (!s._cum) { const cum = [0.0]; for (let i = 1; i < s.path.length; i++) cum.push(cum[i - 1] + Math.hypot(s.path[i][0] - s.path[i - 1][0], s.path[i][1] - s.path[i - 1][1])); s._cum = cum; }
    const cum = s._cum, total = cum[cum.length - 1];
    if (total <= 1e-9) return s.path[0];
    const d = Math.min(Math.max(p, 0.0), 1.0) * total;
    let lo = 0;
    while (lo + 1 < cum.length && cum[lo + 1] <= d) lo++;              // bisect_right - 1
    const i = Math.min(Math.max(lo, 0), s.path.length - 2), seg = cum[i + 1] - cum[i], fr = seg > 1e-9 ? (d - cum[i]) / seg : 0.0, a = s.path[i], b = s.path[i + 1];
    return [a[0] + (b[0] - a[0]) * fr, a[1] + (b[1] - a[1]) * fr];
  }
  const fidelityOf = (err) => { const over = Math.max(0.0, err - FIDELITY_FREE); return O.rnd(100.0 * Math.min(Math.max(1.0 - over / FIDELITY_SPAN, 0.0), 1.0), 1); };

  const PRIM_TIPS = {
    integrate: "Integration wandered: keep the spout high and circle slowly around the centre — the canvas needs an even mix.",
    flood_drop: "The flood strayed from its dot: drop to the crema and stay with it — still where it rests, forward only where it moves.",
    push_drop: "Pushed drops landed off the stack: re-drop just behind the last element, then a short burst forward — no more.",
    wiggle: "The wiggle strayed from its line: the wrist oscillates, the arm only drifts — practise the drift line dry, then add the wiggle.",
    draw_line: "Line work missed the curve: lift, thin the stream, and draw with the whole arm — slow, deliberate, one stroke.",
    pull_through: "The pull-through was off-axis: pick the far-rim spot before you lift and draw straight to it.",
    dot: "Dots landed wide: hover over the spot first, then pulse."
  };
  const rd = (x, n) => O.rnd(x, n);

  class SpoutTrainer {
    constructor(steps, opts) {
      opts = opts || {};
      if (!steps || !steps.length) throw new Error("No route for this design.");
      this.design = opts.title || "Drill";
      this.steps = steps.slice();
      this.tracker = opts.tracker || new SpoutTracker();
      this.tempo = Math.min(Math.max(+(opts.tempo == null ? 1 : opts.tempo), 0.25), 2.0);
      this._cups = new K.CupTracker();
      this._i = 0; this._gating = true; this._gate_t0 = null; this._t_step = 0.0; this._done = false;
      this._frames = []; this._err_sum = 0.0; this._err_n = 0; this._trail = []; this._path_px = []; this._warnings = [];
      this.calibrate_box = null; this.calibrated_at = null; this._report_cache = null; this.frame = null;
    }
    get cup() { return this._cups.cup; }
    get done() { return this._done; }
    get stepIndex() { return Math.min(this._i, this.steps.length - 1); }
    get framesSeen() { return this._frames.length; }
    _px(u) { const [cx, cy, r] = this._cups.cup; return [CV.rint(cx + u[0] * r), CV.rint(cy + u[1] * r)]; }
    requestCalibration(box) { this.calibrate_box = box || [-1, -1, -1, -1]; }

    /** one frame (ImageData-like) -> DrillFrame; the HUD snapshot is in this.snap */
    processFrame(img, t) {
      const f = K.downscale(img), w = f.w, h = f.h, gray = CV.gray(f.rgb, w * h);
      const cup = this._cups.update(gray, w, h, t);
      if (this._cups.estimated && !this._warnings.length) this._warnings.push("Cup rim not detected — using a centred estimate. A plain background and a top-down camera help; a drawn circle on paper works for dry runs.");
      this.frame = f;
      if (this.calibrate_box !== null) {
        let box = this.calibrate_box;
        if (box[0] < 0) { const s = Math.max(Math.trunc(Math.min(h, w) * 0.08), 8); box = [Math.floor(w / 2) - s, Math.floor(h / 2) - s, Math.floor(w / 2) + s, Math.floor(h / 2) + s]; }
        if (this.tracker.calibrate(f, box)) this.calibrated_at = t;
        this.calibrate_box = null;
      }
      const fix = this.tracker.update(f, t, cup), spout = fix ? [fix.x, fix.y] : null;
      if (fix && fix.fresh) {
        this._trail.push(spout); if (this._trail.length > 24) this._trail.shift();
        this._path_px.push(spout); if (this._path_px.length > 20000) this._path_px.shift();
      }
      const [rec, step] = this._advance(spout, t);
      this.snap = this._snapshot(w, h, rec, step, fix);
      return rec;
    }
    _advance(spout, t) {
      const r = this._cups.cup[2];
      let running = false, progress = 0.0;
      const idx = this.stepIndex, step = this.steps[idx];
      if (!this._done) {
        if (this._gating) {
          if (isBreak(step)) { this._gating = false; this._t_step = t; }
          else {
            if (this._gate_t0 === null) this._gate_t0 = t;
            const start = this._px(step.path[0]);
            const near = spout !== null && Math.hypot(spout[0] - start[0], spout[1] - start[1]) <= GATE_TOL * r;
            if (near || (t - this._gate_t0) >= GATE_MAX_WAIT) { this._gating = false; this._t_step = t; }
          }
        }
        if (!this._gating) {
          running = true;
          const duration = step.seconds / this.tempo;
          progress = (t - this._t_step) / Math.max(duration, 1e-6);
          if (progress >= 1.0) {
            progress = 1.0; this._i++; this._gating = true; this._gate_t0 = null;
            if (this._i >= this.steps.length) { this._done = true; this._i = this.steps.length - 1; }
          }
        }
      } else progress = 1.0;
      const target = this._px(pointAt(step, progress));
      let err = null;
      if (spout !== null) err = Math.hypot(spout[0] - target[0], spout[1] - target[1]) / Math.max(r, 1);
      const rec = { t, step: idx, progress, running, spout, target, err, on_path: err !== null && err <= PATH_TOL };
      if (this._frames.length === 20000) { const old = this._frames.shift(); if (old.running && old.err !== null) { this._err_sum -= old.err; this._err_n--; } }
      this._frames.push(rec);
      if (rec.running && rec.err !== null) { this._err_sum += rec.err; this._err_n++; }
      return [rec, step];
    }
    _runningFidelity() { return this._err_n <= 0 ? null : fidelityOf(this._err_sum / this._err_n); }
    _snapshot(w, h, rec, step, fix) {
      const t = rec.t, boxOn = this.calibrate_box !== null || (this.calibrated_at !== null && t - this.calibrated_at < 1.5);
      return { kind: "drill", w, h, cup: this._cups.cup.slice(), steps: this.steps, stepIndex: this.stepIndex, done: this._done, gating: this._gating, rec, fixed: !!fix, fid: this._runningFidelity(),
        title: this.design, tempo: this.tempo, trail: this._trail.map((p) => p.slice()), calib: boxOn ? (this.calibrate_box === null ? "MARKER SAMPLED" : "HOLD THE MARKER IN THE BOX") : null };
    }

    // ───────────── report ─────────────
    report() {
      const key = this._frames.length + "|" + this._done;
      if (this._report_cache && this._report_cache[0] === key) return this._report_cache[1];
      const frames = this._frames.slice(), byStep = {}, run = [];
      for (const f of frames) if (f.running) { (byStep[f.step] = byStep[f.step] || []).push(f); run.push(f); }
      const scores = this.steps.map((s, i) => this._scoreStep(i, s, byStep[i] || []));
      const scored = scores.filter((s) => s.fidelity !== null);
      let overall = null, tracked = 0.0;
      if (scored.length) {
        const wsum = scored.reduce((a, s) => a + s.seconds, 0);
        overall = scored.reduce((a, s) => a + s.fidelity * s.seconds, 0) / wsum;
        tracked = run.length ? run.filter((f) => f.spout !== null).length / run.length : 0.0;
      }
      const rep = { design: this.design, tempo: this.tempo, mode: this.tracker.mode, duration: frames.length ? frames[frames.length - 1].t : 0.0, finished: this._done,
        overall: overall === null ? null : rd(overall, 1), tracked: rd(tracked, 3), steps: scores, tips: this._tips(scores, tracked, overall), frames, warnings: this._warnings.slice() };
      this._report_cache = [key, rep];
      return rep;
    }
    _scoreStep(i, step, fs) {
      const r = this._cups.cup ? this._cups.cup[2] : 1, fixed = fs.filter((f) => f.spout !== null && f.err !== null);
      const sc = { index: i, name: step.name, primitive: step.primitive, seconds: step.seconds, frames: fs.length, tracked: fs.length ? fixed.length / fs.length : 0.0, mean_err: null, fidelity: null,
        wiggle_amp: null, wiggle_hz: null, target_amp: step.amp || null, drift: null, note: "", target_hz: null, steadiness: null, period_cv: null, leaves: null, target_leaves: null,
        amp_cv: null, advance: null, target_advance: null, periods: [], extremes: [], rate_verdict: null };
      if (!fs.length) return sc;
      const notes = [];
      if (fixed.length) { sc.mean_err = rd(O.mean(fixed.map((f) => f.err)), 3); sc.fidelity = fidelityOf(sc.mean_err); } else sc.fidelity = 0.0;
      if (sc.tracked < TRACK_MIN) { sc.fidelity = Math.min(sc.fidelity, 50.0); notes.push("spout lost for " + pyFixed((1 - sc.tracked) * 100, 0) + "% of the step"); }
      if (step.wiggle && fixed.length >= 8) this._scoreWiggle(step, fixed, fs, r, sc, notes);
      if (stepHold(step) && !isBreak(step) && fixed.length >= 4) {
        const xs = fixed.map((f) => f.spout[0] / Math.max(r, 1)), ys = fixed.map((f) => f.spout[1] / Math.max(r, 1)), vx = O.std(xs) ** 2, vy = O.std(ys) ** 2;
        sc.drift = rd(Math.sqrt(vx + vy), 3);
        if (sc.drift > HOLD_DRIFT_MAX) notes.push("drifted during the hold");
      }
      sc.note = notes.join("; ");
      sc.fidelity = rd(sc.fidelity, 1);
      return sc;
    }
    _scoreWiggle(step, fixed, fs, r, sc, notes) {
      const [[ax, ay], [px, py]] = stepAxis(step), rr = Math.max(r, 1), ts = fixed.map((f) => f.t);
      const perp = fixed.map((f) => (f.spout[0] * px + f.spout[1] * py) / rr), par = fixed.map((f) => (f.spout[0] * ax + f.spout[1] * ay) / rr);
      const o = O.analyzeOscillation(ts, perp), amp = o.amplitude, hz = o.frequency;
      sc.wiggle_amp = rd(amp, 3); sc.wiggle_hz = rd(hz, 2);
      sc.target_hz = rd(stepTargetHz(step, this.tempo), 2);
      sc.target_leaves = step.path.length - 1; sc.leaves = o.reversals;
      sc.steadiness = o.steadiness === null ? null : rd(o.steadiness, 1);
      sc.period_cv = o.period_cv === null ? null : rd(o.period_cv, 3);
      sc.amp_cv = o.amp_cv === null ? null : rd(o.amp_cv, 3);
      sc.periods = o.periods.map((p) => rd(p, 3));
      sc.extremes = o.extremes.map((e) => [rd(e[0], 3), rd(e[1], 4)]);
      const span = ts[ts.length - 1] - ts[0];
      if (span > 0.3) sc.advance = rd(O.polyfit1(ts, par)[0], 4);
      const len = Math.hypot(step.path[step.path.length - 1][0] - step.path[0][0], step.path[step.path.length - 1][1] - step.path[0][1]);
      sc.target_advance = rd(len / (step.seconds / this.tempo), 4);
      if (amp < 0.35 * step.amp) notes.push("wiggle too small");
      else if (amp > 2.0 * step.amp) notes.push("wiggle too wide");
      else {
        const verdict = o.method === "turning-points" ? O.rateVerdict(hz, sc.target_hz) : null;
        sc.rate_verdict = verdict;
        if (verdict === "slow" || (verdict === null && hz < 1.5 * this.tempo)) notes.push("wiggle too slow (" + pyFixed(hz, 1) + " Hz, aim " + pyFixed(sc.target_hz, 1) + ")");
        else if (verdict === "fast") notes.push("wiggle too fast (" + pyFixed(hz, 1) + " Hz, aim " + pyFixed(sc.target_hz, 1) + ")");
        else if (o.steadiness !== null && o.periods.length >= 6 && o.steadiness < RHYTHM_MIN) notes.push("uneven rhythm");
      }
      const finished = fs.length && fs[fs.length - 1].progress >= 1.0;
      if (finished && sc.target_leaves && o.reversals < LEAVES_MIN * sc.target_leaves) notes.push("too few leaves (" + o.reversals + " of " + sc.target_leaves + ")");
      if (sc.advance !== null && sc.target_advance > 0.1 && Math.abs(sc.advance - sc.target_advance) > 0.4 * sc.target_advance) notes.push(sc.advance > sc.target_advance ? "drifted too fast" : "drifted too slow");
    }
    _tips(scores, tracked, overall) {
      const tips = [], has = (s, k) => s.note.indexOf(k) >= 0;
      if (overall === null) return ["The drill never got going — bring the spout marker to the blue start dot to begin each step."];
      if (tracked < 0.6) tips.push("Tracking lost the spout for much of the drill. Use a brighter marker (blue or green tape on the spout), even light, and keep the marker facing the camera — or re-calibrate the marker colour from the camera.");
      if (scores.some((s) => has(s, "flow not cut"))) tips.push("You kept pouring through a stop: every element needs its own clean cut — lift the spout fully, then re-drop.");
      const worst = scores.filter((s) => s.fidelity !== null && PRIM_TIPS[s.primitive]).map((s, k) => [s, k]).sort((a, b) => a[0].fidelity - b[0].fidelity || a[1] - b[1]).slice(0, 2).map((x) => x[0]);
      for (const s of worst) if (s.fidelity < 70) tips.push(PRIM_TIPS[s.primitive]);
      const wig = scores.filter((s) => s.primitive === "wiggle" && s.wiggle_hz !== null);
      for (const s of wig) {
        if (has(s, "wiggle too small")) { tips.push("Your wiggle was too subtle to print leaves — aim for ~1 cm side to side from the wrist."); break; }
        if (has(s, "wiggle too wide")) { tips.push("The wiggle was flailing — smaller, wrist-only swings; the arm only drifts."); break; }
        if (has(s, "wiggle too slow")) { tips.push("Wiggle faster — this route wants about " + pyFixed(s.target_hz, 1) + " swings a second at this tempo; a quicker, smaller wrist flick stacks crisp leaves."); break; }
        if (has(s, "wiggle too fast")) { tips.push("Wiggle a touch slower — about " + pyFixed(s.target_hz, 1) + " Hz here, so every leaf has time to print."); break; }
      }
      const un = wig.find((s) => has(s, "uneven rhythm"));
      if (un) tips.push("Your wiggle rate wandered (rhythm " + pyFixed(un.steadiness, 0) + "/100, " + O.steadinessLabel(un.steadiness) + "). Count one leaf per beat with the metronome in the wiggle lab and keep the wrist loose.");
      if (wig.some((s) => has(s, "too few leaves"))) tips.push("Wiggle for the whole drift — stopping early leaves a bare stem.");
      if (wig.some((s) => has(s, "drifted too fast"))) tips.push("The arm drifted too fast for the wiggle: slow the walk toward you so the leaves stack instead of stretch.");
      else if (wig.some((s) => has(s, "drifted too slow"))) tips.push("The arm barely moved during the wiggle: keep a steady drift with the ghost so the leaves march up the cup.");
      if (scores.some((s) => has(s, "drifted during the hold"))) tips.push("You drifted while holding a drop: anchor the elbow against your side and let the cup hand level.");
      if (overall >= 85 && this.tempo < 1.0) tips.push("Clean at this tempo — raise it toward 1.0x, then pour it for real and grade the cup in Analyze.");
      else if (overall >= 85) tips.push("Route learned. Pour it for real: film it in the Video Pour Coach and grade the cup in Analyze.");
      else if (overall < 50 && this.tempo > 0.6) tips.push("Slow the tempo to 0.5x and drill the route dry until the ghost stops getting away from you.");
      if (!tips.length) tips.push("Solid drill — repeat it three times in a row at this tempo before speeding up.");
      return tips;
    }
    /** the report in the shape web/js/drill.js / rehearse.js render (cup-unit samples for the trace picture) */
    toRehearseReport() {
      const rep = this.report(), cup = this._cups.cup || [0, 0, 1], r = Math.max(cup[2], 1);
      return { tempo: rep.tempo, finished: rep.finished, overall: rep.overall, tracked: rep.tracked, game: null, duration: rep.duration, tips: rep.tips, mode: rep.mode,
        warnings: rep.warnings, steps: rep.steps.map((s) => Object.assign({}, s, { wiggle: s.wiggle_hz === null ? null : { hz: s.wiggle_hz, target_hz: s.target_hz, steadiness: s.steadiness, leaves: s.leaves, target_leaves: s.target_leaves, verdict: s.rate_verdict } })),
        samples: this._frames.map((f) => [f.t, f.spout ? (f.spout[0] - cup[0]) / r : 0, f.spout ? (f.spout[1] - cup[1]) / r : 0, f.spout ? 1 : 0]) };
    }
  }

  // ───────────────────────── HUD ─────────────────────────
  function drawDrillHud(ctx, sn) {
    const { w, h, cup, steps, rec } = sn, r = cup[2], s = w / 640, n = steps.length, step = steps[sn.stepIndex];
    const px = (u) => [CV.rint(cup[0] + u[0] * r), CV.rint(cup[1] + u[1] * r)], dotR = Math.max(Math.trunc(r * 0.12), 4);
    ctx.save();
    ctx.globalAlpha = 0.55;
    steps.forEach((st, i) => { if (!isBreak(st)) { const cur = i === sn.stepIndex; K.drawPaths(ctx, [st.path.map(px)], cur ? C.GHOST : C.GHOST_DIM, (cur ? 3 : 1) * s, dotR); } });
    ctx.globalAlpha = 1;
    K.dot(ctx, cup[0], cup[1], r, null, C.WHITE, 1);
    let banner, colour, sub;
    const flowLine = step.height + " spout - flow " + step.flow + " - " + step.tip;
    if (sn.done) {
      banner = "DRILL COMPLETE - " + sn.title.toUpperCase(); colour = C.GREEN;
      sub = sn.fid !== null ? "path fidelity " + pyFixed(sn.fid, 0) + "/100 - stop the camera for the report" : "stop the camera for the report";
    } else if (sn.gating) {
      const start = px(step.path[0]), pulse = 1.0 + 0.25 * Math.sin(rec.t * 6.0);
      K.dot(ctx, start[0], start[1], r * 0.09 * pulse, null, C.BLUE, 2); K.dot(ctx, start[0], start[1], 4, C.BLUE);
      banner = "STEP " + (sn.stepIndex + 1) + "/" + n + "  " + step.name + " - GO TO THE BLUE DOT"; colour = C.BLUE;
      sub = sn.fixed ? flowLine : "spout not seen - show the marker to the camera";
    } else {
      banner = "STEP " + (sn.stepIndex + 1) + "/" + n + "  " + step.name; colour = rec.on_path ? C.GREEN : C.AMBER; sub = flowLine;
      if (rec.spout !== null && !rec.on_path) K.polyline(ctx, [rec.spout, rec.target], C.AMBER, 2);
      else if (rec.spout === null) { colour = C.AMBER; sub = "spout lost - keep the marker facing the camera"; }
      if (step.wiggle) banner += "  ~" + pyFixed(stepTargetHz(step, sn.tempo), 1) + " Hz";
    }
    K.dot(ctx, rec.target[0], rec.target[1], Math.max(Math.trunc(r * 0.06), 7), C.TARGET); K.dot(ctx, rec.target[0], rec.target[1], Math.max(Math.trunc(r * 0.10), 11), null, C.TARGET, 2);
    K.drawTrail(ctx, sn.trail);
    if (rec.spout !== null) K.drawPoint(ctx, rec.spout, 6);
    if (sn.calib) {
      const q = Math.max(Math.trunc(Math.min(h, w) * 0.08), 8), x = Math.floor(w / 2) - q, y = Math.floor(h / 2) - q;
      ctx.strokeStyle = C.TARGET; ctx.lineWidth = 2; ctx.strokeRect(x, y, 2 * q, 2 * q);
      ctx.fillStyle = C.TARGET; ctx.font = 12 * s + "px " + K.FONT; ctx.fillText(sn.calib, x, y - 8);
    }
    K.banner(ctx, w, s, banner, colour, sub);
    let label = sn.title + "  |  " + sn.tempo + "x  |  step " + (sn.stepIndex + 1) + "/" + n;
    if (sn.fid !== null) label += "  |  fidelity " + pyFixed(sn.fid, 0);
    K.bottomBar(ctx, w, h, s, label, rec.progress, sn.done ? C.GREEN : C.TARGET);
    ctx.restore();
  }

  Object.assign(LV, { SpoutTracker, SpoutTrainer, MARKER_PRESETS, PRESETS, drawDrillHud, stepTargetHz, stepOsc, isBreak, pointAt });
  if (typeof module !== "undefined" && module.exports) module.exports = LV;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
