/* coach.js — port of latte_coach/video.py PourVideoCoach + the frame toolkit of latte_coach/cvkit.py (window.LeoVideo.core / .PourVideoCoach).
 * Frames are {width, height, data: RGBA bytes} (an ImageData). Analysis is bit-for-bit the Python one on the same decoded frames
 * (cvkit.js is the OpenCV port); the HUD is drawn with Canvas 2D from a plain-data snapshot, so a pass over a clip can be replayed later. */
(function (root) {
  "use strict";
  const CV = root.LeoCV || (typeof require !== "undefined" ? require("../analyze/cvkit.js") : null);
  const O = root.LeoOsc || (typeof require !== "undefined" ? require("./oscillation.js") : null);
  const PROCESS_WIDTH = 640, SAMPLE_FPS = 12.0;
  const FLOW_POURING = 0.004, FLOW_TOO_HOT = 0.10, WIGGLE_MIN = 0.035, WIGGLE_MAX = 0.30, STEADY_MAX = 0.08, AIM_TOL = 0.22, WIGGLE_FLOOR = 0.015, CUE_HOLD_FRAMES = 3;
  const DEFAULT_WIGGLE_HZ = 3.0;
  // HUD colours as CSS (cvkit.py has them BGR)
  const C = { GREEN: "rgb(80,170,70)", AMBER: "rgb(255,140,30)", BLUE: "rgb(40,120,190)", INFO: "rgb(50,110,150)", GHOST: "rgb(150,220,255)", GHOST_DIM: "rgb(80,105,120)",
    TARGET: "rgb(255,220,60)", WHITE: "#fff", BAR_BG: "rgb(30,30,30)", SUB_BG: "rgb(40,40,40)", SUB_FG: "rgb(255,220,80)" };
  const pyFixed = O.pyFixed;

  // ───────────────────────── frames ─────────────────────────
  /** cvkit.downscale: width 640 (even), height by the aspect (even) -> {w, h, rgb} */
  function downscaleSize(w0, h0) {
    const scale = PROCESS_WIDTH / w0, w = PROCESS_WIDTH - (PROCESS_WIDTH % 2);
    let h = Math.floor(h0 * scale);
    h -= h % 2;
    return { w, h: Math.max(h, 2) };
  }
  function downscale(img) {
    const d = downscaleSize(img.width, img.height);
    return { w: d.w, h: d.h, rgb: CV.resizeLinearRGB(img, d.w, d.h) };
  }
  /** cvkit.find_cup: the Hough circle closest to the frame centre, radius shaved */
  function findCup(g, w, h, shave) {
    const m = Math.min(h, w), blurred = CV.gaussianBlur8(g, w, h, 9, 2);
    const circles = CV.houghCircles(blurred, w, h, 1.2, Math.floor(m / 2), 50, 40, Math.trunc(m * 0.18), Math.trunc(m * 0.55));
    if (!circles.length) return null;
    const cx = Math.floor(w / 2), cy = Math.floor(h / 2);
    let best = null, bd = Infinity;
    for (const c of circles) {
      const x = CV.rint(Math.fround(c[0])), y = CV.rint(Math.fround(c[1])), r = CV.rint(Math.fround(c[2])), d = Math.hypot(x - cx, y - cy);
      if (d < bd) { bd = d; best = [x, y, r]; }
    }
    return [best[0], best[1], Math.trunc(best[2] * shave)];
  }
  const fallbackCup = (h, w) => [Math.floor(w / 2), Math.floor(h / 2), Math.trunc(Math.min(h, w) * 0.38)];

  /** cvkit.CupTracker */
  class CupTracker {
    constructor(recheck, shave) { this.cup = null; this.estimated = false; this.recheck = recheck == null ? 2.0 : recheck; this.shave = shave == null ? 0.92 : shave; this._last_t = -10.0; }
    update(g, w, h, t) {
      if (this.cup === null || this.estimated || (t - this._last_t) > this.recheck) {
        const found = findCup(g, w, h, this.shave);
        this._last_t = t;
        if (found !== null) {
          if (this.cup === null || this.estimated) { this.cup = found; this.estimated = false; }
          else {
            const [fx, fy, fr] = found, [cx, cy, r] = this.cup;
            if (Math.hypot(fx - cx, fy - cy) < 0.3 * r) this.cup = [Math.trunc(0.7 * cx + 0.3 * fx), Math.trunc(0.7 * cy + 0.3 * fy), Math.trunc(0.7 * r + 0.3 * fr)];
          }
        }
      }
      if (this.cup === null) { this.cup = fallbackCup(h, w); this.estimated = true; }
      return this.cup;
    }
  }

  // ───────────────────────── guides ─────────────────────────
  function zigzag(x, y0, y1, amp, steps) {
    steps = steps || 8;
    const out = [];
    for (let i = 0; i <= steps; i++) out.push([x + (i % 2 === 0 ? amp : -amp), y0 + (y1 - y0) * i / steps]);
    return out;
  }
  const GUIDES = {
    "Monk's Head": { wiggle: false, bloom_path: [[0, 0], [0, 0]], finish_target: [0, 0], ghost: [[[0, 0]]], bloom_rate: [0.030, 0.170], bloom_text: "FLOOD AT CENTRE - HOLD POSITION", finish_text: "CUT CLEANLY - LIFT AND STOP" },
    "Heart": { wiggle: false, bloom_path: [[0, 0], [0, 0]], finish_target: [0, 0.6], ghost: [[[0, 0]], [[0, -0.45], [0, 0.7]]], bloom_rate: [0.030, 0.170], bloom_text: "BLOOM AT CENTRE - STEADY FLOW", finish_text: "LIFT + THIN STREAM - PULL THROUGH" },
    "Tulip": { wiggle: false, bloom_path: [[0, 0.3], [0, -0.15]], finish_target: [0, -0.2], ghost: [[[0, 0.35]], [[0, 0]], [[0, -0.3]], [[0, 0.6], [0, -0.55]]], bloom_rate: [0.020, 0.150], bloom_text: "STACK DROPS - FULL STOPS BETWEEN", finish_text: "LIFT + PULL THROUGH THE STACK" },
    "Rosetta": { wiggle: true, bloom_path: [[0, -0.35], [0, 0.45]], finish_target: [0, 0.55], ghost: [zigzag(0, -0.35, 0.5, 0.14), [[0, 0.6], [0, -0.5]]], bloom_rate: [0.030, 0.180], bloom_text: "WIGGLE + DRIFT BACK TO FRONT", finish_text: "LIFT + DRAW THE STEM THROUGH" },
    "Swan": { wiggle: true, bloom_path: [[-0.3, -0.2], [-0.3, 0.35]], finish_target: [0.15, -0.35], ghost: [zigzag(-0.3, -0.25, 0.35, 0.12), [[-0.15, 0.45], [0.2, 0.25], [0.3, -0.1], [0.15, -0.35]], [[0.1, -0.45]]], bloom_rate: [0.030, 0.180], bloom_text: "WIGGLE THE WING ON ONE HALF", finish_text: "THIN STREAM - DRAW NECK, DROP HEAD" },
    "Seahorse": { wiggle: true, bloom_path: [[0, -0.25], [0, 0.35]], finish_target: [0.1, -0.35], ghost: [zigzag(-0.05, -0.2, 0.4, 0.11), [[0, 0.5], [0.25, 0.15], [0.2, -0.25]], [[0.1, -0.4]]], bloom_rate: [0.030, 0.180], bloom_text: "SMALL ROSETTA - CURL THE TAIL", finish_text: "TIGHT NECK CURVE + SNOUT PULL" },
    "Rabbit": { wiggle: false, bloom_path: [[0, 0.25], [0, 0.25]], finish_target: [0, -0.35], ghost: [[[0, 0.25]], [[-0.13, -0.2], [-0.22, -0.62]], [[0.13, -0.2], [0.22, -0.62]], [[0, 0.72]]], bloom_rate: [0.030, 0.170], bloom_text: "MONK'S HEAD BODY - LOWER CENTRE", finish_text: "THIN STREAM - DRAW EARS, DOT TAIL" }
  };
  const VIDEO_DESIGNS = Object.keys(GUIDES);

  /** the design's wiggle rate (Hz) from a route's steps (spout.route_wiggle_target), or null when it has none */
  function routeWiggleHz(steps, tempo) {
    tempo = tempo || 1;
    const wig = (steps || []).filter((s) => s.wiggle && s.seconds > 0);
    if (!wig.length) return null;
    const osc = wig.reduce((a, s) => a + Math.floor((s.path.length - 1) / 2), 0), secs = wig.reduce((a, s) => a + s.seconds, 0);
    return O.rnd(O.targetHzFor(osc, secs, tempo), 3);
  }

  // ───────────────────────── the coach ─────────────────────────
  const cupPx = (cup, u) => [Math.trunc(cup[0] + u[0] * cup[2]), Math.trunc(cup[1] + u[1] * cup[2])];

  /** np.percentile(vals, q) with numpy's lerp */
  function percentile(hist, n, q) {
    const pos = (n - 1) * (q / 100), lo = Math.floor(pos), g = pos - lo;
    const at = (k) => { let c = 0; for (let v = 0; v < 256; v++) { c += hist[v]; if (c > k) return v; } return 255; };
    const a = at(lo), b = at(Math.min(lo + 1, n - 1)), d = b - a;
    return g >= 0.5 ? b - d * (1 - g) : a + d * g;
  }

  class PourVideoCoach {
    constructor(design, targetHz) {
      this.design = GUIDES[design] ? design : "Heart";
      this.guide = GUIDES[this.design];
      this.target_hz = targetHz ? +targetHz : (this.guide.wiggle ? DEFAULT_WIGGLE_HZ : null);
      this._cups = new CupTracker();
      this._baseline = null; this._prev_gray = null; this._last_gray = null; this._last_size = [0, 0];
      this._fill = 0.0; this._flow = 0.0; this._pt = null; this._pt_t = -10.0; this._pt_gray = null; this._fill_hist = [];
      this._osc = new O.OscillationTracker(1.4);
      this._trail = []; this._frames = []; this._warnings = [];
      this._mask_cache = null; this._cue_pending = null; this._cue_count = 0; this._cue_shown = ""; this._report_cache = null;
      this._finals = []; this._seq = 0;
      this.frame = null;           // the last processed frame {w, h, rgb} (for drawing the HUD over it)
    }
    get cup() { return this._cups.cup; }

    _masks(w, h) {
      const [cx, cy, r] = this._cups.cup, key = cx + "," + cy + "," + r + "," + w + "," + h;
      if (!this._mask_cache || this._mask_cache.key !== key) {
        const cup = CV.fillCircle(w, h, cx, cy, r, 255), wide = CV.fillCircle(w, h, cx, cy, Math.trunc(r * 1.1), 255);
        let count = 0; const idx = [];
        for (let i = 0; i < cup.length; i++) if (cup[i]) { count++; idx.push(i); }
        this._mask_cache = { key, cup, wide, count: Math.max(count, 1), idx: Int32Array.from(idx) };
      }
      return this._mask_cache;
    }
    _target(phase) {
      const g = this.guide, cup = this._cups.cup;
      if (phase === "finish") return cupPx(cup, g.finish_target);
      if (phase === "bloom") {
        const [[x0, y0], [x1, y1]] = g.bloom_path, p = Math.min(1.0, Math.max(0.0, (this._fill - 0.05) / 0.50));
        return cupPx(cup, [x0 + (x1 - x0) * p, y0 + (y1 - y0) * p]);
      }
      return cupPx(cup, [0.0, 0.0]);
    }
    /** the moving milk stream among the motion blobs (video.py _pour_point) */
    _pourPoint(motion, gray, w, h, r) {
      const cc = CV.componentStats(motion, w, h), n = cc.n;
      if (n <= 1) return null;
      let bestI = null, bestScore = -1.0, bestGray = 0.0, fbI = null, fbArea = -1;
      for (let i = 1; i < n; i++) {
        const bw = cc.stats[i * 5 + 2], bh = cc.stats[i * 5 + 3], area = cc.stats[i * 5 + 4];
        if (area > fbArea) { fbI = i; fbArea = area; }
        if (area < 20) continue;
        const compact = area / Math.max(bw * bh, 1);
        if (compact < 0.4 || Math.hypot(bw, bh) > 0.35 * r) continue;
        const cx = cc.cents[i * 2], cy = cc.cents[i * 2 + 1];
        const gx = Math.min(Math.max(Math.trunc(cx), 0), w - 1), gy = Math.min(Math.max(Math.trunc(cy), 0), h - 1), g = gray[gy * w + gx];
        const look = this._pt_gray === null ? g / 255.0 : 1.0 - Math.min(Math.abs(g - this._pt_gray), 64.0) / 64.0;
        let score = 2.0 * look + compact;
        if (this._pt !== null) {
          const d = Math.hypot(cx - this._pt[0], cy - this._pt[1]);
          if (d < 0.6 * r) score += 0.5 * (1.0 - d / (0.6 * r));
        }
        if (score > bestScore) { bestI = i; bestScore = score; bestGray = g; }
      }
      const i = bestI !== null ? bestI : fbI;
      if (i === null) return null;
      if (bestI !== null) this._pt_gray = this._pt_gray === null ? bestGray : 0.8 * this._pt_gray + 0.2 * bestGray;
      return [Math.trunc(cc.cents[i * 2]), Math.trunc(cc.cents[i * 2 + 1])];
    }

    /** one frame (an ImageData-like) at time t -> the FrameRecord; the HUD snapshot is in this.snap */
    processFrame(img, t) {
      const f = downscale(img), w = f.w, h = f.h, gray = CV.gray(f.rgb, w * h);
      this.frame = f; this._last_gray = gray; this._last_size = [w, h];
      const cup = this._cups.update(gray, w, h, t), r = cup[2];
      if (this._cups.estimated && !this._warnings.length) {
        this._warnings.push("Cup rim not detected — using a centred estimate. Film more top-down with even lighting for better tracking.");
      }
      const masks = this._masks(w, h);
      if (this._osc.floor === 0.0) this._osc.floor = WIGGLE_FLOOR * r;

      // foam fill fraction (adaptive: crema baseline + Otsu floor)
      const hist = new Int32Array(256), np = masks.idx.length;
      for (let k = 0; k < np; k++) hist[gray[masks.idx[k]]]++;
      if (this._baseline === null) this._baseline = np ? percentile(hist, np, 30) : 0;
      const thr = Math.max(np ? CV.otsu(hist, np) : 0, this._baseline + 28.0);
      let above = 0;
      for (let v = 0; v < 256; v++) if (v >= thr) above += hist[v];
      const fillRaw = np ? above / np : 0;
      this._fill = 0.65 * this._fill + 0.35 * fillRaw;
      this._fill_hist.push([t, this._fill]);
      if (this._fill_hist.length > 64) this._fill_hist.shift();

      // bloom rate: fill change against the oldest sample ~0.4-1.6 s back
      let rate = null;
      for (const [tt, ff] of this._fill_hist) { if (t - tt >= 0.4 && t - tt <= 1.6) { rate = (this._fill - ff) / (t - tt); break; } }

      // pour point + flow from frame differencing
      let flowRaw = 0.0, pourPt = null;
      if (this._prev_gray !== null) {
        let diff = CV.absdiff8(gray, this._prev_gray);
        diff = CV.gaussianBlur8(diff, w, h, 7, 0);
        let motion = CV.thresholdBinary(diff, 16);
        motion = CV.bitAnd(motion, masks.wide);
        motion = CV.opening(motion, w, h, 3);
        let area = 0;
        for (let i = 0; i < motion.length; i++) if (motion[i]) area++;
        flowRaw = area / masks.count;
        if (area >= 50) pourPt = this._pourPoint(motion, gray, w, h, r);
      }
      this._prev_gray = gray;
      this._flow = 0.6 * this._flow + 0.4 * flowRaw;

      if (pourPt !== null) {
        this._osc.push(t, pourPt[0]);
        if (this._pt !== null && Math.hypot(pourPt[0] - this._pt[0], pourPt[1] - this._pt[1]) < 0.6 * r) {
          pourPt = [Math.trunc(0.5 * (pourPt[0] + this._pt[0])), Math.trunc(0.5 * (pourPt[1] + this._pt[1]))];
        }
        this._pt = pourPt; this._pt_t = t;
        this._trail.push(pourPt); if (this._trail.length > 14) this._trail.shift();
      } else if (this._pt !== null && t - this._pt_t > 0.5) this._pt = null;

      const osc = this._osc.window(), amp = osc.amplitude / Math.max(r, 1), freq = osc.frequency;
      const phase = this._fill < 0.05 ? "integrate" : this._fill < 0.55 ? "bloom" : "finish", target = this._target(phase);
      let aimErr = null;
      if (this._pt !== null) aimErr = Math.hypot(this._pt[0] - target[0], this._pt[1] - target[1]) / Math.max(r, 1);
      const [primary, warn, secondary] = this._cues(phase, rate, osc, amp, aimErr);
      const session = this.guide.wiggle ? this._osc.session() : null;
      const rec = { t, phase, fill: this._fill, flow: this._flow, rate, pour_point: this._pt ? [this._pt[0], this._pt[1]] : null, wiggle_amp: amp, wiggle_freq: freq,
        aim_err: aimErr, primary_text: primary, warn, secondary_text: secondary, wiggle_steady: session ? session.steadiness : null, wiggle_leaves: session ? session.reversals : 0 };
      this._frames.push(rec);
      if (this._frames.length > 10000) this._frames.shift();
      // the sharpest of the last 24 frames reads the final score (a monotonic queue, as _FinalWindow)
      const sharp = CV.sharpness(gray, w, h), q = this._finals;
      this._seq++;
      while (q.length && q[0][0] <= this._seq - 24) q.shift();
      while (q.length && q[q.length - 1][1] < sharp) q.pop();
      q.push([this._seq, sharp, t]);
      this.snap = { kind: "pour", w, h, cup: cup.slice(), target, trail: this._trail.map((p) => p.slice()), rec, design: this.design, wiggle: this.guide.wiggle, target_hz: this.target_hz, ghost: this.guide.ghost };
      return rec;
    }
    /** time of the sharpest of the last frames (the end-of-pour frame to grade), or null */
    finalFrameTime() { return this._finals.length ? this._finals[0][2] : null; }

    _heldCue(cue) {
      if (cue === this._cue_pending) this._cue_count++;
      else { this._cue_pending = cue; this._cue_count = 1; }
      if (this._cue_count >= CUE_HOLD_FRAMES) this._cue_shown = cue || "";
      return this._cue_shown;
    }
    _cues(phase, rate, osc, amp, aimErr) {
      const g = this.guide, pouring = this._flow >= FLOW_POURING;
      let warn = false, secondary = "", primary;
      if (phase === "integrate") {
        primary = "INTEGRATE - THIN STEADY STREAM, ~5 CM HIGH";
        if (pouring && this._flow > FLOW_TOO_HOT) { primary = "EASE OFF - GENTLE STREAM WHILE FILLING"; warn = true; }
      } else if (phase === "bloom") {
        const [lo, hi] = g.bloom_rate;
        primary = g.bloom_text;
        if (pouring && rate !== null) {
          if (rate < lo) { primary = "POUR FASTER - OPEN THE FLOW"; warn = true; }
          else if (rate > hi) { primary = "SLOW DOWN - EASE THE FLOW"; warn = true; }
          else primary = "GOOD FLOW - KEEP IT UP";
        }
        if (g.wiggle && pouring) {
          const scaled = O.makeOsc({ amplitude: amp, frequency: osc.frequency, cycles: osc.cycles, reversals: osc.reversals, periods: osc.periods, period_cv: osc.period_cv,
            steadiness: osc.steadiness, n: osc.n, method: osc.method });
          secondary = this._heldCue(O.wiggleCue(scaled, this.target_hz, WIGGLE_MIN, WIGGLE_MAX));
        } else if (!g.wiggle && pouring && amp > STEADY_MAX) secondary = "HOLD STEADY - NO WIGGLE HERE";
      } else primary = g.finish_text;
      if (pouring && aimErr !== null && aimErr > AIM_TOL) { if (!secondary) secondary = "AIM AT THE MARKER"; }
      return [primary, warn, secondary];
    }

    // ───────────── session ─────────────
    sessionReport() {
      const n = this._frames.length;
      if (this._report_cache && this._report_cache[0] === n) return this._report_cache[1];
      const frames = this._frames.slice(), rep = this._buildReport(frames, frames.length ? frames[frames.length - 1].t : 0.0);
      if (!frames.length) rep.tips = [];
      this._report_cache = [n, rep];
      return rep;
    }
    _buildReport(frames, duration) {
      let summary = null;
      if (this.guide.wiggle) {
        const s = this._osc.session();
        if (O.measured(s)) {
          const r = this._cups.cup ? this._cups.cup[2] : 1, d = O.asDict(s), rr = Math.max(r, 1);
          d.amplitude = O.rnd(s.amplitude / rr, 4); d.drift = O.rnd(s.drift / rr, 4);
          d.extremes = d.extremes.map((e) => [e[0], O.rnd(e[1] / rr, 4)]);
          d.target_hz = this.target_hz; d.verdict = O.rateVerdict(s.frequency, this.target_hz); d.label = O.steadinessLabel(s.steadiness);
          summary = d;
        }
      }
      return { design: this.design, duration, frames, events: PourVideoCoach.buildEvents(frames), tips: this._buildTips(frames), final_scores: null,
        warnings: this._warnings.slice(), wiggle_summary: summary, target_hz: this.target_hz };
    }
    static buildEvents(frames) {
      const fmt = (sec) => Math.trunc(sec / 60) + ":" + String(Math.trunc(sec % 60)).padStart(2, "0");
      const events = []; let cur = null, start = 0.0, lastT = 0.0;
      for (const rec of frames) {
        const issue = rec.warn ? rec.primary_text : (rec.secondary_text || null);
        if (issue !== cur) {
          if (cur && lastT - start >= 0.6) events.push(fmt(start) + "-" + fmt(lastT) + "  " + cur);
          cur = issue; start = rec.t;
        }
        lastT = rec.t;
      }
      if (cur && lastT - start >= 0.6) events.push(fmt(start) + "-" + fmt(lastT) + "  " + cur);
      return events;
    }
    _buildTips(frames) {
      const g = this.guide, tips = [], bloom = frames.filter((f) => f.phase === "bloom" && f.flow >= FLOW_POURING), rated = bloom.filter((f) => f.rate !== null);
      if (rated.length) {
        const [lo, hi] = g.bloom_rate, slow = rated.filter((f) => f.rate < lo).length / rated.length, fast = rated.filter((f) => f.rate > hi).length / rated.length;
        if (slow > 0.4) tips.push("Most of your bloom was under-poured. Commit to the flood: drop the spout to the surface, open the flow, and keep the cup tilted so the foam floats instead of sinking.");
        if (fast > 0.3) tips.push("You flooded too hard for stretches of the bloom — the pattern washes out. Ease the tilt of the pitcher; control flow with pitcher angle, not wrist height.");
      }
      if (g.wiggle && bloom.length) {
        const amps = bloom.filter((f) => f.wiggle_amp > 0).map((f) => f.wiggle_amp);
        if (amps.length && O.mean(amps) < WIGGLE_MIN) {
          tips.push("Your oscillation was too subtle to stack leaves. Drill the wrist wiggle away from the machine: ~1 cm side-to-side at about " + pyFixed(this.target_hz || DEFAULT_WIGGLE_HZ, 0) + " Hz, from the wrist — the arm only drifts backward.");
        }
        const s = this._osc.session();
        if (O.measured(s) && s.method === "turning-points") {
          const verdict = O.rateVerdict(s.frequency, this.target_hz);
          if (verdict === "slow") tips.push("You averaged " + pyFixed(s.frequency, 1) + " Hz; this design wants about " + pyFixed(this.target_hz, 1) + " — a quicker, smaller wrist flick stacks more leaves in the same drift.");
          else if (verdict === "fast") tips.push("You averaged " + pyFixed(s.frequency, 1) + " Hz against a target of " + pyFixed(this.target_hz, 1) + " — slow the wrist so each leaf has time to print.");
          if (s.steadiness !== null && s.steadiness < 60) tips.push("Your wiggle rate wandered (rhythm " + pyFixed(s.steadiness, 0) + "/100, " + O.steadinessLabel(s.steadiness) + "). Count one leaf per beat — the Spout Trainer's wiggle lab has a metronome for it.");
        }
      }
      if (!g.wiggle) {
        const amps = bloom.filter((f) => f.wiggle_amp > 0).map((f) => f.wiggle_amp);
        if (amps.length && O.mean(amps) > STEADY_MAX) tips.push("The " + this.design + " needs a stationary spout, but your pour point oscillated. Anchor your elbow against your side and let the cup hand do the levelling.");
      }
      const errs = frames.filter((f) => f.aim_err !== null && f.flow >= FLOW_POURING).map((f) => f.aim_err);
      if (errs.length && O.mean(errs) > 0.3) tips.push("Your pour point drifted well off the target zone. Before pouring, pick the landing spot and keep your eyes on it — steer with small wrist corrections, not the whole arm.");
      if (!tips.length) tips.push("Clean session — flow, aim and rhythm all tracked inside the target bands. Chase consistency now: same cup, same dose, ten pours in a row.");
      return tips;
    }
  }

  // ───────────────────────── HUD drawing (Canvas 2D) ─────────────────────────
  const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  function banner(ctx, w, s, text, colour, sub) {
    ctx.fillStyle = colour; ctx.fillRect(0, 0, w, 34 * s);
    ctx.fillStyle = C.WHITE; ctx.font = "600 " + 15 * s + "px " + FONT; ctx.textBaseline = "alphabetic";
    ctx.fillText(text, 10 * s, 24 * s, w - 20 * s);
    if (sub) {
      ctx.fillStyle = C.SUB_BG; ctx.fillRect(0, 34 * s, w, 24 * s);
      ctx.fillStyle = C.SUB_FG; ctx.font = 12 * s + "px " + FONT; ctx.fillText(sub.slice(0, 90), 10 * s, 51 * s, w - 20 * s);
    }
  }
  function bottomBar(ctx, w, h, s, label, frac, barColour) {
    ctx.fillStyle = C.BAR_BG; ctx.fillRect(0, h - 28 * s, w, 28 * s);
    ctx.fillStyle = "rgb(220,220,220)"; ctx.font = 12 * s + "px " + FONT; ctx.fillText(label, 10 * s, h - 9 * s, w - 175 * s);
    const x0 = w - 150 * s, x1 = w - 10 * s;
    ctx.strokeStyle = "rgb(90,90,90)"; ctx.lineWidth = 1; ctx.strokeRect(x0, h - 20 * s, x1 - x0, 10 * s);
    ctx.fillStyle = barColour; ctx.fillRect(x0, h - 20 * s, (x1 - x0) * Math.min(Math.max(frac, 0), 1), 10 * s);
  }
  function dot(ctx, x, y, rad, fill, stroke, lw) {
    ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); }
  }
  function polyline(ctx, pts, colour, lw) {
    ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.strokeStyle = colour; ctx.lineWidth = lw; ctx.lineJoin = "round"; ctx.stroke();
  }
  function drawPaths(ctx, paths, colour, lw, dotR) {
    paths.forEach((pts) => { if (pts.length === 1) dot(ctx, pts[0][0], pts[0][1], dotR, null, colour, lw); else if (pts.length > 1) polyline(ctx, pts, colour, lw); });
  }
  function drawPoint(ctx, p, r) { dot(ctx, p[0], p[1], r, C.WHITE); dot(ctx, p[0], p[1], r + 1, null, "rgb(30,30,30)", 1); }
  function drawTrail(ctx, trail) { if (trail.length >= 2) polyline(ctx, trail, C.WHITE, 1); }
  function arrow(ctx, a, b, colour, lw) {
    const ang = Math.atan2(b[1] - a[1], b[0] - a[0]), len = Math.hypot(b[0] - a[0], b[1] - a[1]), tip = Math.max(len * 0.25, 6);
    polyline(ctx, [a, b], colour, lw);
    ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[0] - tip * Math.cos(ang - 0.45), b[1] - tip * Math.sin(ang - 0.45)); ctx.lineTo(b[0] - tip * Math.cos(ang + 0.45), b[1] - tip * Math.sin(ang + 0.45));
    ctx.closePath(); ctx.fillStyle = colour; ctx.fill();
  }
  /** the pour coach HUD for a snapshot, over whatever is already on the canvas (a w x h frame) */
  function drawPourHud(ctx, sn) {
    const { w, h, cup, target, rec } = sn, r = cup[2], s = w / 640;
    ctx.save();
    ctx.globalAlpha = 0.5;
    drawPaths(ctx, sn.ghost.map((p) => p.map((u) => cupPx(cup, u))), C.GHOST, 2 * s, Math.max(Math.trunc(r * 0.13), 4));
    ctx.globalAlpha = 1;
    dot(ctx, cup[0], cup[1], r, null, C.WHITE, 1);
    ctx.strokeStyle = C.TARGET; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(target[0] - 9, target[1]); ctx.lineTo(target[0] + 9, target[1]); ctx.moveTo(target[0], target[1] - 9); ctx.lineTo(target[0], target[1] + 9); ctx.stroke();
    dot(ctx, target[0], target[1], 9, null, C.TARGET, 1);
    drawTrail(ctx, sn.trail);
    if (rec.pour_point) {
      drawPoint(ctx, rec.pour_point, 5);
      if (rec.aim_err !== null && rec.aim_err > AIM_TOL) arrow(ctx, rec.pour_point, target, C.AMBER, 2);
    }
    banner(ctx, w, s, rec.primary_text, rec.warn ? C.AMBER : (rec.primary_text.indexOf("GOOD") === 0 ? C.GREEN : C.INFO), rec.secondary_text || null);
    let label = sn.design + "  |  " + rec.phase.toUpperCase() + "  |  fill " + Math.round(rec.fill * 100) + "%";
    if (sn.wiggle && rec.wiggle_amp > 0) {
      label += "  |  wiggle " + pyFixed(rec.wiggle_amp, 2) + "R @ " + pyFixed(rec.wiggle_freq, 1) + "Hz";
      if (sn.target_hz) label += " (aim " + pyFixed(sn.target_hz, 1) + ")";
      if (rec.wiggle_steady !== null) label += "  rhythm " + pyFixed(rec.wiggle_steady, 0);
    }
    bottomBar(ctx, w, h, s, label, rec.fill, C.GREEN);
    ctx.restore();
  }
  /** draw a processed frame ({w,h,rgb}) onto a canvas context at 1:1 */
  function putFrame(ctx, f) {
    const im = ctx.createImageData(f.w, f.h), d = im.data;
    for (let i = 0, j = 0, n = f.w * f.h; i < n; i++, j += 3) { d[i * 4] = f.rgb[j]; d[i * 4 + 1] = f.rgb[j + 1]; d[i * 4 + 2] = f.rgb[j + 2]; d[i * 4 + 3] = 255; }
    ctx.putImageData(im, 0, 0);
  }

  const core = { PROCESS_WIDTH, SAMPLE_FPS, C, FONT, downscale, downscaleSize, findCup, fallbackCup, CupTracker, cupPx, percentile, banner, bottomBar, dot, polyline, drawPaths, drawPoint, drawTrail, arrow, putFrame };
  const LV = root.LeoVideo = root.LeoVideo || {};
  Object.assign(LV, { core, GUIDES, VIDEO_DESIGNS, PourVideoCoach, drawPourHud, routeWiggleHz, DEFAULT_WIGGLE_HZ, constants: { FLOW_POURING, AIM_TOL, WIGGLE_MIN, WIGGLE_MAX, STEADY_MAX } });
  if (typeof module !== "undefined" && module.exports) module.exports = LV;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
