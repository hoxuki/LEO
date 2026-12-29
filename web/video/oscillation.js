/* oscillation.js — port of latte_coach/oscillation.py (window.LeoOsc): the one turning-point wiggle analyser.
 * analyzeOscillation (a finished trace), OscillationTracker (streaming, for a camera), rateVerdict / wiggleCue / steadinessLabel. */
(function (root) {
  "use strict";
  const HYST = 0.30, MIN_PERIODS_FOR_CV = 3, MIN_SAMPLES_PER_CYCLE = 4.0, CV_CLEAN = 0.03, CV_SPAN = 0.35;
  const RATE_SLOW = 0.75, RATE_FAST = 1.35, MIN_HALF_PERIOD = 1.0 / 12.0, MIN_SWING_FRACTION = 0.8;

  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const std = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) * (v - m), 0) / a.length); };
  const median = (a) => { const s = a.slice().sort((x, y) => x - y), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  /** Python round(x, nd) for the report dicts */
  const rnd = (x, nd) => Number(pyFixed(x, nd));
  /** Python's f"{x:.{d}f}": round half to even on exact ties (JS toFixed rounds those up) */
  function pyFixed(x, d) {
    const s = Math.abs(x).toFixed(30), dot = s.indexOf("."), tail = s.slice(dot + 1 + d);
    if (/^50*$/.test(tail)) {
      const head = s.slice(0, dot + 1 + d).replace(/\.$/, "");
      if (+head[head.length - 1] % 2 === 0) return (x < 0 ? "-" : "") + head;
    }
    return x.toFixed(d);
  }
  /** np.polyfit(t, x, 1) -> [slope, intercept] */
  function polyfit1(t, x) {
    const n = t.length, mt = mean(t), mx = mean(x);
    let sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) { sxx += (t[i] - mt) * (t[i] - mt); sxy += (t[i] - mt) * (x[i] - mx); }
    const slope = sxy / sxx;
    return [slope, mx - slope * mt];
  }

  function makeOsc(o) {
    return Object.assign({ amplitude: 0, frequency: 0, cycles: 0, reversals: 0, periods: [], period_cv: null, steadiness: null, amp_cv: null, drift: 0, span: 0,
      n: 0, samples_per_cycle: 0, method: "none", extremes: [] }, o);
  }
  const measured = (o) => o.n > 0 && o.frequency > 0;
  const EMPTY = makeOsc({});

  function asDict(o) {
    return { amplitude: rnd(o.amplitude, 4), frequency: rnd(o.frequency, 3), cycles: rnd(o.cycles, 2), reversals: o.reversals, periods: o.periods.map((p) => rnd(p, 3)),
      period_cv: o.period_cv == null ? null : rnd(o.period_cv, 3), steadiness: o.steadiness == null ? null : rnd(o.steadiness, 1),
      amp_cv: o.amp_cv == null ? null : rnd(o.amp_cv, 3), drift: rnd(o.drift, 4), span: rnd(o.span, 3), n: o.n, samples_per_cycle: rnd(o.samples_per_cycle, 2),
      method: o.method, extremes: o.extremes.map((e) => [rnd(e[0], 3), rnd(e[1], 4)]) };
  }

  function refineExtreme(before, ext, after, kind) {
    const [t0, v0] = before, [t1, v1] = ext, [t2, v2] = after, denom = v0 - 2.0 * v1 + v2;
    if (Math.abs(denom) < 1e-12 || (kind > 0 && denom > 0) || (kind < 0 && denom < 0)) return t1;
    const dt = 0.5 * (t2 - t0);
    if (dt <= 0) return t1;
    const delta = 0.5 * (v0 - v2) / denom * dt;
    return t1 + Math.min(Math.max(delta, -0.5 * dt), 0.5 * dt);
  }

  /** Incremental peak/trough detector with hysteresis (oscillation.Reversals) */
  class Reversals {
    constructor(hysteresis) {
      this.h = Math.max(+hysteresis, 1e-9); this.dir = 0; this.ext_v = 0; this.ext_t = 0; this.extremes = []; this.first_is_sample = false;
      this._maxv = -Infinity; this._tmax = 0; this._minv = Infinity; this._tmin = 0; this._hist = []; this._n = 0;
    }
    _confirm(tExt, vExt, kind) {
      let before = null, after = null;
      const hist = this._hist;
      for (let i = 0; i < hist.length; i++) {
        if (hist[i][0] === tExt) { if (i > 0) before = hist[i - 1]; if (i + 1 < hist.length) after = hist[i + 1]; break; }
      }
      const tRef = before && after ? refineExtreme(before, [tExt, vExt], after, kind) : tExt;
      const p = [tRef, vExt];
      this.extremes.push(p);
      return p;
    }
    push(t, x) {
      this._hist.push([t, x]); if (this._hist.length > 48) this._hist.shift();
      this._n++;
      if (this.dir === 0) {
        if (x > this._maxv) { this._maxv = x; this._tmax = t; }
        if (x < this._minv) { this._minv = x; this._tmin = t; }
        if (this._maxv - x >= this.h) {
          this.first_is_sample = this._tmax === this._hist[0][0] && this._n <= 48;
          this.dir = -1; this.ext_v = x; this.ext_t = t;
          return this._confirm(this._tmax, this._maxv, 1);
        }
        if (x - this._minv >= this.h) {
          this.first_is_sample = this._tmin === this._hist[0][0] && this._n <= 48;
          this.dir = 1; this.ext_v = x; this.ext_t = t;
          return this._confirm(this._tmin, this._minv, -1);
        }
        return null;
      }
      if (this.dir > 0) {
        if (x >= this.ext_v) { this.ext_v = x; this.ext_t = t; }
        else if (this.ext_v - x >= this.h) {
          const te = this.ext_t, ve = this.ext_v;
          this.dir = -1; this.ext_v = x; this.ext_t = t;
          return this._confirm(te, ve, 1);
        }
        return null;
      }
      if (x <= this.ext_v) { this.ext_v = x; this.ext_t = t; }
      else if (x - this.ext_v >= this.h) {
        const te = this.ext_t, ve = this.ext_v;
        this.dir = 1; this.ext_v = x; this.ext_t = t;
        return this._confirm(te, ve, -1);
      }
      return null;
    }
  }

  function pruneExtremes(extremes, amplitude, minGap) {
    minGap = minGap == null ? MIN_HALF_PERIOD : minGap;
    const ext = extremes.slice(), minSwing = MIN_SWING_FRACTION * amplitude;
    let changed = true;
    while (changed && ext.length >= 3) {
      changed = false;
      for (let k = 1; k < ext.length; k++) {
        const gap = ext[k][0] - ext[k - 1][0], swing = Math.abs(ext[k][1] - ext[k - 1][1]);
        if (gap < minGap || swing < minSwing) { ext.splice(k - 1, 2); changed = true; break; }
      }
    }
    return ext;
  }

  const steadinessFromCv = (cv) => (cv == null ? null : 100.0 * Math.min(Math.max(1.0 - (cv - CV_CLEAN) / CV_SPAN, 0.0), 1.0));
  function robustCv(values) {
    if (values.length < MIN_PERIODS_FOR_CV) return null;
    const med = median(values);
    if (med <= 0) return null;
    return 1.4826 * median(values.map((v) => Math.abs(v - med))) / med;
  }

  function summarise(extremes, amplitude, span, n, drift, fallbackHz, dropFirstPeriod) {
    const ext = pruneExtremes(extremes, amplitude), reversals = ext.length, periods = [], halfAmps = [];
    for (let k = 1; k < reversals; k++) halfAmps.push(Math.abs(ext[k][1] - ext[k - 1][1]) / 2.0);
    for (let k = 2; k < reversals; k++) { const p = ext[k][0] - ext[k - 2][0]; if (p > 1e-6) periods.push(p); }
    if (dropFirstPeriod && periods.length) periods.shift();
    let frequency, method;
    if (periods.length) { frequency = 1.0 / median(periods); method = "turning-points"; }
    else { frequency = fallbackHz; method = fallbackHz > 0 ? "crossings" : "none"; }
    const cycles = reversals >= 2 ? (reversals - 1) / 2.0 : 0.0;
    const spc = (span > 0 && frequency > 0 && n > 1) ? ((n - 1) / span) / frequency : 0.0;
    let periodCv = null, steadiness = null, ampCv = null;
    if (periods.length >= MIN_PERIODS_FOR_CV && spc >= MIN_SAMPLES_PER_CYCLE) {
      const mp = mean(periods);
      periodCv = mp > 0 ? std(periods) / mp : null;
      steadiness = steadinessFromCv(robustCv(periods));
    }
    if (halfAmps.length >= MIN_PERIODS_FOR_CV) { const ma = mean(halfAmps); ampCv = ma > 0 ? std(halfAmps) / ma : null; }
    return makeOsc({ amplitude, frequency, cycles, reversals, periods, period_cv: periodCv, steadiness, amp_cv: ampCv, drift, span, n, samples_per_cycle: spc, method, extremes: ext });
  }

  /** full analysis of a 1-D trace (oscillation.analyze_oscillation) */
  function analyzeOscillation(ts, xs, minPoints, minSpan, hysteresis) {
    minPoints = minPoints == null ? 8 : minPoints; minSpan = minSpan == null ? 0.6 : minSpan;
    if (ts.length < minPoints || ts.length !== xs.length) return EMPTY;
    const span = ts[ts.length - 1] - ts[0];
    if (span < minSpan) return EMPTY;
    const [slope, intercept] = polyfit1(ts, xs), resid = xs.map((x, i) => x - (slope * ts[i] + intercept));
    const amplitude = std(resid) * Math.sqrt(2.0);
    const neg = (v) => v < 0 || Object.is(v, -0);
    let crossings = 0;
    for (let i = 1; i < resid.length; i++) if (neg(resid[i]) !== neg(resid[i - 1])) crossings++;
    const fallbackHz = crossings / (2.0 * span), h = hysteresis != null ? hysteresis : HYST * amplitude, det = new Reversals(Math.max(h, 1e-6));
    for (let i = 0; i < ts.length; i++) det.push(ts[i], resid[i]);
    return summarise(det.extremes, amplitude, span, ts.length, slope, fallbackHz, det.first_is_sample);
  }

  /** streaming tracker for a live feed (oscillation.OscillationTracker) */
  class OscillationTracker {
    constructor(windowS, highpassS, floor, powerS, readEvery) {
      this.window_s = windowS == null ? 1.4 : windowS; this.highpass_s = highpassS == null ? 0.6 : highpassS; this.power_s = powerS == null ? 1.5 : powerS;
      this.floor = floor || 0; this.read_every = Math.max(Math.trunc(readEvery == null ? 3 : readEvery), 1);
      this.reset();
    }
    reset() {
      this._samples = []; this._ema = null; this._ema_t = 0; this._power = null; this._det = null; this._n = 0; this.first_t = null; this.last_t = null;
      this._x0 = null; this._last_x = null; this._win_cache = null;
    }
    get amplitude() { return this._power ? Math.sqrt(2.0 * this._power) : 0.0; }
    push(t, x) {
      if (this.first_t === null) { this.first_t = t; this._x0 = x; }
      this.last_t = t; this._last_x = x; this._n++;
      this._samples.push([t, x]);
      while (this._samples.length && t - this._samples[0][0] > this.window_s) this._samples.shift();
      let dt;
      if (this._ema === null) { this._ema = x; this._ema_t = t; dt = 0.0; }
      else {
        dt = Math.max(t - this._ema_t, 0.0);
        this._ema += (1.0 - Math.exp(-dt / Math.max(this.highpass_s, 1e-3))) * (x - this._ema);
        this._ema_t = t;
      }
      const resid = x - this._ema;
      if (this._power === null) this._power = resid * resid;
      else { const a = 1.0 - Math.exp(-dt / Math.max(this.power_s, 1e-3)); this._power += a * (resid * resid - this._power); }
      const amp = this.amplitude;
      if (amp < this.floor) return;
      const h = Math.max(HYST * amp, this.floor * HYST, 1e-6);
      if (this._det === null) {
        this._det = new Reversals(h);
        for (const [tt, xx] of this._samples) this._det.push(tt, xx - this._ema);
        return;
      }
      this._det.h = h;
      this._det.push(t, resid);
    }
    window(t, windowS) {
      if (!this._samples.length) return EMPTY;
      if (windowS == null && t == null && this._win_cache !== null && this._n - this._win_cache[0] < this.read_every) return this._win_cache[1];
      t = t == null ? this.last_t : t;
      const w = windowS == null ? this.window_s : windowS, pts = this._samples.filter((p) => p[0] >= t - w);
      let osc = analyzeOscillation(pts.map((p) => p[0]), pts.map((p) => p[1]), 6, Math.min(0.5, w * 0.4));
      if (osc.amplitude < this.floor) osc = makeOsc({ amplitude: osc.amplitude, n: osc.n, span: osc.span });
      if (windowS == null) this._win_cache = [this._n, osc];
      return osc;
    }
    session() {
      if (this._det === null || this.first_t === null || this.last_t === null) return EMPTY;
      const span = this.last_t - this.first_t, drift = span > 0 ? ((this._last_x || 0.0) - (this._x0 || 0.0)) / span : 0.0;
      return summarise(this._det.extremes, this.amplitude, span, this._n, drift, 0.0, this._det.first_is_sample);
    }
  }

  function rateVerdict(hz, target) {
    if (!target || target <= 0 || !hz || hz <= 0) return null;
    const ratio = hz / target;
    return ratio < RATE_SLOW ? "slow" : ratio > RATE_FAST ? "fast" : "ok";
  }
  function wiggleCue(osc, targetHz, ampMin, ampMax, steadinessMin) {
    steadinessMin = steadinessMin == null ? 45.0 : steadinessMin;
    if (!measured(osc)) return null;
    if (osc.amplitude < ampMin) return "WIGGLE HARDER <->";
    if (osc.amplitude > ampMax) return "SMALLER WIGGLE - WRIST ONLY";
    if (osc.method !== "turning-points") return null;
    const v = rateVerdict(osc.frequency, targetHz);
    if (v === "slow") return "WIGGLE FASTER - AIM " + pyFixed(targetHz, 1) + " HZ";
    if (v === "fast") return "WIGGLE SLOWER - AIM " + pyFixed(targetHz, 1) + " HZ";
    if (osc.steadiness != null && osc.steadiness < steadinessMin) return "KEEP THE RHYTHM EVEN";
    return null;
  }
  const steadinessLabel = (s) => (s == null ? "not enough cycles" : s >= 80 ? "metronome" : s >= 60 ? "steady" : s >= 40 ? "uneven" : "erratic");
  const targetHzFor = (osc, seconds, tempo) => (seconds <= 0 ? 0 : osc * (tempo == null ? 1 : tempo) / seconds);

  root.LeoOsc = { makeOsc, measured, asDict, Reversals, analyzeOscillation, OscillationTracker, rateVerdict, wiggleCue, steadinessLabel, targetHzFor, polyfit1, mean, std, median, rnd, pyFixed, EMPTY };
  if (typeof module !== "undefined" && module.exports) module.exports = root.LeoOsc;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
