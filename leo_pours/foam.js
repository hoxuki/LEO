/*
 * foam.js — LeoFoam: milk on coffee, seen from above. The pour simulator behind Free pour and Trace
 * (plain JavaScript: no modules, no build step, no dependencies).
 *
 * The liquid's surface is the unit disc: x right, y down, the jug and you at +y, the far rim at -y.
 * Two grids move together:
 *   flow (96 x 96)  the current: it carries itself along, dies away, cannot cross the wall, and is thick
 *                   and slow to yield where there is foam (_flow)
 *   milk (n x n)    where the white is, carried by that current without smearing (_carry), and on a third
 *                   of its cells the grain: the milky-brown mix, and which bit of crema sits where (_grain)
 *
 * What the stream does depends on its height:
 *   low   it floats. It makes `rise` R² of white a second, which pushes everything else outward by exactly
 *         its own area, and it shoves the surface away from the jug (`jet`): that, and not the hand, is what
 *         folds a wiggle into leaves. Foam pools under a spout that stands still and cushions the shove, so a
 *         still pour blooms round. For the first `ring` seconds a new drop brings up brown coffee with its
 *         splash: the line between a tulip's layers.
 *   high  it dives. It pulls the surface under (`dive`) and draws a band of it along (`drag_high`): the cut, and what pulls a
 *         round blob out into a heart's point.
 *
 *   var foam = new LeoFoam(384);              // milk cells across the cup; LeoFoam.fit() measures what the device can take
 *   foam.step(dt, spout, q, phi)              // seconds; [x, y] or null; flow 0..1; how much floats: 1 low .. 0 high
 *   foam.stepRoute(step, progress, dt, down)  // the same, driven by a route step (spout.py's route_json)
 *   LeoFoam.ease(step)                        // the step at a speed a hand on a screen can follow
 *   foam.draw(ctx, cx, cy, R, rotationRad)    // into a cup of radius R px
 *   foam.small(k), foam.coverage(), foam.flowActive, foam.flowSpeed(), foam.save(), foam.load(state), foam.reset()
 *   foam.foam (Float32Array n*n, row = y, 0..1), foam.ax (the grid's axis), foam.t, foam.poured (R² of white)
 */
(function (global) {
  "use strict";

  var DEFAULTS = {
    rise: 0.22,                          // R²/s of white from a low, fully open stream
    ring: 0.18,                          // s: how long the splash of a new drop brings up brown
    dive: 0.20,                          // R²/s of surface a high, fully open stream pulls under
    jet: 2.3,                            // R/s: a low, fully open stream's shove away from the jug
    cushion: 0.85, pool_t: 0.7, pool_r: 0.1,       // a still spout loses this much of the shove, after this long; gone again after moving this far
    drag: 1.0, drag_high: 0.5,           // how much of the spout's own motion the surface takes on, low and high
    grip: 14, grip_high: 40,             // 1/s: how fast it does
    reach: 0.05, reach_q: 0.02, reach_high: 0.1, max_push: 3.5,     // R, R per unit of flow, R, R/s
    damp: 1.5, damp_foam: 3.0,           // 1/s: how fast a current dies in coffee, in foam
    visc: 0.001, visc_foam: 0.3,         // R²/s: how thick coffee and foam are
    hold: 1.0,                           // R/s²: foam keeps its shape below this push
    slice: 0.9, slice_r: 0.09,           // how much of the foam's thickness a high stream takes away, and how near (R)
    longest: 1 / 30                      // s: a longer frame is worked out in several steps
  };
  var FLOW_Q = { THIN: 0.35, OPEN: 1.0, PUSH: 0.85, PULSE: 0.7, STOP: 0.0 };
  var HEIGHT_PHI = { HIGH: 0.04, LOW: 1.0, LIFT: 0.0 };
  var BREAKS = { stop: true, lift: true };
  var EXTENT = 1.08, FLOW_N = 96, THICKEN = 8, PRESS = 14, OVER = 1.7;       // half the grids' width in R; flow cells; solver sweeps
  var SHORTEST = 1 / 75, JUMP = 0.25, NEAR = 0.16, QUIET = 2e-3;
  var TAU = 2 * Math.PI;

  /** A square grid over the cup: its axis, its spacing, and for each row the first and last cell inside (never on the grid's edge). */
  function grid(n) {
    var g = { n: n, h: 2 * EXTENT / (n - 1), ax: new Float32Array(n), a: new Int32Array(n), b: new Int32Array(n), cells: 0 }, i, j;
    for (i = 0; i < n; i++) g.ax[i] = -EXTENT + i * g.h;
    for (j = 0; j < n; j++) {
      g.a[j] = n; g.b[j] = -1;
      for (i = 0; i < n; i++) if (g.ax[i] * g.ax[i] + g.ax[j] * g.ax[j] <= 1) { if (i < g.a[j]) g.a[j] = i; g.b[j] = i; g.cells++; }
    }
    return g;
  }
  /** Where a finer grid's cells fall on the flow grid: whole cell and fraction, the same for rows and columns. */
  function onFlow(g) {
    var k = (FLOW_N - 1) / (g.n - 1), i; g.i = new Int32Array(g.n); g.f = new Float32Array(g.n);
    for (i = 0; i < g.n; i++) { g.i[i] = Math.min(i * k | 0, FLOW_N - 2); g.f[i] = i * k - g.i[i]; }
    return g;
  }
  function has(o, k) { return o != null && Object.prototype.hasOwnProperty.call(o, k); }
  function unit(v) { v = +v; return v > 0 ? (v < 1 ? v : 1) : 0; }           // NaN is 0

  function LeoFoam(n, opts) {
    n = Math.max(48, Math.round(+n || 256));
    var M = FLOW_N * FLOW_N, k, F = function (N) { return new Float32Array(N); };
    this.cfg = {}; for (k in DEFAULTS) this.cfg[k] = has(opts, k) ? +opts[k] : DEFAULTS[k];
    this.n = n;
    this.milk = onFlow(grid(n)); this.ax = this.milk.ax;
    this.fine = onFlow(grid(Math.max(48, Math.round(n / 3)))); this.flow = grid(FLOW_N);
    this.foam = F(n * n); this._foam = F(n * n);
    k = this.fine.n * this.fine.n;
    this.mix = F(k); this.ox = F(k); this.oy = F(k); this._mix = F(k); this._ox = F(k); this._oy = F(k);
    ["u", "v", "p", "_u", "_v", "_w", "_al", "_be", "_bx", "_by", "_dx", "_dy", "_inv"].forEach(function (f) { this[f] = F(M); }, this);
    var g = this.flow, i, j, q, In = this._in = new Uint8Array(M);
    for (j = 0; j < FLOW_N; j++) for (i = g.a[j]; i <= g.b[j]; i++) In[j * FLOW_N + i] = 1;
    for (q = FLOW_N; q < M - FLOW_N; q++) if (In[q]) this._inv[q] = 1 / Math.max(1, In[q - 1] + In[q + 1] + In[q - FLOW_N] + In[q + FLOW_N]);
    this.reset();
  }
  LeoFoam.DEFAULTS = DEFAULTS; LeoFoam.FLOW_Q = FLOW_Q; LeoFoam.HEIGHT_PHI = HEIGHT_PHI;

  LeoFoam.prototype.reset = function () {
    var g = this.fine, i, j, q;
    ["foam", "mix", "u", "v", "p"].forEach(function (f) { this[f].fill(0); }, this);
    for (j = 0, q = 0; j < g.n; j++) for (i = 0; i < g.n; i++, q++) { this.ox[q] = g.ax[i]; this.oy[q] = g.ax[j]; }
    this.t = 0; this.poured = 0; this.speed = 0; this.flowActive = false;
    this._prev = null; this._wait = 0; this._pool = 0; this._drop = 0; this._lastQ = 0; this._q = 0;
    return this;
  };
  // a cup put aside, to go on with later: every field, and everything a step remembers
  var FIELDS = ["foam", "mix", "ox", "oy", "u", "v", "p"], REST = ["t", "poured", "speed", "flowActive", "_prev", "_wait", "_pool", "_drop", "_lastQ", "_q"];
  LeoFoam.prototype.save = function () { var s = {}; FIELDS.forEach(function (f) { s[f] = this[f].slice(); }, this); REST.forEach(function (f) { s[f] = this[f]; }, this); return s; };
  LeoFoam.prototype.load = function (s) { FIELDS.forEach(function (f) { this[f].set(s[f]); }, this); REST.forEach(function (f) { this[f] = s[f]; }, this); return this; };

  // ───────────────────────────────────────────────────────────── route helpers
  LeoFoam.isBreak = function (step) { return !!(step && BREAKS[step.primitive]); };
  /** [flow, how much floats] a route step asks for; an unknown word is a half-open, low stream. */
  LeoFoam.stepFlow = function (step) {
    return [step && has(FLOW_Q, step.flow) ? FLOW_Q[step.flow] : 0.5, step && has(HEIGHT_PHI, step.height) ? HEIGHT_PHI[step.height] : 1.0];
  };
  var CUM = new WeakMap();               // arc lengths per path array
  function lengths(path) {
    var c = CUM.get(path), k; if (c && c.length === path.length) return c;
    c = new Float64Array(path.length);
    for (k = 1; k < path.length; k++) { var dx = path[k][0] - path[k - 1][0], dy = path[k][1] - path[k - 1][1]; c[k] = c[k - 1] + Math.sqrt(dx * dx + dy * dy); }
    CUM.set(path, c); return c;
  }
  /** Where the spout is at progress p of a step, at a constant speed along its path (Step.point_at in spout.py). */
  LeoFoam.pointAt = function (step, p) {
    var path = step && step.path; if (!path || !path.length) return [0, 0];
    var c = lengths(path), last = path.length - 1; if (!last || c[last] <= 1e-9) return [+path[0][0], +path[0][1]];
    var s = unit(p) * c[last], i = 0; while (i < last - 1 && c[i + 1] <= s) i++;
    var f = c[i + 1] - c[i] > 1e-9 ? (s - c[i]) / (c[i + 1] - c[i]) : 0;
    return [path[i][0] + (path[i + 1][0] - path[i][0]) * f, path[i][1] + (path[i + 1][1] - path[i][1]) * f];
  };
  // A barista's wrist swings 3 or 4 times a second; a mouse or a finger does not. The same wiggle with fewer, wider swings in the same
  // time folds the same leaves. A step's `wide` says how wide: [to each side at the start, at the end], in R; else the fewer the wider.
  var HAND_HZ = 1.7;
  LeoFoam.ease = function (s) {
    var v = s.path, n = v.length - 1, w = s.wide; if (!s.wiggle || n < 4) return s;
    var m = Math.max(2, n - 2 * Math.max(0, Math.round(n / 2 - HAND_HZ * s.seconds)));       // the same side at the end: one wiggle runs on into the next
    if (m === n && !w) return s;
    var c = v.map(function (p, i) { return i && i < n ? [0, 1].map(function (k) { return (v[i - 1][k] + 2 * p[k] + v[i + 1][k]) / 4; }) : null; }), path = [], i;
    [[0, 1, 2], [n, n - 1, n - 2]].forEach(function (e) { c[e[0]] = [0, 1].map(function (k) { return 2 * c[e[1]][k] - c[e[2]][k]; }); });
    for (i = 0; i <= m; i++) {                   // the middle line, plus the swing with its sides taken out
      var t = i * n / m, j = Math.min(Math.floor(t), n - 1), f = t - j, d = [0, 1].map(function (k) {
        var a = (v[j][k] - c[j][k]) * (j % 2 ? -1 : 1), b = (v[j + 1][k] - c[j + 1][k]) * (j % 2 ? 1 : -1); return a + (b - a) * f;
      }), wide = (i % 2 ? -1 : 1) * (w ? (w[0] + (w[1] - w[0]) * i / m) / Math.max(Math.sqrt(d[0] * d[0] + d[1] * d[1]), 1e-6) : Math.min(1.7, n / m));
      path.push([0, 1].map(function (k) { return c[j][k] + (c[j + 1][k] - c[j][k]) * f + wide * d[k]; }));
    }
    return Object.assign({}, s, { path: path });
  };
  /** One frame of a route step; `down` false = lifted. A stop or lift with the spout still down pours 0.7x the last flow. */
  LeoFoam.prototype.stepRoute = function (step, progress, dt, down) {
    var qp = LeoFoam.stepFlow(step), q = qp[0], phi = qp[1];
    if (LeoFoam.isBreak(step)) { q = this._lastQ * 0.7; phi = 1; } else this._lastQ = q;
    return this.step(dt, down ? LeoFoam.pointAt(step, progress) : null, q, phi);
  };

  // ────────────────────────────────────────────────────────────────── physics
  /** Advance dt seconds. A broken pointer sample (NaN, a short array) is a lifted spout. */
  LeoFoam.prototype.step = function (dt, spout, q, phi) {
    dt = +dt; if (!(dt > 0)) return this;
    this.t += dt; this._wait += Math.min(dt, 0.1);
    if (this._wait < SHORTEST) return this;                // a 144 Hz screen: take the next frame with it
    dt = this._wait; this._wait = 0; q = unit(q); phi = unit(phi);
    var x = spout ? +spout[0] : NaN, y = spout ? +spout[1] : NaN, on = q > 0 && isFinite(x) && isFinite(y), a = this._prev, s;
    if (on) {
      var r = Math.sqrt(x * x + y * y); if (r > 0.97) { x *= 0.97 / r; y *= 0.97 / r; }
      if (!a || Math.abs(x - a[0]) + Math.abs(y - a[1]) > JUMP) a = [x, y];           // set down somewhere new: a move, not a stroke
    }
    this._prev = on ? [x, y] : null;
    this._q = on ? q : 0;
    var k = Math.ceil(dt / this.cfg.longest - 1e-6), h = dt / k;
    for (s = 0; s < k; s++) {
      if (on) this._sub(h, a[0] + (x - a[0]) * s / k, a[1] + (y - a[1]) * s / k, (x - a[0]) / k, (y - a[1]) / k, q, phi);
      else { this._pool *= Math.exp(-h / this.cfg.pool_t); this._drop = 0; if (this.flowActive) this._sub(h, 0, 0, 0, 0, 0, 0); }
    }
    return this;
  };

  /** One small step with the spout moving from (x, y) by (lx, ly). */
  LeoFoam.prototype._sub = function (h, x, y, lx, ly, q, phi) {
    var c = this.cfg, L = Math.sqrt(lx * lx + ly * ly), sx = 0, sy = 0, made = 0;
    if (q > 0) {
      this._pool = (this._pool + h / c.pool_t * q * phi) / (1 + h / c.pool_t + L / c.pool_r);
      var drag = c.drag_high + (c.drag - c.drag_high) * phi;
      sx = drag * lx / h; sy = drag * ly / h - c.jet * q * phi * (1 - c.cushion * this._pool);
      var fast = Math.sqrt(sx * sx + sy * sy); if (fast > c.max_push) { sx *= c.max_push / fast; sy *= c.max_push / fast; }
      made = h * q * (c.rise * phi - c.dive * (1 - phi));   // R² of surface made, or (negative) swallowed
    }
    var S = this._stream = { x: x, y: y, lx: lx, ly: ly, L: L, L2: L * L, made: made, white: 0 };
    if (made > 0) { this._drop += h; S.white = this._drop > c.ring ? 1 : 0; this.poured += made; }
    this._flow(h, S, q, phi, sx, sy);
    this._carry(S);
    this._grain(S, h, q, phi);
  };

  /** Distance from the spout's track to (x, y), with the nearest point of the track taken off: [dx, dy, d] in OFF. */
  var OFF = new Float64Array(3);
  function off(S, x, y) {
    x -= S.x; y -= S.y;
    if (S.L2 > 1e-12) { var t = (x * S.lx + y * S.ly) / S.L2; t = t < 0 ? 0 : t > 1 ? 1 : t; x -= t * S.lx; y -= t * S.ly; }
    OFF[0] = x; OFF[1] = y; OFF[2] = Math.sqrt(x * x + y * y);
  }
  /** The milk made this step takes room: all that was within distance o of the track is now within d, where the two
   *  areas (2Ld + πd²) differ by exactly `made`. Returns o; -1 where there is only new milk. */
  function before(S, d) { var A = 2 * S.L * d + Math.PI * d * d - S.made; return A < 0 ? -1 : (Math.sqrt(S.L2 + Math.PI * A) - S.L) / Math.PI; }

  LeoFoam.prototype._flow = function (h, S, q, phi, sx, sy) {
    var c = this.cfg, g = this.flow, n = FLOW_N, X = g.ax, A = g.a, B = g.b, u = this.u, v = this.v, U = this._u, V = this._v, w = this._w;
    var al = this._al, be = this._be, foam = this.foam, N = this.n, k = h / g.h, near = (N - 1) / (n - 1), i, j, p, it, col, gx, gy, ix, iy, fx, fy, row, r, a, b, c0, d;
    // how white it is here; the surface carries its own motion along, and loses some
    var e0 = Math.exp(-h * c.damp), e1 = Math.exp(-h * c.damp_foam) - e0, thin = h * c.visc / (g.h * g.h), thick = h * c.visc_foam / (g.h * g.h) - thin, going = this.flowActive;
    for (j = 0; j < n; j++) for (row = Math.round(j * near) * N, i = A[j], p = j * n + i; i <= B[j]; i++, p++) {
      w[p] = foam[row + Math.round(i * near)];
      a = al[p] = thin + thick * w[p]; be[p] = 1 / (1 + 4 * a);
      if (!going) continue;
      gx = i - u[p] * k; gy = j - v[p] * k; ix = gx | 0; iy = gy | 0; fx = gx - ix; fy = gy - iy; r = iy * n + ix;
      if (ix < 0 || iy < 0 || ix > n - 2 || iy > n - 2) { U[p] = V[p] = 0; continue; }
      a = (1 - fx) * (1 - fy); b = fx * (1 - fy); c0 = (1 - fx) * fy; d = (e0 + e1 * w[p]);
      U[p] = d * (a * u[r] + b * u[r + 1] + c0 * u[r + n] + fx * fy * u[r + n + 1]);
      V[p] = d * (a * v[r] + b * v[r + 1] + c0 * v[r + n] + fx * fy * v[r + n + 1]);
    }
    if (going) { u.set(U); v.set(V); }
    // the stream grips the surface
    if (sx || sy) {
      var sig = c.reach_high + (c.reach + c.reach_q * q - c.reach_high) * phi, s2 = -0.5 / (sig * sig), grip = 1 - Math.exp(-(c.grip_high + (c.grip - c.grip_high) * phi) * h);
      var far = 5 * sig, lo = Math.min(S.y, S.y + S.ly) - far, hi = Math.max(S.y, S.y + S.ly) + far;
      for (j = 0; j < n; j++) if (X[j] >= lo && X[j] <= hi) for (i = A[j], p = j * n + i; i <= B[j]; i++, p++) {
        off(S, X[i], X[j]); if (OFF[2] > far) continue;
        a = grip * Math.exp(OFF[2] * OFF[2] * s2); u[p] += a * (sx - u[p]); v[p] += a * (sy - v[p]);
        if (OFF[2] < c.slice_r) { a = al[p] *= 1 - c.slice * (1 - phi); be[p] = 1 / (1 + 4 * a); }       // foam runs thin where it is sheared
      }
    }
    // foam is thick: motion inside it spreads through it (implicit viscosity), and it holds its shape under a small push
    U.set(u); V.set(v);
    for (it = 0; it < THICKEN; it++) for (col = 0; col < 2; col++) for (j = 0; j < n; j++)
      for (i = A[j] + ((A[j] + j + col) & 1), p = j * n + i; i <= B[j]; i += 2, p += 2) {
        a = al[p]; b = be[p];
        u[p] = (U[p] + a * (u[p - 1] + u[p + 1] + u[p - n] + u[p + n])) * b;
        v[p] = (V[p] + a * (v[p - 1] + v[p + 1] + v[p - n] + v[p + n])) * b;
      }
    for (j = 0; j < n; j++) for (i = A[j], p = j * n + i; i <= B[j]; i++, p++) if (w[p] > 0) {
      a = Math.sqrt(u[p] * u[p] + v[p] * v[p]); b = c.hold * h * w[p]; a = a > b ? 1 - b / a : 0; u[p] *= a; v[p] *= a;
    }
    this._still();
    // where everything was a moment ago: back along the current (mid-point rule), and the push of the new milk with the wall's share of it
    var bx = this._bx, by = this._by, dx = this._dx, dy = this._dy, peak = 0, m = S.made / TAU, cx = S.x + S.lx / 2, cy = S.y + S.ly / 2, r2 = cx * cx + cy * cy;
    var wall = r2 > 1e-6, wx = wall ? cx / r2 : 0, wy = wall ? cy / r2 : 0, x, y;
    for (j = 0; j < n; j++) for (i = A[j], p = j * n + i; i <= B[j]; i++, p++) {
      a = u[p]; b = v[p]; d = a * a + b * b; if (d > peak) peak = d;
      gx = i - 0.5 * a * k; gy = j - 0.5 * b * k; ix = gx | 0; iy = gy | 0; fx = gx - ix; fy = gy - iy; r = iy * n + ix;
      a = (1 - fx) * (1 - fy); b = fx * (1 - fy); c0 = (1 - fx) * fy; d = fx * fy;
      x = h * (a * u[r] + b * u[r + 1] + c0 * u[r + n] + d * u[r + n + 1]);
      y = h * (a * v[r] + b * v[r + 1] + c0 * v[r + n] + d * v[r + n + 1]);
      if (m) {
        x -= m * X[i]; y -= m * X[j];
        if (wall) { a = X[i] - wx; b = X[j] - wy; d = m / Math.max(a * a + b * b, 1e-3); x += a * d; y += b * d; }
        bx[p] = x; by[p] = y;
        off(S, X[i], X[j]); if (OFF[2] > NEAR * 0.7) { d = (OFF[2] - before(S, OFF[2])) / OFF[2]; x += OFF[0] * d; y += OFF[1] * d; }
      }
      dx[p] = x; dy[p] = y;
    }
    this.speed = Math.sqrt(peak); this.flowActive = q > 0 || this.speed > QUIET;
  };

  /** Take out the part of the current that would pile liquid up: solve for the pressure (red-black, over-relaxed; the wall is solid). */
  LeoFoam.prototype._still = function () {
    var g = this.flow, n = FLOW_N, A = g.a, B = g.b, u = this.u, v = this.v, P = this.p, D = this._w, inv = this._inv, In = this._in, i, j, p, it, col, h = 0.5 * g.h, c;
    for (j = 0; j < n; j++) for (i = A[j], p = j * n + i; i <= B[j]; i++, p++) D[p] = h * (u[p + 1] - u[p - 1] + v[p + n] - v[p - n]);
    for (it = 0; it < PRESS; it++) for (col = 0; col < 2; col++) for (j = 0; j < n; j++)
      for (i = A[j] + ((A[j] + j + col) & 1), p = j * n + i; i <= B[j]; i += 2, p += 2)
        P[p] += OVER * ((P[p + 1] + P[p - 1] + P[p + n] + P[p - n] - D[p]) * inv[p] - P[p]);
    h = 0.5 / g.h;
    for (j = 0; j < n; j++) for (i = A[j], p = j * n + i; i <= B[j]; i++, p++) {
      c = P[p];
      u[p] -= h * ((In[p + 1] ? P[p + 1] : c) - (In[p - 1] ? P[p - 1] : c));
      v[p] -= h * ((In[p + n] ? P[p + n] : c) - (In[p - n] ? P[p - n] : c));
    }
  };

  /** Carry the white: each cell takes what was where it came from (cubic, kept inside its neighbours' range so edges stay clean).
   *  Next to the stream the flow grid is too coarse for the new milk's push, so there it is worked out cell by cell. */
  LeoFoam.prototype._carry = function (S) {
    var g = this.milk, n = g.n, A = this.foam, a = this._foam, k = 1 / g.h, m = FLOW_N, I = g.i, Fr = g.f, X = g.ax, pass, i, j, p, jr, fy, r, fx, x, y, ix, iy, q, v, c, d;
    for (pass = 0; pass < (S.made ? 2 : 1); pass++) {
      var DX = pass ? this._bx : this._dx, DY = pass ? this._by : this._dy, j0 = 0, j1 = n - 1, i0 = 0, i1 = n - 1;
      if (pass) {
        j0 = Math.max(0, Math.floor((Math.min(S.y, S.y + S.ly) - NEAR + EXTENT) * k)); j1 = Math.min(n - 1, Math.ceil((Math.max(S.y, S.y + S.ly) + NEAR + EXTENT) * k));
        i0 = Math.max(0, Math.floor((Math.min(S.x, S.x + S.lx) - NEAR + EXTENT) * k)); i1 = Math.min(n - 1, Math.ceil((Math.max(S.x, S.x + S.lx) + NEAR + EXTENT) * k));
      }
      for (j = j0; j <= j1; j++) {
        jr = I[j] * m; fy = Fr[j];
        var from = Math.max(g.a[j], i0), to = Math.min(g.b[j], i1);
        for (i = from, p = j * n + i; i <= to; i++, p++) {
          r = jr + I[i]; fx = Fr[i];
          x = (1 - fy) * (DX[r] + fx * (DX[r + 1] - DX[r])) + fy * (DX[r + m] + fx * (DX[r + m + 1] - DX[r + m]));
          y = (1 - fy) * (DY[r] + fx * (DY[r + 1] - DY[r])) + fy * (DY[r + m] + fx * (DY[r + m + 1] - DY[r + m]));
          c = 0;
          if (pass) {
            off(S, X[i], X[j]); d = OFF[2]; v = before(S, d);
            if (S.made > 0) { c = 0.5 + k * (S.made - 2 * S.L * d - Math.PI * d * d) / (2 * S.L + TAU * d + 1e-9); c = c < 0 ? 0 : c > 1 ? 1 : c; }     // how much of the cell is new milk
            if (d > 1e-9) { v = (d - (v < 0 ? 0 : v)) / d; x += OFF[0] * v; y += OFF[1] * v; }
          }
          x = i - x * k; y = j - y * k; ix = x | 0; iy = y | 0;
          if (ix < 1 || iy < 1 || ix > n - 3 || iy > n - 3) { a[p] = 0; continue; }
          q = iy * n + ix;
          var a0 = A[q], a1 = A[q + 1], a2 = A[q + n], a3 = A[q + n + 1], lo = a0 < a1 ? a0 : a1, hi = a0 < a1 ? a1 : a0;
          if (a2 < lo) lo = a2; else if (a2 > hi) hi = a2; if (a3 < lo) lo = a3; else if (a3 > hi) hi = a3;
          v = a0;
          if (hi - lo > 1e-3) { v = cubic(A, q, n, x - ix, y - iy); v = v < lo ? lo : v > hi ? hi : v; }
          a[p] = c ? v + (S.white - v) * c : v;
        }
      }
    }
    this.foam = a; this._foam = A;
  };
  function cubic(A, q, n, x, y) {        // Catmull-Rom over 4 x 4 cells
    var a0 = x * (-0.5 + x * (1 - 0.5 * x)), a1 = 1 + x * x * (-2.5 + 1.5 * x), a2 = x * (0.5 + x * (2 - 1.5 * x)), a3 = x * x * (-0.5 + 0.5 * x), p = q - n, r = q + n, s = r + n;
    return y * (-0.5 + y * (1 - 0.5 * y)) * (a0 * A[p - 1] + a1 * A[p] + a2 * A[p + 1] + a3 * A[p + 2])
         + (1 + y * y * (-2.5 + 1.5 * y)) * (a0 * A[q - 1] + a1 * A[q] + a2 * A[q + 1] + a3 * A[q + 2])
         + y * (0.5 + y * (2 - 1.5 * y)) * (a0 * A[r - 1] + a1 * A[r] + a2 * A[r + 1] + a3 * A[r + 2])
         + y * y * (-0.5 + 0.5 * y) * (a0 * A[s - 1] + a1 * A[s] + a2 * A[s + 1] + a3 * A[s + 2]);
  }

  /** Carry the crema's own pattern (as where each bit of it started) and the milky-brown mix. New milk arrives with a tan edge,
   *  and a stream that dives lightens the crema it stirs. */
  LeoFoam.prototype._grain = function (S, h, q, phi) {
    var g = this.fine, n = g.n, k = 1 / g.h, m = FLOW_N, I = g.i, Fr = g.f, X = g.ax, i, j, p, r, s, fx, fy, x, y, ix, iy, a, b, c, d, new_;
    var DX = this._dx, DY = this._dy, BX = this._bx, BY = this._by, M = this.mix, P = this.ox, Q = this.oy, M2 = this._mix, P2 = this._ox, Q2 = this._oy, stir = q * (1 - phi) * h * 1.2;
    for (j = 0; j < n; j++) for (i = g.a[j], p = j * n + i; i <= g.b[j]; i++, p++) {
      r = I[j] * m + I[i]; fx = Fr[i]; fy = Fr[j]; a = (1 - fx) * (1 - fy); b = fx * (1 - fy); c = (1 - fx) * fy; d = fx * fy; new_ = 0;
      if (q > 0) off(S, X[i], X[j]);
      if (S.made && OFF[2] < NEAR) {
        x = a * BX[r] + b * BX[r + 1] + c * BX[r + m] + d * BX[r + m + 1]; y = a * BY[r] + b * BY[r + 1] + c * BY[r + m] + d * BY[r + m + 1];
        s = before(S, OFF[2]); if (s < 0) { s = 0; new_ = 1; }
        if (OFF[2] > 1e-9) { s = (OFF[2] - s) / OFF[2]; x += OFF[0] * s; y += OFF[1] * s; }
      } else { x = a * DX[r] + b * DX[r + 1] + c * DX[r + m] + d * DX[r + m + 1]; y = a * DY[r] + b * DY[r + 1] + c * DY[r + m] + d * DY[r + m + 1]; }
      x = i - x * k; y = j - y * k; ix = x | 0; iy = y | 0;
      if (new_ || ix < 0 || iy < 0 || ix > n - 2 || iy > n - 2) { M2[p] = new_; P2[p] = X[i]; Q2[p] = X[j]; continue; }
      s = iy * n + ix; fx = x - ix; fy = y - iy; a = (1 - fx) * (1 - fy); b = fx * (1 - fy); c = (1 - fx) * fy; d = fx * fy;
      M2[p] = a * M[s] + b * M[s + 1] + c * M[s + n] + d * M[s + n + 1];
      P2[p] = a * P[s] + b * P[s + 1] + c * P[s + n] + d * P[s + n + 1];
      Q2[p] = a * Q[s] + b * Q[s + 1] + c * Q[s + n] + d * Q[s + n + 1];
      if (stir && OFF[2] < 0.4 && M2[p] < 0.55) M2[p] += (0.55 - M2[p]) * stir * Math.exp(-50 * OFF[2] * OFF[2]);
    }
    this.mix = M2; this.ox = P2; this.oy = Q2; this._mix = M; this._ox = P; this._oy = Q;
  };

  // ─────────────────────────────────────────────────────────────── reading it
  LeoFoam.prototype.flowSpeed = function () { return this.flowActive ? this.speed : 0; };
  /** The share of the cup that is white. */
  LeoFoam.prototype.coverage = function () {
    var g = this.milk, i, j, w = 0;
    for (j = 0; j < g.n; j++) for (i = g.a[j]; i <= g.b[j]; i++) if (this.foam[j * g.n + i] > 0.5) w++;
    return w / g.cells;
  };
  /** The white on a k x k grid over the same square, each cell the average of what it covers. */
  LeoFoam.prototype.small = function (k) {
    var n = this.n, s = new Float32Array(k * k), c = new Float32Array(k * k), i, j, p, q;
    for (j = 0, p = 0; j < n; j++) for (i = 0; i < n; i++, p++) { q = (j * k / n | 0) * k + (i * k / n | 0); s[q] += this.foam[p]; c[q]++; }
    for (q = 0; q < s.length; q++) s[q] /= Math.max(c[q], 1);
    return s;
  };
  /** The finest milk grid this device pours smoothly, measured on a short wiggle. Call it before pouring live: it also stops using
   *  WebGL where that is too slow to draw every frame (worked out in software: 40 ms and more a picture; the plain drawing takes 3). */
  LeoFoam.fit = function () {
    var f = new LeoFoam(192), i, t = 0, u, quickest = 1e9, x;
    for (i = 0; i < 24; i++) { if (i === 12) t = performance.now(); f.step(DEFAULTS.longest, [0.1 * Math.sin(i), 0.2], 0.8, 1); }
    t = (performance.now() - t) / 12;
    if (typeof document !== "undefined" && painter()) {
      x = document.createElement("canvas"); x.width = x.height = 700; x = x.getContext("2d");
      for (i = 0; i < 3; i++) { u = performance.now(); f.draw(x, 350, 350, 340); x.getImageData(350, 350, 1, 1); quickest = Math.min(quickest, performance.now() - u); }      // reading a pixel waits for the picture
      if (quickest > 25) { painter.none = true; GL = null; }
    }
    return t < 3 ? 384 : t < 6 ? 256 : 192;
  };

  // ─────────────────────────────────────────────────────────────── drawing it
  // The picture is made by the graphics chip: crisp milk edges at any size, the crema's grain read from a noise tile at the place
  // each bit of it came from (so the pattern stretches and swirls with the liquid), a little light on the raised foam, ripples
  // round the stream. Without WebGL2 the same colours are worked out cell by cell.
  var EDGE = 1.02, NOISE = 256;          // R covered by the picture; the noise tile's side
  var VERT = "#version 300 es\nin vec2 a;out vec2 v;void main(){v=a*1.02;gl_Position=vec4(a.x,-a.y,0.,1.);}";
  var FRAG = "#version 300 es\nprecision highp float;uniform sampler2D F,G,N;uniform float n,m,px;uniform vec4 s;in vec2 v;out vec4 o;" +
    "vec2 at(vec2 p,float k){return((p+1.08)/2.16*(k-1.)+.5)/k;}" +
    "float T(vec2 p){return texture(F,at(p,n)).r;}" +
    "float white(vec2 p){vec2 t=at(p,n)*n-.5,i=floor(t),f=t-i,w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f),w=w1+w2," +
    "a=(i-.5)/n,b=(i+.5+w2/w)/n,c=(i+2.5)/n;" +          // Catmull-Rom from nine filtered reads
    "return(texture(F,a).r*w0.x+texture(F,vec2(b.x,a.y)).r*w.x+texture(F,vec2(c.x,a.y)).r*w3.x)*w0.y" +
    "+(texture(F,vec2(a.x,b.y)).r*w0.x+texture(F,b).r*w.x+texture(F,vec2(c.x,b.y)).r*w3.x)*w.y" +
    "+(texture(F,vec2(a.x,c.y)).r*w0.x+texture(F,vec2(b.x,c.y)).r*w.x+texture(F,c).r*w3.x)*w3.y;}" +
    "void main(){float r=length(v);if(r>1.){o=vec4(0.);return;}" +
    "float f=white(v),k=max(.12,.8*fwidth(f)),w=smoothstep(.5-k,.5+k,f);vec2 d=vec2(.018,0.);" +
    "float a=T(v-d.xy),b=T(v+d.xy),c=T(v-d.yx),e=T(v+d.yx),h=(a+b+c+e)*.25;vec2 g=vec2(b-a,e-c);vec4 q=texture(G,at(v,m));" +
    "vec2 y=mat2(.8,.6,-.6,.8)*q.xy;float big=texture(N,q.xy*.6).r,mid=texture(N,y*1.9+.37).g;" +          // turned against each other, so the tile's repeats never line up
    "float t=(big-.5)*.65+(mid-.5)*.35+(texture(N,q.yx*4.3+.71).b-.5)*.36;" +
    "vec3 crema=mix(vec3(.48,.24,.095),vec3(.685,.41,.187),smoothstep(-.68,.68,t))-.06*smoothstep(.55,.85,texture(N,y*5.1+.13).a)*smoothstep(.35,.75,mid);" +     // tones, and specks
    "crema=mix(crema,vec3(.85,.65,.43),clamp(q.z*(.8+.35*t),0.,.88))*(1.-.3*h*(1.-w));" +
    "vec3 milk=vec3(.968,.94,.893)-.07*(1.-h)+(texture(N,q.xy*1.1).a-.5)*.03,p=mix(crema,milk,w);" +
    "p+=.065*dot(g,vec2(.5,.85))*mix(.45,1.,w);" +          // the light comes from the far left
    "float z=distance(v,s.xy);p+=.055*s.z*cos(z*70.-s.w*26.)*exp(-z*8.);" +
    "vec2 l=v-vec2(-.36,-.5)+g*.2;p+=.075*exp(-7.*dot(l,l));p*=(1.-.10*r*r)*(1.-.38*smoothstep(.93,1.,r));" +
    "o=vec4(p,1.)*smoothstep(1.,1.-2.*px,r);}";
  var GL = null, TILE = null;            // one drawing context and one noise tile, shared by every cup on the page

  /** A tile of smooth noise that repeats without a seam: four different ones, in the four channels. */
  function noise() {
    if (TILE) return TILE;
    var N = NOISE, out = new Uint8Array(N * N * 4), seed = 7, c, o, i, j, k, f;
    function rnd() { seed = (seed + 0x6D2B79F5) | 0; var t = Math.imul(seed ^ (seed >>> 15), seed | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }
    for (c = 0; c < 4; c++) {
      var sum = new Float32Array(N * N), amp = 1, all = 0;
      for (f = 6; f <= 96; f *= 2, amp *= 0.62) {
        var lat = new Float32Array(f * f); for (k = 0; k < lat.length; k++) lat[k] = rnd(); all += amp;
        for (j = 0, o = 0; j < N; j++) {
          var y = j * f / N, y0 = y | 0, v = y - y0, r0 = y0 * f, r1 = ((y0 + 1) % f) * f; v = v * v * (3 - 2 * v);
          for (i = 0; i < N; i++, o++) { var x = i * f / N, x0 = x | 0, u = x - x0, x1 = (x0 + 1) % f; u = u * u * (3 - 2 * u); sum[o] += amp * ((1 - v) * ((1 - u) * lat[r0 + x0] + u * lat[r0 + x1]) + v * ((1 - u) * lat[r1 + x0] + u * lat[r1 + x1])); }
        }
      }
      for (o = 0; o < sum.length; o++) out[o * 4 + c] = Math.max(0, Math.min(255, 127.5 + (sum[o] / all - 0.5) * 460));
    }
    return (TILE = out);
  }
  function painter() {                   // the WebGL2 side: null when the browser has none (tried once; again after a lost context)
    if (GL && GL.gl.isContextLost()) GL = null;
    if (GL !== null || painter.none) return GL;
    var c = document.createElement("canvas"), gl = c.getContext("webgl2", { premultipliedAlpha: true, antialias: false, depth: false, stencil: false });
    function shader(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(prog, s); }
    function texture(unit, wrap, min) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); [[gl.TEXTURE_WRAP_S, wrap], [gl.TEXTURE_WRAP_T, wrap], [gl.TEXTURE_MIN_FILTER, min], [gl.TEXTURE_MAG_FILTER, gl.LINEAR]].forEach(function (p) { gl.texParameteri(gl.TEXTURE_2D, p[0], p[1]); }); }
    if (gl) {
      var prog = gl.createProgram(), U = {}; shader(gl.VERTEX_SHADER, VERT); shader(gl.FRAGMENT_SHADER, FRAG); gl.linkProgram(prog);
      if (gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        gl.useProgram(prog); ["F", "G", "N", "n", "m", "px", "s"].forEach(function (k) { U[k] = gl.getUniformLocation(prog, k); });
        gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
        var a = gl.getAttribLocation(prog, "a"); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
        texture(0, gl.CLAMP_TO_EDGE, gl.LINEAR); texture(1, gl.CLAMP_TO_EDGE, gl.LINEAR); texture(2, gl.REPEAT, gl.LINEAR_MIPMAP_LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, NOISE, NOISE, 0, gl.RGBA, gl.UNSIGNED_BYTE, noise()); gl.generateMipmap(gl.TEXTURE_2D);
        gl.uniform1i(U.F, 0); gl.uniform1i(U.G, 1); gl.uniform1i(U.N, 2);
        return (GL = { gl: gl, c: c, U: U });
      }
    }
    painter.none = true; return null;
  }
  LeoFoam.prototype._pack = function () {        // the grain as the shader reads it: where from, and how milky
    var m = this.fine.n, G = this._rgba || (this._rgba = new Float32Array(m * m * 4)), p;
    for (p = 0; p < m * m; p++) { G[p * 4] = this.ox[p]; G[p * 4 + 1] = this.oy[p]; G[p * 4 + 2] = this.mix[p]; }
    return G;
  };
  LeoFoam.prototype._paint = function (P, D) {
    var gl = P.gl, m = this.fine.n, s = this._prev || [9, 9];
    if (P.c.width !== D) { P.c.width = P.c.height = D; gl.viewport(0, 0, D, D); }
    if (P.of !== this || P.at !== this.t) {
      gl.activeTexture(gl.TEXTURE0); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, this.n, this.n, 0, gl.RED, gl.FLOAT, this.foam);
      gl.activeTexture(gl.TEXTURE1); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, m, m, 0, gl.RGBA, gl.FLOAT, this._pack());
      P.of = this; P.at = this.t;
    }
    gl.uniform1f(P.U.n, this.n); gl.uniform1f(P.U.m, m); gl.uniform1f(P.U.px, 2 * EDGE / D); gl.uniform4f(P.U.s, s[0], s[1], this._q, this.t % 60);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    return P.c;
  };
  LeoFoam.prototype._plain = function () {       // no WebGL2: one pixel per milk cell
    var n = this.n, g = this.milk, m = this.fine.n, k = (m - 1) / (n - 1), d = this._2d, N = noise(), i, j, p, q, t, u, r, w, z, v;
    if (!d) { d = this._2d = document.createElement("canvas"); d.width = d.height = n; d.x = d.getContext("2d"); d.i = d.x.createImageData(n, n); }
    if (d.at === this.t) return d;
    function tile(x, y, c) { return N[(((y * NOISE) & (NOISE - 1)) * NOISE + ((x * NOISE) & (NOISE - 1))) * 4 + c] / 255 - 0.5; }
    function mid(F, q) { return (1 - r) * ((1 - u) * F[q] + u * F[q + 1]) + r * ((1 - u) * F[q + m] + u * F[q + m + 1]); }
    for (j = 0; j < n; j++) for (i = g.a[j], p = j * n + i; i <= g.b[j]; i++, p++) {
      q = Math.min(j * k | 0, m - 2) * m + Math.min(i * k | 0, m - 2); u = i * k % 1; r = j * k % 1;
      var x = 4 + mid(this.ox, q), y = 4 + mid(this.oy, q);
      t = tile(x * 0.6, y * 0.6, 0) * 0.65 + tile(x * 1.9, y * 1.9, 1) * 0.35; w = (this.foam[p] - 0.35) / 0.3; w = w < 0 ? 0 : w > 1 ? 1 : w; w = w * w * (3 - 2 * w);
      t = (t + 0.6) / 1.2; t = t < 0 ? 0 : t > 1 ? 1 : t; z = mid(this.mix, q) * 0.8; v = 1 - 0.1 * (g.ax[i] * g.ax[i] + g.ax[j] * g.ax[j]); q = p * 4;
      d.i.data[q] = v * (((122 + 53 * t) * (1 - z) + 217 * z) * (1 - w) + 246 * w); d.i.data[q + 1] = v * (((61 + 44 * t) * (1 - z) + 166 * z) * (1 - w) + 239 * w);
      d.i.data[q + 2] = v * (((24 + 24 * t) * (1 - z) + 110 * z) * (1 - w) + 227 * w); d.i.data[q + 3] = 255;
    }
    d.x.putImageData(d.i, 0, 0); d.at = this.t; return d;
  };
  /** Paint the liquid into the circle (cx, cy, R), turned about its centre. */
  LeoFoam.prototype.draw = function (ctx, cx, cy, R, rotationRad) {
    var P = painter(), m = ctx.getTransform ? ctx.getTransform() : { a: 1, b: 0 }, dpr = Math.sqrt(m.a * m.a + m.b * m.b) || 1, half = P ? EDGE : EXTENT + this.milk.h / 2;
    var pic = P ? this._paint(P, Math.max(64, Math.min(1400, Math.round(2 * EDGE * R * dpr)))) : this._plain();
    ctx.save(); ctx.translate(cx, cy); ctx.rotate(rotationRad || 0);
    if (!P) { ctx.beginPath(); ctx.arc(0, 0, R, 0, TAU); ctx.clip(); }
    ctx.drawImage(pic, -half * R, -half * R, 2 * half * R, 2 * half * R); ctx.restore();
    return this;
  };

  global.LeoFoam = LeoFoam;
  if (typeof module !== "undefined" && module.exports) module.exports = LeoFoam;
})(typeof window !== "undefined" ? window : this);
