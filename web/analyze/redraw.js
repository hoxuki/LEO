/* redraw.js — draw *this* cup again from one rectified photo (window.LeoRedraw): where the design sits and which way it points,
 * a pour for it on the practice simulator, three rounds of pour, compare and correct, and whether the result is good enough to
 * show. Loads after ../trainer/foam.js, cvkit.js and reverse.js.
 *
 *   LeoRedraw.redraw(family, x) -> the finished fit {iou, leaves, plain, passed, why, steps (unrounded), rotation, mirrored, cup, ...}
 *   LeoRedraw.pour(steps, n) -> the poured cup (a LeoFoam)
 *   LeoRedraw.compare(cup, pose, foam, grey) -> {iou, leaves}: how much the outlines overlap, and whether the stripes run the
 *                                               same way (-1 to 1)
 *   LeoRedraw.stem / swans(foam, levelled brightness) -> where it sits; for a swan, the poses it may have
 *   LeoRedraw.MARKS: family -> [overlap, stripes] a re-pour must reach to be shown
 *
 * foam, grey: flat Float32Array(112*112), row by row: how milky and how bright each cell of the photo is. Points are [x, y] in cup
 * units (centre 0, rim 1, y down). A route is poured in the simulator's frame, with the design's point at the far rim (-y). A pose
 * {rotation, mirrored} is how that cup lies on the photo: turn the photo `rotation` degrees clockwise, then mirror it.
 */
(function (root) {
  "use strict";
  const need = (name, file) => root[name] || (typeof require !== "undefined" ? require(file) : null);
  const CV = need("LeoCV", "./cvkit.js"), Rev = need("LeoReverse", "./reverse.js"), Foam = need("LeoFoam", "../trainer/foam.js");
  const { rint } = CV, { S, integrate, stop, draw, pull, finalize, DISC, IN: N } = Rev;
  const f32 = Math.fround, NN = N * N, clamp = (v, a, b) => Math.min(Math.max(v, a), b);

  const U = DISC * N;                     // pixels per cup radius
  const C = (N - 1) / 2;                  // cup centre in pixel indices
  const AX = Float64Array.from({ length: N }, (_, i) => (i - C) / U);
  const X = new Float64Array(NN), Y = new Float64Array(NN), R = new Float64Array(NN);
  for (let j = 0, p = 0; j < N; j++) for (let i = 0; i < N; i++, p++) { X[p] = AX[i]; Y[p] = AX[j]; R[p] = Math.hypot(AX[i], AX[j]); }

  // ---------------------------------------------------------------- picture operations
  /** an n x n picture read between its cells at (x, y); 0 outside */
  function sample(src, x, y, n = N) {
    const sx = Math.floor(x), sy = Math.floor(y), fx = x - sx, fy = y - sy;
    if (sx >= 0 && sy >= 0 && sx < n - 1 && sy < n - 1) {
      const k = sy * n + sx;
      return (1 - fy) * ((1 - fx) * src[k] + fx * src[k + 1]) + fy * ((1 - fx) * src[k + n] + fx * src[k + n + 1]);
    }
    const at = (i, j) => (i < 0 || j < 0 || i >= n || j >= n ? 0 : src[j * n + i]);
    return (1 - fy) * ((1 - fx) * at(sx, sy) + fx * at(sx + 1, sy)) + fy * ((1 - fx) * at(sx, sy + 1) + fx * at(sx + 1, sy + 1));
  }
  /** turn about the cup centre so the direction `deg` clockwise from up becomes up */
  function turn(img, deg) {
    const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180), out = new Float32Array(NN);
    for (let y = 0, p = 0; y < N; y++) for (let x = 0; x < N; x++, p++) out[p] = sample(img, C + c * (x - C) - s * (y - C), C + s * (x - C) + c * (y - C));
    return out;
  }
  /** a point of the turned picture back in the photo's frame */
  function back(x, y, deg) {
    const a = deg * Math.PI / 180;
    return [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
  }
  function blur(src, sigma) {
    const k = CV.gaussKernel(rint(sigma * 8 + 1) | 1, sigma);
    return CV.sepFilter(src, N, N, k, k);
  }
  const DIFF = [-1, 0, 1], SMOOTH = [1, 2, 1];
  const sobel = (img) => [CV.sepFilter(img, N, N, DIFF, SMOOTH), CV.sepFilter(img, N, N, SMOOTH, DIFF)];

  /** percentiles (between ranks) of the values where keep(p) */
  function percentiles(img, keep, qs) {
    const v = [];
    for (let p = 0; p < NN; p++) if (keep(p)) v.push(img[p]);
    const s = Float32Array.from(v).sort();
    return qs.map((q) => {
      const pos = (q / 100) * (s.length - 1), lo = Math.floor(pos), a = s[lo], b = s[Math.min(lo + 1, s.length - 1)];
      return a + (b - a) * (pos - lo);
    });
  }
  /** the brightness stretched so the cup runs from 0 to 1 */
  function level(grey) {
    const [lo, hi] = percentiles(grey, (p) => R[p] < 0.9, [2, 98]), span = Math.max(hi - lo, 1e-3);
    return Float32Array.from(grey, (v) => (v - lo) / span);
  }

  /** the cells of a k x k ellipse as [dx, dy] */
  function ellipse(k) {
    const r = k >> 1, out = [];
    for (let dy = -r; dy <= r; dy++) {
      const w = rint(r * Math.sqrt((r * r - dy * dy) / (r * r)));
      for (let dx = -w; dx <= w; dx++) out.push([dx, dy]);
    }
    return out;
  }
  /** grow (isMax) or shrink a 0/1 mask by the cells `offs`; outside the picture never votes */
  function morph(src, n, offs, isMax) {
    const o = new Uint8Array(n * n);
    for (let y = 0, p = 0; y < n; y++) for (let x = 0; x < n; x++, p++) {
      let v = isMax ? 0 : 1;
      for (const [dx, dy] of offs) {
        const xx = x + dx, yy = y + dy;
        if (xx >= 0 && yy >= 0 && xx < n && yy < n && src[yy * n + xx] === (isMax ? 1 : 0)) { v = isMax ? 1 : 0; break; }
      }
      o[p] = v;
    }
    return o;
  }
  /** a mask's outline filled in: gaps up to about k cells closed (the crema lines), then the holes */
  function filled(mask, n, k) {
    const offs = ellipse(k), m = morph(morph(mask, n, offs, true), n, offs, false);
    // what the background reaches from outside (4-connected) is the outside; the rest is the shape
    const out = new Uint8Array(n * n).fill(1), stack = [];
    const visit = (p) => { if (out[p] && !m[p]) { out[p] = 0; stack.push(p); } };
    for (let i = 0; i < n; i++) { visit(i); visit((n - 1) * n + i); visit(i * n); visit(i * n + n - 1); }
    while (stack.length) {
      const p = stack.pop(), x = p % n;
      if (x > 0) visit(p - 1);
      if (x < n - 1) visit(p + 1);
      if (p >= n) visit(p - n);
      if (p < n * (n - 1)) visit(p + n);
    }
    return out;
  }
  const above = (img, t) => Uint8Array.from(img, (v) => (v > t ? 1 : 0));
  /** intersection over union of two 0/1 masks */
  function overlap(a, b) {
    let inter = 0, uni = 0;
    for (let p = 0; p < a.length; p++) { inter += a[p] & b[p]; uni += a[p] | b[p]; }
    return inter / Math.max(uni, 1);
  }

  // ---------------------------------------------------------------- which way it points: hearts, tulips, rosettas
  const ANGLES = Array.from({ length: 60 }, (_, k) => -90 + 3 * k);
  const AXES = Array.from({ length: 37 }, (_, o) => C - 18 + o);      // candidate stem columns
  const COLS = 34;                                                    // how far each side is compared
  const DISC92 = Float32Array.from(R, (r) => (r < 0.92 ? 1 : 0));

  /** correlation of the picture with its mirror image about each candidate column, added into `sym` with weight 1/2 */
  function mirrorScore(img, sym, o0) {
    let mean = 0, n = 0;
    for (let p = 0; p < NN; p++) if (DISC92[p]) { mean += img[p]; n++; }
    mean /= n;
    const m = new Float32Array(NN);                                   // by columns; the disc is its own transpose
    for (let y = 0, p = 0; y < N; y++) for (let x = 0; x < N; x++, p++) m[x * N + y] = (img[p] - mean) * DISC92[p];
    for (let o = 0; o < AXES.length; o++) {
      let pq = 0, pp = 0;
      for (let j = 0; j < COLS; j++) {
        const l = clamp(Math.floor(AXES[o] - j), 0, N - 1), r = clamp(Math.trunc(2 * AXES[o] - l), 0, N - 1);
        for (let y = 0, a = l * N, b = r * N; y < N; y++, a++, b++) {
          const u = m[a], v = m[b];
          pq += u * v; pp += u * u * DISC92[b] + v * v * DISC92[a];
        }
      }
      sym[o0 + o] += pq / (pp / 2 + 1e-6) / 2;
    }
  }
  /** which side of column `a` a column is on, ignoring the stem itself */
  const side = (col, a) => (Math.abs(col - a) > 1.5 ? Math.sign(col - a) : 0);

  /** the line a design is folded along: the one that mirrors well and has V-shaped stripes beside it. {deg: where its top points,
   *  clockwise from up; rotation; col: the line's column once that is up; x: the same in the pour's frame} */
  function stem(foam, g) {
    const bf = blur(foam, 12), bg = blur(g, 6), fine = [foam.map((q, p) => q - bf[p]), g.map((q, p) => q - bg[p])];
    const nA = AXES.length, score = new Float64Array(ANGLES.length * nA), chev = new Float64Array(score.length), num = new Float64Array(N), den = new Float64Array(N);
    ANGLES.forEach((a, k) => {
      for (const img of fine) mirrorScore(turn(img, a), score, k * nA);
      const [gx, gy] = sobel(turn(g, a));
      num.fill(0); den.fill(0);
      for (let y = 0, p = 0; y < N; y++) for (let x = 0; x < N; x++, p++) if (DISC92[p]) { num[x] += gx[p] * gy[p]; den[x] += gx[p] * gx[p] + gy[p] * gy[p]; }
      for (let o = 0; o < nA; o++) {
        let s = 0, e = 0;
        for (let x = 0; x < N; x++) if (Math.abs(x - AXES[o]) <= 18) { const w = side(x, AXES[o]); s += w * num[x]; e += Math.abs(w) * den[x]; }
        chev[k * nA + o] = s / (e + 1e-6);
      }
    });
    let best = 0;
    for (let i = 0; i < score.length; i++) { score[i] += 2.5 * Math.abs(chev[i]); if (score[i] > score[best]) best = i; }
    const down = chev[best] < 0, axis = AXES[best % nA], col = down ? 2 * C - axis : axis, deg = ANGLES[Math.floor(best / nA)] + (down ? 180 : 0);       // V's the other way up: turn it over
    return { deg, rotation: 180 - deg, col, x: clamp((C - col) / U, -0.35, 0.35) };
  }

  // ---------------------------------------------------------------- where a swan sits
  const DOT = ellipse(7);
  const RING = Array.from({ length: 24 }, (_, i) => [10 * Math.cos(i * Math.PI / 12), 10 * Math.sin(i * Math.PI / 12)]);

  /** brightness stretched from the crema (0) to the milk (1): cleaner than the foam map */
  function bright(f, g) {
    const crema = percentiles(g, (p) => R[p] < 0.95 && f[p] < 0.3, [50])[0] || 0;               // 0: no crema at all
    const milk = percentiles(g, (p) => R[p] < 0.9, [97])[0], span = Math.max(milk - crema, 1e-3);
    return g.map((v, p) => (R[p] < 0.93 ? clamp((v - crema) / span, 0, 1) : 0));
  }
  /** best small isolated blob on the upper left and on the upper right: [{score, x, y}] */
  function heads(b) {
    const v = new Float32Array(24), blob = new Float32Array(NN), refl = CV.refl;
    for (let y = 0, p = 0; y < N; y++) for (let x = 0; x < N; x++, p++) {
      if (!(R[p] < 0.9 && Y[p] < 0.1)) continue;
      let dot = 0;
      for (const [dx, dy] of DOT) dot += b[refl(y + dy, N) * N + refl(x + dx, N)] / DOT.length;
      RING.forEach(([dx, dy], k) => { v[k] = sample(b, x + dx, y + dy); });
      v.sort();
      blob[p] = Math.max(dot - v[19], 0);
    }
    return [-1, 1].map((s) => {
      let top = -1, at = 0;
      for (let p = 0; p < NN; p++) {
        const dx = (X[p] - s * 0.35) / 0.25, dy = (Y[p] + 0.58) / 0.25, val = blob[p] ? blob[p] * Math.exp(-(dx * dx + dy * dy) / 2) : 0;
        if (val > top) { top = val; at = p; }
      }
      return { score: top, x: X[at], y: Y[at] };
    });
  }
  /** degrees clockwise from up toward the centre of curvature of the body's stripes */
  function arcUp(f, g) {
    const [gx, gy] = sobel(blur(g, 0.7)), soft = blur(f, 4);
    let a = 0, b = 0, d = 0, r0 = 0, r1 = 0, sw = 0, sx = 0, sy = 0;
    for (let p = 0; p < NN; p++) {
      if (!(R[p] < 0.9)) continue;
      const mag = Math.hypot(gx[p], gy[p]) + 1e-6, nx = gx[p] / mag, ny = gy[p] / mag, w = mag * soft[p], xx = 1 - nx * nx, yy = 1 - ny * ny, xy = nx * ny;
      a += w * xx; b -= w * xy; d += w * yy;
      r0 += w * (xx * X[p] - xy * Y[p]); r1 += w * (yy * Y[p] - xy * X[p]);
      sw += w; sx += w * X[p]; sy += w * Y[p];
    }
    // the point closest to all the lines along the gradients (they are radii)
    const det = a * d - b * b;
    if (Math.abs(det) < 1e-6) return 0;
    return Math.atan2((r0 * d - b * r1) / det - sx / sw, sy / sw - (a * r1 - b * r0) / det) * 180 / Math.PI;
  }

  /** where a swan may sit: upright, as people photograph them, and, when its stripes curve another way, turned that way; the head on
   *  either side: [{rotation, mirrored, base, head, wing, clear}], the three points upright (u right, v down), the head left of the
   *  wing; `clear`: how much of a dot of its own the head is */
  function swans(foam, g) {
    const b = bright(foam, g), arc = arcUp(foam, g), mid = Math.trunc(C);
    return (Math.abs(arc) > 25 ? [0, arc] : [0]).flatMap((deg) => {
      const bt = turn(b, deg), spots = heads(bt), milk = CV.opening(above(bt, 0.5), N, N, 3);
      let low = -1;
      for (let y = 0; y < N; y++) if (Math.abs(AX[y]) < 0.9) for (let x = mid - 7; x < mid + 9; x++) if (milk[y * N + x]) { low = y; break; }
      const base = back(0, low >= 0 ? (AX[low] + 0.67) / 2 : 0.67, deg);
      return [-1, 1].map((s) => {
        const at = spots[(s + 1) / 2], [hx, hy] = at.score > 0.02 ? [at.x, at.y] : [s * 0.3, -0.58];
        // wing tip: the farthest milk up and away from the head, taken halfway to the usual place
        let far = 0, wx = -s * 0.33, wy = -0.75;
        for (let p = 0; p < NN; p++) if (milk[p] && R[p] < 0.9 && -s * X[p] > 0.05) { const v = -s * 0.45 * X[p] - 0.9 * Y[p]; if (v > far) { far = v; wx = X[p]; wy = Y[p]; } }
        const head = back(hx, hy, deg), wing = back((wx - s * 0.33) / 2, (wy - 0.75) / 2, deg);
        // upright: the base below the middle of head and wing
        let ux = (head[0] + wing[0]) / 2 - base[0], uy = (head[1] + wing[1]) / 2 - base[1];
        const len = Math.hypot(ux, uy) || 1; ux /= len; uy /= len;
        const pts = [base, head, wing].map((q) => [q[1] * ux - q[0] * uy, -(q[0] * ux + q[1] * uy)]), mirrored = pts[1][0] > pts[2][0];
        const [B, H, W] = mirrored ? pts.map((q) => [-q[0], q[1]]) : pts;
        return { rotation: Math.atan2(ux, uy) * 180 / Math.PI, mirrored, base: B, head: H, wing: W, clear: at.score };
      });
    });
  }

  // ---------------------------------------------------------------- what else the photo says
  const G = 96, EXTENT = 1.08, CLOSE = 15;                            // the grid outlines are compared on, half its width in cup radii, gaps closed
  const AT = Float64Array.from({ length: G }, (_, i) => (2 * i / (G - 1) - 1) * EXTENT), CELL = (AT[1] - AT[0]) ** 2;

  /** where an outline ends (1 % tails left out), its middle and its area in R² */
  function measure(o) {
    const row = new Float64Array(G), col = new Float64Array(G);
    let n = 0;
    for (let j = 0, p = 0; j < G; j++) for (let i = 0; i < G; i++, p++) if (o[p]) { row[j]++; col[i]++; n++; }
    const edge = (h, f) => { let s = 0; for (let i = 0; i < G; i++) { s += h[i]; if (n && s >= f * n) return AT[i]; } return 0; };
    const mid = (h) => h.reduce((s, v, i) => s + v * AT[i], 0) / Math.max(n, 1);
    return { low: edge(row, 0.01), high: edge(row, 0.99), left: edge(col, 0.01), right: edge(col, 0.99), cx: mid(col), cy: mid(row), area: n * CELL };
  }
  /** the photo's milk in the pour's frame: its filled outline, measured, and how much milk that takes (R²): what is really
   *  white, but between `lo` and `hi` of the outline */
  function outline(foam, { rotation, mirrored }, lo, hi) {
    const c = Math.cos(rotation * Math.PI / 180), s = Math.sin(rotation * Math.PI / 180), m = new Uint8Array(G * G);
    for (let j = 0, p = 0; j < G; j++) for (let i = 0; i < G; i++, p++) {
      const x = mirrored ? -AT[i] : AT[i], y = AT[j];
      if (x * x + y * y <= 0.81) m[p] = sample(foam, C + U * (c * x + s * y), C + U * (c * y - s * x)) > 0.5 ? 1 : 0;
    }
    const o = filled(m, G, CLOSE), cc = CV.componentStats(o, G, G), shape = o.map((v, p) => (v && cc.stats[cc.labels[p] * 5 + 4] >= 25 ? 1 : 0));
    const got = measure(shape);
    return { shape, ...got, milk: clamp(m.reduce((q, v, p) => q + (v & shape[p]), 0) * CELL, lo * got.area, hi * got.area) };
  }

  /** the structure tensor of a picture inside `keep`: [xx - yy, 2 xy, xx + yy], smoothed */
  function tensor(img, keep) {
    const [gx, gy] = sobel(img).map((v) => v.map((q, p) => (keep[p] ? q : 0)));
    const [xx, yy, xy] = [gx.map((v) => v * v), gy.map((v) => v * v), gx.map((v, p) => v * gy[p])].map((v) => blur(v, 2));
    return [xx.map((v, p) => v - yy[p]), xy.map((v) => 2 * v), xx.map((v, p) => v + yy[p])];
  }
  /** a heart rocked out of ripples, or one solid pool? The strength of fine stripes that run one way inside it */
  function rippled(foam, g) {
    const inner = morph(filled(foam.map((v, p) => (v > 0.5 && R[p] < 0.93 ? 1 : 0)), N, 17), N, ellipse(9), false), soft = blur(g, 2);
    const [re, im] = tensor(g.map((v, p) => v - soft[p]), ALL);
    let s = 0, n = 0;
    for (let p = 0; p < NN; p++) if (inner[p]) { s += Math.sqrt(Math.hypot(re[p], im[p])); n++; }
    return s > 0.145 * n;
  }
  const ALL = new Uint8Array(NN).fill(1);

  /** how many layers a tulip has: bright bands met going up beside the stem, read along the slope that shows them best */
  function layers(foam, g, { deg, col }) {
    const t = turn(g, deg), o = filled(above(turn(foam, deg), 0.5), N, 17), k = CV.gaussKernel(17, 2.5);
    let a = N, b = 0, best = null;
    for (let y = 0; y < N; y++) for (let x = Math.round(col) - 6; x <= col + 6; x++) if (o[y * N + x] && R[y * N + x] < 0.93) { a = Math.min(a, y); b = Math.max(b, y); }
    a = Math.max(4, a - 4); b = Math.min(N - 5, b + 4);
    for (const slope of [0.5, 0.8, 1.1, 1.4]) {
      const raw = new Float32Array(N);
      for (let y = 0; y < N; y++) for (let d = 3; d <= 7; d++) raw[y] += (sample(t, col + d, y - slope * d) + sample(t, col - d, y - slope * d)) / 10;
      const p = CV.sepFilter(raw, N, 1, k, [1]), on = p.slice(a, b + 1), mean = on.reduce((s, v) => s + v, 0) / on.length, spread = on.reduce((s, v) => s + (v - mean) ** 2, 0) / on.length;
      if (!best || spread > best.spread) best = { spread, p };
    }
    // peaks that stand 0.04 above the dips on both sides
    const { p } = best;
    let n = 0;
    for (let i = a + 1; i < b; i++) {
      if (!(p[i] > p[i - 1] && p[i] >= p[i + 1])) continue;
      let l = p[i], r = p[i];
      for (let j = i - 1; j >= a && p[j] <= p[i]; j--) l = Math.min(l, p[j]);
      for (let j = i + 1; j <= b && p[j] <= p[i]; j++) r = Math.min(r, p[j]);
      if (p[i] - Math.max(l, r) >= 0.04) n++;
    }
    return clamp(n, 3, 7);
  }

  // ---------------------------------------------------------------- pouring it
  const RISE = Foam.DEFAULTS.rise, ROUNDS = 3;                        // R² of white a second from a low, open stream; pours to get it right
  const ROCK = 1.7, PACE = 2.5;                                       // swings a second: on one spot, and the quickest a hand is asked for
  const inside = (x, y) => { const k = Math.min(1, 0.88 / Math.max(Math.hypot(x, y), 1e-9)); return [x * k, y * k]; };
  const radius = (secs) => Math.sqrt(RISE * secs / Math.PI);          // of the round a still pour makes

  /** pour a route in steps of dt seconds and let it settle; the integration floats no foam, so it is left out */
  function pour(steps, n, dt = 1 / 30) {
    const cup = new Foam(n, { longest: dt });
    for (const s of steps) {
      if (s.primitive === "integrate") continue;
      const m = Math.max(1, Math.round(s.seconds / dt)), down = !Foam.isBreak(s);
      for (let i = 0; i < m; i++) cup.stepRoute(s, (i + 0.5) / m, dt, down);
    }
    for (let t = 0; t < 1.5 && cup.flowActive; t += dt) cup.step(dt, null, 0, 0);
    return cup;
  }
  /** pour a recipe's current numbers, lay the outline over the photo's, keep the best route so far, and correct the numbers.
   *  A recipe: {want: the photo's outline, p: the numbers, route(p) -> steps, next(p, is, milk, wide) -> numbers for the next
   *  round, from the outline this one made, how much more milk it needs (x) and how much wider it should be (x)} */
  function round(r) {
    const { want } = r, steps = finalize(r.route(r.p)), cup = pour(steps, G, 1 / 15), o = filled(above(cup.foam, 0.45), G, CLOSE), iou = overlap(o, want.shape), is = measure(o);
    if (!r.steps || iou > r.iou) { r.iou = iou; r.steps = steps; }
    r.p = { ...r.p, ...r.next(r.p, is, clamp(want.milk / Math.max(cup.coverage() * Math.PI, 0.05), 0.6, 1.6), (want.right - want.left) / Math.max(is.right - is.left, 0.1)) };
    return cup;
  }
  /** seconds of rocking on one spot (easing `dy` up the cup), `a` to each side */
  function rock(x, y, a, secs, dy, tip) {
    const n = 2 * Math.max(2, Math.round(secs * ROCK)), pts = [];
    for (let i = 0; i <= n; i++) pts.push(inside(x + a * (i % 2 ? 1 : -1) * (i ? 1 : 0.4), y + dy * (i / n - 0.5)));
    return S("wiggle", pts, secs, tip, a);
  }
  const cut = (x, from, to, tip) => pull(...inside(x, from), ...inside(x, to), 1.2, tip);

  function monk(want) {
    return { want, p: { T: want.milk / RISE, x: want.cx, y: want.cy }, route: ({ T, x, y }) => [integrate(),
      S("flood_drop", [inside(x, y)], T, "Drop low, open the flow and hold still while the circle grows. Then lift.")],
    next: (p, is, milk) => ({ T: clamp(p.T * milk, 0.8, 9), x: p.x + want.cx - is.cx, y: p.y + want.cy - is.cy }) };
  }

  /** rock on one spot, hold, ease forward while still pouring, cut */
  function heart(want, x, ripples) {
    const [rocks, holds] = ripples ? [0.5, 0.2] : [0.4, 0.3];         // shares of the time
    return { want, p: { T: clamp(want.milk / RISE, 1, 8), y: want.cy + 0.06, a: ripples ? 0.24 : 0.04, c: want.low - 0.02 }, route: ({ T, y, a, c }) => [integrate(),
      rock(x, y, a, rocks * T, 0.04, ripples ? "Drop low on one spot and rock your wrist: every swing leaves a ring." : "Drop low in the middle and open the flow, with the smallest rock of the wrist."),
      S("flood_drop", [inside(x, y)], holds * T, "Keep pouring and hold still while the pool grows."),
      S("push_drop", [inside(x, y), inside(x, y - 0.5 * radius(T))], (1 - rocks - holds) * T, "Still pouring, ease forward, away from you: the pool folds round into two lobes."),
      stop(0.5), cut(x, y + radius(T) - 0.4, c, "Lift, thin the stream and draw one straight line through the middle, away from you. It pulls out the point.")],
    next: (p, is, milk, wide) => {
      wide /= (want.high - want.low) / Math.max(is.high - is.low, 0.1);
      return { T: clamp(p.T * milk, 0.8, 8.5), y: clamp(p.y + want.cy - is.cy, -0.6, 0.7), c: clamp(p.c + 0.8 * (want.low - is.low), -0.95, 0),
        a: ripples ? clamp(p.a * wide, 0.12, 0.32) : clamp(p.a * wide ** 2, 0.02, 0.1) };
    } };
  }

  // how a tulip's milk is shared out over its layers, the rocked base first
  const SHARES = { 3: [2.6, 1.1, 0.95], 4: [2.7, 1.0, 0.7, 0.7], 5: [2.6, 0.9, 0.7, 0.5, 0.55], 6: [2.5, 0.85, 0.65, 0.5, 0.4, 0.5], 7: [2.4, 0.8, 0.6, 0.5, 0.4, 0.35, 0.45] };
  /** a wide rocked base, k - 1 drops pushed in behind it, one cut through them all */
  function tulip(want, x, k) {
    const sum = SHARES[k].reduce((p, q) => p + q, 0);
    return { want, k, p: { T: clamp(want.milk / RISE, 1.2, 8), y0: want.cy + 0.05, y1: want.high - 0.12, a: 0.24, c: want.low - 0.02 }, route: ({ T, y0, y1, a, c }) => {
      const t = SHARES[k].map((v) => T * v / sum), steps = [integrate(), rock(x, y0, a, t[0], 0.06, "The bottom layer: stay on one spot and rock your wrist. Every swing leaves a ring.")];
      for (let i = 1; i < k; i++) {
        const last = i === k - 1, y = last ? y1 : y0 + 0.05 + (y1 - y0 - 0.05) * (i - 1) / (k - 2), run = last || i === 1 ? 0.1 : 0.05;
        steps.push(stop(0.6), S("flood_drop", [inside(x, y + run), inside(x, y)], t[i],
          last ? "The top layer: one small drop, nudged forward. The cut turns it into a heart." : `Layer ${i + 1} of ${k}: drop in behind the last one and nudge it forward.`));
      }
      return [...steps, stop(0.5), cut(x, y1, c, "Lift, thin the stream and draw one straight line through every layer, away from you.")];
    }, next: (p, is, milk, wide) => {
      const y0 = clamp(p.y0 + want.cy - is.cy, -0.6, 0.5);
      return { T: clamp(p.T * milk, 1, 8.5), y0, y1: Math.max(clamp(p.y1 + 0.8 * (want.high - is.high), 0, 0.85), y0 + 0.12 * (k - 1)), a: clamp(p.a * wide ** 1.5, 0.1, 0.4), c: clamp(p.c + 0.8 * (want.low - is.low), -0.95, 0) };
    } };
  }

  /** swing wide on one spot (body and wings), ease back narrowing (the leaves), one drop on top, one cut */
  function rosetta(want, x) {
    const top = 0.6;                                                  // s, the last drop
    return { want, p: { T: clamp(want.milk / RISE, 2, 8), y0: want.cy - 0.05, y1: want.high - 0.2, a: 0.26, c: want.low - 0.02 }, route: ({ T, y0, y1, a, c }) => {
      const leaves = Math.max(0.4 * T - top, 1.6), wings = Math.max(T - top - leaves, 0.8), n = clamp(Math.floor(2 * PACE * leaves), 4, 14), pts = [];
      const m = 2 * Math.max(2, Math.round(wings * ROCK));
      for (let i = 0; i <= n; i++) pts.push(inside(x + (a / 2 + (0.07 - a / 2) * i / n) * ((i + m) % 2 ? 1 : -1), y0 + (y1 - y0) * i / n));
      return [integrate(), rock(x, y0, a, wings, 0, "Drop low on one spot and swing wide. This pool curls round into the wings."),
        S("wiggle", pts, leaves, "Keep swinging as you ease back towards you, narrower each time: every swing is a leaf.", (a / 2 + 0.07) / 2),
        stop(0.4), S("flood_drop", [inside(x, y1 + 0.2), inside(x, y1 + 0.1)], top, "One small drop at the top, nudged forward, for the heart."),
        stop(0.4), cut(x, y1 + 0.1, c, "Lift, thin the stream and draw one straight line through the middle, away from you.")];
    }, next: (p, is, milk, wide) => {
      const y0 = clamp(p.y0 + want.cy - is.cy, -0.6, 0.4);
      return { T: clamp(p.T * milk, 1.8, 8.5), y0, y1: Math.max(clamp(p.y1 + 0.8 * (want.high - is.high), 0, 0.74), y0 + 0.35), a: clamp(p.a * wide ** 1.5, 0.12, 0.42), c: clamp(p.c + 0.8 * (want.low - is.low), -0.95, 0) };
    } };
  }

  /** a smooth curve through the points (Catmull-Rom) */
  function spline(p, k = 6) {
    const out = [];
    for (let i = 0; i < p.length - 1; i++) {
      const a = p[Math.max(i - 1, 0)], b = p[i], c = p[i + 1], d = p[Math.min(i + 2, p.length - 1)];
      for (let j = 0; j < k; j++) {
        const t = j / k;
        out.push([0, 1].map((m) => 0.5 * (2 * b[m] + (c[m] - a[m]) * t + (2 * a[m] - 5 * b[m] + 4 * c[m] - d[m]) * t * t + (3 * b[m] - a[m] - 3 * c[m] + d[m]) * t ** 3)));
      }
    }
    out.push(p[p.length - 1]);
    return out;
  }
  /** upright (u, v) in the pour's frame */
  const flip = ([u, v]) => { const k = Math.min(1, 0.9 / Math.max(Math.hypot(u, v), 1e-9)); return [-u * k, -v * k]; };
  /** half swings from p0 to p1, a0 wide narrowing to a1, across the way they go (`flat` 1: always level) */
  function sweep(p0, p1, a0, a1, n, secs, flat, tip) {
    const dx = p1[0] - p0[0], dy = p1[1] - p0[1], ln = Math.hypot(dx, dy) || 1, up = dy > 0 ? 1 : -1, pts = [];
    let nx = Math.abs(dy) / ln * (1 - flat) + flat, ny = -up * dx / ln * (1 - flat);
    const q = Math.hypot(nx, ny); nx /= q; ny /= q;
    for (let i = 0; i <= n; i++) { const f = i / n, s = (a0 + (a1 - a0) * f) * (i % 2 ? 1 : -1); pts.push(flip([p0[0] + dx * f + nx * s, p0[1] + dy * f + ny * s])); }
    return S("wiggle", pts, secs, tip, (a0 + a1) / 2);
  }
  const line = (name, pts, secs, tip, low) => { const s = draw(pts.map(flip), secs, tip); s.name = name; if (low) s.height = "LOW"; return s; };

  /** body, wing, a thin cut back along the wing, neck, head, beak. The photo gives the base, the head and the wing's tip */
  function swan(want, pose) {
    const { head: H, wing: W } = pose, sx = (W[0] - H[0]) / 0.8;       // sizes were set on a swan 0.8 wide and 1.25 tall
    // (the neck and head bring milk of their own: 0.12)
    return { want, p: { T: clamp((want.milk - 0.12) / RISE, 1.6, 7), a: 0.24, B: pose.base }, route: ({ T, a, B }) => {
      const sy = (B[1] - (H[1] + W[1]) / 2) / 1.25, body = [B[0] + 0.02, B[1] - 0.36 * sy], breast = [B[0] - 0.22 * sx, B[1] - 0.3 * sy], tb = 0.4 * T, tw = 0.6 * T;
      return [integrate(),
        sweep([body[0], body[1] + 0.02], [body[0] + 0.02, body[1] - 0.02], a * sx, a * sx, 2 * Math.max(1, Math.round(1.8 * tb)), tb, 1, "Drop low on one spot and swing wide: these curves are the body."),
        sweep([body[0] + 0.04 * sx, body[1] - 0.04], W, 0.18 * sx, 0.04, Math.min(12, Math.floor(2 * PACE * tw)), tw, 0.3, "Keep swinging as you back up to one side, narrower each time, into a wing."),
        stop(0.3),
        line("CUT BACK", spline([[W[0] - 0.06 * sx, W[1] + 0.02], [(W[0] + breast[0]) / 2 + 0.02 * sx, (W[1] + breast[1]) / 2 - 0.06 * sy], [breast[0] + 0.16 * sx, breast[1] - 0.12 * sy], breast]), 1.2,
          "Lift, and draw a thin line from the tip of the wing back down to the breast."),
        line("SWEEP THE NECK", spline([breast, [H[0] - 0.08 * sx, breast[1] - 0.18 * sy], [H[0] - 0.07 * sx, breast[1] - 0.42 * sy], [H[0] + 0.08 * sx, H[1] + 0.36 * sy], [H[0] + 0.12 * sx, H[1] + 0.17 * sy], [H[0] + 0.03 * sx, H[1] + 0.02]]), 1.7,
          "Come down low, keep the stream thin and sweep the neck up in an S, away from the wing.", true),
        S("dot", [flip(H)], 0.4, "One tiny drop for the head."),
        line("BEAK", [[H[0] + 0.02, H[1]], [H[0] - 0.16 * sx, H[1] + 0.09 * sy]], 0.4, "Drag a short, thin tail out of the head.")];
    }, next: (p, is, milk, wide) => ({ T: clamp(p.T * milk, 1.4, 7.5), a: clamp(p.a * wide ** 1.5, 0.12, 0.4),
      B: [clamp(p.B[0] - 0.7 * ((want.left + want.right) / 2 - (is.left + is.right) / 2), -0.35, 0.35), clamp(p.B[1] - 0.8 * (want.low - is.low), 0.3, 0.85)] }) };
  }

  // ---------------------------------------------------------------- is it their design?
  const D90 = Uint8Array.from(R, (r) => (r <= 0.9 ? 1 : 0)), D93 = Uint8Array.from(R, (r) => (r <= 0.93 ? 1 : 0));
  /** the poured cup laid over the photo: how white each of its 112 x 112 cells is */
  function laid(cup, { rotation, mirrored }) {
    const n = 128, s = cup.small(n), c = Math.cos(rotation * Math.PI / 180), q = Math.sin(rotation * Math.PI / 180), out = new Float32Array(NN), k = n / (2 * EXTENT);
    for (let p = 0; p < NN; p++) if (R[p] <= 1) out[p] = sample(s, ((c * X[p] - q * Y[p]) * (mirrored ? -1 : 1) + EXTENT) * k - 0.5, (q * X[p] + c * Y[p] + EXTENT) * k - 0.5, n);
    return out;
  }
  /** which way the stripes run inside a drawing (doubled angle, as long as they are clear), its own edge left out */
  function stripes(img, shape) {
    const inner = morph(shape, N, ellipse(5), false), [re, im, all] = tensor(blur(img, 0.5).map((v) => v / 16), inner.map((v, p) => v & D93[p]));
    return [re, im].map((v) => v.map((q, p) => q / (all[p] + 1e-4)));
  }
  function compare(cup, pose, foam, grey) {
    const got = laid(cup, pose), [a, b] = [[foam, 0.5], [got, 0.45]].map(([img, t]) => filled(img.map((v, p) => (v > t && D93[p] ? 1 : 0)), N, 17));
    const [lo, hi] = percentiles(grey, (p) => D90[p], [5, 95]), s = stripes(grey.map((v) => v / Math.max(hi - lo, 0.2)), a), t = stripes(got, b);
    let num = 0, den = 0;
    for (let p = 0; p < NN; p++) {
      if (!((a[p] || b[p]) && D90[p])) continue;
      num += s[0][p] * t[0][p] + s[1][p] * t[1][p];
      den += (s[0][p] ** 2 + s[1][p] ** 2 + t[0][p] ** 2 + t[1][p] ** 2) / 2;
    }
    return { iou: overlap(a, b), leaves: den > 0 ? num / den : 0 };
  }

  // what a re-pour must reach to be shown: family -> [outline overlap, stripes]. A circle and a solid heart have no stripes to compare:
  // there the outline has to do it alone (a heart upside down overlaps up to 0.75)
  const MARKS = { "Monk's Head": [0.75, -1], Heart: [0.6, 0.4], Tulip: [0.6, 0.4], Rosetta: [0.5, 0.4], Swan: [0.5, 0.4] }, SOLID = 0.8;
  const FINAL_N = 192;                                                // cells across the cup that is shown

  /** the finished fit from the inverse network's 3x112x112 input x. `steps` holds the route even when `passed` is false, and
   *  `why` says why it is; `plain`: only the outlines were compared; `cup` is the poured cup, for LeoFoam.load and draw */
  function redraw(family, x) {
    const t0 = Date.now(), [foam, grey] = [1, 2].map((k) => Float32Array.from(x.subarray(k * NN, (k + 1) * NN), (v) => v / 255)), g = level(grey);
    const ripples = family === "Heart" && rippled(foam, g), poses = family === "Swan" ? swans(foam, g) : family === "Monk's Head" ? [{ rotation: 0 }] : [stem(foam, g)];
    const recipe = {
      Heart: (p) => heart(outline(foam, p, 0.75, 0.9), p.x, ripples),
      Tulip: (p) => tulip(outline(foam, p, 0.75, 0.9), p.x, layers(foam, g, p)),
      Rosetta: (p) => rosetta(outline(foam, p, 0.72, 0.85), p.x),
      Swan: (p) => swan(outline(foam, p, 0.65, 0.85), p),
      "Monk's Head": (p) => monk(outline(foam, p, 0.75, 1)),
    }[family];
    // more than one way it may lie: pour each once, and go on with the one that looks most like the photo
    let best = null;
    for (const pose of poses) {
      const r = recipe(pose), cup = round(r), m = poses.length > 1 ? compare(cup, pose, foam, grey) : null, score = m ? m.leaves + m.iou / 2 + pose.clear / 2 : 0;
      if (!best || score > best.score) best = { r, pose, score };
    }
    const { r, pose } = best;
    for (let k = 1; k < ROUNDS; k++) round(r);
    for (const s of r.steps) s.seconds = Math.round(s.seconds * 100) / 100;
    const cup = pour(r.steps, FINAL_N), match = compare(cup, pose, foam, grey), [iouMark, leavesMark] = MARKS[family];
    const solid = family === "Heart" && !ripples && match.leaves < leavesMark, threshold = solid ? SOLID : iouMark;
    const why = match.iou < threshold ? `the outlines overlap only ${rint(match.iou * 100)}%` : !solid && match.leaves < leavesMark ? "the stripes of LEO's re-pour don't run the way yours do" : null;
    return { rotation: pose.rotation, mirrored: !!pose.mirrored, ...match, plain: solid || leavesMark < 0, threshold, passed: why === null, why, steps: r.steps, count: r.k || null,
      cup: { n: FINAL_N, ...cup.save() }, tried: poses.length, seconds: (Date.now() - t0) / 1000 };
  }

  root.LeoRedraw = { redraw, pour, compare, level, stem, swans, layers, rippled, MARKS };
  if (typeof module !== "undefined" && module.exports) module.exports = root.LeoRedraw;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
