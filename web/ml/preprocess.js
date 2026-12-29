/* preprocess.js — exact pre/post-processing for LEO's three nets (see README.md). Exposes window.LeoPre.
 * Images are RGBA ImageData-likes: {data: Uint8ClampedArray, width, height} (or a canvas: LeoPre.imageData(canvas)).
 *
 *   LeoPre.grade(model, img, calibration?)   -> LearnedCoach.analyze_photo_direct's dict (minus the CV "overall" weights quirk)
 *   LeoPre.segment(model, img, {tta})        -> {label (Uint8Array h*w: 0 outside/1 crema/2 foam), ok, cup_center, cup_radius,
 *                                               ellipse, confidence, coverage, probs, lab, rgb, ...}
 *   LeoPre.inverseInput(seg)                 -> {x: Uint8Array 3*112*112, A} | null   (input_from_segmenter)
 *   LeoPre.inverse(model, x)                 -> InversePour.predict_input's fields
 * Python parity: grader = PIL bilinear+antialias resize (torchvision Resize); segmenter = cv2 letterbox (INTER_AREA /
 * INTER_LINEAR); inverse rectifier = cv2.warpAffine (fixed-point 1/32 px) with a plain least-squares ellipse fit
 * (cv2.fitEllipse's algebraic fit).  The nets see RGB.
 */
(function (root) {
  "use strict";
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

  function imageData(src) {   // canvas / ImageData / {data,width,height}
    if (src.data && src.width) return src;
    const c = src.getContext("2d");
    return c.getImageData(0, 0, src.width, src.height);
  }

  // ---- resampling ----------------------------------------------------------
  // PIL (Pillow ImagingResample, BILINEAR): triangle filter widened by the downscale factor, 22-bit fixed point,
  // horizontal pass then vertical, uint8 in between. Returns taps {lo[], n[], w[] (stride maxn)}.
  function pilCoeffs(inSize, outSize) {
    const scale = inSize / outSize, fs = Math.max(scale, 1), support = fs, ss = 1 / fs;
    const maxn = Math.ceil(support) * 2 + 1, lo = new Int32Array(outSize), cnt = new Int32Array(outSize);
    const w = new Int32Array(outSize * maxn), tmp = new Float64Array(maxn);
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      let xmin = Math.trunc(center - support + 0.5), xmax = Math.trunc(center + support + 0.5);
      if (xmin < 0) xmin = 0;
      if (xmax > inSize) xmax = inSize;
      const n = xmax - xmin;
      let tot = 0;
      for (let x = 0; x < n; x++) { const d = Math.abs((x + xmin - center + 0.5) * ss); tmp[x] = d < 1 ? 1 - d : 0; tot += tmp[x]; }
      for (let x = 0; x < n; x++) { const k = tot !== 0 ? tmp[x] / tot : 0; w[xx * maxn + x] = Math.trunc(k * 4194304 + (k < 0 ? -0.5 : 0.5)); }
      lo[xx] = xmin; cnt[xx] = n;
    }
    return { lo, cnt, w, maxn };
  }
  const clip8 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);

  /** torchvision transforms.Resize((s, s)) on a PIL RGB image -> Uint8Array HWC RGB. */
  function resizePIL(img, size, sizeH) {
    const W = img.width, H = img.height, OW = size, OH = sizeH || size, px = img.data;
    const cx = pilCoeffs(W, OW), cy = pilCoeffs(H, OH);
    const tmp = new Uint8Array(H * OW * 3);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < OW; x++) {
        const lo = cx.lo[x], n = cx.cnt[x], wb = x * cx.maxn;
        for (let c = 0; c < 3; c++) {
          let s = 2097152;
          for (let k = 0; k < n; k++) s += px[(y * W + lo + k) * 4 + c] * cx.w[wb + k];
          tmp[(y * OW + x) * 3 + c] = clip8(Math.floor(s / 4194304));
        }
      }
    const out = new Uint8Array(OH * OW * 3);
    for (let y = 0; y < OH; y++) {
      const lo = cy.lo[y], n = cy.cnt[y], wb = y * cy.maxn;
      for (let x = 0; x < OW * 3; x++) {
        let s = 2097152;
        for (let k = 0; k < n; k++) s += tmp[(lo + k) * OW * 3 + x] * cy.w[wb + k];
        out[y * OW * 3 + x] = clip8(Math.floor(s / 4194304));
      }
    }
    return out;
  }

  // cv2.resize weights over a source axis of length `sIn` (the padded square), dst `dOut`: {lo, w[][]}
  function cvCoeffs(sIn, dOut, area) {
    const scale = sIn / dOut, out = [];
    for (let d = 0; d < dOut; d++) {
      if (area) {          // INTER_AREA: fractional box (resizeArea)
        const f1 = d * scale, f2 = f1 + scale, s1 = Math.ceil(f1), s2 = Math.floor(f2), taps = [];
        const cell = Math.min(scale, sIn - f1);
        if (s1 - f1 > 1e-3) taps.push([Math.floor(s1 - 1), (s1 - f1) / cell]);
        for (let s = s1; s < s2; s++) taps.push([s, 1 / cell]);
        if (f2 - s2 > 1e-3) taps.push([s2, (f2 - s2) / cell]);
        out.push(taps);
      } else {             // INTER_LINEAR, half-pixel centres, edge-clamped
        let s = (d + 0.5) * scale - 0.5;
        if (s < 0) s = 0;
        const i0 = Math.min(Math.floor(s), sIn - 1), f = s - i0;
        out.push(f > 0 && i0 + 1 < sIn ? [[i0, 1 - f], [i0 + 1, f]] : [[i0, 1]]);
      }
    }
    return out;
  }

  /** inference.py/segmenter.letterbox: pad to a square with black, resize to size. -> {rgb: Uint8Array HWC, scale, x0, y0} */
  function letterbox(img, size) {
    const W = img.width, H = img.height, s = Math.max(W, H), x0 = (s - W) >> 1, y0 = (s - H) >> 1;
    const area = s > size, cx = cvCoeffs(s, size, area), cy = cvCoeffs(s, size, area), px = img.data;
    // horizontal pass over the real rows only (padding is zero), float intermediate
    const tmp = new Float32Array(H * size * 3);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < size; x++) {
        const t = cx[x];
        for (let c = 0; c < 3; c++) {
          let a = 0;
          for (let k = 0; k < t.length; k++) { const sx = t[k][0] - x0; if (sx >= 0 && sx < W) a += px[(y * W + sx) * 4 + c] * t[k][1]; }
          tmp[(y * size + x) * 3 + c] = a;
        }
      }
    const rgb = new Uint8Array(size * size * 3);
    for (let y = 0; y < size; y++) {
      const t = cy[y];
      for (let x = 0; x < size * 3; x++) {
        let a = 0;
        for (let k = 0; k < t.length; k++) { const sy = t[k][0] - y0; if (sy >= 0 && sy < H) a += tmp[sy * size * 3 + x] * t[k][1]; }
        rgb[y * size * 3 + x] = clip8(Math.round(a));
      }
    }
    return { rgb, scale: size / s, x0, y0 };
  }

  /** Uint8 HWC RGB -> Float32 CHW, (v/255 - mean) / std (optionally mirrored left-right). */
  function toTensor(rgb, size, flip) {
    const out = new Float32Array(3 * size * size);
    for (let c = 0; c < 3; c++) {
      const m = MEAN[c], sd = STD[c];
      for (let y = 0; y < size; y++)
        for (let x = 0; x < size; x++)
          out[(c * size + y) * size + x] = (rgb[(y * size + (flip ? size - 1 - x : x)) * 3 + c] / 255 - m) / sd;
    }
    return out;
  }

  // ---- grader ---------------------------------------------------------------
  const COL_TO_KEY = { contrast: "contrast_score", definition: "definition", symmetry: "symmetry", centering: "centering",
    coverage: "surface_coverage", texture: "texture", sheen: "sheen", crema: "crema_quality" };
  const r1 = (v) => Math.round(v * 10) / 10, r3 = (v) => Math.round(v * 1000) / 1000;

  function softmax(a) {
    let m = -Infinity, s = 0;
    for (const v of a) if (v > m) m = v;
    const o = Array.from(a, (v) => { const e = Math.exp(v - m); s += e; return e; });
    return o.map((v) => v / s);
  }

  /** calibration.json = {elements, policy}: port of calibration.calibrate_elements. */
  function calibrateElements(pattern, raw, cal) {
    if (pattern === "Heart" || pattern === "Monk's Head") return { count: 1, range: [1, 1], reliable: true, unit: "element", method: "fixed" };
    const c0 = cal && cal.elements && cal.elements[pattern];
    if (!c0) return null;
    let c = c0.method === "linear" && raw != null ? c0.a * raw + c0.b : c0.constant;
    c = Math.min(Math.max(c, c0.lo != null ? c0.lo : 1), c0.hi != null ? c0.hi : 16);
    const lo = Math.max(1, Math.floor(c + c0.resid_lo)), hi = Math.max(lo, Math.ceil(c + c0.resid_hi));
    const pol = cal.policy && cal.policy[pattern];
    const exactOk = pol && typeof pol === "object" ? !!pol.exact_ok : true;
    return { count: r1(c), range: [lo, hi], reliable: !!c0.reliable && exactOk, unit: c0.unit || "element", method: c0.method };
  }

  /** Port of LearnedCoach.analyze_photo_direct on the net outputs. */
  function gradeOutputs(model, out, cal) {
    const meta = model.man.meta, labels = meta.labels, cols = meta.score_columns, raw = out.reg;
    const probs = softmax(out.logits), order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const label = labels[order[0][1]], res = {};
    cols.forEach((c, i) => { res[COL_TO_KEY[c]] = r1(raw[i] * 100); });
    res.predicted_rating = r1(raw[cols.length] * 10);
    if (raw.length >= cols.length + 3) {
      const base = cols.length + 1;
      res.elements = r1(raw[base] * meta.elements_scale);
      res.cut_quality = r3(raw[base + 1]);
      const cc = calibrateElements(label, res.elements, cal);
      if (cc) { res.elements_calibrated = cc.count; res.count_range = cc.range; res.count_reliable = cc.reliable; res.count_unit = cc.unit; }
    }
    res.pattern_confidence = r3(order[0][0]);
    res.pattern_top2 = order.slice(0, 2).map(([p, i]) => [labels[i], r3(p)]);
    res.overall = r1(Object.entries(meta.overall_weights).reduce((s, [k, w]) => s + res[k === "contrast" ? "contrast_score" : k] * w, 0));
    res.pattern_identified = label;
    res.probs = Object.fromEntries(labels.map((l, i) => [l, probs[i]]));
    return res;
  }

  function grade(model, img, cal) {
    const size = model.man.input.shape[1];
    return gradeOutputs(model, model.run(toTensor(resizePIL(img, size), size)), cal);
  }

  // ---- segmenter ------------------------------------------------------------
  /** Largest 4-connected liquid component, holes filled (as crema unless the net said foam). Port of clean_label. */
  function cleanLabel(lab, S) {
    const N = S * S, comp = new Int32Array(N), stack = new Int32Array(N);
    let best = 0, bestArea = 0, id = 0;
    for (let s = 0; s < N; s++) {
      if (lab[s] < 1 || comp[s]) continue;
      id++; let top = 0, area = 0; stack[top++] = s; comp[s] = id;
      while (top) {
        const p = stack[--top]; area++;
        const x = p % S, y = (p / S) | 0;
        if (x > 0 && lab[p - 1] >= 1 && !comp[p - 1]) { comp[p - 1] = id; stack[top++] = p - 1; }
        if (x < S - 1 && lab[p + 1] >= 1 && !comp[p + 1]) { comp[p + 1] = id; stack[top++] = p + 1; }
        if (y > 0 && lab[p - S] >= 1 && !comp[p - S]) { comp[p - S] = id; stack[top++] = p - S; }
        if (y < S - 1 && lab[p + S] >= 1 && !comp[p + S]) { comp[p + S] = id; stack[top++] = p + S; }
      }
      if (area > bestArea) { bestArea = area; best = id; }
    }
    const out = new Uint8Array(N);
    if (!best) return out;
    // hole fill: whatever the component's complement doesn't reach from the border through 4-connected non-component pixels
    const outside = new Uint8Array(N); let top = 0;
    const push = (p) => { if (comp[p] !== best && !outside[p]) { outside[p] = 1; stack[top++] = p; } };
    for (let i = 0; i < S; i++) { push(i); push((S - 1) * S + i); push(i * S); push(i * S + S - 1); }
    while (top) {
      const p = stack[--top], x = p % S, y = (p / S) | 0;
      if (x > 0) push(p - 1); if (x < S - 1) push(p + 1); if (y > 0) push(p - S); if (y < S - 1) push(p + S);
    }
    for (let p = 0; p < N; p++) if (!outside[p]) out[p] = lab[p] === 2 ? 2 : 1;
    return out;
  }

  /** (3,S,S) Float32Array class probabilities of the letterboxed photo, flip-TTA averaged like Segmenter.probs. */
  function segProbs(model, rgb, S, tta) {
    const soft = (lg) => {
      const o = new Float32Array(3 * S * S);
      for (let p = 0; p < S * S; p++) {
        const a = lg[p], b = lg[S * S + p], c = lg[2 * S * S + p], m = Math.max(a, b, c);
        const ea = Math.exp(a - m), eb = Math.exp(b - m), ec = Math.exp(c - m), z = ea + eb + ec;
        o[p] = ea / z; o[S * S + p] = eb / z; o[2 * S * S + p] = ec / z;
      }
      return o;
    };
    const p0 = soft(model.run(toTensor(rgb, S, false)).logits);
    if (!tta) return p0;
    const p1 = soft(model.run(toTensor(rgb, S, true)).logits);
    for (let c = 0; c < 3; c++)
      for (let y = 0; y < S; y++)
        for (let x = 0; x < S; x++) {
          const i = (c * S + y) * S + x;
          p0[i] = 0.5 * (p0[i] + p1[(c * S + y) * S + (S - 1 - x)]);
        }
    return p0;
  }

  /** Least-squares conic fit (what cv2.fitEllipse solves) of the boundary pixels of mask -> {cx, cy, a1, a2, v1} (semi-axes). */
  function fitEllipse(mask, S) {
    const pts = [];
    for (let y = 0; y < S; y++)
      for (let x = 0; x < S; x++) {
        if (!mask[y * S + x]) continue;
        if (x === 0 || y === 0 || x === S - 1 || y === S - 1 || !mask[y * S + x - 1] || !mask[y * S + x + 1] || !mask[(y - 1) * S + x] || !mask[(y + 1) * S + x]) pts.push(x, y);
      }
    const n = pts.length / 2;
    if (n < 5) return null;
    let mx = 0, my = 0, x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let i = 0; i < n; i++) { const x = pts[2 * i], y = pts[2 * i + 1]; mx += x; my += y; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    mx /= n; my /= n;
    const sc = 100 / Math.max(x1 - x0, y1 - y0, 1);
    // normal equations of  A x^2 + B xy + C y^2 + D x + E y = 1  on centred, scaled points
    const M = Array.from({ length: 5 }, () => new Float64Array(6));
    for (let i = 0; i < n; i++) {
      const x = (pts[2 * i] - mx) * sc, y = (pts[2 * i + 1] - my) * sc, r = [x * x, x * y, y * y, x, y];
      for (let a = 0; a < 5; a++) { for (let b = 0; b < 5; b++) M[a][b] += r[a] * r[b]; M[a][5] += r[a]; }
    }
    for (let c = 0; c < 5; c++) {       // Gauss-Jordan with partial pivoting
      let p = c;
      for (let r = c + 1; r < 5; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      if (Math.abs(M[c][c]) < 1e-12) return null;
      for (let r = 0; r < 5; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k < 6; k++) M[r][k] -= f * M[c][k]; }
    }
    const [A, B, C, D, E] = M.map((r, i) => r[5] / r[i]);
    const det = 4 * A * C - B * B;
    if (!(det > 0)) return null;
    const cx = (B * E - 2 * C * D) / det, cy = (B * D - 2 * A * E) / det;      // centre: 2M c = -v
    const K = 1 - (A * cx * cx + B * cx * cy + C * cy * cy) - (D * cx + E * cy);
    if (!(K > 0)) return null;
    const tr = A + C, df = Math.sqrt((A - C) * (A - C) + B * B), l1 = (tr + df) / 2, l2 = (tr - df) / 2;
    if (!(l2 > 0)) return null;
    let vx = B / 2, vy = l1 - A;                                                // eigenvector of l1
    if (Math.abs(vx) + Math.abs(vy) < 1e-12) { vx = 1; vy = 0; }
    const nv = Math.hypot(vx, vy);
    return { cx: cx / sc + mx, cy: cy / sc + my, a1: Math.sqrt(K / l1) / sc, a2: Math.sqrt(K / l2) / sc, v1: [vx / nv, vy / nv] };
  }

  function segment(model, img, opts) {
    const S = model.man.input.shape[1], tta = !opts || opts.tta !== false, H = img.height, W = img.width;
    const lb = letterbox(img, S), p = segProbs(model, lb.rgb, S, tta), N = S * S;
    let lab = new Uint8Array(N), conf = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const a = p[i], b = p[N + i], c = p[2 * N + i];
      lab[i] = b > a ? (c > b ? 2 : 1) : (c > a ? 2 : 0);
      conf[i] = Math.max(a, b, c);
    }
    lab = cleanLabel(lab, S);
    // undo the letterbox: nearest-neighbour up to the padded square (cv2 INTER_NEAREST), crop
    const sq = Math.round(S / lb.scale), label = new Uint8Array(H * W), f = S / sq;
    for (let y = 0; y < H; y++) {
      const sy = Math.min(S - 1, Math.floor((y + lb.y0) * f));
      for (let x = 0; x < W; x++) label[y * W + x] = lab[sy * S + Math.min(S - 1, Math.floor((x + lb.x0) * f))];
    }
    let area = 0, foam = 0, sx = 0, sy = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const v = label[y * W + x]; if (v) { area++; sx += x; sy += y; if (v === 2) foam++; } }
    const res = { label, width: W, height: H, ok: area >= 0.01 * H * W, probs: p, lab, rgb: lb.rgb, size: S, letterbox: lb };
    if (!res.ok) { res.error = "No cup found by the learned segmenter."; return res; }
    let cs = 0, cn = 0;
    for (let i = 0; i < N; i++) if (lab[i]) { cs += conf[i]; cn++; }
    res.cup_center = [Math.round(sx / area), Math.round(sy / area)];
    res.cup_radius = Math.round(Math.sqrt(area / Math.PI));
    res.confidence = cn ? cs / cn : 0;
    res.coverage = foam / Math.max(area, 1);
    const cup = new Uint8Array(N);
    for (let i = 0; i < N; i++) cup[i] = lab[i] ? 1 : 0;
    res.ellipse = fitEllipse(cup, S);          // in the letterboxed frame, as the inverse net wants it
    return res;
  }

  // ---- inverse net input ------------------------------------------------------
  const IN = 112, DISC = 0.46;

  /** cv2.warpAffine(src float32 SxS, A (forward 2x3), (IN,IN), INTER_LINEAR, border 0): OpenCV's 1/32-pixel fixed point. */
  function warpAffine(src, S, A) {
    const det = A[0] * A[4] - A[1] * A[3], D = det ? 1 / det : 0;
    const a11 = A[4] * D, a22 = A[0] * D, a12 = -A[1] * D, a21 = -A[3] * D;
    const b1 = -a11 * A[2] - a12 * A[5], b2 = -a21 * A[2] - a22 * A[5];
    const M = [a11, a12, b1, a21, a22, b2], out = new Float32Array(IN * IN), rnd = (v) => Math.round(v);
    const adx = new Int32Array(IN), bdx = new Int32Array(IN);
    for (let x = 0; x < IN; x++) { adx[x] = rnd(M[0] * x * 1024); bdx[x] = rnd(M[3] * x * 1024); }
    const px = (x, y) => (x < 0 || y < 0 || x >= S || y >= S ? 0 : src[y * S + x]);
    for (let y = 0; y < IN; y++) {
      const X0 = rnd((M[1] * y + M[2]) * 1024) + 16, Y0 = rnd((M[4] * y + M[5]) * 1024) + 16;
      for (let x = 0; x < IN; x++) {
        const X = (X0 + adx[x]) >> 5, Y = (Y0 + bdx[x]) >> 5, sx = X >> 5, sy = Y >> 5, fx = (X & 31) / 32, fy = (Y & 31) / 32;
        out[y * IN + x] = (1 - fy) * ((1 - fx) * px(sx, sy) + fx * px(sx + 1, sy)) + fy * ((1 - fx) * px(sx, sy + 1) + fx * px(sx + 1, sy + 1));
      }
    }
    return out;
  }

  /** inverse.input_from_segmenter on a segment() result: {x: Uint8Array(3*IN*IN), A: [2x3 rectifier]} or null. */
  function inverseInput(seg) {
    if (!seg.ok || !seg.ellipse) return null;
    const S = seg.size, N = S * S, lab = seg.lab;
    let cupN = 0;
    for (let i = 0; i < N; i++) if (lab[i]) cupN++;
    if (cupN < 0.01 * N || cupN < 30) return null;
    const e = seg.ellipse, k = DISC * IN, v = e.v1;
    // L = k * R diag(1/a1, 1/a2) R^T  (same matrix as rectifier(): 2/w = 1/a)
    const i1 = 1 / e.a1, i2 = 1 / e.a2, L00 = k * (v[0] * v[0] * i1 + v[1] * v[1] * i2), L11 = k * (v[1] * v[1] * i1 + v[0] * v[0] * i2),
      L01 = k * v[0] * v[1] * (i1 - i2);
    const A = [L00, L01, IN / 2 - (L00 * e.cx + L01 * e.cy), L01, L11, IN / 2 - (L01 * e.cx + L11 * e.cy)];
    const pc = new Float32Array(N), pf = new Float32Array(N), grey = new Float32Array(N), rgb = seg.rgb;
    for (let i = 0; i < N; i++) {
      if (lab[i]) { pc[i] = seg.probs[N + i]; pf[i] = seg.probs[2 * N + i]; }
      // cv2 BGR2GRAY fixed point
      grey[i] = (rgb[3 * i] * 9798 + rgb[3 * i + 1] * 19235 + rgb[3 * i + 2] * 3735 + 16384) >> 15;
    }
    const wc = warpAffine(pc, S, A), wf = warpAffine(pf, S, A), wg = warpAffine(grey, S, A);
    const R = Math.trunc(DISC * IN), c0 = IN / 2, inside = new Uint8Array(IN * IN);
    let m = 0, cnt = 0;
    for (let y = 0; y < IN; y++) for (let x = 0; x < IN; x++)
      if ((x - c0) * (x - c0) + (y - c0) * (y - c0) <= R * R) { inside[y * IN + x] = 1; m += wg[y * IN + x]; cnt++; }
    m /= cnt;
    let sv = 0;
    for (let i = 0; i < IN * IN; i++) if (inside[i]) sv += (wg[i] - m) * (wg[i] - m);
    const sd = Math.sqrt(sv / cnt) + 1e-3, x = new Uint8Array(3 * IN * IN);
    for (let i = 0; i < IN * IN; i++) {
      x[i] = Math.min(255, Math.max(0, wc[i] * 255));
      x[IN * IN + i] = Math.min(255, Math.max(0, wf[i] * 255));
      x[2 * IN * IN + i] = inside[i] ? Math.min(255, Math.max(0, 128 + 48 * (wg[i] - m) / sd)) : 0;
    }
    return { x, A };
  }

  /** Port of InversePour.predict_input (flip TTA). */
  function inverse(model, xu8) {
    const fam = model.man.meta.families;
    const x0 = new Float32Array(xu8.length), x1 = new Float32Array(xu8.length);
    for (let c = 0; c < 3; c++) for (let y = 0; y < IN; y++) for (let x = 0; x < IN; x++) {
      const v = xu8[(c * IN + y) * IN + x] / 255;
      x0[(c * IN + y) * IN + x] = v; x1[(c * IN + y) * IN + (IN - 1 - x)] = v;
    }
    const o0 = model.run(x0), o1 = model.run(x1);
    const avg = (k) => { const a = softmax(o0[k]), b = softmax(o1[k]); return a.map((v, i) => 0.5 * (v + b[i])); };
    const famP = avg("family"), cntP = avg("count_v"), cntI = avg("count_i"), wingP = avg("wings");
    const am = (a) => a.indexOf(Math.max(...a));
    let ax = [o0.axis[0] - o1.axis[0], o0.axis[1] + o1.axis[1]];
    const nrm = Math.max(Math.hypot(ax[0], ax[1]), 1e-6); ax = [ax[0] / nrm, ax[1] / nrm];
    const slots = [], K = model.man.meta.slots;
    for (let i = 0; i < K; i++) {
      const r = o0.slots.subarray(i * 6, i * 6 + 6), pres = 1 / (1 + Math.exp(-r[0]));
      if (pres < 0.5) continue;
      slots.push({ p: r3(pres), wiggle: r[1] > 0, x: r[2], y0: r[3], y1: r[4], width: r[5] });
    }
    slots.sort((a, b) => 0.5 * (a.y0 + a.y1) - 0.5 * (b.y0 + b.y1));
    const cdf = []; cntP.reduce((s, v, i) => (cdf[i] = s + v), 0);
    const ss = (t) => { let i = 0; while (i < cdf.length && cdf[i] < t) i++; return i; };   // np.searchsorted(left)
    const lo = ss(0.1) + 1, hi = Math.max(ss(0.9) + 1, lo), f = am(famP);
    return { family: fam[f], family_probs: Object.fromEntries(fam.map((n, i) => [n, r3(famP[i])])), count: am(cntP) + 1,
      count_probs: cntP, count_range: [lo, hi], count_intended: am(cntI) + 1, wings: am(wingP), axis: ax, slots,
      confidence: Math.max(...famP) };
  }

  const api = { imageData, resizePIL, letterbox, toTensor, grade, gradeOutputs, calibrateElements, segment, cleanLabel,
    fitEllipse, warpAffine, inverseInput, inverse, softmax, IN };
  root.LeoPre = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
