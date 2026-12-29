/* cvkit.js — the handful of OpenCV operations LEO's classical grader uses, in plain JS (window.LeoCV).
 * Port of what latte_coach/cvkit.py + coach.py call: cv2.resize (INTER_LINEAR, fixed point), BGR2GRAY (fixed point),
 * Laplacian variance, GaussianBlur, Canny, HoughCircles (HOUGH_GRADIENT), BGR2LAB, Otsu, erode/dilate/open/close
 * (rectangular), medianBlur, adaptiveThreshold(MEAN_C), boxFilter, connectedComponents, findContours (outer, NONE),
 * contourArea / arcLength / convexHull / convexityDefects, warpAffine (INTER_NEAREST), percentile.
 * Grey / mask images are Uint8Array w*h (row-major); colour images are interleaved RGB Uint8Array. */
(function (root) {
  "use strict";

  /** round half to even (cvRound / Python round) */
  function rint(v) {
    const f = Math.floor(v), d = v - f;
    return d < 0.5 ? f : d > 0.5 ? f + 1 : (f % 2 === 0 ? f : f + 1);
  }
  const refl = (i, n) => (n === 1 ? 0 : (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i));
  const clampi = (i, n) => (i < 0 ? 0 : i >= n ? n - 1 : i);

  // ---------------------------------------------------------------- resize / grey
  /** cv2.resize(rgba image, (dw, dh), INTER_LINEAR) for 8-bit, 11-bit fixed point -> interleaved RGB */
  function resizeLinearRGB(img, dw, dh) {
    const sw = img.width, sh = img.height, src = img.data;
    if (dw === sw && dh === sh) {
      const o = new Uint8Array(sw * sh * 3);
      for (let i = 0, j = 0; i < sw * sh; i++, j += 3) { o[j] = src[i * 4]; o[j + 1] = src[i * 4 + 1]; o[j + 2] = src[i * 4 + 2]; }
      return o;
    }
    const taps = (sIn, dOut, noClamp) => {
      // hal::resize: scale = 1 / (dsize / ssize) in double, fx a float32, the 11-bit weights cvRound(float * 2048) (ties to even)
      const f = Math.fround, scale = 1 / (dOut / sIn);
      const i0 = new Int32Array(dOut), i1 = new Int32Array(dOut), a0 = new Int32Array(dOut), a1 = new Int32Array(dOut);
      for (let d = 0; d < dOut; d++) {
        let fx = f((d + 0.5) * scale - 0.5), s = Math.floor(fx);
        fx = f(fx - s);
        if (!noClamp) { if (s < 0) { fx = 0; s = 0; } if (s >= sIn - 1) { fx = 0; s = sIn - 1; } }   // x only: rows are clipped instead
        i0[d] = Math.min(Math.max(s, 0), sIn - 1); i1[d] = Math.min(Math.max(s + 1, 0), sIn - 1);
        a0[d] = rint(f(f(1 - fx) * 2048)); a1[d] = rint(f(fx * 2048));
      }
      return { i0, i1, a0, a1 };
    };
    const cx = taps(sw, dw), cy = taps(sh, dh, true);
    const need = new Uint8Array(sh);
    for (let y = 0; y < dh; y++) { need[cy.i0[y]] = 1; need[cy.i1[y]] = 1; }
    const hrow = new Array(sh), out = new Uint8Array(dw * dh * 3);
    for (let y = 0; y < sh; y++) {
      if (!need[y]) continue;
      const r = new Int32Array(dw * 3), rb = y * sw * 4;
      for (let x = 0; x < dw; x++) {
        const p0 = rb + cx.i0[x] * 4, p1 = rb + cx.i1[x] * 4, w0 = cx.a0[x], w1 = cx.a1[x];
        r[x * 3] = src[p0] * w0 + src[p1] * w1; r[x * 3 + 1] = src[p0 + 1] * w0 + src[p1 + 1] * w1; r[x * 3 + 2] = src[p0 + 2] * w0 + src[p1 + 2] * w1;
      }
      hrow[y] = r;
    }
    for (let y = 0; y < dh; y++) {
      const r0 = hrow[cy.i0[y]], r1 = hrow[cy.i1[y]], b0 = cy.a0[y], b1 = cy.a1[y], o = y * dw * 3;
      if (b1 === 0 || b0 === 0) { const r = b1 === 0 ? r0 : r1; for (let k = 0; k < dw * 3; k++) out[o + k] = (r[k] + 1023) >> 11; continue; }
      for (let k = 0; k < dw * 3; k++) {
        // OpenCV's vectorised vertical pass: ((b0*(S0>>4))>>16 + (b1*(S1>>4))>>16 + 2) >> 2
        out[o + k] = (((b0 * (r0[k] >> 4)) >> 16) + ((b1 * (r1[k] >> 4)) >> 16) + 2) >> 2;
      }
    }
    return out;
  }

  /** cv2.cvtColor(.., COLOR_BGR2GRAY) on interleaved RGB (fixed point 14) */
  function gray(rgb, n) {
    const g = new Uint8Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 3) g[i] = (rgb[j] * 9798 + rgb[j + 1] * 19235 + rgb[j + 2] * 3735 + 16384) >> 15;
    return g;
  }

  /** variance of the 3x3 Laplacian (cvkit.sharpness) */
  function sharpness(g, w, h) {
    let s = 0, s2 = 0;
    for (let y = 0; y < h; y++) {
      const ym = refl(y - 1, h) * w, y0 = y * w, yp = refl(y + 1, h) * w;
      for (let x = 0; x < w; x++) {
        const xm = refl(x - 1, w), xp = refl(x + 1, w);
        const v = g[ym + x] + g[yp + x] + g[y0 + xm] + g[y0 + xp] - 4 * g[y0 + x];
        s += v; s2 += v * v;
      }
    }
    const n = w * h, m = s / n;
    return s2 / n - m * m;
  }

  // ---------------------------------------------------------------- filters
  /** the WebAssembly SIMD loops of ml/nn.js when that is loaded and the browser has them (same bits out, faster), else null */
  const simd = () => (root.LeoNN ? root.LeoNN.simd() : null);
  /** separable float filter on a Uint8Array/Float32Array plane, BORDER_REFLECT_101 -> Float32Array */
  function sepFilter(src, w, h, kx, ky) {
    const S = simd();
    if (S) {
      const n = w * h, nx = kx.length, ny = ky.length, c = S.at(8 * (nx + ny) + 4 * (2 * n + (w + nx) + (h + ny) * w));
      const cy = c + 8 * nx, s = cy + 8 * ny, o = s + 4 * n, line = o + 4 * n;
      S.f64.set(kx, c >> 3); S.f64.set(ky, cy >> 3); S.f32.set(src, s >> 2);
      S.x.sep(s, w, h, c, nx, cy, ny, o, line, line + 4 * (w + nx));
      return S.f32.slice(o >> 2, (o >> 2) + n);
    }
    const rx = (kx.length - 1) >> 1, ry = (ky.length - 1) >> 1, tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    const xi = new Int32Array(kx.length);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let a = 0;
        for (let k = 0; k < kx.length; k++) a += kx[k] * src[row + refl(x + k - rx, w)];
        tmp[row + x] = a;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let a = 0;
        for (let k = 0; k < ky.length; k++) a += ky[k] * tmp[refl(y + k - ry, h) * w + x];
        out[y * w + x] = a;
      }
    }
    return out;
  }
  function gaussKernel(ksize, sigma) {
    const k = new Float64Array(ksize), c = (ksize - 1) / 2;
    let s = 0;
    for (let i = 0; i < ksize; i++) { k[i] = Math.exp(-((i - c) * (i - c)) / (2 * sigma * sigma)); s += k[i]; }
    for (let i = 0; i < ksize; i++) k[i] /= s;
    return k;
  }
  /** cv2.GaussianBlur(uint8, (k,k), sigma) -> Uint8Array; OpenCV's bit-exact path (kernel in 1/256, two integer passes) */
  function gaussianBlur8(g, w, h, ksize, sigma) {
    // sigma <= 0 with a 3/5/7 kernel: OpenCV's fixed small kernels (exact in 1/256)
    const SMALL = { 3: [64, 128, 64], 5: [16, 64, 96, 64, 16], 7: [8, 28, 56, 72, 56, 28, 8] }, r = (ksize - 1) >> 1;
    let c;
    if (!(sigma > 0) && SMALL[ksize]) c = SMALL[ksize].slice();
    else { c = Array.from(gaussKernel(ksize, sigma), (v) => Math.round(v * 256)); c[r] += 256 - c.reduce((a, b) => a + b, 0); }
    const hp = new Int32Array(w * h), o = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let a = 0;
        for (let k = 0; k < ksize; k++) a += c[k] * g[row + refl(x + k - r, w)];
        hp[row + x] = a;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let a = 0;
        for (let k = 0; k < ksize; k++) a += c[k] * hp[refl(y + k - r, h) * w + x];
        o[y * w + x] = (a + 32768) >> 16;
      }
    }
    return o;
  }
  /** cv2.blur(float32 plane, (k,k)) (BORDER_REFLECT_101) */
  function boxBlurF(src, w, h, k) {
    const kk = new Float64Array(k).fill(1 / k);
    return sepFilter(src, w, h, kk, kk);
  }
  /** cv2.boxFilter(uint8, k) with BORDER_REPLICATE, normalised, rounded to uint8 */
  function boxFilter8Replicate(src, w, h, k) {
    const r = (k - 1) >> 1, tmp = new Int32Array(w * h), out = new Uint8Array(w * h), inv = 1 / (k * k);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let s = 0;
      for (let t = -r; t <= r; t++) s += src[row + clampi(t, w)];
      for (let x = 0; x < w; x++) {
        tmp[row + x] = s;
        s += src[row + clampi(x + r + 1, w)] - src[row + clampi(x - r, w)];
      }
    }
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let t = -r; t <= r; t++) s += tmp[clampi(t, h) * w + x];
      for (let y = 0; y < h; y++) {
        out[y * w + x] = Math.min(255, Math.round(s * inv));
        s += tmp[clampi(y + r + 1, h) * w + x] - tmp[clampi(y - r, h) * w + x];
      }
    }
    return out;
  }

  /** erode (min) / dilate (max) with a k x k rectangle; pixels outside the image never vote (cv2's default border) */
  function morph(src, w, h, k, isMax, region) {
    const r = (k - 1) >> 1, tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
    const S = !region && simd();
    if (S) {
      const n = w * h, W = (w + 15) & ~15, s = S.at(2 * n + W + k + 16 + (h + k) * W);
      S.u8.set(src, s);
      S.x.morph(s, w, h, k, isMax ? 1 : 0, s + n, s + 2 * n);
      return S.u8.slice(s + n, s + 2 * n);
    }
    const y0 = region ? region.y0 : 0, y1 = region ? region.y1 : h;
    for (let y = Math.max(0, y0 - r); y < Math.min(h, y1 + r); y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let m = isMax ? 0 : 255;
        const a = Math.max(0, x - r), b = Math.min(w - 1, x + r);
        if (isMax) { for (let i = a; i <= b; i++) if (src[row + i] > m) m = src[row + i]; }
        else { for (let i = a; i <= b; i++) if (src[row + i] < m) m = src[row + i]; }
        tmp[row + x] = m;
      }
    }
    for (let y = y0; y < y1; y++) {
      const a = Math.max(0, y - r), b = Math.min(h - 1, y + r);
      for (let x = 0; x < w; x++) {
        let m = isMax ? 0 : 255;
        if (isMax) { for (let i = a; i <= b; i++) if (tmp[i * w + x] > m) m = tmp[i * w + x]; }
        else { for (let i = a; i <= b; i++) if (tmp[i * w + x] < m) m = tmp[i * w + x]; }
        out[y * w + x] = m;
      }
    }
    return out;
  }
  const erode = (s, w, h, k, reg) => morph(s, w, h, k, false, reg);
  const dilate = (s, w, h, k, reg) => morph(s, w, h, k, true, reg);
  const opening = (s, w, h, k) => dilate(erode(s, w, h, k), w, h, k);
  const closing = (s, w, h, k) => erode(dilate(s, w, h, k), w, h, k);

  /** cv2.medianBlur(uint8, 5) (replicate border) inside a box, rest 0 */
  function median5(src, w, h, box) {
    const out = new Uint8Array(w * h), v = new Uint8Array(25);
    const bx0 = box ? box.x0 : 0, bx1 = box ? box.x1 : w, by0 = box ? box.y0 : 0, by1 = box ? box.y1 : h;
    const S = simd();
    if (S) {
      const n = w * h, s = S.at(2 * n + (h + 4) * (w + 20));
      S.u8.set(src, s); S.u8.fill(0, s + n, s + 2 * n);
      S.x.median5(s, w, h, bx0, bx1, by0, by1, s + n, s + 2 * n);
      return S.u8.slice(s + n, s + 2 * n);
    }
    for (let y = by0; y < by1; y++) {
      for (let x = bx0; x < bx1; x++) {
        let n = 0;
        for (let dy = -2; dy <= 2; dy++) {
          const row = clampi(y + dy, h) * w;
          for (let dx = -2; dx <= 2; dx++) v[n++] = src[row + clampi(x + dx, w)];
        }
        // selection of the 13th smallest by insertion sort
        for (let i = 1; i < 25; i++) { const t = v[i]; let j = i - 1; while (j >= 0 && v[j] > t) { v[j + 1] = v[j]; j--; } v[j + 1] = t; }
        out[y * w + x] = v[12];
      }
    }
    return out;
  }

  // ---------------------------------------------------------------- thresholds
  /** cv2.threshold(THRESH_OTSU) threshold of a uint8 sample (getThreshVal_Otsu_8u) */
  function otsu(hist, n) {
    let mu = 0;
    for (let i = 0; i < 256; i++) mu += i * hist[i];
    mu /= n;
    let q1 = 0, mu1 = 0, best = -1, thr = 0;
    for (let i = 0; i < 256; i++) {
      const p = hist[i] / n, pq = q1;
      q1 += p;
      const q2 = 1 - q1;
      if (Math.min(q1, q2) < 1.1920929e-7 || Math.max(q1, q2) >= 1 - 1.1920929e-7) { mu1 = q1 ? (mu1 * pq + i * p) / q1 : 0; continue; }
      mu1 = (mu1 * pq + i * p) / q1;
      const mu2 = (mu - q1 * mu1) / q2, s = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
      if (s > best) { best = s; thr = i; }
    }
    return thr;
  }

  // ---------------------------------------------------------------- colour
  /** cv2 BGR2LAB (8-bit): returns {L, a, b} Uint8Arrays; floating point formula, rounded */
  /** cv2.cvtColor(.., COLOR_BGR2LAB) on 8-bit, bit-exact: OpenCV's fixed-point RGB2Lab_b (gamma LUT, 12-bit XYZ coefficients, cube-root LUT). */
  let labTabs = null;
  function lab8(rgb, n) {
    if (!labTabs) {
      const f = Math.fround, gamma = new Int32Array(256), cbrt = new Int32Array(3072);
      for (let i = 0; i < 256; i++) {
        const x = i / 255, g = x <= 809 / 20000 ? x / (323 / 25) : Math.pow((x + 11 / 200) / (1 + 11 / 200), 12 / 5);
        gamma[i] = rint(2040 * g);
      }
      const lthresh = f(216 / 24389), lscale = f(841 / 108), lbias = f(16 / 116);
      for (let i = 0; i < 3072; i++) {
        const x = i / 2040;
        cbrt[i] = rint(32768 * f(x < lthresh ? x * lscale + lbias : Math.cbrt(x)));
      }
      const W = [0.950456, 1, 1.088754], M = [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]];
      labTabs = { gamma, cbrt, C: M.map((r, i) => r.map((c) => rint(4096 * c / W[i]))) };
    }
    const { gamma, cbrt, C } = labTabs, L = new Uint8Array(n), A = new Uint8Array(n), B = new Uint8Array(n);
    const [c0, c1, c2] = C[0], [c3, c4, c5] = C[1], [c6, c7, c8] = C[2], cl = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const r = gamma[rgb[j]], g = gamma[rgb[j + 1]], b = gamma[rgb[j + 2]];
      const fX = cbrt[(r * c0 + g * c1 + b * c2 + 2048) >> 12], fY = cbrt[(r * c3 + g * c4 + b * c5 + 2048) >> 12], fZ = cbrt[(r * c6 + g * c7 + b * c8 + 2048) >> 12];
      L[i] = cl((296 * fY - 1336934 + 16384) >> 15);
      A[i] = cl((500 * (fX - fY) + 128 * 32768 + 16384) >> 15);
      B[i] = cl((200 * (fY - fZ) + 128 * 32768 + 16384) >> 15);
    }
    return { L, a: A, b: B };
  }

  // ---------------------------------------------------------------- edges / Hough
  function sobel3(g, w, h, replicate) {
    const dx = new Int16Array(w * h), dy = new Int16Array(w * h), ix = (i, n) => (replicate ? clampi(i, n) : refl(i, n));
    for (let y = 0; y < h; y++) {
      const ym = ix(y - 1, h) * w, y0 = y * w, yp = ix(y + 1, h) * w;
      for (let x = 0; x < w; x++) {
        const xm = ix(x - 1, w), xp = ix(x + 1, w);
        dx[y0 + x] = (g[ym + xp] + 2 * g[y0 + xp] + g[yp + xp]) - (g[ym + xm] + 2 * g[y0 + xm] + g[yp + xm]);
        dy[y0 + x] = (g[yp + xm] + 2 * g[yp + x] + g[yp + xp]) - (g[ym + xm] + 2 * g[ym + x] + g[ym + xp]);
      }
    }
    return { dx, dy };
  }

  /** cv2.Canny from precomputed derivatives (L1 gradient, aperture 3) -> Uint8Array 0/1 */
  function canny(dx, dy, w, h, low, high) {
    const W = w + 2, mag = new Int32Array(W * (h + 2));
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) mag[(y + 1) * W + x + 1] = Math.abs(dx[y * w + x]) + Math.abs(dy[y * w + x]);
    const TG22 = 13573, st = new Uint8Array(w * h), stack = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const j = (y + 1) * W + x + 1, m = mag[j];
        if (m <= low) continue;
        const xs = dx[y * w + x], ys = dy[y * w + x], ax = Math.abs(xs), ay = Math.abs(ys) * 32768, tg22x = ax * TG22;
        let ok;
        if (ay < tg22x) ok = m > mag[j - 1] && m >= mag[j + 1];
        else {
          const tg67x = tg22x + ax * 65536;
          if (ay > tg67x) ok = m > mag[j - W] && m >= mag[j + W];
          else { const s = (xs ^ ys) < 0 ? -1 : 1; ok = m > mag[j - W - s] && m > mag[j + W + s]; }
        }
        if (!ok) continue;
        if (m > high) { st[y * w + x] = 2; stack.push(y * w + x); } else st[y * w + x] = 1;
      }
    }
    while (stack.length) {
      const p = stack.pop(), x = p % w, y = (p / w) | 0;
      for (let dy2 = -1; dy2 <= 1; dy2++) for (let dx2 = -1; dx2 <= 1; dx2++) {
        const xx = x + dx2, yy = y + dy2;
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        const q = yy * w + xx;
        if (st[q] === 1) { st[q] = 2; stack.push(q); }
      }
    }
    const out = new Uint8Array(w * h);
    for (let i = 0; i < out.length; i++) out[i] = st[i] === 2 ? 1 : 0;
    return out;
  }

  /** cv2.HoughCircles(HOUGH_GRADIENT) -> [[x, y, r], ...] strongest first: OpenCV 4.13 hough.cpp (HoughCirclesGradient, the threaded
   *  accumulate / find-centres / estimate-radius path), float32 arithmetic emulated with Math.fround. */
  function houghCircles(g, w, h, dp, minDist, param1, param2, minRadius, maxRadius) {
    const f = Math.fround, SHIFT = 10, ONE = 1 << SHIFT;
    dp = Math.max(f(dp), 1); const idp = f(1 / dp);
    const { dx, dy } = sobel3(g, w, h, true);
    const edges = canny(dx, dy, w, h, Math.max(1, Math.floor(param1 / 2)), param1);
    const acols = Math.ceil(w * idp), arows = Math.ceil(h * idp), astep = acols + 2, arowsT = arows + 2, accum = new Int32Array(astep * arowsT);
    const nzx = [], nzy = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        if (!edges[p]) continue;
        const vx = dx[p], vy = dy[p];
        if (vx === 0 && vy === 0) continue;
        const mag = f(Math.sqrt(f(vx * vx + vy * vy)));
        if (mag < 1) continue;
        nzx.push(x); nzy.push(y);
        let sx = rint(f(f(f(vx * idp) * ONE) / mag)), sy = rint(f(f(f(vy * idp) * ONE) / mag));
        const x0 = rint(f(f(x * idp) * ONE)), y0 = rint(f(f(y * idp) * ONE));
        for (let k = 0; k < 2; k++) {
          let x1 = x0 + minRadius * sx, y1 = y0 + minRadius * sy;
          for (let r = minRadius; r <= maxRadius; x1 += sx, y1 += sy, r++) {
            const x2 = x1 >> SHIFT, y2 = y1 >> SHIFT;
            if (x2 < 0 || y2 < 0 || x2 >= acols || y2 >= arows) break;
            accum[y2 * astep + x2]++;
          }
          sx = -sx; sy = -sy;
        }
      }
    }
    const nz = nzx.length;
    if (nz <= 0) return [];
    const thr = Math.round(param2), centers = [];
    for (let y = 1; y < arowsT - 1; y++) {
      for (let x = 1; x < astep - 1; x++) {
        const b = y * astep + x, v = accum[b];
        if (v > thr && v > accum[b - 1] && v >= accum[b + 1] && v > accum[b - astep] && v >= accum[b + astep]) centers.push(b);
      }
    }
    if (!centers.length) return [];
    centers.sort((a, b) => accum[b] - accum[a] || a - b);              // hough_cmp_gt
    const X = Float32Array.from(nzx), Y = Float32Array.from(nzy);
    const minR2 = f(minRadius * minRadius), maxR2 = f(maxRadius * maxRadius), nBinsPerDr = 10;
    const nBins = rint(f(f((maxRadius - minRadius) / dp) * nBinsPerDr)), bins = new Int32Array(nBins);
    const binOf = (r2) => Math.max(0, Math.min(nBins - 1, rint(f(f(f(f(Math.sqrt(r2)) - minRadius) / dp) * nBinsPerDr))));
    // bin(r2) is monotone: tabulate it per integer r2, marking the (rare) cells that hold a bin boundary as -1 (computed exactly)
    const lutN = Math.ceil(maxR2) + 2, lut = new Int16Array(lutN);
    for (let k = 0; k < lutN; k++) { const lo = binOf(k), hi = binOf(f(k + 1 - 1e-4)); lut[k] = lo === hi ? lo : -1; }
    const est = [];
    // the vote below in SIMD: same float32 arithmetic, points and tables copied in once
    const S = simd();
    let vote = null;
    if (S) {
      const m = (nz + 3) & ~3, px = S.at(12 * m + 4 * (nBins + 2) + 2 * lutN), py = px + 4 * m, rare = py + 4 * m, bn = rare + 4 * m, lt = bn + 4 * (nBins + 2);
      S.f32.fill(1e9, px >> 2, rare >> 2); S.f32.set(X, px >> 2); S.f32.set(Y, py >> 2);
      for (let k = 0; k < lutN; k++) S.i16[(lt >> 1) + k] = lut[k] < 0 ? nBins + 1 : lut[k];
      S.i16[lt >> 1] = nBins;                                    // floor(r2) = 0 stands for "outside the radius range" (minRadius >= 1)
      const all = S.i32.subarray(bn >> 2, (bn >> 2) + nBins + 2);
      vote = minR2 < 1 ? null : (cx, cy) => {
        all.fill(0);
        const k = S.x.hough(px, py, m, cx, cy, minR2, maxR2, lt, nBins, bn, rare);
        for (let i = 0; i < k; i++) all[binOf(S.f32[(rare >> 2) + i])]++;
        bins.set(all.subarray(0, nBins));
        return m - all[nBins];
      };
    }
    for (const ofs of centers) {
      const yy = (ofs / astep) | 0, xx = ofs - yy * astep, cxf = f(f(xx + 0.5) * dp), cyf = f(f(yy + 0.5) * dp);
      bins.fill(0);
      let nzCount = 0;
      if (vote) nzCount = vote(cxf, cyf);
      else for (let j = 0; j < nz; j++) {
        const ddx = cxf - X[j], ddy = cyf - Y[j], r2 = f(f(ddx * ddx) + f(ddy * ddy));
        if (minR2 <= r2 && r2 <= maxR2) {
          nzCount++;
          const b = lut[r2 | 0];
          bins[b >= 0 ? b : binOf(r2)]++;
        }
      }
      let maxCount = 0, rBest = 0;
      if (nzCount > thr) {
        for (let j = nBins - 1; j > 0; j--) {
          if (bins[j]) {
            const upbin = j; let cur = 0;
            for (; j > upbin - nBinsPerDr && j >= 0; j--) cur += bins[j];
            const rCur = f(f(f(f(f(upbin + j) / 2) / nBinsPerDr) * dp) + minRadius);
            if (f(cur * rBest) >= f(maxCount * rCur) || (rBest < 1.1920929e-7 && cur >= maxCount)) { rBest = rCur; maxCount = cur; }
          }
        }
      }
      if (maxCount > thr) est.push([cxf, cyf, rBest, maxCount]);
    }
    est.sort((a, b) => b[3] - a[3] || b[2] - a[2] || a[0] - b[0] || a[1] - b[1]);   // cmpAccum
    const minD2 = f(f(minDist) * f(minDist)), circles = [];
    for (const c of est) {                                                           // RemoveOverlaps
      let ok = true;
      for (const k of circles) { const ddx = f(c[0] - k[0]), ddy = f(c[1] - k[1]); if (f(f(ddx * ddx) + f(ddy * ddy)) < minD2) { ok = false; break; } }
      if (ok) circles.push(c);
    }
    return circles.map((c) => [c[0], c[1], c[2]]);
  }

  // ---------------------------------------------------------------- components / contours
  /** 8-connected components of mask>0: {labels Int32Array, areas[] (index 1..n)} */
  function components8(mask, w, h) {
    const lab = new Int32Array(w * h), areas = [0], stack = new Int32Array(w * h);
    let n = 0;
    for (let s = 0; s < w * h; s++) {
      if (!mask[s] || lab[s]) continue;
      n++; let top = 0, a = 0; stack[top++] = s; lab[s] = n;
      while (top) {
        const p = stack[--top], x = p % w, y = (p / w) | 0; a++;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
          const q = yy * w + xx;
          if (mask[q] && !lab[q]) { lab[q] = n; stack[top++] = q; }
        }
      }
      areas.push(a);
    }
    return { labels: lab, areas, n };
  }

  const DX = [1, 1, 0, -1, -1, -1, 0, 1], DY = [0, -1, -1, -1, 0, 1, 1, 1];
  /** cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_NONE): [{x: Int32Array, y: Int32Array}] (Suzuki border following) */
  function outerContours(mask, w, h) {
    const W = w + 2, bin = new Uint8Array(W * (h + 2));
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) bin[(y + 1) * W + x + 1] = 1;
    const cc = components8(mask, w, h), seen = new Uint8Array(cc.n + 1), out = [];
    const off = DX.map((d, i) => d + DY[i] * W);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const l = cc.labels[y * w + x];
        if (!l || seen[l]) continue;
        seen[l] = 1;
        const i0 = (y + 1) * W + x + 1, xs = [], ys = [];
        let s = 4, i1 = -1;
        const sEnd0 = 4;
        do { s = (s - 1) & 7; if (bin[i0 + off[s]]) { i1 = i0 + off[s]; break; } } while (s !== sEnd0);
        if (i1 < 0) { out.push({ x: Int32Array.of(x), y: Int32Array.of(y) }); continue; }
        let i3 = i0, px = x, py = y, guard = 0;
        for (;;) {
          let i4;
          for (;;) { s++; i4 = i3 + off[s & 7]; if (bin[i4]) break; }
          s &= 7;
          xs.push(px); ys.push(py);
          px += DX[s]; py += DY[s];
          if ((i4 === i0 && i3 === i1) || ++guard > 4 * w * h) break;
          i3 = i4; s = (s + 4) & 7;
        }
        out.push({ x: Int32Array.from(xs), y: Int32Array.from(ys) });
      }
    }
    return out;
  }
  function contourArea(c) {
    let a = 0; const n = c.x.length;
    for (let i = 0; i < n; i++) { const j = (i + 1) % n; a += c.x[i] * c.y[j] - c.x[j] * c.y[i]; }
    return Math.abs(a) / 2;
  }
  function arcLength(c) {
    let p = 0; const n = c.x.length;
    for (let i = 0; i < n; i++) { const j = (i + 1) % n; p += Math.hypot(c.x[j] - c.x[i], c.y[j] - c.y[i]); }
    return p;
  }
  /** number of convexity defects deeper than `thr` px (coach._deep_defects) */
  function deepDefects(c, thr) {
    const n = c.x.length;
    if (n < 4) return 0;
    const ord = Array.from({ length: n }, (_, i) => i).sort((a, b) => c.x[a] - c.x[b] || c.y[a] - c.y[b] || a - b);
    const cross = (o, a, b) => (c.x[a] - c.x[o]) * (c.y[b] - c.y[o]) - (c.y[a] - c.y[o]) * (c.x[b] - c.x[o]);
    const pts = ord.filter((v, i) => i === 0 || c.x[v] !== c.x[ord[i - 1]] || c.y[v] !== c.y[ord[i - 1]]);
    if (pts.length < 3) return 0;
    const lo = [];
    for (const p of pts) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    const up = [];
    for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
    const hull = lo.slice(0, -1).concat(up.slice(0, -1));
    if (hull.length < 3) return 0;
    hull.sort((a, b) => a - b);
    let count = 0;
    for (let k = 0; k < hull.length; k++) {
      const a = hull[k], b = hull[(k + 1) % hull.length];
      const len = Math.hypot(c.x[b] - c.x[a], c.y[b] - c.y[a]);
      if (len < 1e-9) continue;
      let best = 0;
      for (let i = (a + 1) % n; i !== b; i = (i + 1) % n) {
        const d = Math.abs(cross(a, b, i)) / len;
        if (d > best) best = d;
      }
      if (best > thr) count++;
    }
    return count;
  }

  // ---------------------------------------------------------------- warp / stats
  /** cv2.getRotationMatrix2D */
  function rotationMatrix(cx, cy, angle, scale) {
    const a = scale * Math.cos(angle * Math.PI / 180), b = scale * Math.sin(angle * Math.PI / 180);
    return [a, b, (1 - a) * cx - b * cy, -b, a, b * cx + (1 - a) * cy];
  }
  /** cv2.warpAffine(uint8 mask, M, (w,h), INTER_NEAREST, border 0) with OpenCV's 10-bit fixed point */
  function warpNearest(src, w, h, M) {
    const det = M[0] * M[4] - M[1] * M[3], D = det ? 1 / det : 0;
    const a11 = M[4] * D, a22 = M[0] * D, a12 = -M[1] * D, a21 = -M[3] * D;
    const b1 = -a11 * M[2] - a12 * M[5], b2 = -a21 * M[2] - a22 * M[5], S = 1024;
    const out = new Uint8Array(w * h), adx = new Int32Array(w), bdx = new Int32Array(w);
    for (let x = 0; x < w; x++) { adx[x] = rint(a11 * x * S); bdx[x] = rint(a21 * x * S); }
    for (let y = 0; y < h; y++) {
      const X0 = rint((a12 * y + b1) * S) + 512, Y0 = rint((a22 * y + b2) * S) + 512;
      for (let x = 0; x < w; x++) {
        const X = (X0 + adx[x]) >> 10, Y = (Y0 + bdx[x]) >> 10;
        if (X >= 0 && Y >= 0 && X < w && Y < h) out[y * w + x] = src[Y * w + X];
      }
    }
    return out;
  }
  /** np.percentile(values, q) (linear), values a Uint8Array */
  function percentile(vals, q) {
    const hist = new Int32Array(256);
    for (let i = 0; i < vals.length; i++) hist[vals[i]]++;
    const n = vals.length, pos = (q / 100) * (n - 1), lo = Math.floor(pos), f = pos - lo;
    const at = (k) => { let c = 0; for (let v = 0; v < 256; v++) { c += hist[v]; if (c > k) return v; } return 255; };
    const a = at(lo), b = at(Math.min(lo + 1, n - 1));
    return a + (b - a) * f;
  }


  // ---------------------------------------------------------------- ops for the video coach / spout trainer
  /** cv2.absdiff(uint8, uint8) */
  function absdiff8(a, b) { const o = new Uint8Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i]; return o; }
  /** cv2.threshold(THRESH_BINARY): 255 where v > thr */
  function thresholdBinary(a, thr) { const o = new Uint8Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] > thr ? 255 : 0; return o; }
  /** cv2.bitwise_and(a, b) on masks */
  function bitAnd(a, b) { const o = new Uint8Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] & b[i]; return o; }
  /** cv2.circle(mask, (cx, cy), r, val, -1): OpenCV's midpoint filler, spans clipped to the image; returns the mask (w*h) */
  function fillCircle(w, h, cx, cy, r, val) {
    const mask = new Uint8Array(w * h), v = val == null ? 255 : val;
    const hline = (yy, x0, x1) => { if (yy < 0 || yy >= h) return; for (let xx = Math.max(x0, 0); xx <= Math.min(x1, w - 1); xx++) mask[yy * w + xx] = v; };
    for (let err = 0, dx = r, dy = 0, plus = 1, minus = r * 2 - 1; dx >= dy;) {
      hline(cy - dy, cx - dx, cx + dx); hline(cy + dy, cx - dx, cx + dx);
      hline(cy - dx, cx - dy, cx + dy); hline(cy + dx, cx - dy, cx + dy);
      dy++; err += plus; plus += 2;
      const m = err <= 0 ? 0 : -1;
      err -= minus & m; dx += m; minus -= m & 2;
    }
    return mask;
  }
  /** cv2.connectedComponentsWithStats(mask, 8): {n (incl. background 0), labels, stats Int32Array(n*5: x, y, w, h, area), cents Float64Array(n*2)}.
   *  OpenCV numbers components by the 2x2 block scan that finds them first (row pair, then column pair), which this reproduces. */
  function componentStats(mask, w, h) {
    const lab = new Int32Array(w * h), stack = new Int32Array(w * h), bw = (w + 1) >> 1, comps = [];
    for (let s = 0; s < w * h; s++) {
      if (!mask[s] || lab[s]) continue;
      const id = comps.length + 1;
      let top = 0, area = 0, sx = 0, sy = 0, x0 = w, y0 = h, x1 = -1, y1 = -1, key = Infinity;
      stack[top++] = s; lab[s] = id;
      while (top) {
        const p = stack[--top], x = p % w, y = (p / w) | 0, k = (y >> 1) * bw + (x >> 1);
        area++; sx += x; sy += y; if (k < key) key = k;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy; if (yy < 0 || yy >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx; if (xx < 0 || xx >= w) continue;
            const q = yy * w + xx;
            if (mask[q] && !lab[q]) { lab[q] = id; stack[top++] = q; }
          }
        }
      }
      comps.push({ id, key, st: [x0, y0, x1 - x0 + 1, y1 - y0 + 1, area], c: [sx / area, sy / area] });
    }
    const n = comps.length + 1, order = comps.slice().sort((a, b) => a.key - b.key), remap = new Int32Array(n), st = [0, 0, 0, 0, 0], cs = [0, 0];
    order.forEach((c, i) => { remap[c.id] = i + 1; st.push(...c.st); cs.push(...c.c); });
    if (comps.length > 1) for (let i = 0; i < lab.length; i++) if (lab[i]) lab[i] = remap[lab[i]];
    return { n, labels: lab, stats: Int32Array.from(st), cents: Float64Array.from(cs) };
  }
  /** cv2.cvtColor(BGR2HSV) on 8-bit (H 0-179), bit-exact fixed point; input interleaved RGB -> {H, S, V} */
  let hsvTabs = null;
  function hsv8(rgb, n) {
    if (!hsvTabs) {
      const sdiv = new Int32Array(256), hdiv = new Int32Array(256);
      for (let i = 1; i < 256; i++) { sdiv[i] = rint((255 * 4096) / i); hdiv[i] = rint((180 * 4096) / (6 * i)); }
      hsvTabs = { sdiv, hdiv };
    }
    const { sdiv, hdiv } = hsvTabs, H = new Uint8Array(n), S = new Uint8Array(n), V = new Uint8Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const r = rgb[j], g = rgb[j + 1], b = rgb[j + 2];
      const v = Math.max(r, g, b), diff = v - Math.min(r, g, b);
      let hh = v === r ? g - b : v === g ? b - r + 2 * diff : r - g + 4 * diff;
      hh = (hh * hdiv[diff] + 2048) >> 12;
      if (hh < 0) hh += 180;
      H[i] = hh; S[i] = (diff * sdiv[v] + 2048) >> 12; V[i] = v;
    }
    return { H, S, V };
  }
  /** cv2.inRange on an HSV triple -> 255 / 0 */
  function inRangeHSV(hsv, lo, hi) {
    const n = hsv.H.length, o = new Uint8Array(n);
    for (let i = 0; i < n; i++) o[i] = (hsv.H[i] >= lo[0] && hsv.H[i] <= hi[0] && hsv.S[i] >= lo[1] && hsv.S[i] <= hi[1] && hsv.V[i] >= lo[2] && hsv.V[i] <= hi[2]) ? 255 : 0;
    return o;
  }

  root.LeoCV = { rint, refl, resizeLinearRGB, gray, sharpness, gaussianBlur8, boxBlurF, boxFilter8Replicate, erode, dilate, opening, closing,
    median5, otsu, lab8, sobel3, canny, houghCircles, components8, outerContours, contourArea, arcLength, deepDefects, rotationMatrix, sepFilter, gaussKernel,
    warpNearest, percentile, absdiff8, thresholdBinary, bitAnd, fillCircle, componentStats, hsv8, inRangeHSV };
  if (typeof module !== "undefined" && module.exports) module.exports = root.LeoCV;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
