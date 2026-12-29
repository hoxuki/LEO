/* The SIMD kernels of web/ml/nn.js (WebAssembly, fixed-width simd128: Chrome 91, Firefox 89, Safari 16.4).
 * scripts/build_web_kernels.py compiles this file and embeds the result in nn.js. Tensors are NCHW float32.
 *
 * Dense convolutions (1x1 and k x k alike) become one matrix product: the K = ci*kh*kw inputs of 8 output pixels are
 * packed side by side, and a 4-output x 8-pixel micro-kernel sums them without touching memory in between. */
#include <wasm_simd128.h>
#define EXPORT(n) __attribute__((export_name(#n))) void n
#define INLINE static inline __attribute__((always_inline))
typedef float f32;

INLINE v128_t vexp(v128_t x) {                                   /* Cephes expf, ~1e-7 relative */
  x = wasm_f32x4_min(wasm_f32x4_max(x, wasm_f32x4_splat(-87.3f)), wasm_f32x4_splat(87.3f));
  v128_t n = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(1.44269504088896341f)));
  x = wasm_f32x4_sub(x, wasm_f32x4_mul(n, wasm_f32x4_splat(0.693359375f)));
  x = wasm_f32x4_add(x, wasm_f32x4_mul(n, wasm_f32x4_splat(2.12194440e-4f)));
  v128_t y = wasm_f32x4_splat(1.9875691500e-4f);
#define STEP(c) y = wasm_f32x4_add(wasm_f32x4_mul(y, x), wasm_f32x4_splat(c))
  STEP(1.3981999507e-3f); STEP(8.3334519073e-3f); STEP(4.1665795894e-2f); STEP(1.6666665459e-1f); STEP(5.0000001201e-1f);
  STEP(1.0f); STEP(1.0f);
  return wasm_f32x4_mul(y, wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23));
}

INLINE v128_t vact(v128_t v, int kind) {
  const v128_t one = wasm_f32x4_splat(1.0f);
  /* below -40 both curves are < 1e-15: exactly 0 there, or the leftovers turn subnormal downstream and run 10x slower */
  const v128_t live = wasm_f32x4_gt(v, wasm_f32x4_splat(-40.0f));
  if (kind == 1) return wasm_v128_and(live, wasm_f32x4_div(v, wasm_f32x4_add(one, vexp(wasm_f32x4_neg(v)))));    /* silu */
  if (kind == 2) return wasm_f32x4_max(v, wasm_f32x4_splat(0.0f));                          /* relu */
  return wasm_v128_and(live, wasm_f32x4_div(one, wasm_f32x4_add(one, vexp(wasm_f32x4_neg(v)))));                 /* sigmoid */
}

EXPORT(act)(f32 *a, int n, int kind) {
  int i = 0;
  for (; i + 4 <= n; i += 4) wasm_v128_store(a + i, vact(wasm_v128_load(a + i), kind));
  if (i < n) {
    f32 t[4] = {0};
    for (int k = i; k < n; k++) t[k - i] = a[k];
    wasm_v128_store(t, vact(wasm_v128_load(t), kind));
    for (int k = i; k < n; k++) a[k] = t[k - i];
  }
}

EXPORT(add)(const f32 *a, const f32 *b, f32 *o, int n) {
  int i = 0;
  for (; i + 4 <= n; i += 4) wasm_v128_store(o + i, wasm_f32x4_add(wasm_v128_load(a + i), wasm_v128_load(b + i)));
  for (; i < n; i++) o[i] = a[i] + b[i];
}

/* copy C planes of H x W into planes with a zero border */
static void pad(const f32 *in, f32 *out, int C, int H, int W, int ph, int pw) {
  const int PW = W + 2 * pw, PH = H + 2 * ph;
  for (int c = 0; c < C; c++)
    for (int y = 0; y < PH; y++, out += PW) {
      const int iy = y - ph;
      for (int x = 0; x < PW; x++) out[x] = 0;
      if (iy >= 0 && iy < H) __builtin_memcpy(out + pw, in + (c * H + iy) * W, W * sizeof(f32));
    }
}

/* out[r][0..8] = bias[r] + sum_k w[k][r] * x[k][0..8] for 4 outputs r */
INLINE void micro(const f32 *x, const f32 *w, const f32 *bias, int K, v128_t *o) {
  v128_t a0 = wasm_v128_load32_splat(bias), a1 = a0, b0 = wasm_v128_load32_splat(bias + 1), b1 = b0;
  v128_t c0 = wasm_v128_load32_splat(bias + 2), c1 = c0, d0 = wasm_v128_load32_splat(bias + 3), d1 = d0;
  for (int k = 0; k < K; k++, x += 8, w += 4) {
    const v128_t x0 = wasm_v128_load(x), x1 = wasm_v128_load(x + 4);
    v128_t s = wasm_v128_load32_splat(w);
    a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(s, x0)); a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(s, x1));
    s = wasm_v128_load32_splat(w + 1);
    b0 = wasm_f32x4_add(b0, wasm_f32x4_mul(s, x0)); b1 = wasm_f32x4_add(b1, wasm_f32x4_mul(s, x1));
    s = wasm_v128_load32_splat(w + 2);
    c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(s, x0)); c1 = wasm_f32x4_add(c1, wasm_f32x4_mul(s, x1));
    s = wasm_v128_load32_splat(w + 3);
    d0 = wasm_f32x4_add(d0, wasm_f32x4_mul(s, x0)); d1 = wasm_f32x4_add(d1, wasm_f32x4_mul(s, x1));
  }
  o[0] = a0; o[1] = a1; o[2] = b0; o[3] = b1; o[4] = c0; o[5] = c1; o[6] = d0; o[7] = d1;
}

/* dense conv. w: [ceil(co/4)][K][4], bias: padded to a multiple of 4,
 * tmp: ci*(H+2ph)*(W+2pw) floats when padded or strided, then K*tile floats (tile = the 32K-float rule below) */
EXPORT(dense)(const f32 *in, const f32 *w, const f32 *bias, f32 *out, f32 *tmp, int ci, int H, int W, int co,
              int kh, int kw, int s, int ph, int pw, int OH, int OW) {
  const int P = OH * OW, K = ci * kh * kw, PW = W + 2 * pw, plane = PW * (H + 2 * ph);
  int tile = (32768 / K) & ~7;
  if (tile < 8) tile = 8;
  if (ph || pw) { pad(in, tmp, ci, H, W, ph, pw); in = tmp; tmp += ci * plane; }
  for (int t = 0; t < P; t += tile) {
    const int te = t + tile < P ? t + tile : P;
    f32 *q = tmp;
    for (int p = t; p < te; p += 8) {
      int at[8], n = te - p < 8 ? te - p : 8, run = kh == 1 && kw == 1 && s == 1 && n == 8;
      for (int j = 0; j < n; j++) at[j] = ((p + j) / OW) * s * PW + ((p + j) % OW) * s;
      for (int c = 0; c < ci; c++)
        for (int ky = 0; ky < kh; ky++)
          for (int kx = 0; kx < kw; kx++, q += 8) {
            const f32 *src = in + c * plane + ky * PW + kx;
            if (run) { wasm_v128_store(q, wasm_v128_load(src + p)); wasm_v128_store(q + 4, wasm_v128_load(src + p + 4)); }
            else { int j = 0; for (; j < n; j++) q[j] = src[at[j]]; for (; j < 8; j++) q[j] = 0; }
          }
    }
    for (int o = 0; o < co; o += 4) {
      const f32 *wo = w + o * K;
      const int rows = co - o < 4 ? co - o : 4;
      q = tmp;
      for (int p = t; p < te; p += 8, q += 8 * K) {
        v128_t r[8];
        micro(q, wo, bias + o, K, r);
        if (te - p >= 8)
          for (int k = 0; k < rows; k++) { f32 *d = out + (o + k) * P + p; wasm_v128_store(d, r[2 * k]); wasm_v128_store(d + 4, r[2 * k + 1]); }
        else
          for (int k = 0; k < rows; k++) __builtin_memcpy(out + (o + k) * P + p, r + 2 * k, (te - p) * sizeof(f32));
      }
    }
  }
}

INLINE v128_t row(const f32 *p, int s) {                         /* 4 pixels, every s-th */
  return s == 1 ? wasm_v128_load(p) : wasm_i32x4_shuffle(wasm_v128_load(p), wasm_v128_load(p + 4), 0, 2, 4, 6);
}

INLINE void depthwise(const f32 *in, const f32 *w, const f32 *bias, f32 *out, f32 *tmp, int C, int H, int W, int k,
                      int s, int pd, int OH, int OW) {
  const int PW = W + 2 * pd;
  for (int c = 0; c < C; c++, w += k * k, in += H * W) {
    pad(in, tmp, 1, H, W, pd, pd);
    const v128_t b = wasm_v128_load32_splat(bias + c);
    for (int y = 0; y < OH; y++, out += OW) {
      const f32 *src = tmp + y * s * PW;
      int x = 0;
      for (; x + 16 <= OW; x += 16) {
        v128_t a0 = b, a1 = b, a2 = b, a3 = b;
        for (int ky = 0; ky < k; ky++)
          for (int kx = 0; kx < k; kx++) {
            const f32 *p = src + ky * PW + x * s + kx;
            const v128_t m = wasm_v128_load32_splat(w + ky * k + kx);
            a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(m, row(p, s))); a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(m, row(p + 4 * s, s)));
            a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(m, row(p + 8 * s, s))); a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(m, row(p + 12 * s, s)));
          }
        wasm_v128_store(out + x, a0); wasm_v128_store(out + x + 4, a1); wasm_v128_store(out + x + 8, a2); wasm_v128_store(out + x + 12, a3);
      }
      for (; x < OW; x += 4) {                                   /* reads up to 7 floats past the plane: tmp has slack */
        v128_t a = b;
        for (int ky = 0; ky < k; ky++)
          for (int kx = 0; kx < k; kx++)
            a = wasm_f32x4_add(a, wasm_f32x4_mul(wasm_v128_load32_splat(w + ky * k + kx), row(src + ky * PW + x * s + kx, s)));
        if (OW - x >= 4) wasm_v128_store(out + x, a);
        else __builtin_memcpy(out + x, &a, (OW - x) * sizeof(f32));
      }
    }
  }
}

EXPORT(dw)(const f32 *in, const f32 *w, const f32 *bias, f32 *out, f32 *tmp, int C, int H, int W, int k, int s, int pd,
           int OH, int OW) {
  if (k == 3 && s == 1) depthwise(in, w, bias, out, tmp, C, H, W, 3, 1, pd, OH, OW);
  else if (k == 5 && s == 1) depthwise(in, w, bias, out, tmp, C, H, W, 5, 1, pd, OH, OW);
  else if (k == 3) depthwise(in, w, bias, out, tmp, C, H, W, 3, 2, pd, OH, OW);
  else depthwise(in, w, bias, out, tmp, C, H, W, 5, 2, pd, OH, OW);
}

/* ---- image and simulator loops (cvkit.js, seam_sim.js): bit-identical to their JavaScript versions ------------------- */

/* HoughCircles, one candidate centre: histogram the edge points' radii. lut maps floor(r2) to a bin; lut[0] and every
 * r2 outside [lo, hi] go to bin `none`; cells holding a bin boundary map to none + 1 and their r2 is listed for the caller */
__attribute__((export_name("hough"))) int hough(const f32 *X, const f32 *Y, int n, f32 cx, f32 cy, f32 lo, f32 hi,
                                                const short *lut, int none, int *bins, f32 *rare) {
  const v128_t vx = wasm_f32x4_splat(cx), vy = wasm_f32x4_splat(cy), l = wasm_f32x4_splat(lo), h = wasm_f32x4_splat(hi);
  int nr = 0;
  for (int j = 0; j < n; j += 4) {                               /* the caller pads X, Y to 4 with points out of range */
    const v128_t dx = wasm_f32x4_sub(vx, wasm_v128_load(X + j)), dy = wasm_f32x4_sub(vy, wasm_v128_load(Y + j));
    const v128_t r2 = wasm_f32x4_add(wasm_f32x4_mul(dx, dx), wasm_f32x4_mul(dy, dy));
    const v128_t in = wasm_v128_and(wasm_f32x4_ge(r2, l), wasm_f32x4_le(r2, h));
    int i[4]; f32 r[4];
    wasm_v128_store(i, wasm_v128_and(wasm_i32x4_trunc_sat_f32x4(r2), in));
    wasm_v128_store(r, r2);
    for (int k = 0; k < 4; k++) {
      const int b = lut[i[k]];
      bins[b]++;
      if (b > none) rare[nr++] = r[k];
    }
  }
  return nr;
}

/* Jacobi sweeps of the pressure solve: floats in, doubles inside, floats out. E/W/S/N: 1.0 where that neighbour is in the cup.
 * P and Q need n floats of slack on both sides. Returns 1 when the result is in Q. */
__attribute__((export_name("jacobi"))) int jacobi(f32 *P, f32 *Q, const f32 *div, const f32 *E, const f32 *W, const f32 *S,
                                                  const f32 *N, const f32 *inv, int n, int iters) {
#define D(p) wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(p))
#define IF(m, v) wasm_v128_and(v, wasm_f64x2_gt(D(m), zero))
  const v128_t zero = wasm_f64x2_splat(0.0);
  const int t = n * n;
  for (int it = 0; it < iters; it++) {
    for (int p = 0; p < t; p += 2) {
      v128_t a = wasm_f64x2_add(IF(E + p, D(P + p + 1)), IF(W + p, D(P + p - 1)));
      a = wasm_f64x2_add(wasm_f64x2_add(a, IF(S + p, D(P + p + n))), IF(N + p, D(P + p - n)));
      a = wasm_f64x2_mul(wasm_f64x2_sub(a, D(div + p)), D(inv + p));
      wasm_v128_store64_lane(Q + p, wasm_f32x4_demote_f64x2_zero(a), 0);
    }
    f32 *x = P; P = Q; Q = x;
  }
  return iters & 1;
}

/* one line of a separable filter: out[x] = sum_k c[k] * src[x + k*step], doubles inside */
INLINE void fir(const f32 *src, int step, const double *c, int k, f32 *out, int n) {
  int x = 0;
  for (; x + 4 <= n; x += 4) {
    v128_t a = wasm_f64x2_splat(0.0), b = a;
    for (int j = 0; j < k; j++) {
      const v128_t v = wasm_v128_load(src + x + j * step), m = wasm_v128_load64_splat(c + j);
      a = wasm_f64x2_add(a, wasm_f64x2_mul(m, wasm_f64x2_promote_low_f32x4(v)));
      b = wasm_f64x2_add(b, wasm_f64x2_mul(m, wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(v, v, 2, 3, 2, 3))));
    }
    wasm_v128_store(out + x, wasm_i32x4_shuffle(wasm_f32x4_demote_f64x2_zero(a), wasm_f32x4_demote_f64x2_zero(b), 0, 1, 4, 5));
  }
  for (; x < n; x++) {
    double a = 0;
    for (int j = 0; j < k; j++) a += c[j] * src[x + j * step];
    out[x] = (f32)a;
  }
}
INLINE int refl(int i, int n) { while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i; return i; }

/* BORDER_REFLECT_101. line: w + kx floats; tmp: (h + ky) * w floats */
EXPORT(sep)(const f32 *src, int w, int h, const double *cx, int kx, const double *cy, int ky, f32 *out, f32 *line, f32 *tmp) {
  const int rx = (kx - 1) >> 1, ry = (ky - 1) >> 1;
  for (int y = 0; y < h; y++, src += w) {
    __builtin_memcpy(line + rx, src, w * sizeof(f32));
    for (int i = 0; i < rx; i++) { line[i] = src[refl(i - rx, w)]; line[rx + w + i] = src[refl(w + i, w)]; }
    fir(line, 1, cx, kx, tmp + (ry + y) * w, w);
  }
  for (int i = 0; i < ry; i++) {
    __builtin_memcpy(tmp + i * w, tmp + (ry + refl(i - ry, h)) * w, w * sizeof(f32));
    __builtin_memcpy(tmp + (ry + h + i) * w, tmp + (ry + refl(h + i, h)) * w, w * sizeof(f32));
  }
  for (int y = 0; y < h; y++) fir(tmp + y * w, w, cy, ky, out + y * w, w);
}

/* k x k erode (max = 0) / dilate (max = 1); pixels outside the image never vote. tmp: (w + k + 16) + (h + k) * W bytes, W = w rounded up to 16 */
typedef unsigned char u8;
EXPORT(morph)(const u8 *src, int w, int h, int k, int max, u8 *out, u8 *tmp) {
  const int r = (k - 1) >> 1, W = (w + 15) & ~15;
  const v128_t none = wasm_u8x16_splat(max ? 0 : 255);
  u8 *line = tmp, *mid = tmp + W + 2 * r + 16;
#define PICK(a, b) (max ? wasm_u8x16_max(a, b) : wasm_u8x16_min(a, b))
  for (int i = 0; i < W + 2 * r; i++) line[i] = max ? 0 : 255;
  for (int i = 0; i < r * W; i += 16) { wasm_v128_store(mid + i, none); wasm_v128_store(mid + (r + h) * W + i, none); }
  for (int y = 0; y < h; y++) {
    __builtin_memcpy(line + r, src + y * w, w);
    for (int x = 0; x < W; x += 16) {
      v128_t a = none;
      for (int j = 0; j < k; j++) a = PICK(a, wasm_v128_load(line + x + j));
      wasm_v128_store(mid + (r + y) * W + x, a);
    }
  }
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x += 16) {
      v128_t a = none;
      for (int j = 0; j < k; j++) a = PICK(a, wasm_v128_load(mid + (y + j) * W + x));
      if (w - x >= 16) wasm_v128_store(out + y * w + x, a);
      else __builtin_memcpy(out + y * w + x, &a, w - x);
    }
}

/* 5 x 5 median of rows y0..y1, columns x0..x1 (replicated border). tmp: (h + 4) * (w + 20) bytes */
EXPORT(median5)(const u8 *src, int w, int h, int x0, int x1, int y0, int y1, u8 *out, u8 *tmp) {
  const int W = w + 20;
  for (int y = 0; y < h + 4; y++) {
    const u8 *s = src + (y < 2 ? 0 : y - 2 >= h ? h - 1 : y - 2) * w;
    u8 *d = tmp + y * W;
    d[0] = d[1] = s[0];
    __builtin_memcpy(d + 2, s, w);
    for (int i = w + 2; i < W; i++) d[i] = s[w - 1];
  }
  for (int y = y0; y < y1; y++)
    for (int x = x0; x < x1; x += 16) {
      v128_t v[25];
      for (int j = 0; j < 25; j++) v[j] = wasm_v128_load(tmp + (y + j / 5) * W + x + j % 5);
      for (int i = 0; i < 13; i++)                               /* 13 selection passes: v[12] is the 13th smallest */
        for (int j = i + 1; j < 25; j++) {
          const v128_t lo = wasm_u8x16_min(v[i], v[j]);
          v[j] = wasm_u8x16_max(v[i], v[j]); v[i] = lo;
        }
      if (x1 - x >= 16) wasm_v128_store(out + y * w + x, v[12]);
      else __builtin_memcpy(out + y * w + x, v + 12, x1 - x);
    }
}
