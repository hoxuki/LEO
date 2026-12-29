/* nn.js — zero-dependency CNN inference for LEO's exported graphs (see README.md).
 *   LeoNN.load(manifest, bin, opts)  -> Model        (bin: ArrayBuffer | Uint8Array; manifest: object | JSON string)
 *   LeoNN.fetchModel(baseUrl)        -> Promise<Model>   (fetches <baseUrl>.json + .bin)
 *   model.run(Float32Array CHW)      -> { outputName: Float32Array } (copies; buffers are reused between runs)
 *   model.shapes                     -> tensor name -> [C,H,W]
 * NCHW float32. The convolutions and activations run in a small WebAssembly SIMD module (scripts/web_kernels.c, embedded
 * below); a browser without it, or load(..., {wasm: false}), gets the plain JavaScript kernels. Weights and activations
 * live in one block of memory laid out at load time (activations recycled by liveness), so a run allocates only its outputs.
 */
(function (root) {
  "use strict";

  // ---- fp16 -> fp32 via a 64K table (built once) --------------------------
  let F16 = null;
  function f16table() {
    if (F16) return F16;
    F16 = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
      F16[h] = e === 0 ? s * m * 5.960464477539063e-8
        : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * Math.pow(2, e - 15);
    }
    return F16;
  }
  function decodeF16(bytes, n) {
    const t = f16table(), out = new Float32Array(n);
    // explicit little-endian read (no alignment assumptions)
    for (let i = 0; i < n; i++) out[i] = t[bytes[2 * i] | (bytes[2 * i + 1] << 8)];
    return out;
  }

  // ---- WebAssembly SIMD ------------------------------------------------------
  const KERNELS = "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";   // web_kernels.c 8e14eb44d732
  let MODULE;                                 // undefined: not tried yet, null: not available
  function wasmModule() {
    if (MODULE !== undefined) return MODULE;
    try { MODULE = new WebAssembly.Module(Uint8Array.from(atob(KERNELS), (c) => c.charCodeAt(0))); } catch (e) { MODULE = null; }
    return MODULE;
  }
  /** a shared instance for the image loops (cvkit.js): {x: exports, at(bytes) -> byte offset of a
   *  scratch block of that size, u8, f32...: views of the memory}; null without WebAssembly SIMD. Valid until the next at(). */
  let SHARED;
  function simd() {
    if (SHARED !== undefined) return SHARED;
    const mod = wasmModule();
    if (!mod) return (SHARED = null);
    const memory = new WebAssembly.Memory({ initial: 64 }), x = new WebAssembly.Instance(mod, { env: { memory } }).exports;
    const s = { x, at(bytes) {
      const need = 65536 + bytes - memory.buffer.byteLength;
      if (need > 0) memory.grow(Math.ceil(need / 65536));
      if (!s.u8 || s.u8.buffer !== memory.buffer) {
        const b = memory.buffer;
        s.u8 = new Uint8Array(b); s.i16 = new Int16Array(b); s.i32 = new Int32Array(b); s.f32 = new Float32Array(b); s.f64 = new Float64Array(b);
      }
      return 65536;
    } };
    return (SHARED = s);
  }
  const ACT = { silu: 1, relu: 2, sigmoid: 3 };
  const align = (n) => (n + 3) & ~3;          // in floats: every block starts on 16 bytes

  /** which SIMD kernel runs this conv: "dense", "dw" (depthwise) or null (the general JavaScript loop) */
  function kernelOf(op) {
    const k = op.k[0], s = op.stride[0], pd = op.pad[0];
    if (op.dilation[0] !== 1 || op.dilation[1] !== 1 || s !== op.stride[1]) return null;
    if (op.groups === 1) return k === 1 && op.k[1] === 1 && (pd || op.pad[1]) ? null : "dense";
    return op.groups === op.cin && op.cin === op.cout && k === op.k[1] && pd === op.pad[1] && (k === 3 || k === 5) && (s === 1 || s === 2) ? "dw" : null;
  }

  // ---- JavaScript kernels ----------------------------------------------------
  function activate(a, off, n, kind) {
    const end = off + n;
    if (kind === "silu") for (let i = off; i < end; i++) { const v = a[i]; a[i] = v / (1 + Math.exp(-v)); }
    else if (kind === "relu") for (let i = off; i < end; i++) { if (a[i] < 0) a[i] = 0; }
    else if (kind === "sigmoid") for (let i = off; i < end; i++) a[i] = 1 / (1 + Math.exp(-a[i]));
  }

  // pointwise 1x1, stride 1: out[o,:] = b[o] + sum_i w[o,i] * in[i,:]; 4 output channels per pass,
  // pixels tiled so the four accumulators stay in cache
  function conv1x1(inp, W, wo, bo, out, ci, co, P, act) {
    const TILE = 512;
    for (let o = 0; o < co; o += 4) {
      const nb = Math.min(4, co - o);
      for (let p0 = 0; p0 < P; p0 += TILE) {
        const p1 = Math.min(P, p0 + TILE);
        for (let r = 0; r < nb; r++) out.fill(W[bo + o + r], (o + r) * P + p0, (o + r) * P + p1);
        if (nb === 4) {
          const o0 = o * P, o1 = o0 + P, o2 = o1 + P, o3 = o2 + P;
          for (let i = 0; i < ci; i++) {
            const w0 = W[wo + o * ci + i], w1 = W[wo + (o + 1) * ci + i],
              w2 = W[wo + (o + 2) * ci + i], w3 = W[wo + (o + 3) * ci + i], ib = i * P;
            for (let p = p0; p < p1; p++) {
              const x = inp[ib + p];
              out[o0 + p] += w0 * x; out[o1 + p] += w1 * x; out[o2 + p] += w2 * x; out[o3 + p] += w3 * x;
            }
          }
        } else {
          for (let r = 0; r < nb; r++) {
            const ob = (o + r) * P;
            for (let i = 0; i < ci; i++) {
              const w = W[wo + (o + r) * ci + i], ib = i * P;
              for (let p = p0; p < p1; p++) out[ob + p] += w * inp[ib + p];
            }
          }
        }
      }
    }
    if (act) activate(out, 0, co * P, act);
  }

  // general conv (grouped / depthwise / strided / padded / dilated): tap-wise row accumulation,
  // valid output ranges are precomputed per tap so no bounds checks sit in the inner loop
  function convGeneral(inp, W, wo, bo, out, ci, H, Wd, co, g, kh, kw, sh, sw, ph, pw, dh, dw, OH, OW, act) {
    const cpg = ci / g, opg = co / g, plane = OH * OW;
    for (let o = 0; o < co; o++) {
      const ob = o * plane, gi = (o / opg) | 0;
      out.fill(W[bo + o], ob, ob + plane);
      for (let i = 0; i < cpg; i++) {
        const ib = (gi * cpg + i) * H * Wd, wb = wo + (o * cpg + i) * kh * kw;
        for (let ky = 0; ky < kh; ky++) {
          const dy = ky * dh - ph;
          let y0 = dy < 0 ? Math.ceil(-dy / sh) : 0;
          let y1 = Math.min(OH - 1, Math.floor((H - 1 - dy) / sh));
          for (let kx = 0; kx < kw; kx++) {
            const w = W[wb + ky * kw + kx];
            if (w === 0) continue;
            const dx = kx * dw - pw;
            const x0 = dx < 0 ? Math.ceil(-dx / sw) : 0;
            const x1 = Math.min(OW - 1, Math.floor((Wd - 1 - dx) / sw));
            if (x1 < x0) continue;
            for (let oy = y0; oy <= y1; oy++) {
              let ip = ib + (oy * sh + dy) * Wd + x0 * sw + dx, op = ob + oy * OW + x0;
              const oe = ob + oy * OW + x1;
              if (sw === 1) for (; op <= oe; op++, ip++) out[op] += w * inp[ip];
              else for (; op <= oe; op++, ip += sw) out[op] += w * inp[ip];
            }
          }
        }
      }
    }
    if (act) activate(out, 0, co * plane, act);
  }

  function adaptiveAvg(inp, out, C, H, W, OH, OW) {
    for (let c = 0; c < C; c++)
      for (let oy = 0; oy < OH; oy++) {
        const y0 = Math.floor(oy * H / OH), y1 = Math.ceil((oy + 1) * H / OH);
        for (let ox = 0; ox < OW; ox++) {
          const x0 = Math.floor(ox * W / OW), x1 = Math.ceil((ox + 1) * W / OW);
          let s = 0;
          for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) s += inp[c * H * W + y * W + x];
          out[c * OH * OW + oy * OW + ox] = s / ((y1 - y0) * (x1 - x0));
        }
      }
  }

  // torch.nn.functional.interpolate (size given, no scale_factor): scale = in/out
  function upsample(inp, out, C, H, W, OH, OW, mode, alignCorners) {
    const sy = alignCorners ? (OH > 1 ? (H - 1) / (OH - 1) : 0) : H / OH;
    const sx = alignCorners ? (OW > 1 ? (W - 1) / (OW - 1) : 0) : W / OW;
    const y0 = new Int32Array(OH), y1 = new Int32Array(OH), ly = new Float32Array(OH);
    const x0 = new Int32Array(OW), x1 = new Int32Array(OW), lx = new Float32Array(OW);
    const axis = (n, inN, scale, a0, a1, l) => {
      for (let d = 0; d < n; d++) {
        if (mode === "nearest") { a0[d] = a1[d] = Math.min(inN - 1, Math.floor(d * scale)); l[d] = 0; continue; }
        let s = alignCorners ? d * scale : (d + 0.5) * scale - 0.5;
        if (s < 0) s = 0;
        const i0 = Math.min(Math.floor(s), inN - 1);
        a0[d] = i0; a1[d] = Math.min(i0 + 1, inN - 1); l[d] = s - i0;
      }
    };
    axis(OH, H, sy, y0, y1, ly); axis(OW, W, sx, x0, x1, lx);
    for (let c = 0; c < C; c++) {
      const ib = c * H * W, ob = c * OH * OW;
      for (let y = 0; y < OH; y++) {
        const r0 = ib + y0[y] * W, r1 = ib + y1[y] * W, fy = ly[y], gy = 1 - fy;
        for (let x = 0; x < OW; x++) {
          const fx = lx[x];
          out[ob + y * OW + x] = gy * ((1 - fx) * inp[r0 + x0[x]] + fx * inp[r0 + x1[x]])
            + fy * ((1 - fx) * inp[r1 + x0[x]] + fx * inp[r1 + x1[x]]);
        }
      }
    }
  }

  const prod = (s) => s.reduce((a, b) => a * b, 1);
  const convOut = (n, k, s, p, d) => Math.floor((n + 2 * p - d * (k - 1) - 1) / s) + 1;

  class Model {
    constructor(man, bin, opts) {
      this.man = man;
      this._plan();
      const raw = decodeF16(bin instanceof Uint8Array ? bin : new Uint8Array(bin), man.weights);
      const mod = opts && opts.wasm === false ? null : wasmModule();
      if (mod) try { this._layout(raw, mod); } catch (e) { this.x = null; }      // e.g. no memory for the block: plain JavaScript
      if (!this.x) this._layout(raw, null);
    }

    /** One block of memory: weights (packed for their kernel), activations, scratch. this.x = the SIMD exports or null. */
    _layout(raw, mod) {
      const sh = this.shapes, ops = this.man.ops;
      let end = mod ? 16384 : 0;                                  // in floats; the module's own stack and data sit below 64 KB
      const take = (n) => { const at = end; end += align(n); return at; };
      this.x = null; this.W = raw; this.conv = new Array(ops.length).fill(null);
      let scratch = 0;
      const packs = [];
      if (mod) ops.forEach((op, i) => {
        if (op.w === undefined) return;
        const kind = op.op === "conv" ? kernelOf(op) : null;
        if (!kind) {                                              // JavaScript reads these weights: moved as they are
          const n = op.op === "conv" ? op.cout * (op.cin / op.groups) * op.k[0] * op.k[1] : op.cin * op.cout;
          packs.push([op, this.conv[i] = { kind, n, w: take(n), b: take(op.cout) }]);
          return;
        }
        const [, H, W] = sh[op.in[0]], plane = (H + 2 * op.pad[0]) * (W + 2 * op.pad[1]), K = op.cin * op.k[0] * op.k[1];
        const c = this.conv[i] = { kind, w: take(kind === "dense" ? align(op.cout) * K : op.cout * op.k[0] * op.k[1]), b: take(op.cout), K };
        packs.push([op, c]);
        scratch = Math.max(scratch, kind === "dw" ? plane + 16 : (op.pad[0] || op.pad[1] ? op.cin * plane : 0) + K * Math.max(8, Math.floor(32768 / K) & ~7));
      });
      // activations: replay the run's lifetimes once, handing dead slots to later tensors
      const free = [], slot = {}, at = {};
      const drop = (name, i) => { if (this.last[name] === i && slot[name]) { free.push(slot[name]); slot[name] = null; } };
      const place = (name) => {
        const n = prod(sh[name]);
        let best = -1;
        for (let k = 0; k < free.length; k++) if (free[k].n >= n && (best < 0 || free[k].n < free[best].n)) best = k;
        slot[name] = best >= 0 ? free.splice(best, 1)[0] : { at: take(n), n: align(n) };
        at[name] = slot[name].at;
      };
      place(this.man.input.name);
      ops.forEach((op, i) => {
        // element-wise ops may write over a dying input; a mul's broadcast operand stays live until after
        // the op (its slot can be larger than it is and would be overwritten mid-loop)
        if (op.op === "act" || op.op === "add" || op.op === "mul") { drop(op.in[0], i); if (op.op === "add") drop(op.in[1], i); }
        place(op.out);
        op.in.forEach((n) => drop(n, i));
      });
      this.tmp = take(scratch) * 4;
      let F;
      if (mod) {
        const memory = new WebAssembly.Memory({ initial: Math.ceil(end * 4 / 65536) });
        const x = new WebAssembly.Instance(mod, { env: { memory } }).exports;
        F = new Float32Array(memory.buffer);
        for (const [op, c] of packs) {
          if (!c.kind) F.set(raw.subarray(op.w, op.w + c.n), c.w);
          else if (c.kind === "dw") F.set(raw.subarray(op.w, op.w + op.cout * op.k[0] * op.k[1]), c.w);
          else for (let o = 0; o < op.cout; o++) for (let k = 0, d = c.w + (o & ~3) * c.K + (o & 3), w = op.w + o * c.K; k < c.K; k++) F[d + 4 * k] = raw[w + k];
          F.set(raw.subarray(op.b, op.b + op.cout), c.b);
        }
        this.x = x; this.W = F;                                   // the unpacked copy can go
      } else F = new Float32Array(end);
      this.T = {};
      for (const n in at) this.T[n] = F.subarray(at[n], at[n] + prod(sh[n]));
    }

    // shape inference + last-use table
    _plan() {
      const sh = { [this.man.input.name]: this.man.input.shape.slice() };
      const last = {};
      this.man.ops.forEach((op, i) => {
        const a = sh[op.in[0]];
        let o;
        switch (op.op) {
          case "conv":
            o = [op.cout, convOut(a[1], op.k[0], op.stride[0], op.pad[0], op.dilation[0]),
              convOut(a[2], op.k[1], op.stride[1], op.pad[1], op.dilation[1])]; break;
          case "act": case "add": case "mul": o = a.slice(); break;
          case "gap": o = [a[0], 1, 1]; break;
          case "adaptive_avg": o = [a[0], op.size[0], op.size[1]]; break;
          case "flatten": o = [prod(a), 1, 1]; break;
          case "linear": o = [op.cout, 1, 1]; break;
          case "upsample": { const s = op.size || sh[op.in[1]].slice(1); o = [a[0], s[0], s[1]]; break; }
          case "concat": o = [op.in.reduce((s, n) => s + sh[n][0], 0), a[1], a[2]]; break;
          case "softmax": o = a.slice(); break;
          default: throw new Error("LeoNN: unknown op " + op.op);
        }
        sh[op.out] = o;
        op.in.forEach((n) => { last[n] = i; });
      });
      Object.values(this.man.outputs).forEach((n) => { last[n] = Infinity; });
      this.shapes = sh; this.last = last;
    }

    run(input) {
      const man = this.man, W = this.W, sh = this.shapes, T = this.T, x = this.x, inName = man.input.name;
      if (input.length !== prod(sh[inName])) throw new Error("LeoNN: input length " + input.length + " != " + prod(sh[inName]));
      T[inName].set(input);
      const act = x ? (t, n, kind) => x.act(t.byteOffset, n, ACT[kind]) : (t, n, kind) => activate(t, 0, n, kind);
      man.ops.forEach((op, i) => {
        const a = T[op.in[0]], as = sh[op.in[0]], os = sh[op.out], out = T[op.out];
        const c = this.conv[i], w0 = c ? c.w : op.w, b0 = c ? c.b : op.b;
        switch (op.op) {
          case "conv": {
            const [kh, kw] = op.k;
            if (c && c.kind) {
              if (c.kind === "dense") x.dense(a.byteOffset, c.w * 4, c.b * 4, out.byteOffset, this.tmp, op.cin, as[1], as[2], op.cout, kh, kw, op.stride[0], op.pad[0], op.pad[1], os[1], os[2]);
              else x.dw(a.byteOffset, c.w * 4, c.b * 4, out.byteOffset, this.tmp, op.cout, as[1], as[2], kh, op.stride[0], op.pad[0], os[1], os[2]);
              if (op.act) act(out, out.length, op.act);
            } else if (kh === 1 && kw === 1 && op.groups === 1 && op.stride[0] === 1 && op.stride[1] === 1 && !op.pad[0] && !op.pad[1])
              conv1x1(a, W, w0, b0, out, as[0], op.cout, as[1] * as[2], op.act);
            else
              convGeneral(a, W, w0, b0, out, as[0], as[1], as[2], op.cout, op.groups, kh, kw, op.stride[0], op.stride[1],
                op.pad[0], op.pad[1], op.dilation[0], op.dilation[1], os[1], os[2], op.act);
            break;
          }
          case "act": {   // may alias its input (released above), which is fine element-wise
            const n = out.length;
            if (out.byteOffset !== a.byteOffset) out.set(a);
            act(out, n, op.fn); break;
          }
          case "add": {
            const b = T[op.in[1]], n = out.length;
            if (x) x.add(a.byteOffset, b.byteOffset, out.byteOffset, n);
            else for (let k = 0; k < n; k++) out[k] = a[k] + b[k];
            break;
          }
          case "mul": {   // [C,H,W] * [C,1,1]
            const s = T[op.in[1]], P = as[1] * as[2];
            for (let c = 0; c < as[0]; c++) { const m = s[c], ob = c * P; for (let p = 0; p < P; p++) out[ob + p] = a[ob + p] * m; }
            break;
          }
          case "gap": {
            const P = as[1] * as[2];
            for (let c = 0; c < as[0]; c++) { let s = 0; for (let p = c * P, e = p + P; p < e; p++) s += a[p]; out[c] = s / P; }
            break;
          }
          case "adaptive_avg": adaptiveAvg(a, out, as[0], as[1], as[2], os[1], os[2]); break;
          case "flatten": for (let k = 0; k < out.length; k++) out[k] = a[k]; break;
          case "linear": {
            const cin = op.cin;
            for (let o = 0; o < op.cout; o++) {
              let s = W[b0 + o];
              for (let k = 0, wb = w0 + o * cin; k < cin; k++) s += W[wb + k] * a[k];
              out[o] = s;
            }
            if (op.act) act(out, op.cout, op.act);
            break;
          }
          case "upsample": upsample(a, out, as[0], as[1], as[2], os[1], os[2], op.mode, !!op.align_corners); break;
          case "concat": { let off = 0; op.in.forEach((n) => { out.set(T[n], off); off += T[n].length; }); break; }
          case "softmax": {
            let m = -Infinity, s = 0;
            for (let k = 0; k < a.length; k++) if (a[k] > m) m = a[k];
            for (let k = 0; k < a.length; k++) { out[k] = Math.exp(a[k] - m); s += out[k]; }
            for (let k = 0; k < a.length; k++) out[k] /= s;
            break;
          }
        }
      });
      const res = {};
      for (const [k, n] of Object.entries(man.outputs)) res[k] = Float32Array.from(T[n]);
      return res;
    }
  }

  function load(manifest, bin, opts) {
    return new Model(typeof manifest === "string" ? JSON.parse(manifest) : manifest, bin, opts);
  }

  async function fetchModel(baseUrl) {
    const [m, b] = await Promise.all([fetch(baseUrl + ".json"), fetch(baseUrl + ".bin")]);
    if (!m.ok || !b.ok) throw new Error("LeoNN: cannot fetch " + baseUrl);
    return load(await m.json(), await b.arrayBuffer());
  }

  const api = { load, fetchModel, Model, decodeF16, simd };
  root.LeoNN = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
