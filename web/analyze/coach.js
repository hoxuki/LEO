/* coach.js — the classical-CV half of HybridCoach (window.LeoCoach): LatteArtCoach.segment + the eight metrics
 * (+ difficulty), and feedback.rule_based_feedback / wbc_grade. Port of latte_coach/coach.py + feedback.py on top of cvkit.js.
 *   LeoCoach.segment(rgbaImage)            -> seg {ok, error, retake, w, h, rgb, lab, cup:{x,y,r}, cupMask, foamMask, cupArea, foamArea}
 *   LeoCoach.features(seg)                 -> {contrast_score, definition, symmetry, centering, surface_coverage, texture, sheen,
 *                                              crema_quality, difficulty, overall}
 *   LeoCoach.feedback(scores)              -> rule_based_feedback dict;  LeoCoach.wbcGrade(overall) -> [label, emoji]
 */
(function (root) {
  "use strict";
  const CV = root.LeoCV || (typeof require !== "undefined" ? require("./cvkit.js") : null);
  const r1 = (v) => Math.round(v * 10) / 10;
  const WEIGHTS = { contrast: 0.18, definition: 0.19, symmetry: 0.15, centering: 0.10, surface_coverage: 0.07, texture: 0.13, sheen: 0.06, crema_quality: 0.12 };
  const MIN_SIDE = 120, BLUR_THRESHOLD = 15.0, TARGET_WIDTH = 800;

  /** The photo's cup (Hough), then foam (Otsu, 2-means fallback), at the grader's 800 px working width. */
  function segment(img) {
    const w0 = img.width, h0 = img.height;
    if (!w0 || !h0) return { ok: false, error: "Invalid image data" };
    if (Math.min(h0, w0) < MIN_SIDE) {
      return { ok: false, retake: true, focus: 0, error: `This photo is too small (${w0}×${h0} px) to judge the foam. Upload one at least 400 px wide, taken from directly above the cup.` };
    }
    const w = TARGET_WIDTH, h = Math.trunc(h0 * (TARGET_WIDTH / w0));
    const rgb = CV.resizeLinearRGB(img, w, h), n = w * h, g = CV.gray(rgb, n);
    const seg = { ok: false, w, h, rgb, gray: g };
    seg.focus = CV.sharpness(g, w, h);
    if (seg.focus < BLUR_THRESHOLD) {
      seg.retake = true;
      seg.error = "This photo is too blurry to judge the foam's texture and contrast. Please retake: hold the camera still, directly above the cup, with even lighting.";
      return seg;
    }
    // find_cup: closest Hough circle to the frame centre, radius shaved by 0.90
    const m = Math.min(h, w), blurred = CV.gaussianBlur8(g, w, h, 9, 2);
    const circles = CV.houghCircles(blurred, w, h, 1.2, Math.floor(m / 2), 50, 40, Math.trunc(m * 0.18), Math.trunc(m * 0.55));
    if (!circles.length) {
      seg.error = "Could not confidently detect the cup rim. Try a top-down shot with even lighting and a plain background.";
      return seg;
    }
    const c0 = [Math.floor(w / 2), Math.floor(h / 2)];
    let best = null, bd = Infinity;
    for (const c of circles) {
      const x = CV.rint(Math.fround(c[0])), y = CV.rint(Math.fround(c[1])), r = CV.rint(Math.fround(c[2])), d = Math.hypot(x - c0[0], y - c0[1]);
      if (d < bd) { bd = d; best = [x, y, r]; }
    }
    const cup = { x: best[0], y: best[1], r: Math.trunc(best[2] * 0.90) };
    seg.cup = cup;
    // cv2.circle(mask, (x, y), r, 255, -1): OpenCV's midpoint filler (imgproc/drawing.cpp Circle), spans clipped to the image
    const mask = new Uint8Array(n);
    let area = 0;
    const hline = (yy, x0, x1) => {
      if (yy < 0 || yy >= h) return;
      for (let xx = Math.max(x0, 0); xx <= Math.min(x1, w - 1); xx++) { if (!mask[yy * w + xx]) area++; mask[yy * w + xx] = 1; }
    };
    for (let err = 0, dx = cup.r, dy = 0, plus = 1, minus = cup.r * 2 - 1; dx >= dy;) {
      hline(cup.y - dy, cup.x - dx, cup.x + dx); hline(cup.y + dy, cup.x - dx, cup.x + dx);
      hline(cup.y - dx, cup.x - dy, cup.x + dy); hline(cup.y + dx, cup.x - dy, cup.x + dy);
      dy++; err += plus; plus += 2;
      const m = err <= 0 ? 0 : -1;
      err -= minus & m; dx += m; minus -= m & 2;
    }
    seg.cupMask = mask; seg.cupArea = Math.max(area, 1);
    seg.lab = CV.lab8(rgb, n);
    seg.foamMask = segmentFoam(seg);
    let fa = 0;
    for (let i = 0; i < n; i++) if (seg.foamMask[i]) fa++;
    seg.foamArea = fa;
    seg.ok = true;
    return seg;
  }

  function segmentFoam(seg) {
    const { w, h, cupMask: mask } = seg, n = w * h, L = seg.lab.L;
    const hist = new Int32Array(256);
    for (let i = 0; i < n; i++) hist[mask[i] ? L[i] : 0]++;        // cv2.bitwise_and(L, L, mask): zeros outside the cup
    const thr = CV.otsu(hist, n);
    let foam = new Uint8Array(n), fa = 0;
    for (let i = 0; i < n; i++) if (mask[i] && L[i] > thr) { foam[i] = 255; fa++; }
    const frac = fa / seg.cupArea;
    if (frac < 0.03 || frac > 0.97) {
      // a degenerate Otsu split (washed-out pour): 2-means on the cup's L (cv2.kmeans there is randomly seeded; this is Lloyd from min/max)
      let lo = 255, hi = 0;
      for (let i = 0; i < n; i++) if (mask[i]) { if (L[i] < lo) lo = L[i]; if (L[i] > hi) hi = L[i]; }
      let c0 = lo, c1 = hi;
      for (let it = 0; it < 30; it++) {
        let s0 = 0, n0 = 0, s1 = 0, n1 = 0;
        for (let i = 0; i < n; i++) if (mask[i]) { if (Math.abs(L[i] - c0) <= Math.abs(L[i] - c1)) { s0 += L[i]; n0++; } else { s1 += L[i]; n1++; } }
        const a = n0 ? s0 / n0 : c0, b = n1 ? s1 / n1 : c1;
        if (Math.abs(a - c0) < 1e-3 && Math.abs(b - c1) < 1e-3) break;
        c0 = a; c1 = b;
      }
      foam = new Uint8Array(n);
      for (let i = 0; i < n; i++) if (mask[i] && Math.abs(L[i] - c1) < Math.abs(L[i] - c0)) foam[i] = 255;
    }
    foam = CV.opening(foam, w, h, 5);
    foam = CV.closing(foam, w, h, 5);
    return foam;
  }

  // ---------------------------------------------------------------- metrics
  function contrast(seg, crema) {
    const L = seg.lab.L, { foamMask: foam, cupMask: cup } = seg, n = seg.w * seg.h;
    let fs = 0, fn = 0, cs = 0, cn = 0;
    for (let i = 0; i < n; i++) {
      if (foam[i]) { fs += L[i]; fn++; }
      if (crema[i]) { cs += L[i]; cn++; }
    }
    if (!fn || !cn) return 0.0;
    const mf = fs / fn, delta = Math.abs(mf - cs / cn), base = Math.min(100.0, delta / 100.0 * 100.0);
    return r1(base * (0.65 + 0.35 * Math.min(1.0, mf / 210.0)));
  }

  function definition(seg) {
    const { w, h, foamMask: foam } = seg, n = w * h, L = seg.lab.L;
    if (!seg.foamArea) return 0.0;
    const dil = CV.dilate(foam, w, h, 5), ero = CV.erode(foam, w, h, 5);
    let sum = 0, cnt = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        if (dil[p] === ero[p]) continue;
        const ym = CV.refl(y - 1, h) * w, yp = CV.refl(y + 1, h) * w, xm = CV.refl(x - 1, w), xp = CV.refl(x + 1, w), y0 = y * w;
        const gx = (L[ym + xp] + 2 * L[y0 + xp] + L[yp + xp]) - (L[ym + xm] + 2 * L[y0 + xm] + L[yp + xm]);
        const gy = (L[yp + xm] + 2 * L[yp + x] + L[yp + xp]) - (L[ym + xm] + 2 * L[ym + x] + L[ym + xp]);
        sum += Math.sqrt(gx * gx + gy * gy); cnt++;
      }
    }
    if (!cnt) return 0.0;
    const sharp = Math.min(1.0, (sum / cnt) / 45.0);
    const cs = CV.outerContours(foam, w, h);
    if (!cs.length) return 0.0;
    let big = cs[0], ba = -1;
    for (const c of cs) { const a = CV.contourArea(c); if (a > ba) { ba = a; big = c; } }
    const area = Math.max(ba, 1.0), perim = CV.arcLength(big), complexity = perim / (2.0 * Math.sqrt(Math.PI * area));
    const ragged = complexity <= 3.0 ? 1.0 : Math.max(0.5, 1.0 - 0.15 * (complexity - 3.0));
    return r1(100.0 * sharp * ragged);
  }

  /** LatteArtCoach.principal_rotation: the foam rotated so its principal axis is vertical -> {rotated, mean} | null */
  function principalRotation(mask, w, h) {
    let n = 0, mx = 0, my = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) { n++; mx += x; my += y; }
    if (n < 50) return null;
    mx /= n; my /= n;
    let sxx = 0, sxy = 0, syy = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) { const dx = x - mx, dy = y - my; sxx += dx * dx; sxy += dx * dy; syy += dy * dy; }
    sxx /= n - 1; sxy /= n - 1; syy /= n - 1;
    const angle = 0.5 * Math.atan2(2 * sxy, sxx - syy) * 180 / Math.PI;       // major axis of the covariance
    const M = CV.rotationMatrix(mx, my, angle - 90.0, 1.0);
    return { rotated: CV.warpNearest(mask, w, h, M), mean: [mx, my] };
  }

  function symmetry(seg, rot) {
    const { w, h, foamMask: foam } = seg;
    const pr = rot || principalRotation(foam, w, h);
    if (!pr) return 0.0;
    const R = pr.rotated;
    let x0 = Infinity, x1 = -1, y0 = Infinity, y1 = -1, sx = 0, n = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (R[y * w + x]) { n++; sx += x; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (!n) return 0.0;
    const cx = CV.rint(sx / n), half = Math.max(cx - x0, x1 - cx) + 1;
    const xa = Math.max(0, cx - half), xb = Math.min(w, cx + half + 1), padR = (cx + half + 1) > w ? (cx + half + 1) - xb : 0;
    const padL = (cx - half) < 0 ? Math.abs(cx - half) : 0, rw = (xb - xa) + padL + padR, rh = y1 - y0 + 1;
    const roi = new Uint8Array(rw * rh);
    for (let y = 0; y < rh; y++) for (let x = xa; x < xb; x++) roi[y * rw + (x - xa) + padL] = R[(y0 + y) * w + x];
    let inter = 0, a = 0, b = 0;
    for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) {
      const p = roi[y * rw + x] > 0, q = roi[y * rw + (rw - 1 - x)] > 0;
      if (p && q) inter++;
      if (p) a++;
      if (q) b++;
    }
    return r1(Math.min(100.0, 2.0 * inter / (a + b + 1e-6) * 100.0));
  }

  function centering(seg) {
    const { w, h, foamMask: foam, cup } = seg;
    let m00 = 0, m10 = 0, m01 = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (foam[y * w + x]) { m00++; m10 += x; m01 += y; }
    if (!m00) return 0.0;
    const off = Math.hypot(m10 / m00 - cup.x, m01 / m00 - cup.y) / Math.max(cup.r, 1);
    return r1(Math.max(0.0, 100.0 * (1.0 - Math.pow(off / 0.55, 1.8))));
  }

  function coverage(seg) {
    const ratio = seg.foamArea / Math.max(seg.cupArea, 1), ideal = 0.65;
    const score = ratio <= ideal ? ratio / ideal * 100.0 : 100.0 * (1.0 - ((ratio - ideal) / (1.0 - ideal)) * 0.65);
    return r1(Math.max(0.0, Math.min(100.0, score)));
  }

  function texture(seg) {
    const { w, h, foamMask: foam } = seg, n = w * h, L = seg.lab.L;
    const interior = CV.erode(foam, w, h, 9);
    let ni = 0;
    const hist = new Int32Array(256);
    for (let i = 0; i < n; i++) if (interior[i]) { ni++; hist[L[i]]++; }
    if (ni < 500) return 50.0;
    const thr = CV.otsu(hist, ni), bright = new Uint8Array(n);
    let nb = 0;
    for (let i = 0; i < n; i++) if (interior[i] && L[i] >= thr) { bright[i] = 1; nb++; }
    if (nb < 500) return 50.0;
    // bubbles: small dark blobs inside the bright foam
    const cup = seg.cup;
    const box = { x0: Math.max(0, cup.x - cup.r - 12), x1: Math.min(w, cup.x + cup.r + 13), y0: Math.max(0, cup.y - cup.r - 12), y1: Math.min(h, cup.y + cup.r + 13) };
    const blur = CV.median5(L, w, h, box), mean = CV.boxFilter8Replicate(blur, w, h, 21);
    let dark = new Uint8Array(n);
    for (let i = 0; i < n; i++) if (bright[i] && blur[i] - mean[i] <= -6) dark[i] = 255;
    dark = CV.opening(dark, w, h, 3);
    const cc = CV.components8(dark, w, h), maxBlob = 0.01 * nb;
    let bubble = 0;
    for (let i = 1; i <= cc.n; i++) if (cc.areas[i] <= maxBlob) bubble += cc.areas[i];
    const bubblePenalty = Math.min(55.0, bubble / nb * 900.0);
    // mottle: local std of L across the bright foam
    const lf = new Float32Array(n), l2 = new Float32Array(n);
    for (let i = 0; i < n; i++) { lf[i] = L[i]; l2[i] = L[i] * L[i]; }
    const m1 = CV.boxBlurF(lf, w, h, 15), m2 = CV.boxBlurF(l2, w, h, 15);
    let ms = 0;
    for (let i = 0; i < n; i++) if (bright[i]) ms += Math.sqrt(Math.max(m2[i] - m1[i] * m1[i], 0));
    const mottlePenalty = Math.min(35.0, Math.max(0.0, (ms / nb - 5.0) * 3.5));
    return r1(Math.max(0.0, 100.0 - bubblePenalty - mottlePenalty));
  }

  function sheen(seg) {
    const L = seg.lab.L, n = seg.w * seg.h, foam = seg.foamMask;
    const px = new Uint8Array(seg.foamArea);
    let k = 0;
    for (let i = 0; i < n; i++) if (foam[i]) px[k++] = L[i];
    if (px.length < 200) return 50.0;
    const lift = CV.percentile(px, 98) - CV.percentile(px, 50);
    return r1(Math.min(100.0, lift / 35.0 * 100.0));
  }

  function cremaQuality(seg, crema) {
    const n = seg.w * seg.h, A = seg.lab.a, B = seg.lab.b;
    let cnt = 0, sa = 0, sb = 0;
    for (let i = 0; i < n; i++) if (crema[i]) { cnt++; sa += A[i]; sb += B[i]; }
    if (cnt < 200) return 50.0;
    const ma = sa / cnt, mb = sb / cnt;
    let va = 0, vb = 0;
    for (let i = 0; i < n; i++) if (crema[i]) { va += (A[i] - ma) * (A[i] - ma); vb += (B[i] - mb) * (B[i] - mb); }
    const clip = (v) => Math.min(1, Math.max(0, v));
    const warmth = clip((ma - 128) / 18.0) * 0.5 + clip((mb - 128) / 40.0) * 0.5;
    const spread = Math.sqrt(va / cnt + vb / cnt), uniformity = clip(1.0 - (spread - 6.0) / 24.0);
    return r1(100.0 * (0.45 * warmth + 0.55 * uniformity));
  }

  function difficulty(seg) {
    const cs = CV.outerContours(seg.foamMask, seg.w, seg.h);
    if (!cs.length) return 0.0;
    let big = cs[0], ba = -1;
    for (const c of cs) { const a = CV.contourArea(c); if (a > ba) { ba = a; big = c; } }
    if (ba < 100 || big.x.length < 5) return 0.0;
    return r1(Math.min(100.0, CV.deepDefects(big, 8.0) * 12.0));
  }

  function features(seg) {
    const n = seg.w * seg.h, crema = new Uint8Array(n);
    for (let i = 0; i < n; i++) crema[i] = seg.cupMask[i] && !seg.foamMask[i] ? 1 : 0;
    const out = {
      contrast_score: contrast(seg, crema), definition: definition(seg), symmetry: symmetry(seg), centering: centering(seg),
      surface_coverage: coverage(seg), texture: texture(seg), sheen: sheen(seg), crema_quality: cremaQuality(seg, crema),
    };
    out.difficulty = difficulty(seg);
    out.overall = r1(out.contrast_score * WEIGHTS.contrast + out.definition * WEIGHTS.definition + out.symmetry * WEIGHTS.symmetry +
      out.centering * WEIGHTS.centering + out.surface_coverage * WEIGHTS.surface_coverage + out.texture * WEIGHTS.texture +
      out.sheen * WEIGHTS.sheen + out.crema_quality * WEIGHTS.crema_quality);
    return out;
  }

  // ---------------------------------------------------------------- feedback.py
  function wbcGrade(s) {
    if (s >= 85) return ["Excellent", "🏆"];
    if (s >= 70) return ["Proficient", "🥇"];
    if (s >= 55) return ["Developing", "🥈"];
    if (s >= 40) return ["Needs Work", "🥉"];
    return ["Significant Issues", "⚠️"];
  }

  function feedback(sc) {
    const g = (k) => (sc[k] == null ? 0 : sc[k]);
    const contrast_ = g("contrast_score"), definition_ = g("definition"), symmetry_ = g("symmetry"), centering_ = g("centering"),
      coverage_ = g("surface_coverage"), texture_ = g("texture"), sheen_ = g("sheen"), crema_ = g("crema_quality"), overall = g("overall");
    const band = (v, hi, mid, m) => (v >= hi ? m[0] : v >= mid ? m[1] : m[2]);
    const tips = [];
    if (contrast_ < 65) tips.push("Steam milk to 62-65 °C and pour within 20 s to preserve microfoam texture.");
    if (definition_ < 60) tips.push("Lower your pitcher spout to just above the foam during the pattern phase.");
    if (symmetry_ < 60) tips.push("Practise consistent wrist oscillation: ~1 cm side-to-side at steady frequency.");
    if (centering_ < 65) tips.push("Always start your pour at dead-centre before introducing movement.");
    if (coverage_ < 55) tips.push("Delay levelling the cup until foam nearly reaches the rim.");
    if (texture_ < 60) tips.push("Visible bubbles: purge the wand, stretch only 2-3 s, then keep the tip submerged in a whirlpool. Tap and swirl before pouring.");
    if (sheen_ < 55) tips.push("Dull foam: pour within ~20 s of texturing and keep the milk swirling so it stays glossy and fluid right up to the pour.");
    if (crema_ < 55) tips.push("Weak crema: dial in a fresh espresso shot and pour onto it within ~30 s, before the crema thins and pales.");
    if (!tips.length) tips.push("Maintain your technique — focus on speed consistency and pour height.");
    return {
      pattern_identified: "Unknown (pattern recognition unavailable)",
      overall_impression: `Overall score of ${overall}/100. ${wbcGrade(overall)[0]}.`,
      contrast_feedback: band(contrast_, 80, 60, [
        "Strong contrast between the white microfoam and brown crema — the design pops visually.",
        "Moderate contrast. The foam may be slightly under-textured or the espresso was light. Aim for silk-like microfoam and a darker, fresh crema.",
        "Low contrast — foam and crema are hard to distinguish. Check milk temperature (60-65 °C) and pour within 30 s of pulling the shot."]),
      definition_feedback: band(definition_, 75, 50, [
        "Boundaries between foam and crema are sharp and well-defined.",
        "Edges show moderate sharpness. Lower the pitcher tip closer to the surface during the detail phase to tighten lines.",
        "Blurry, feathered edges throughout. Usually over-aerated milk (large bubbles) or the pitcher held too high. Aim for a flat, glossy surface before the pattern."]),
      symmetry_feedback: band(symmetry_, 75, 50, [
        "Good bilateral symmetry — the left and right halves are well-balanced.",
        "Slight asymmetry. Pour from exactly the 6 o'clock handle position and keep wrist oscillation even.",
        "Significant asymmetry — the pour likely drifted during oscillation. Practise the wrist wiggle with equal amplitude on both sides."]),
      centering_feedback: band(centering_, 80, 55, [
        "Design is well-centred in the cup.",
        "Slightly off-centre. Use the handle as a consistent axis reference before pouring.",
        "Noticeably off-centre. Steady your elbow, tilt the cup consistently, and start the pour at the cup's geometric centre."]),
      coverage_feedback: band(coverage_, 75, 50, [
        "Excellent surface coverage — the design fills the cup confidently.",
        "Coverage is adequate but the design could be larger. Increase milk volume slightly or start the pattern phase earlier.",
        "Under-coverage: the design fills less than half the surface. Often the cup was levelled too early. Hold the tilt until foam pushes the design near the rim."]),
      texture_feedback: band(texture_, 80, 55, [
        "Smooth, glossy microfoam — no significant bubbles or mottling detected.",
        "Some surface bubbles or patchiness. Swirl and tap the pitcher before pouring.",
        "Large bubbles / blotchy foam dominate. Re-learn the stretch phase: aerate only briefly at the start, then bury the wand tip to spin a vortex."]),
      sheen_feedback: band(sheen_, 75, 45, [
        "Foam looks glossy and wet — that mirror-like sheen is exactly right.",
        "Foam looks a little dull. Pour sooner after texturing and keep the milk moving so it stays fluid (note: sheen also depends on your lighting).",
        "Matte, dry-looking foam — usually over-stretched or stood too long. Aerate less and pour within ~20 s (this metric is lighting-sensitive)."]),
      crema_feedback: band(crema_, 75, 50, [
        "Even, warm hazelnut crema — a great canvas for the design.",
        "Crema is slightly pale or uneven. Dial in a fresh shot and pour onto it promptly before the crema thins.",
        "Crema looks pale, grey, or patchy — check grind/extraction and use the shot within ~30 s so the crema is still rich and even."]),
      top_improvement: tips[0],
      technique_tips: tips.slice(0, 3),
    };
  }

  root.LeoCoach = { WEIGHTS, segment, features, feedback, wbcGrade, principalRotation, r1 };
  if (typeof module !== "undefined" && module.exports) module.exports = root.LeoCoach;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
