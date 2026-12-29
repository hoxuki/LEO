/* pipeline.js — the whole Analyze pipeline for one photo (window/self.LeoPipeline), recon.analyse in plain JS:
 *   latte gate -> hybrid grade (CV metrics + the grader net) -> feedback -> cup crop -> reverse-engineer -> side-by-side view.
 *   analyse(img {data RGBA, width, height}, {grader, segmenter, inverse}, calibration, {gate, progress, graded}) -> bundle
 *   crema(img, {segmenter}) -> what to do with this espresso, before the milk goes in
 * `graded(bundle)` is called as soon as the score is ready: drawing the re-pour takes longest.
 * Runs unchanged on the main thread or in worker.js. Needs ../ml/nn, preprocess, cvkit, coach, ../trainer/foam, reverse, redraw. */
(function (root) {
  "use strict";
  const CV = root.LeoCV, Pre = root.LeoPre, Coach = root.LeoCoach, Rev = root.LeoReverse;
  const MIN_FOAM = 0.03, MIN_SIDE = 120, RECON_PX = 480;
  const NOT_A_LATTE = "This doesn't look like a latte from above — LEO couldn't find a cup of coffee in it. Retake it straight down over the cup, with the whole cup in the frame.";
  const NO_FOAM = "LEO can see the coffee but no milk foam on it. Retake it after the pour.";
  const NN_KEYS = ["elements", "cut_quality", "elements_calibrated", "count_range", "count_reliable", "count_unit"];

  /** recon.latte_gate on the learned segmenter's read: null, or the retake message */
  function gateOf(seg, img) {
    if (Math.min(img.width, img.height) < MIN_SIDE) return null;
    if (!seg.ok) return NOT_A_LATTE;
    if (seg.coverage < MIN_FOAM) return NO_FOAM;
    return null;
  }

  /** the user's photo cropped to a square around the cup (RGBA 512 px); a centre crop when the cup wasn't found */
  function photoSquare(img, cvSeg, size) {
    if (cvSeg && cvSeg.ok && cvSeg.cup) {
      const w = cvSeg.w, h = cvSeg.h, rgba = new Uint8ClampedArray(w * h * 4), rgb = cvSeg.rgb;
      for (let i = 0; i < w * h; i++) { rgba[i * 4] = rgb[i * 3]; rgba[i * 4 + 1] = rgb[i * 3 + 1]; rgba[i * 4 + 2] = rgb[i * 3 + 2]; rgba[i * 4 + 3] = 255; }
      const half = cvSeg.cup.r * 1.12, k = size / (2 * half);
      return Rev.warpBilinear({ data: rgba, width: w, height: h }, [k, 0, size / 2 - cvSeg.cup.x * k, 0, k, size / 2 - cvSeg.cup.y * k], size, size);
    }
    const s = Math.min(img.width, img.height), x0 = (img.width - s) >> 1, y0 = (img.height - s) >> 1, k = size / s;
    return Rev.warpBilinear(img, [k, 0, -x0 * k, 0, k, -y0 * k], size, size);
  }

  /** HybridCoach.analyze_photo_direct: CV metrics win when the cup is found, the net adds the pattern/rating/count */
  function hybridGrade(img, cvSeg, M, cal) {
    if (!cvSeg.ok && cvSeg.retake) return { error: cvSeg.error, retake: true };
    const nn = Pre.grade(M.grader, img, cal);
    delete nn.probs;
    if (!cvSeg.ok) { nn.engine_note = "The cup rim couldn't be measured directly — these scores are the neural net's estimate."; return nn; }
    const res = Coach.features(cvSeg);
    res.pattern_identified = nn.pattern_identified; res.predicted_rating = nn.predicted_rating;
    res.pattern_confidence = nn.pattern_confidence; res.pattern_top2 = nn.pattern_top2;
    for (const k of NN_KEYS) if (nn[k] != null) res[k] = nn[k];
    return res;
  }

  function analyse(img, M, cal, opts) {
    opts = opts || {};
    const say = opts.progress || (() => {}), T0 = Date.now(), tm = {};
    const out = { results: null, feedback: {}, cup: null, recipe: null, view: null, timing: tm };
    let t = Date.now();
    const lap = (k) => { tm[k] = (Date.now() - t) / 1000; t = Date.now(); };
    say("Looking for the cup…");
    const seg = Pre.segment(M.segmenter, img);
    lap("segmenter");
    if (opts.gate !== false) {
      const msg = gateOf(seg, img);
      if (msg) { out.results = { error: msg, not_latte: true, no_milk: msg === NO_FOAM }; tm.total = (Date.now() - T0) / 1000; return out; }
    }
    say("Measuring the eight criteria…");
    const cvSeg = Coach.segment(img);
    lap("cv_segment");
    const results = hybridGrade(img, cvSeg, M, cal);
    lap("grade");
    out.results = results;
    out.cup_xy = cvSeg.ok ? [cvSeg.cup.x, cvSeg.cup.y, cvSeg.cup.r] : null;
    if (results.error) { tm.total = (Date.now() - T0) / 1000; return out; }
    out.grade = Coach.wbcGrade(results.overall);
    const fb = Coach.feedback(results);
    if (results.pattern_identified) fb.pattern_identified = results.pattern_identified;
    out.feedback = fb;
    out.cup = photoSquare(img, cvSeg, 512);
    if (opts.graded) opts.graded(out);
    say("Reading how it was poured…");
    const inp = Pre.inverseInput(seg), pred = inp ? Pre.inverse(M.inverse, inp.x) : null;
    lap("inverse");
    say("Pouring one like it in the simulator…");
    out.recipe = Rev.reverseEngineer({
      x: inp && inp.x, A: inp && inp.A, pred, letterbox: seg.letterbox, pattern: fb.pattern_identified || "Unknown", hints: results,
      policy: cal && cal.policy, coverage: seg.ok ? seg.coverage : 0,
    });
    lap("reverse");
    out.view = reconView(img, out.recipe);
    lap("view");
    tm.total = (Date.now() - T0) / 1000;
    return out;
  }

  /** the photo turned flat, next to the cup LEO poured after it and how that cup lies on the photo (null when no route is shown) */
  function reconView(img, { steps, fit, frame }) {
    if (!steps) return null;
    const { cup, rotation, mirrored, iou, plain, threshold } = fit;
    return { yours: Rev.rectifiedPhoto(img, frame, RECON_PX), cup, rotation, mirrored, plain, match: 100 * iou, threshold: 100 * threshold };
  }

  // ------------------------------------------------------------------ the crema check
  const NO_ESPRESSO = "LEO couldn't make out the coffee in this photo. Retake it straight down over the cup, close enough that the cup fills most of the picture.";
  const MILK = [87, 1, 11];                                   // L* a* b* of the foam in real lattes

  /** An espresso, before the milk goes in -> {verdict: "pour" | "swirl" | "pale" | "none" | "milk", area} or {error}. `area` is the oval
   *  it was read in, in photo pixels. The limits were set on openly licensed photos and tried on a second batch: DATA_SOURCES.md. */
  function crema(img, M) {
    const seg = Pre.segment(M.segmenter, img), S = seg.size, e = seg.ellipse;
    if (!seg.ok || !e) return { error: NO_ESPRESSO };
    const { L, a, b } = CV.lab8(seg.rgb, S * S), [vx, vy] = e.v1, { scale, x0, y0 } = seg.letterbox;
    let both = 0, either = 0, n = 0, bare = 0, grey = 0, milk = 0, pale = 0;
    for (let y = 0, p = 0; y < S; y++) for (let x = 0; x < S; x++, p++) {
      const dx = x - e.cx, dy = y - e.cy, r2 = ((dx * vx + dy * vy) / e.a1) ** 2 + ((dy * vx - dx * vy) / e.a2) ** 2, coffee = seg.lab[p] > 0;
      if (r2 <= 1 && coffee) both++;
      if (r2 <= 1 || coffee) either++;
      if (r2 > 0.72 || !coffee) continue;                      // the edge is left out: the cup's wall tints it
      const l = L[p] / 2.55, A = a[p] - 128, B = b[p] - 128, colour = Math.hypot(A, B);
      n++;
      if (l < 10) bare++;                                       // black coffee; the darkest crema is twice as light
      else if (l < 30 && colour < 12) grey++;                   // the same under a soft light; crema stays brown, but shade can grey it
      if (Math.hypot(l - MILK[0], A - MILK[1], B - MILK[2]) < 42) pale++;
      if (seg.lab[p] === 2 && l > 60 && colour < 28) milk++;
    }
    const oval = both > 0.88 * either, brown = n - milk;        // crema seen from above is an oval; black coffee and odd photos rarely read as one
    const area = { x: (e.cx + 0.5) / scale - x0, y: (e.cy + 0.5) / scale - y0, rx: e.a1 / scale, ry: e.a2 / scale, turn: Math.atan2(vy, vx) };
    if (oval ? bare + grey > 0.6 * brown : bare > 0.3 * brown) return { verdict: "none", area };
    if (!oval || !n) return { error: NO_ESPRESSO };
    return { verdict: milk > 0.12 * n ? "milk" : bare > 0.06 * brown ? "swirl" : pale > 0.45 * n ? "pale" : "pour", area };
  }

  root.LeoPipeline = { analyse, crema, gateOf, hybridGrade, photoSquare, reconView, NOT_A_LATTE, NO_FOAM, MIN_FOAM, RECON_PX };
  if (typeof module !== "undefined" && module.exports) module.exports = root.LeoPipeline;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
