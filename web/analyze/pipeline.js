/* pipeline.js — the whole Analyze pipeline for one photo (window/self.LeoPipeline), recon.analyse in plain JS:
 *   latte gate -> hybrid grade (CV metrics + the grader net) -> feedback -> cup crop -> reverse-engineer -> side-by-side view.
 *   analyse(img {data RGBA, width, height}, {grader, segmenter, inverse}, calibration, {gate, progress, graded}) -> bundle
 * `graded(bundle)` is called as soon as the score is ready: drawing the re-pour takes longest.
 * Runs unchanged on the main thread or in worker.js. Needs ../ml/nn, preprocess, cvkit, coach, ../trainer/foam, reverse, redraw. */
(function (root) {
  "use strict";
  const Pre = root.LeoPre, Coach = root.LeoCoach, Rev = root.LeoReverse;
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
      if (msg) { out.results = { error: msg, not_latte: true }; tm.total = (Date.now() - T0) / 1000; return out; }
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

  root.LeoPipeline = { analyse, gateOf, hybridGrade, photoSquare, reconView, NOT_A_LATTE, NO_FOAM, MIN_FOAM, RECON_PX };
  if (typeof module !== "undefined" && module.exports) module.exports = root.LeoPipeline;
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : globalThis);
