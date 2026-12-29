/* Port of latte_coach.spout.SpoutTrainer.replay_touch scoring: a trace made on the phone screen,
   replayed against the route the trainer showed.

   PORTED FAITHFULLY: the forced step/progress replay (_advance with `forced`), the ghost position by
   arc length (Step.point_at), per-frame error in cup radii, fidelity (_fidelity: free 0.06, span 0.40),
   break steps scored by the share of frames the spout was lifted, the tracked-fraction cap (< 50% caps a
   step at 50), hold-drift check (std > 0.08), seconds-weighted overall fidelity, tracked fraction, and the
   tip list (_tips).
   SIMPLIFIED: the wiggle numbers (rate, rhythm, leaves) come from the trainer's own on-screen detector
   (game.steps[k].wiggle) instead of re-running oscillation.analyze_oscillation; so the "wiggle too
   small/wide" amplitude notes and the drift-speed notes are not produced, and "uneven rhythm" needs
   >= 7 reversals in place of Python's >= 6 measured periods.
   NOT PORTED: the simulated-cup image and its photo grade (they need pour_sim + the grader). */
(function () {
  "use strict";
  var LEO = window.LEO;
  var FREE = 0.06, SPAN = 0.40, TRACK_MIN = 0.5, HOLD_DRIFT_MAX = 0.08, RHYTHM_MIN = 45, LEAVES_MIN = 0.6, RATE_SLOW = 0.75, RATE_FAST = 1.35;

  function fidelity(err) { var over = Math.max(0, err - FREE); return Math.round(1000 * Math.min(Math.max(1 - over / SPAN, 0), 1)) / 10; }
  function r1(x) { return Math.round(x * 10) / 10; }
  function r3(x) { return Math.round(x * 1000) / 1000; }

  function pointAt(step, p) {                                    // constant speed by arc length
    var path = step.path;
    if (path.length === 1) return path[0];
    var cum = [0], i;
    for (i = 1; i < path.length; i++) cum.push(cum[i - 1] + Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]));
    var total = cum[cum.length - 1];
    if (total <= 1e-9) return path[0];
    var s = Math.min(Math.max(p, 0), 1) * total;
    var lo = 0; while (lo + 1 < cum.length && cum[lo + 1] <= s) lo++;
    i = Math.min(Math.max(lo, 0), path.length - 2);
    var seg = cum[i + 1] - cum[i], f = seg > 1e-9 ? (s - cum[i]) / seg : 0, a = path[i], b = path[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
  }

  function rateVerdict(hz, target) {
    if (!target || target <= 0 || !hz || hz <= 0) return null;
    var r = hz / target; return r < RATE_SLOW ? "slow" : r > RATE_FAST ? "fast" : "ok";
  }
  LEO.steadinessLabel = function (s) { return s == null ? "not enough cycles" : s >= 80 ? "metronome" : s >= 60 ? "steady" : s >= 40 ? "uneven" : "erratic"; };

  var PRIM_TIPS = {
    integrate: "Integration wandered: keep the spout high and circle slowly around the centre — the canvas needs an even mix.",
    flood_drop: "The flood strayed from its dot: drop to the crema and stay with it — still where it rests, forward only where it moves.",
    push_drop: "Pushed drops landed off the stack: re-drop just behind the last element, then a short burst forward — no more.",
    wiggle: "The wiggle strayed from its line: the wrist oscillates, the arm only drifts — practise the drift line dry, then add the wiggle.",
    draw_line: "Line work missed the curve: lift, thin the stream, and draw with the whole arm — slow, deliberate, one stroke.",
    pull_through: "The pull-through was off-axis: pick the far-rim spot before you lift and draw straight to it.",
    dot: "Dots landed wide: hover over the spot first, then pulse."
  };

  // value = the trainer's setComponentValue payload {samples, done, duration, tempo, game}; steps = normalised route
  function score(steps, tempo, value) {
    var samples = value.samples || [], frames = [], lastForced = null;
    tempo = Math.min(Math.max(+tempo || 1, 0.25), 2);
    samples.forEach(function (sm) {
      var t = +sm[0], x = +sm[1], y = +sm[2], down = !!sm[3];
      if (![t, x, y].every(isFinite)) return;
      var forced = sm.length >= 6 ? [Math.round(+sm[4]), +sm[5]] : null, running = false, progress = 0, idx;
      if (forced) {
        idx = Math.min(Math.max(forced[0], 0), steps.length - 1);
        if (forced[1] >= 0) { running = true; progress = Math.min(Math.max(forced[1], 0), 1); }
        lastForced = forced;
      } else idx = 0;
      var tgt = pointAt(steps[idx], progress), err = down ? Math.hypot(x - tgt[0], y - tgt[1]) : null;
      frames.push({ t: t, step: idx, progress: progress, running: running, spout: down ? [x, y] : null, err: err });
    });
    var finished = value.done != null && lastForced ? !!value.done : false;
    var game = value.game || null, gsteps = (game && game.steps) || [];
    var byStep = {}, run = [];
    frames.forEach(function (f) { if (f.running) { (byStep[f.step] = byStep[f.step] || []).push(f); run.push(f); } });

    var scores = steps.map(function (st, i) {
      var fs = byStep[i] || [], fixed = fs.filter(function (f) { return f.spout && f.err !== null; });
      var sc = { index: i, name: st.name, primitive: st.primitive, seconds: st.seconds, frames: fs.length, tracked: fs.length ? fixed.length / fs.length : 0,
                 mean_err: null, fidelity: null, note: "", wiggle: null };
      if (!fs.length) return sc;
      var notes = [];
      if (LEO.isBreak(st)) {
        var lifted = fs.filter(function (f) { return !f.spout; }).length / fs.length;
        sc.fidelity = r1(100 * lifted); sc.tracked = r3(1 - lifted);
        if (lifted < 0.5) sc.note = "flow not cut - lift the spout off the glass";
        return sc;
      }
      if (fixed.length) { sc.mean_err = r3(fixed.reduce(function (a, f) { return a + f.err; }, 0) / fixed.length); sc.fidelity = fidelity(sc.mean_err); }
      else sc.fidelity = 0;
      if (sc.tracked < TRACK_MIN) { sc.fidelity = Math.min(sc.fidelity, 50); notes.push("spout lost for " + Math.round((1 - sc.tracked) * 100) + "% of the step"); }
      var g = gsteps.filter(function (x) { return x.index === i; })[0], w = g && g.wiggle;
      if (st.wiggle && fixed.length >= 8 && w) {
        var th = LEO.targetHz(st, tempo), verdict = rateVerdict(w.hz, th), tl = st.path.length - 1;
        sc.wiggle = { hz: Math.round(w.hz * 100) / 100, target_hz: Math.round(th * 100) / 100, steadiness: w.steadiness, leaves: w.reversals, target_leaves: tl, verdict: verdict };
        if (verdict === "slow") notes.push("wiggle too slow (" + w.hz.toFixed(1) + " Hz, aim " + th.toFixed(1) + ")");
        else if (verdict === "fast") notes.push("wiggle too fast (" + w.hz.toFixed(1) + " Hz, aim " + th.toFixed(1) + ")");
        else if (w.steadiness != null && w.reversals >= 7 && w.steadiness < RHYTHM_MIN) notes.push("uneven rhythm");
        if (fs[fs.length - 1].progress >= 1 && tl && w.reversals < LEAVES_MIN * tl) notes.push("too few leaves (" + w.reversals + " of " + tl + ")");
      }
      if (st.path.length === 1 && fixed.length >= 4) {
        var n = fixed.length, mx = 0, my = 0, vx = 0, vy = 0;
        fixed.forEach(function (f) { mx += f.spout[0]; my += f.spout[1]; }); mx /= n; my /= n;
        fixed.forEach(function (f) { vx += (f.spout[0] - mx) * (f.spout[0] - mx); vy += (f.spout[1] - my) * (f.spout[1] - my); });
        sc.drift = r3(Math.sqrt(vx / n + vy / n));
        if (sc.drift > HOLD_DRIFT_MAX) notes.push("drifted during the hold");
      }
      sc.note = notes.join("; "); sc.fidelity = r1(sc.fidelity);
      return sc;
    });

    var scored = scores.filter(function (s) { return s.fidelity !== null; }), overall = null, tracked = 0;
    if (scored.length) {
      var wsum = scored.reduce(function (a, s) { return a + s.seconds; }, 0);
      overall = r1(scored.reduce(function (a, s) { return a + s.fidelity * s.seconds; }, 0) / wsum);
      var rn = run.filter(function (f) { return !LEO.isBreak(steps[f.step]); });
      tracked = rn.length ? r3(rn.filter(function (f) { return f.spout; }).length / rn.length) : 0;
    }
    return { tempo: tempo, finished: finished, overall: overall, tracked: tracked, steps: scores, game: game, duration: +value.duration || (frames.length ? frames[frames.length - 1].t : 0),
             tips: tips(scores, tracked, overall, tempo), samples: samples };
  }

  function tips(scores, tracked, overall, tempo) {
    var out = [];
    if (overall === null) return ["The drill never got going — rest the spout on the blue start dot to begin each step."];
    if (tracked < 0.6) out.push("The spout left the glass for much of the drill. Keep the tip resting on the screen through every pouring step and lift only where the route says STOP or LIFT.");
    if (scores.some(function (s) { return s.note.indexOf("flow not cut") >= 0; })) out.push("You kept pouring through a stop: every element needs its own clean cut — lift the spout fully, then re-drop.");
    scores.filter(function (s) { return s.fidelity !== null && PRIM_TIPS[s.primitive]; }).sort(function (a, b) { return a.fidelity - b.fidelity; }).slice(0, 2)
      .forEach(function (s) { if (s.fidelity < 70) out.push(PRIM_TIPS[s.primitive]); });
    var wig = scores.filter(function (s) { return s.primitive === "wiggle" && s.wiggle; }), f;
    if ((f = wig.filter(function (s) { return s.note.indexOf("wiggle too slow") >= 0; })[0]))
      out.push("Wiggle faster — this route wants about " + f.wiggle.target_hz.toFixed(1) + " swings a second at this tempo; a quicker, smaller wrist flick stacks crisp leaves.");
    else if ((f = wig.filter(function (s) { return s.note.indexOf("wiggle too fast") >= 0; })[0]))
      out.push("Wiggle a touch slower — about " + f.wiggle.target_hz.toFixed(1) + " Hz here, so every leaf has time to print.");
    if ((f = wig.filter(function (s) { return s.note.indexOf("uneven rhythm") >= 0; })[0]))
      out.push("Your wiggle rate wandered (rhythm " + Math.round(f.wiggle.steadiness) + "/100, " + LEO.steadinessLabel(f.wiggle.steadiness) + "). Count one leaf per beat with the metronome in the wiggle lab and keep the wrist loose.");
    if (wig.some(function (s) { return s.note.indexOf("too few leaves") >= 0; })) out.push("Wiggle for the whole drift — stopping early leaves a bare stem.");
    if (scores.some(function (s) { return s.note.indexOf("drifted during the hold") >= 0; })) out.push("You drifted while holding a drop: anchor the elbow against your side and let the cup hand level.");
    if (overall >= 85 && tempo < 1) out.push("Clean at this tempo — raise it toward 1.0x, then pour it for real and grade the cup in Analyze.");
    else if (overall >= 85) out.push("Route learned. Pour it for real and grade the cup in Analyze.");
    else if (overall < 50 && tempo > 0.6) out.push("Slow the tempo to 0.5x and drill the route dry until the ghost stops getting away from you.");
    if (!out.length) out.push("Solid drill — repeat it three times in a row at this tempo before speeding up.");
    return out;
  }

  // the drill journal entry (same fields as the retired Streamlit drill log)
  function drillEntry(report, designTitle, key, extra) {
    var g = report.game || {}, wig = report.steps.filter(function (s) { return s.wiggle; })[0];
    return Object.assign({ timestamp: Math.floor(Date.now() / 1000), barista: LEO.prefs.get("barista", ""), design: designTitle, fidelity: report.overall,
      tracked: report.tracked, tempo: report.tempo, mode: "trace", steps: report.steps.length, duration: Math.round(report.duration * 10) / 10,
      finished: report.finished, score: g.score || 0, combo: g.max_combo || 0, accuracy: g.accuracy || 0, grade: g.grade || "",
      wiggle_hz: wig ? wig.wiggle.hz : 0, rhythm: wig ? (wig.wiggle.steadiness || 0) : 0 }, extra || {});
  }

  LEO.drill = { score: score, pointAt: pointAt, fidelity: fidelity, drillEntry: drillEntry };
})();
