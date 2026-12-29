/* Port of latte_coach/gamify.py (XP, levels, streaks, badges, the Path to the Lion) and the
   journal.py stats (summarize, weakest_metrics, build_plan). Fully derived from the journal, so there
   is nothing extra to store. Constants (levels, badge texts, path steps, drill texts) come from
   data/core.js, exported from the Python module itself; only the badge predicates are written here. */
(function () {
  "use strict";
  var LEO = window.LEO, G = LEO.D.gamify, num = LEO.num, pyRound = LEO.pyRound, METRICS = LEO.D.metrics;

  function entryXp(e) { return G.xpBase + pyRound(Number(e.overall || 0) / 10); }
  function drillXp(d) { return 5 + pyRound(Number(d.fidelity || 0) / 20); }

  function levelFor(xp) {
    var idx = 0, L = G.levels;
    for (var i = 0; i < L.length; i++) if (xp >= L[i][0]) idx = i;
    var th = L[idx][0], name = L[idx][1], nxt = idx + 1 < L.length ? L[idx + 1] : null, progress = 1;
    if (nxt) { var span = nxt[0] - th; progress = span ? (xp - th) / span : 1; }
    return { number: idx + 1, name: name, xp: xp, next_name: nxt ? nxt[1] : null, next_at: nxt ? nxt[0] : null,
             progress: Math.round(Math.min(progress, 1) * 1000) / 1000 };
  }

  function dayNo(ts) { var d = new Date(ts * 1000); return Math.round(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 864e5); }
  function streaks(entries, today, drills) {
    var set = {};
    entries.concat(drills || []).forEach(function (e) { if (e.timestamp) set[dayNo(e.timestamp)] = 1; });
    var days = Object.keys(set).map(Number).sort(function (a, b) { return a - b; });
    if (!days.length) return { current: 0, best: 0 };
    var best = 1, run = 1, i;
    for (i = 1; i < days.length; i++) { run = days[i] - days[i - 1] === 1 ? run + 1 : 1; best = Math.max(best, run); }
    var t = today instanceof Date ? dayNo(today.getTime() / 1000) : today != null ? dayNo(today) : dayNo(Date.now() / 1000), current;
    if (days[days.length - 1] !== t && days[days.length - 1] !== t - 1) current = 0;
    else { current = 1; for (i = days.length - 1; i > 0; i--) { if (days[i] - days[i - 1] === 1) current++; else break; } }
    return { current: current, best: best };
  }

  function designDone(es, design, min) { return es.some(function (e) { return e.design === design && (num(e.overall) || 0) >= min; }); }
  function improved(es, by) {
    var ov = es.slice().sort(function (a, b) { return a.timestamp - b.timestamp; }).map(function (e) { return num(e.overall); }).filter(function (v) { return v !== null; });
    if (ov.length < 10) return false;
    var s = function (a) { return a.reduce(function (x, y) { return x + y; }, 0) / 5; };
    return s(ov.slice(-5)) - s(ov.slice(-10, -5)) >= by;
  }
  function designs(list) { var o = {}; list.forEach(function (e) { if (e.design) o[e.design] = 1; }); return Object.keys(o).length; }
  var CHECK = {
    first_pour: function (es) { return es.length >= 1; },
    ten_pours: function (es) { return es.length >= 10; },
    fifty_pours: function (es) { return es.length >= 50; },
    three_streak: function (es, st) { return st.best >= 3; },
    week_streak: function (es, st) { return st.best >= 7; },
    gold_cup: function (es) { return es.some(function (e) { return (num(e.overall) || 0) >= 85; }); },
    straight_a: function (es) { return es.some(function (e) { return METRICS.every(function (c) { return (num(e[c]) || 0) >= 70; }); }); },
    collector: function (es) { return designs(es) >= 4; },
    monk: function (es) { return designDone(es, "Monk's Head", 60); },
    heart: function (es) { return designDone(es, "Heart", 65); },
    tulip: function (es) { return designDone(es, "Tulip", 65); },
    rosetta: function (es) { return designDone(es, "Rosetta", 70); },
    swan: function (es) { return designDone(es, "Swan", 70); },
    improver: function (es) { return improved(es, 5); },
    shadow_pourer: function (es, st, ds) { return ds.filter(function (d) { return d.finished !== false; }).length >= 10; },
    choreographer: function (es, st, ds) { return designs(ds) >= 5; },
    in_rhythm: function (es, st, ds) { return ds.some(function (d) { return (num(d.fidelity) || 0) >= 85; }); }
  };

  function pathStatus(es) {
    var have = false;
    return G.path.map(function (step) {
      var done = step.design !== null ? designDone(es, step.design, step.target) : es.some(function (e) { return (num(e.overall) || 0) >= step.target; });
      var active = !done && !have; have = have || active;
      return Object.assign({}, step, { done: done, active: active });
    });
  }

  function summary(entries, today, drills) {
    var es = entries.slice().sort(function (a, b) { return (a.timestamp || 0) - (b.timestamp || 0); });
    var ds = (drills || []).slice().sort(function (a, b) { return (a.timestamp || 0) - (b.timestamp || 0); });
    var xp = es.reduce(function (a, e) { return a + entryXp(e); }, 0) + ds.reduce(function (a, d) { return a + drillXp(d); }, 0);
    var st = streaks(es, today, ds);
    return { pours: es.length, drills: ds.length, xp: xp, level: levelFor(xp), streaks: st,
             badges: G.badges.filter(function (b) { return CHECK[b.id](es, st, ds); }), badges_total: G.badges.length, path: pathStatus(es) };
  }

  // ── journal.py ──
  function weakest(entries, last) {
    var recent = entries.slice().sort(function (a, b) { return a.timestamp - b.timestamp; }).slice(-(last || 10)), out = [];
    METRICS.forEach(function (c) {
      var v = recent.map(function (e) { return num(e[c]); }).filter(function (x) { return x !== null; });
      if (v.length) out.push([c, v.reduce(function (a, b) { return a + b; }, 0) / v.length]);
    });
    out.sort(function (a, b) { return a[1] - b[1]; });                      // stable, like Python's sort
    return out;
  }
  function summarize(entries) {
    var es = entries.slice().sort(function (a, b) { return a.timestamp - b.timestamp; });
    var sc = es.filter(function (e) { return num(e.overall) !== null; });
    if (!sc.length) return { count: 0 };
    var ov = sc.map(function (e) { return e.overall; }), best = sc[0];
    sc.forEach(function (e) { if (e.overall > best.overall) best = e; });
    var l5 = ov.slice(-5), p5 = ov.slice(-10, -5), avg = function (a) { return a.reduce(function (x, y) { return x + y; }, 0) / a.length; };
    var r1 = function (x) { return Math.round(x * 10) / 10; };
    return { count: es.length, best: best.overall, best_design: best.design || "—", last5_avg: r1(avg(l5)),
             delta: p5.length ? r1(avg(l5) - avg(p5)) : null, weakest: weakest(es).slice(0, 3) };
  }
  function buildPlan(entries, days) {
    days = days || 7;
    var wk = entries.length ? weakest(entries) : [], ranked = wk.slice(0, 3).map(function (x) { return x[0]; });
    var focus = ranked.length ? ranked : ["texture", "symmetry", "centering"], scores = {};
    wk.forEach(function (x) { scores[x[0]] = x[1]; });
    var plan = [];
    for (var day = 1; day < days; day++) {
      var m = focus[(day - 1) % focus.length], d = LEO.D.drills[m];
      plan.push({ day: day, metric: m, label: LEO.D.metricLabels[m], name: d.name, drill: d.drill, why: d.why,
                  current: scores[m] != null ? Math.round(scores[m] * 10) / 10 : null });
    }
    plan.push({ day: days, metric: "benchmark", label: "Benchmark", name: "Free-pour test",
                drill: "Pour your main design 3 times, photograph each, and run them through the Analyze tab. Log all three — the journal chart tells you whether the week moved the needle.",
                why: "What gets measured gets better.", current: null });
    return plan;
  }
  function badgeProgress(id, s, entries, drills) {
    var best = s.streaks.best;
    var counts = { first_pour: [s.pours, 1], ten_pours: [s.pours, 10], fifty_pours: [s.pours, 50], three_streak: [best, 3], week_streak: [best, 7],
      collector: [designs(entries), 4], shadow_pourer: [drills.filter(function (d) { return d.finished !== false; }).length, 10], choreographer: [designs(drills), 5] };
    if (!counts[id]) return [0, ""];
    var have = counts[id][0], need = counts[id][1];
    return [Math.min(have / need, 0.99), Math.min(have, need) + "/" + need];
  }

  LEO.gamify = { entryXp: entryXp, drillXp: drillXp, levelFor: levelFor, streaks: streaks, summary: summary, pathStatus: pathStatus,
                 weakest: weakest, summarize: summarize, buildPlan: buildPlan, badgeProgress: badgeProgress };
  // the shared snapshot every view reads (recomputed after each change)
  LEO.snapshot = function () {
    if (!LEO._snap) LEO._snap = { entries: LEO.pours, drills: LEO.drills, summary: summary(LEO.pours, null, LEO.drills) };
    return LEO._snap;
  };
})();
