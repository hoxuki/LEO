/* LEO web app: tiny helpers shared by every module. Everything hangs off window.LEO. */
(function () {
  "use strict";
  var LEO = window.LEO = window.LEO || {};
  LEO.D = window.LEO_DATA || {};
  LEO.views = {};
  LEO.$ = function (s, r) { return (r || document).querySelector(s); };
  LEO.$$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  LEO.esc = function (s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  };
  // Python's round(): halves go to the even neighbour (the XP rules were written against it)
  LEO.pyRound = function (x) {
    var f = Math.floor(x), d = x - f;
    if (d < 0.5) return f;
    if (d > 0.5) return f + 1;
    return f % 2 === 0 ? f : f + 1;
  };
  LEO.num = function (v) { return typeof v === "number" && isFinite(v) ? v : null; };
  LEO.clamp = function (v, a, b) { return v < a ? a : v > b ? b : v; };
  LEO.fmtDate = function (ts, long) {
    var d = new Date(ts * 1000), m = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][d.getMonth()];
    var s = (d.getDate() < 10 ? "0" : "") + d.getDate() + " " + m;
    if (long) s += " " + d.getFullYear();
    return s + ", " + (d.getHours() < 10 ? "0" : "") + d.getHours() + ":" + (d.getMinutes() < 10 ? "0" : "") + d.getMinutes();
  };
  // localStorage for small prefs only; every access guarded (private windows, blocked storage)
  LEO.prefs = {
    get: function (k, d) { try { var v = localStorage.getItem("leo." + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
    set: function (k, v) { try { localStorage.setItem("leo." + k, JSON.stringify(v)); } catch (_) {} }
  };
  LEO.bus = document.createElement("span");
  LEO.emit = function (n, detail) { LEO.bus.dispatchEvent(new CustomEvent(n, { detail: detail })); };
  LEO.on = function (n, fn) { LEO.bus.addEventListener(n, fn); };
  // design-name vocabulary (mirrors latte_coach.tutorials._norm / resolve_design / search_tutorials)
  LEO.norm = function (s) { return String(s || "").toLowerCase().replace(/'/g, "").replace(/[^a-z0-9]+/g, " ").trim(); };
  LEO.resolveDesign = function (name) {
    if (!name) return null;
    var key = " " + LEO.norm(name) + " ", rows = LEO.D.aliases || [];
    for (var i = 0; i < rows.length; i++) if (key.indexOf(" " + rows[i][0] + " ") >= 0) return rows[i][1];
    return null;
  };
  LEO.designInfo = function (key) {
    var ds = LEO.D.designs || [];
    for (var i = 0; i < ds.length; i++) if (ds[i].key === key) return ds[i];
    return null;
  };
  LEO.isComposite = function (name, key) {
    var norm = LEO.norm(name);
    if (!key || !norm) return false;
    return (LEO.D.norms[key] || [LEO.norm(key)]).indexOf(norm) < 0;
  };
  function countOf(h, q) { var n = 0, i = 0; while ((i = h.indexOf(q, i)) >= 0) { n++; i += q.length; } return n; }
  LEO.search = function (query) {
    var ds = LEO.D.designs || [], q = String(query || "").trim().toLowerCase();
    if (!q) return ds.map(function (d) { return d.key; });
    var canon = LEO.resolveDesign(q), out = [];
    ds.forEach(function (d) {
      var s = canon === d.key ? 100 : 0;
      if (d.key.toLowerCase().indexOf(q) >= 0) s += 10;
      s += countOf(LEO.D.hay[d.key] || "", q);
      if (s) out.push([s, d.key]);
    });
    out.sort(function (a, b) { return b[0] - a[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0); });
    return out.map(function (x) { return x[1]; });
  };
  // grammar vocabulary (reverse._GRAMMAR): the elements a name spells out, or null for "no pour vocabulary"
  LEO.compose = function (name) {
    var q = String(name || "").trim().toLowerCase();
    if (!q) return null;
    var g = LEO.D.grammar || {}, hits = Object.keys(g).filter(function (k) { return q.indexOf(k) >= 0; });
    if (!hits.length) return null;
    hits.sort(function (a, b) { return b.length - a.length; });
    var prims = ["integrate"], desc = [];
    hits.slice(0, 3).forEach(function (k) {
      g[k].prims.forEach(function (p) { if (prims[prims.length - 1] !== p) prims.push(p); });
      desc.push(g[k].desc);
    });
    return { name: q.replace(/\b\w/g, function (c) { return c.toUpperCase(); }), prims: prims, desc: desc };
  };
  // routes (data/routes.js) with the step defaults a hand-made route may omit
  var SPEC = {
    integrate: ["INTEGRATE", "HIGH", "THIN"], flood_drop: ["DROP & FLOOD", "LOW", "OPEN"], push_drop: ["PUSHED DROP", "LOW", "PUSH"],
    wiggle: ["WIGGLE", "LOW", "OPEN"], draw_line: ["DRAW", "HIGH", "THIN"], pull_through: ["PULL THROUGH", "HIGH", "THIN"],
    dot: ["DOT", "LOW", "PULSE"], stop: ["STOP THE FLOW", "LIFT", "STOP"], lift: ["LIFT & CUT", "LIFT", "STOP"]
  };
  LEO.normRoute = function (steps) {
    var last = [0, 0];
    return (steps || []).map(function (s) {
      var sp = SPEC[s.primitive] || SPEC.dot, path = (s.path && s.path.length ? s.path : [last]).map(function (p) { return [+p[0], +p[1]]; });
      last = path[path.length - 1];
      var wig = !!(s.wiggle || s.primitive === "wiggle"), osc = s.osc != null ? s.osc : (wig ? Math.floor((path.length - 1) / 2) : 0);
      return { name: s.name || sp[0], primitive: s.primitive, path: path, seconds: +s.seconds || 1, tip: s.tip || "", height: s.height || sp[1],
               flow: s.flow || sp[2], wiggle: wig, amp: s.amp || 0, osc: osc, target_hz: s.target_hz || 0 };
    });
  };
  LEO.isBreak = function (s) { return s.primitive === "stop" || s.primitive === "lift"; };
  LEO.targetHz = function (s, tempo) { return s.wiggle && s.seconds > 0 ? s.osc * tempo / s.seconds : 0; };
  LEO.routeSeconds = function (steps, tempo) { return steps.reduce(function (a, s) { return a + s.seconds; }, 0) / Math.max(tempo, 1e-6); };
  LEO.getRoute = function (key) {
    var r = (window.LEO_ROUTES || {})[key];
    return r ? { key: key, title: r.title, steps: LEO.normRoute(r.steps), src: r.src, seconds: r.seconds } : null;
  };
  // the route as a cup drawing (inline SVG)
  LEO.routeSVG = function (steps) {
    var paths = steps.filter(function (s) { return !LEO.isBreak(s); }).map(function (s) {
      if (s.path.length === 1) return '<circle cx="' + s.path[0][0].toFixed(3) + '" cy="' + s.path[0][1].toFixed(3) + '" r="0.05" fill="var(--accent)"/>';
      return '<polyline points="' + s.path.map(function (p) { return p[0].toFixed(3) + "," + p[1].toFixed(3); }).join(" ") +
        '" fill="none" stroke="var(--accent)" stroke-width="0.035" stroke-linecap="round" stroke-linejoin="round"/>';
    }).join("");
    return '<svg class="route-svg" viewBox="-1.1 -1.1 2.2 2.2" role="img" aria-label="The route drawn on the cup">' +
      '<circle r="1" fill="var(--accent-soft)" stroke="var(--line)" stroke-width="0.03"/>' + paths + "</svg>";
  };
  LEO.tidyCue = function (t) { return String(t || "").replace(/ - /g, " — "); };
})();
