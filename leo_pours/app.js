/* LEO Pours: the pour studio and the lessons. Plain JS, no dependencies.
   foam.js (LeoFoam, the simulator) and routes.js (LEO_ROUTES, LEO_LESSONS) are generated
   by scripts/build_leo_pours.py; everything else is hand-written.

   Units: the foam field lives in "cup units" of the liquid surface (surface radius = 1).
   The pointer, the spout and the drawing use "rim units" (cup rim radius = 1); the surface
   radius in rim units is ratio(fill), so a pour aimed beyond it lands on the dry wall. */
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var ROUTES = window.LEO_ROUTES || [], LESSONS = window.LEO_LESSONS || {};
  var BY = {}; ROUTES.forEach(function (r) { BY[r.name] = r; });
  var ORDER = ["Monk's Head", "Heart", "Tulip"];

  // ── storage (every access guarded: it can throw or come back empty) ──
  function load(k, d) { try { var v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch (_) { return d; } }
  function save(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (_) {} }
  var best = load("leoPours.best", {}), skipped = !!load("leoPours.skip", false);

  var narrow = Math.min(innerWidth, innerHeight) < 500;
  var N = LeoFoam.fit();                            // milk cells across the cup: as fine as this device pours smoothly
  var BRIM = 1.03, GHOST_DT = 1 / 60, STRING = 0.04;

  var cv = $("cv"), ctx = cv.getContext("2d"), stage = $("stage");
  var foam = new LeoFoam(N);
  var hS = $("height"), fS = $("flow");

  var S = { x: 0, y: 0.35, px: 0, py: 0.35, lx: 0, ly: 0.35, vx: 0, vy: 0, hand: 0, over: false, down: false, high: false, pen: null, keyPour: false,
            h: 0, q: 0, fill: 0.5, spilled: 0, spillI: 0, sa: Math.PI / 2, foamy: 0, rate: 0.05, demo: false, jug: 0.4,
            rec: [], t: 0, mode: "live", play: null, snap: null, poured: false, targets: {} };
  var appMode = "free", freeDesign = "Heart", L = { name: ORDER[0], i: 0 };
  if (!BY[freeDesign] && ROUTES.length) freeDesign = ROUTES[0].name;
  // ?design=<name> preselects a design; ?embed=1 (hosted inside the LEO web app) skips the help sheet and the service worker
  var qp = new URLSearchParams(location.search), embed = qp.get("embed") === "1";
  if (BY[qp.get("design")]) freeDesign = qp.get("design");
  if (embed) document.body.classList.add("embed", "free");   // hosted: the parent shows the wordmark and drives the design (the picker stays in Learn mode)
  var anim = 0;                                     // real seconds, for the spill animation

  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  // fill 0..1 -> surface radius / rim radius. Concave: the level rises fast at first.
  function ratio(f) { var l = 1 - Math.pow(1 - clamp(f, 0, 1), 2); return 0.62 + 0.38 * l; }
  function phiOf(h) { var t = clamp((h - 0.15) / 0.6, 0, 1); return 0.04 + 0.96 * (1 - t * t * (3 - 2 * t)); }
  function surfacing(f) { var t = clamp((f - 0.30) / 0.20, 0, 1); return t * t * (3 - 2 * t); }   // no foam until about half full

  // ── routes and the ghost ─────────────────────────────────────────────
  function curName() { return appMode === "learn" ? L.name : freeDesign; }
  /** The steps to pour. A cup that starts half full has had its base poured already. */
  function curRoute() {
    var r = BY[curName()]; if (!r) return [];
    if (!r.eased) { r.eased = r.steps.map(LeoFoam.ease); r.top = r.eased.filter(function (s) { return s.primitive !== "integrate"; }); }
    return halfFull() ? r.top : r.eased;
  }
  function halfFull() { return appMode === "free" && $("half").checked; }
  function routeFrames(route, dt) {
    var out = [], k, j; dt = dt || GHOST_DT;
    for (k = 0; k < route.length; k++) {
      var s = route[k], nf = Math.max(Math.round(s.seconds / dt), 1), brk = LeoFoam.isBreak(s);
      for (j = 0; j < nf; j++) out.push({ s: s, k: k, p: (j + 0.5) / nf, down: !brk });
    }
    return out;
  }
  // How fast the cup fills at full flow, so that half a cup is enough room for the whole design.
  function fillRate() { var v = 0; curRoute().forEach(function (s) { if (!LeoFoam.isBreak(s) && s.primitive !== "integrate") v += LeoFoam.stepFlow(s)[0] * s.seconds; }); return clamp(0.4 / Math.max(v, 1), 0.02, 0.06); }
  function ghostSim(f, dt) {                        // one ghost frame
    var pos = LeoFoam.pointAt(f.s, f.p), rr = ratio(S.fill), base = f.s.primitive === "integrate";
    S.x = pos[0] * rr; S.y = pos[1] * rr; S.h = f.s.height === "LOW" ? 0 : 1; S.q = f.down ? LeoFoam.stepFlow(f.s)[0] : 0;
    advance(dt, S.x, S.y, S.h, S.q);
    if (base) S.fill = Math.max(S.fill, 0.5 * f.p);                                     // the base ends with the cup half full
  }

  // ── state resets ─────────────────────────────────────────────────────
  function setCup(fill) {
    foam.reset(); S.fill = fill; S.spilled = 0; S.spillI = 0; S.foamy = 0; S.sa = Math.PI / 2; S.rate = fillRate();
    S.rec = []; S.t = 0; S.h = 0; S.q = 0; S.poured = false; S.snap = null; S.demo = false;
    $("result").hidden = true; msg(""); guideTo(bounds()[0]);
  }
  function reset() { stopPlayback(); if (appMode === "learn" && unlocked(L.name)) setPre(L.i); else setCup(halfFull() ? 0.5 : 0); }
  var note = "", noteAt = -9;
  function msg(t) { note = t; noteAt = anim; }      // shown for a few seconds, then the guide speaks again

  // ── geometry: the cup fills the stage ────────────────────────────────
  var G = { W: 300, H: 300 };
  function geom() {
    var S0 = Math.min(G.W, G.H) / 2 * 1.02;
    return { W: G.W, H: G.H, cx: G.W / 2, cy: G.H / 2, S0: S0, Rr: S0 * 0.8, Co: S0 * 0.89 };
  }
  function resize() {
    var r = stage.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
    G.W = Math.max(r.width, 50); G.H = Math.max(r.height, 50);
    cv.width = Math.round(G.W * dpr); cv.height = Math.round(G.H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  function toRim(ev) {
    var r = cv.getBoundingClientRect(), g = geom(), ahead = ev.pointerType === "touch" ? 46 : 0;     // the finger holds the jug: the milk lands ahead of it, where you can see it
    return [(ev.clientX - r.left - r.width / 2) / g.Rr, (ev.clientY - ahead - r.top - r.height / 2) / g.Rr];
  }

  // ── input ────────────────────────────────────────────────────────────
  var pointers = {}, lead = null;                    // the first finger holds the jug; a second one only lifts it
  cv.addEventListener("contextmenu", function (e) { e.preventDefault(); });
  cv.addEventListener("pointerdown", function (e) {
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    cv.focus({ preventScroll: true });
    if (S.mode === "watch" || S.demo) reset();      // after (or during) LEO's pour: your turn, in a fresh cup
    if (S.mode !== "live") stopPlayback();
    if (!Object.keys(pointers).length) { lead = e.pointerId; S.down = true; }
    pointers[e.pointerId] = true; S.over = true;
    S.high = e.button === 2 || e.shiftKey || Object.keys(pointers).length > 1;
    e.preventDefault();
    if (e.pointerId !== lead) return;
    S.pen = e.pointerType === "pen" ? e.pressure : null;
    var c = toRim(e); S.px = c[0]; S.py = c[1]; if (S.q < 0.05) { S.x = c[0]; S.y = c[1]; }
  });
  cv.addEventListener("pointermove", function (e) {
    S.over = true;
    if (S.down && e.pointerId !== lead) return;
    var c = toRim(e); S.px = c[0]; S.py = c[1];
    if (e.pointerType === "pen" && S.down) S.pen = e.pressure;
    if (S.down) S.high = (e.buttons & 2) !== 0 || e.shiftKey || Object.keys(pointers).length > 1;
  });
  function up(e) {
    delete pointers[e.pointerId];
    if (e.pointerId === lead || !Object.keys(pointers).length) { S.down = false; S.pen = null; S.high = false; lead = null; }
    else S.high = Object.keys(pointers).length > 1;
  }
  cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
  cv.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse" && !S.down) S.over = false; });
  cv.addEventListener("wheel", function (e) { e.preventDefault(); fS.value = clamp(+fS.value - Math.sign(e.deltaY) * 5, 10, 100); }, { passive: false });
  cv.addEventListener("keydown", function (e) {
    if (e.code === "Space") { S.keyPour = true; S.high = e.shiftKey; S.over = true; e.preventDefault(); }
    else if (/^Digit\d$/.test(e.code)) fS.value = (+e.code.slice(5) || 10) * 10;
    else if (e.key.indexOf("Arrow") === 0) {
      var d = 0.04;
      if (e.key === "ArrowLeft") S.px -= d; if (e.key === "ArrowRight") S.px += d;
      if (e.key === "ArrowUp") S.py -= d; if (e.key === "ArrowDown") S.py += d;
      S.over = true; e.preventDefault();
    } else if (e.key === "Shift") S.high = true;
  });
  cv.addEventListener("keyup", function (e) { if (e.code === "Space") S.keyPour = false; if (e.key === "Shift") S.high = false; });

  // ── one frame of the barista's own pour ──────────────────────────────
  function liveFrame(dt) {
    // a jug has some weight: held still, the spout trails the hand on a short string, so a tremble does not reach the milk; a real swing takes it along
    var pouring = S.down || S.keyPour, ex = S.px - S.x, ey = S.py - S.y, far = Math.sqrt(ex * ex + ey * ey), pull = 1, k = 1 - Math.exp(-dt / 0.06);
    S.vx += ((S.px - S.lx) / dt - S.vx) * k; S.vy += ((S.py - S.ly) / dt - S.vy) * k; S.lx = S.px; S.ly = S.py;
    S.hand = Math.max(Math.sqrt(S.vx * S.vx + S.vy * S.vy), S.hand * Math.exp(-dt / 0.3));          // how fast it really goes; a turn at the end of a swing does not count as still
    if (S.q > 0.02) pull = Math.max(0, 1 - STRING * clamp(1.5 - S.hand / 0.4, 0, 1) / Math.max(far, 1e-9)) * (1 - Math.exp(-dt / 0.02));
    S.x += ex * pull; S.y += ey * pull;
    var hTarget = S.pen != null ? 1 - clamp((S.pen - 0.08) / 0.55, 0, 1) : (S.high ? 1 : +hS.value / 100);
    S.h += (hTarget - S.h) * (1 - Math.exp(-dt / 0.10));            // the pitcher takes a moment to rise or sink
    var qT = pouring ? +fS.value / 100 * (1 - 0.55 * S.h * surfacing(S.fill)) * guideFlow() : 0;     // lifting the jug thins the stream, once the base is poured
    S.q += (qT - S.q) * (1 - Math.exp(-dt / (qT > S.q ? 0.08 : 0.05)));
    if (S.q < 0.01 && !pouring) S.q = 0;
    if (!S.rec.length) snapshot();
    if (S.q > 0.05) S.poured = true;
    S.rec.push([S.t, S.x, S.y, S.h, S.q]);
    advance(dt, S.x, S.y, S.h, S.q);
    guide(dt);
  }
  function snapshot() { S.snap = { f: foam.save(), fill: S.fill, spilled: S.spilled, sa: S.sa, foamy: S.foamy }; }

  // ── the guide: a dot that pours the route with you, and waits when you fall behind ──
  // the route step it is on, how far along it, whether you are with it, whether you must let go first, seconds the milk still needs to settle (of how many)
  var Gd = { k: 0, p: 0, on: false, off: false, wait: 0, rest: 0 };
  var touch = window.matchMedia && matchMedia("(pointer: coarse)").matches;
  var LIFT = touch ? "put a second finger down" : "hold the right button or Shift", SINK = touch ? "take the second finger off" : "let go of the right button or Shift";
  function bounds() {                               // the first and last step to pour: all of them, or this lesson's
    var r = curRoute(); if (appMode === "learn" && LESSONS[L.name] && unlocked(L.name)) { var st = LESSONS[L.name].steps[L.i]; return [st.from, st.to]; }
    return [0, r.length - 1];
  }
  function guideTo(k, rest) { Gd.k = k; Gd.p = 0; Gd.on = Gd.off = false; Gd.wait = Gd.rest = rest || 0; }
  function apart(a, b) {                             // too far from the end of one part to the start of the next to keep pouring
    var e = a.path[a.path.length - 1], p = b.path[0];
    return !b.wiggle && (a.height === "LOW" || b.height === "LOW") && Math.sqrt(Math.pow(p[0] - e[0], 2) + Math.pow(p[1] - e[1], 2)) > 0.17;
  }
  function nextPour(k) { var r = curRoute(); while (r[k] && LeoFoam.isBreak(r[k])) k++; return k; }
  function guideStep() { return $("guide").checked && Gd.k <= bounds()[1] ? curRoute()[Gd.k] : null; }
  function guideFlow() { var s = guideStep(); return s && Gd.on && s.height === "LOW" && !LeoFoam.isBreak(s) ? LeoFoam.stepFlow(s)[0] : 1; }      // it opens and closes the jug for you
  function guide(dt) {
    var s = guideStep(), pour = S.down || S.keyPour, n; if (!s) return;
    if (Gd.off) { if (!pour) guideTo(Gd.k, 0.3); return; }
    if (Gd.wait > 0) { Gd.wait -= dt; return; }
    if (LeoFoam.isBreak(s)) {                        // between two parts: let go, or lift straight into a part that is poured high
      var k = nextPour(Gd.k), rest = 0; n = curRoute()[k];
      if (!pour) { while (Gd.k < k) rest += curRoute()[Gd.k++].seconds; guideTo(k, n ? Math.min(rest, 0.8) : 0); }
      else if (S.high && n && n.height !== "LOW") guideTo(k);
      return;
    }
    if (s.primitive === "integrate") { Gd.on = pour; Gd.p = clamp(S.fill / 0.5, 0, 1); if (Gd.p >= 1) guideTo(Gd.k + 1); return; }     // the base: until the cup is half full
    if (!pour) { if (Gd.on && Gd.p > 0.7) guideTo(Gd.k + 1); Gd.on = false; return; }                            // lifted: it stays where you left it
    var P = LeoFoam.pointAt(s, Gd.p), rr = ratio(S.fill), d = Math.sqrt(Math.pow(S.x - P[0] * rr, 2) + Math.pow(S.y - P[1] * rr, 2)), right = (s.height !== "LOW") === (S.h > 0.5);
    if (!right || !Gd.on && d > 0.2) return;
    Gd.on = true; Gd.p += dt / s.seconds * clamp((0.36 - d) / 0.16, 0, 1);
    if (Gd.p >= 1) { n = curRoute()[++Gd.k]; Gd.p = 0; if (n && !LeoFoam.isBreak(n) && apart(s, n)) { Gd.on = false; Gd.off = true; } }
  }
  var SAY = {
    integrate: "circle slowly until the cup is half full", flood_drop: "Low and still on the dot: let a white circle grow", dot: "Low and still for a moment: one small round",
    push_drop: "Set down on the dot and push gently away from you", draw_line: "draw the line with the dot", pull_through: "one straight line through the middle, away from you"
  };
  function coach() {
    var s = guideStep(), r = curRoute(), pouring = S.q > 0.05, high, t, n;
    if (S.mode !== "live" || !$("guide").checked || !r.length || appMode === "learn" && !unlocked(L.name)) return "";
    if (!s) return appMode === "learn" ? "That was this step. Next when you are ready." : "That was the whole pour. Score it, or Clear and go again.";
    if (Gd.off) return "Let go, then go to the next dot.";
    if (Gd.wait > 0) return "Let the milk settle until the dot is full.";
    if (LeoFoam.isBreak(s)) { n = nextPour(Gd.k); return n > bounds()[1] || !r[n] || r[n].height === "LOW" ? "Let go." : "Now lift the jug: " + LIFT + "."; }
    high = s.height !== "LOW"; t = SAY[s.primitive];
    if (s.primitive === "flood_drop" && s.path.length > 1) t = "Low on the dot: let the white grow while you ease away from you with it";
    if (s.wiggle) { var dy = s.path[s.path.length - 1][1] - s.path[0][1]; t = "Swing side to side with the dot" + (dy > 0.05 ? ", easing back towards you" : dy < -0.05 ? ", moving away from you" : ""); }
    if (pouring && high !== S.h > 0.5) return high ? "Now lift the jug: " + LIFT + "." : "Lower the jug: " + SINK + ".";
    t = high ? "High (" + LIFT + "): " + t : t.charAt(0).toUpperCase() + t.slice(1);
    return t + ".";
  }
  function drawGuide(cx, cy, Rs) {
    var s = guideStep(), i, j, k, n, P, r = curRoute(), b = bounds(), gold = "255,190,70";
    if (S.mode !== "live" || !r.length || S.demo) return;
    if (s && LeoFoam.isBreak(s)) { k = nextPour(Gd.k); s = k <= b[1] ? r[k] : null; }        // between parts the dot already waits at the next one
    ctx.save(); ctx.lineCap = "round";
    if (!S.poured) {                                 // before you start: the whole route, numbered where each part begins
      ctx.setLineDash([6, 7]); ctx.lineWidth = 2; ctx.strokeStyle = "rgba(" + gold + ",.55)"; ctx.fillStyle = "rgba(255,224,150,.95)"; ctx.font = "bold 13px system-ui, sans-serif";
      for (k = i = 0; k < r.length; k++) {
        if (LeoFoam.isBreak(r[k])) continue;
        n = !k || LeoFoam.isBreak(r[k - 1]) || apart(r[k - 1], r[k]); i += n; if (k < b[0] || k > b[1]) continue;     // a number each time the jug is set down
        ctx.beginPath(); r[k].path.forEach(function (p, m) { ctx[m ? "lineTo" : "moveTo"](cx + p[0] * Rs, cy + p[1] * Rs); }); ctx.stroke();
        if (n) ctx.fillText(String(i), cx + r[k].path[0][0] * Rs + 12, cy + r[k].path[0][1] * Rs - 10);
      }
      ctx.setLineDash([]);
    }
    if (s) {
      P = LeoFoam.pointAt(s, Gd.p); var X = cx + P[0] * Rs, Y = cy + P[1] * Rs, a = X, c = Y, u = Math.max(Rs / 220, 0.75), wait = Gd.on ? 0 : 0.5 + 0.5 * Math.sin(anim * 5);
      if (s.path.length > 1) for (j = 1; j <= 14; j++) {                             // the way ahead, for the next half second or so
        P = LeoFoam.pointAt(s, Math.min(1, Gd.p + j / 14 * 0.6 / s.seconds)); i = cx + P[0] * Rs; k = cy + P[1] * Rs;
        ctx.strokeStyle = "rgba(" + gold + "," + 0.85 * (1 - j / 15) + ")"; ctx.lineWidth = 4 * u; ctx.beginPath(); ctx.moveTo(a, c); ctx.lineTo(i, k); ctx.stroke(); a = i; c = k;
      }
      ctx.lineWidth = 2.5 * u; ctx.strokeStyle = "rgba(60,30,12,.85)"; ctx.fillStyle = "rgb(" + gold + ")"; var full = Gd.wait > 0 ? 1 - Gd.wait / Gd.rest : s.height === "LOW" ? 1 : 0.35;
      if (Gd.wait > 0) wait = 0.5;
      ctx.beginPath(); ctx.arc(X, Y, (9 + 5 * wait) * u, 0, 7); ctx.globalAlpha = 0.2 + 0.8 * full; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke();
      ctx.strokeStyle = "rgb(" + gold + ")"; ctx.lineWidth = 3 * u;
      if (s.path.length === 1 && Gd.p > 0) { ctx.beginPath(); ctx.arc(X, Y, 16 * u, -Math.PI / 2, -Math.PI / 2 + Gd.p * 2 * Math.PI); ctx.stroke(); }      // a still pour fills a ring
      if (s.height !== "LOW") { ctx.beginPath(); ctx.moveTo(X, Y - 16 * u); ctx.lineTo(X, Y - 32 * u); ctx.moveTo(X - 6 * u, Y - 26 * u); ctx.lineTo(X, Y - 32 * u); ctx.lineTo(X + 6 * u, Y - 26 * u); ctx.stroke(); }   // up: pour this one high
    }
    ctx.restore();
  }

  // one step of milk into the cup: foam, the level, the spill. Live, Replay and the lessons all go through here.
  function advance(dt, x, y, h, q) {
    var rr = ratio(S.fill), cx = x / rr, cy = y / rr;
    var on = cx * cx + cy * cy <= 1.0;               // beyond the liquid the milk runs down the dry wall: volume, no foam
    var pour = q > 0 && on;
    foam.step(dt, pour ? [cx, cy] : null, pour ? q : 0, phiOf(h) * surfacing(S.fill));
    S.fill += q * S.rate * (2 - surfacing(S.fill)) * dt;                              // a cup is narrow at the bottom: it fills faster there
    if (S.fill > BRIM) { S.spilled += S.fill - BRIM; S.fill = BRIM; }
    else if (S.fill > 1 && q < 0.02) {               // the bulge drains back to exactly full
      var d = (S.fill - 1) * (1 - Math.exp(-dt / 0.3));
      S.fill -= d; S.spilled += d;
      if (S.fill - 1 < 0.002) { S.spilled += S.fill - 1; S.fill = 1; }
    }
    S.spillI = clamp((S.fill - 1) / (BRIM - 1), 0, 1);
    var rad = Math.sqrt(x * x + y * y);
    if (q > 0.05 && rad > 0.2) {                     // the rim point nearest the pour
      var da = Math.atan2(y, x) - S.sa; da = Math.atan2(Math.sin(da), Math.cos(da));
      S.sa += da * (1 - Math.exp(-dt / 0.25));
    }
    if (S.spillI > 0.02) carryOff(dt);
    S.t += dt;
  }
  function carryOff(dt) {                            // foam at the spill point leaves with the milk
    var n = foam.n, ax = foam.ax, px = Math.cos(S.sa), py = Math.sin(S.sa), R = 0.32, i, j, mx = 0;
    var k = 9 * S.spillI * dt;
    for (j = 0; j < n; j++) {
      var dy = ax[j] - py; if (dy > R || dy < -R) continue;
      for (i = 0; i < n; i++) {
        var dx = ax[i] - px, r = Math.sqrt(dx * dx + dy * dy);
        if (r >= R) continue;
        var p = j * n + i, v = foam.foam[p];
        if (r < 0.15 && v > mx) mx = v;
        foam.foam[p] = v * Math.exp(-k * (1 - r / R));
      }
    }
    S.foamy += (clamp(mx * 1.3, 0, 1) - S.foamy) * (1 - Math.exp(-dt * 3));
  }

  // ── playback: the ghost, or the barista's own take ───────────────────
  function stopPlayback() { S.mode = "live"; S.play = null; }
  function startGhost(frames, whenDone) { S.mode = "watch"; S.play = { frames: frames, i: 0, acc: 0, done: whenDone }; }
  function watch() {
    reset();
    startGhost(routeFrames(curRoute()), function () { msg("Your turn: press on the cup and follow the dot."); });
    msg("Watch the " + title() + ", then pour it yourself.");
  }
  function replay() {
    if (!S.rec.length || !S.snap) { msg("Pour something first."); return; }
    var take = S.rec.slice(), sn = S.snap;
    foam.load(sn.f); S.fill = sn.fill; S.spilled = sn.spilled; S.sa = sn.sa; S.foamy = sn.foamy; S.spillI = 0;
    $("result").hidden = true;
    S.mode = "replay"; S.play = { take: take, i: 0, acc: 0 }; msg("Replay");
  }
  function playFrame(dt) {
    var P = S.play;
    if (!P) { S.mode = "live"; return; }
    if (S.mode === "watch") {
      P.acc += dt;
      while (P.acc >= GHOST_DT && P.i < P.frames.length) { ghostSim(P.frames[P.i++], GHOST_DT); P.acc -= GHOST_DT; }
      if (P.i >= P.frames.length) { var d = P.done; stopPlayback(); S.q = 0; S.demo = true; S.over = false; if (d) d(); }
    } else {
      var take = P.take;
      while (P.i < take.length - 1 && take[P.i + 1][0] <= take[0][0] + P.acc + dt) {
        var a = take[P.i], b = take[P.i + 1]; P.i++;
        S.x = b[1]; S.y = b[2]; S.h = b[3]; S.q = b[4];
        advance(Math.max(b[0] - a[0], 1e-3), b[1], b[2], b[3], b[4]);
      }
      P.acc += dt;
      if (P.i >= take.length - 1) { S.rec = take; stopPlayback(); msg(""); }
    }
  }

  // ── scoring: your foam against the route poured by the simulator, less a spill penalty ──
  function title() { var r = BY[curName()]; return r ? r.title : curName(); }
  // LEO's own cup of the design: poured bit by bit in spare moments, so that Score does not have to wait for it
  var K = 96;                                        // both cups are compared on this grid
  function aim() { var nm = curName(); return S.targets[nm] || (S.targets[nm] = { f: new LeoFoam(192), fr: routeFrames(curRoute().filter(function (s) { return s.primitive !== "integrate"; }), 1 / 30), i: 0, m: null, ms: 0 }); }
  function aimStep(T) {
    var f = T.fr[T.i++];
    if (f) T.f.stepRoute(f.s, f.p, 1 / 30, f.down);
    else if (T.f.flowActive && T.i < T.fr.length + 150) T.f.step(1 / 30, null, 0, 0);        // the milk drifts on for a second or two, in your cup as well
    else { T.m = T.f.small(K); T.f = null; }
  }
  function aimIdle() {                               // a few steps while nothing is pouring; during a pour one at most, and none on a slow device
    var T = aim(), t = performance.now(), u; if (T.m || S.q && T.ms > 4) return;
    do { aimStep(T); u = performance.now(); T.ms = u - t; } while (!T.m && !S.q && u - t < 5);
  }
  function target() { var T = aim(); while (!T.m) aimStep(T); return T.m; }
  function blur(a, r) {                              // three box blurs, about a Gaussian of r cells
    var t = 0, k, i, j, d, o = a, w = 2 * r + 1, n;
    for (t = 0; t < 6; t++) { n = new Float32Array(K * K); d = t % 2 ? K : 1; for (j = 0; j < K; j++) for (i = r; i < K - r; i++) { var p = t % 2 ? i * K + j : j * K + i, s = 0; for (k = -r; k <= r; k++) s += o[p + k * d]; n[p] = s / w; } o = n; }
    return o;
  }
  /** Where a cup's white sits, how much there is, how much of the shape is coffee showing between the leaves, and how much of the
   *  white lies outside a plain round of the same size (what the cut makes of it: 0.025 in a puddle, from its soft edge). */
  function shape(m) {
    var x = 0, y = 0, a = 0, p, q = blur(m, 4), inn = 0, white = 0, out = 0;
    for (p = 0; p < m.length; p++) { a += m[p]; x += m[p] * (p % K); y += m[p] * Math.floor(p / K); if (q[p] > 0.4) { inn++; white += m[p]; } }
    x /= Math.max(a, 1e-6); y /= Math.max(a, 1e-6);
    for (p = 0; p < m.length; p++) if (Math.pow(p % K - x, 2) + Math.pow(Math.floor(p / K) - y, 2) > a / Math.PI) out += m[p] / a;
    return { m: m, a: a, x: x, y: y, lines: inn ? 1 - white / inn : 0, out: out };
  }
  /** How alike two cups are, 0..1. The same design a little to one side or a little smaller is still that design, so yours is slid
   *  and scaled onto LEO's first (a bit), and both are softened: leaves a hair's breadth off would otherwise count for nothing. */
  function alike(A, B) {
    var k = clamp(Math.sqrt(A.a / Math.max(B.a, 1e-6)), 0.8, 1.25), dx = clamp(A.x - B.x, -K / 10, K / 10), dy = clamp(A.y - B.y, -K / 10, K / 10), m = new Float32Array(K * K), i, j, p, inter = 0, all = 0;
    for (j = 0, p = 0; j < K; j++) for (i = 0; i < K; i++, p++) {
      var x = B.x + dx + (i - B.x) * k, y = B.y + dy + (j - B.y) * k, x0 = Math.floor(x), y0 = Math.floor(y), u = x - x0, v = y - y0, q = y0 * K + x0;
      if (x0 >= 0 && y0 >= 0 && x0 < K - 1 && y0 < K - 1) m[p] = (1 - v) * ((1 - u) * A.m[q] + u * A.m[q + 1]) + v * ((1 - u) * A.m[q + K] + u * A.m[q + K + 1]);
    }
    A = blur(m, 2); B = blur(B.m, 2);
    for (p = 0; p < m.length; p++) { inter += Math.min(A[p], B[p]); all += Math.max(A[p], B[p]); }
    return all ? inter / all : 0;
  }
  function score() {
    var A = shape(foam.small(K)), B = shape(target()), shown = $("result"), tips = [];
    shown.hidden = false;
    if (A.a < 12) { $("sc").textContent = "No foam yet"; $("sctext").textContent = "Pour something first, then score it."; return null; }
    var same = Math.round(100 * alike(A, B)), leafy = B.lines > 0.1, leaves = leafy ? clamp(A.lines / B.lines, 0, 1) : 1 - clamp((A.lines - B.lines - 0.05) / 0.3, 0, 1);
    var cut = !leafy && B.out > 0.05 ? clamp((A.out - 0.025) / (B.out - 0.025), 0, 1) : 1, swung = curRoute().some(function (s) { return s.wiggle; }); leaves *= cut;
    var pen = Math.min(40, Math.round(S.spilled * 150)), pct = Math.max(0, Math.round(same * (0.4 + 0.6 * leaves)) - pen);
    if (pen > 0) tips.push("Stop pouring before the brim: the design should finish as the cup fills.");
    if (cut < 0.6) tips.push("It is still a round: lift, thin the stream, and draw one quick line right through it.");
    if (leafy && leaves < 0.6) tips.push(swung ? "The leaves ran together: keep swinging, and ease back a little faster or pour a little less."
      : "The layers ran together: stop between the drops, and set each one down a little nearer to you.");
    if (A.a < 0.6 * B.a) tips.push("Too little white: bring the spout lower and pour a little longer on each part.");
    else if (A.a > 1.6 * B.a) tips.push("Too much white: lift sooner, or pour a little less.");
    if (!tips.length && Math.abs(A.x - B.x) + Math.abs(A.y - B.y) > K / 10) tips.push("It sits off to one side: start on the first dot.");
    if (!tips.length) tips.push(pct >= 60 ? "Clean: that is the " + title() + "." : "Close: follow the dot, and keep the last line high and quick.");
    $("sc").textContent = pct + "% like LEO's";
    $("sctext").textContent = "Next to the " + title() + " as LEO pours it: shape " + same + "%" + (leafy ? (swung ? ", leaves " : ", layers ") + Math.round(100 * leaves) + "%" : "") +
      (pen ? ", −" + pen + " for spilling" : "") + ". " + tips.join(" ");
    var nm = curName();
    if (pct > (best[nm] || 0)) { best[nm] = pct; save("leoPours.best", best); }
    S.lastScore = { pct: pct, same: same, leaves: leaves, pen: pen };
    fillPicker();
    if (appMode === "learn") { renderLearn(); var nx = ORDER[ORDER.indexOf(nm) + 1]; if (pct >= 50 && nx) msg(nx + " unlocked."); }
    return S.lastScore;
  }

  function askScore() {                              // LEO's cup may still need a moment on a slow phone: say so, or the tap looks dead
    stopPlayback(); if (aim().m) { score(); return; }
    $("result").hidden = false; $("sc").textContent = "Comparing…"; $("sctext").textContent = "LEO is pouring the same design to hold beside yours.";
    setTimeout(score, 50);
  }

  // ── drawing ──────────────────────────────────────────────────────────
  // spilled latte: milky light brown (#b08560), toward the foam colour when the spill was mostly foam
  function tint(al) { var m = [176 + 62 * S.foamy, 133 + 98 * S.foamy, 96 + 118 * S.foamy]; return "rgba(" + m.map(Math.round).join(",") + "," + al + ")"; }
  function rr2(x, y, w, h, r) { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, r); else ctx.rect(x, y, w, h); }

  function puddle(g) {
    if (S.spilled < 0.0005) return;
    var R = g.S0 * Math.min(0.9, 0.05 + 0.6 * Math.sqrt(S.spilled)), i, a, r;
    // it starts as a crescent hugging the cup on the saucer (flat along the rim, long around it), then rounds out and creeps outward
    var flat = clamp(1 - R / (0.45 * g.S0), 0, 1), tang = 1 + 1.3 * flat;
    var d = g.Co + R * (0.25 + 0.55 * (1 - flat)) * 0.9;
    ctx.save(); ctx.translate(g.cx, g.cy); ctx.rotate(S.sa);
    function blob(sc) {
      ctx.beginPath();
      for (i = 0; i <= 48; i++) {
        a = i / 48 * Math.PI * 2;
        r = R * sc * (1 + 0.14 * Math.sin(3 * a + 1) + 0.09 * Math.sin(5 * a + 2.3) + 0.06 * Math.sin(2 * a + S.sa));
        var X = d + r * Math.cos(a) * (flat > 0.5 ? 0.55 : 1), Y = r * Math.sin(a) * tang;
        i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
      }
      ctx.closePath();
    }
    ctx.fillStyle = tint(0.62); blob(1); ctx.fill();                 // translucent: the saucer shows through
    ctx.fillStyle = tint(0.25); blob(0.7); ctx.fill();
    ctx.strokeStyle = "rgba(92,58,32,0.38)"; ctx.lineWidth = 1.6; blob(1); ctx.stroke();   // the soft darker edge
    ctx.fillStyle = "rgba(255,255,255,0.38)";                       // a small glossy highlight
    ctx.beginPath(); ctx.ellipse(d + R * 0.2, -R * 0.25 * tang, R * 0.16, R * 0.06, -0.5, 0, 7); ctx.fill();
    ctx.restore();
  }
  function rivulets(g) {
    var I = S.spillI; if (I < 0.02) return;
    var n = I > 0.8 ? 3 : I > 0.4 ? 2 : 1, k, t;
    ctx.save(); ctx.lineCap = "round";
    for (k = 0; k < n; k++) {
      var a = S.sa + (k - (n - 1) / 2) * 0.11, ca = Math.cos(a), sa = Math.sin(a), w = Math.sin(anim * 3 + k * 2) * 2.5;
      var x0 = g.cx + ca * g.Rr * 0.97, y0 = g.cy + sa * g.Rr * 0.97, x1 = g.cx + ca * g.S0 * 0.93, y1 = g.cy + sa * g.S0 * 0.93;
      var mx = (x0 + x1) / 2 - sa * w, my = (y0 + y1) / 2 + ca * w;
      ctx.strokeStyle = tint(0.85); ctx.lineWidth = 2 + 3 * I;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.quadraticCurveTo(mx, my, x1, y1); ctx.stroke();
      ctx.strokeStyle = "rgba(255,255,255,0.55)"; ctx.lineWidth = 1.2; ctx.setLineDash([5, 9]); ctx.lineDashOffset = -anim * 50;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.quadraticCurveTo(mx, my, x1, y1); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = tint(0.95);                                    // drips falling to the saucer
      for (t = 0; t < 2; t++) {
        var u = (anim * 0.8 + k * 0.37 + t * 0.5) % 1;
        ctx.beginPath(); ctx.arc(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, 1.6 + 1.6 * I, 0, 7); ctx.fill();
      }
    }
    ctx.restore();
  }

  function draw() {
    var g = geom(), cx = g.cx, cy = g.cy, S0 = g.S0, Rr = g.Rr, Co = g.Co, Rs = Rr * ratio(S.fill), grd;
    ctx.fillStyle = "#4a3c33"; ctx.fillRect(0, 0, g.W, g.H);
    grd = ctx.createRadialGradient(cx, cy, S0, cx, cy, Math.max(g.W, g.H) * 0.7);
    grd.addColorStop(0, "rgba(0,0,0,0.25)"); grd.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = grd; ctx.fillRect(0, 0, g.W, g.H);
    // saucer
    ctx.save(); ctx.shadowColor = "rgba(0,0,0,0.4)"; ctx.shadowBlur = 14; ctx.shadowOffsetY = 4;
    ctx.fillStyle = "#e9e3da"; ctx.beginPath(); ctx.arc(cx, cy, S0, 0, 7); ctx.fill(); ctx.restore();
    grd = ctx.createRadialGradient(cx, cy, S0 * 0.6, cx, cy, S0);
    grd.addColorStop(0, "#f4f0ea"); grd.addColorStop(1, "#d8d0c5");
    ctx.fillStyle = grd; ctx.beginPath(); ctx.arc(cx, cy, S0, 0, 7); ctx.fill();
    ctx.strokeStyle = "rgba(0,0,0,0.07)"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(cx, cy, S0 * 0.9, 0, 7); ctx.stroke();
    puddle(g);
    // the handle (toward you), then the cup
    ctx.fillStyle = "#f4f1ec"; rr2(cx - S0 * 0.14, cy + Co * 0.8, S0 * 0.28, S0 * 0.3, S0 * 0.1); ctx.fill();
    ctx.save(); ctx.shadowColor = "rgba(0,0,0,0.35)"; ctx.shadowBlur = 10; ctx.shadowOffsetY = 3;
    ctx.fillStyle = "#f4f1ec"; ctx.beginPath(); ctx.arc(cx, cy, Co, 0, 7); ctx.fill(); ctx.restore();
    ctx.strokeStyle = "rgba(0,0,0,0.12)"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(cx, cy, Co, 0, 7); ctx.stroke();
    // the inner wall, in shadow toward the liquid line
    var t = Rs / Rr;
    grd = ctx.createRadialGradient(cx, cy, 0, cx, cy, Rr);
    grd.addColorStop(Math.max(t - 0.002, 0), "#8d847a"); grd.addColorStop(Math.min(t, 1), "#968d82");
    grd.addColorStop(Math.min(t + 0.10 * (1 - t) + 0.001, 1), "#cfc7bc"); grd.addColorStop(1, "#f3efe9");
    ctx.fillStyle = grd; ctx.beginPath(); ctx.arc(cx, cy, Rr, 0, 7); ctx.fill();
    ctx.strokeStyle = "rgba(0,0,0,0.22)"; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(cx, cy, Rr - 1.5, 0, 7); ctx.stroke();
    // the liquid: the foam field drawn into the current surface disc
    foam.draw(ctx, cx, cy, Rs, 0);
    if (t < 0.999) { ctx.strokeStyle = "rgba(50,24,8,0.45)"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(cx, cy, Rs, 0, 7); ctx.stroke(); }
    if (S.fill > 1.0005) {                                           // the convex bulge catching the light
      var b = clamp((S.fill - 1) / (BRIM - 1), 0, 1);
      ctx.strokeStyle = "rgba(255,240,220," + (0.18 + 0.32 * b) + ")"; ctx.lineWidth = 2 + 2 * b;
      ctx.beginPath(); ctx.arc(cx, cy, Rr - 2, Math.PI * 0.95, Math.PI * 1.75); ctx.stroke();
    }
    rivulets(g);
    if ($("guide").checked) drawGuide(cx, cy, Rs);
    if (S.over || S.mode !== "live") jug(cx + S.x * Rr, cy + S.y * Rr, S.h, Math.max(Rr / 260, 0.62));
    hud();
  }

  // the pitcher from above: its spout over the pour, its body and handle towards you, see-through so that it never hides the design, and
  // only an outline while it rests. Lifted, it looks bigger and its shadow slides away.
  function jug(X, Y, h, u) {
    function outline() {
      ctx.beginPath(); ctx.moveTo(0, -5); ctx.bezierCurveTo(6, 4, 14, 18, 30, 30); ctx.arc(0, 66, 47, -0.87, 1.36); ctx.lineTo(9, 146); ctx.arc(0, 146, 9, 0, Math.PI); ctx.lineTo(-9, 112);
      ctx.arc(0, 66, 47, Math.PI - 1.36, Math.PI + 0.87); ctx.bezierCurveTo(-14, 18, -6, 4, 0, -5); ctx.closePath();
    }
    S.jug += ((S.q > 0.01 ? 1 : 0.4) - S.jug) * 0.1;
    if (S.q > 0.01) {                                // the stream: a thread from high up, a ribbon from low
      ctx.fillStyle = "rgba(252,248,242,.9)"; ctx.beginPath(); ctx.arc(X, Y, (2 + 5 * S.q) * u, 0, 7); ctx.fill();
      ctx.strokeStyle = "rgba(120,80,50,.35)"; ctx.lineWidth = 1; ctx.stroke();
    }
    ctx.save(); ctx.globalAlpha = S.jug; ctx.translate(X + 16 * h * u, Y + (6 + 20 * h) * u); ctx.scale(u * (1 + 0.2 * h), u * (1 + 0.2 * h)); outline(); ctx.fillStyle = "rgba(20,8,2," + (0.16 - 0.06 * h) + ")"; ctx.fill(); ctx.restore();
    ctx.save(); ctx.globalAlpha = S.jug; ctx.translate(X, Y); ctx.scale(u * (1 + 0.28 * h), u * (1 + 0.28 * h)); outline();
    var g = ctx.createLinearGradient(-47, 0, 47, 0); g.addColorStop(0, "rgba(236,239,243,.42)"); g.addColorStop(0.45, "rgba(176,182,190,.26)"); g.addColorStop(1, "rgba(238,241,245,.4)");
    ctx.fillStyle = g; ctx.fill(); ctx.strokeStyle = "rgba(255,255,255,.75)"; ctx.lineWidth = 1.6; ctx.stroke();
    ctx.beginPath(); ctx.arc(0, 66, 36, 0, 7); ctx.fillStyle = "rgba(252,248,242,.22)"; ctx.fill(); ctx.restore();
  }

  var cache = {};
  function setText(id, v, cls) { var e = $(id), k = id + (cls || ""); if (cache[k] !== v) { cache[k] = v; e.textContent = v; } if (cls !== undefined) e.className = cls; }
  function hud() {
    setText("hH", "height " + (S.h < 0.25 ? "low" : S.h > 0.7 ? "high" : "mid"));
    setText("hF", "flow " + Math.round(S.q * 100) + "%");
    setText("msg", note && anim - noteAt < 5 ? note : coach());
    var over = S.spillI > 0.05;
    setText("lv", over ? "Overflowing!" : Math.round(Math.min(1, S.fill) * 100) + "% full", over ? "over" : "");
    var gw = Math.round(Math.min(1, S.fill) * 100) + "%";
    if (cache.lg !== gw) { cache.lg = gw; $("lg").style.width = gw; }
    $("lg").parentNode.classList.toggle("red", S.fill > 1.0005);
    setText("hv", +hS.value < 25 ? "low" : +hS.value > 70 ? "high" : "mid");
    setText("fv", fS.value + "%");
  }

  // ── loop ─────────────────────────────────────────────────────────────
  var last = null;
  function frame(now) {
    var dt = last == null ? 1 / 60 : Math.min((now - last) / 1000, 1 / 20); last = now;
    anim += dt;
    if (S.mode === "live") { liveFrame(dt); aimIdle(); } else playFrame(dt);
    draw();
    requestAnimationFrame(frame);
  }

  // ── progress, picker, modes ──────────────────────────────────────────
  function unlocked(name) {
    var i = ORDER.indexOf(name);
    return i <= 0 || skipped || (best[ORDER[i - 1]] || 0) >= 50;
  }
  function fillPicker() {
    var pick = $("pick"), cur = curName(), html = "";
    function opt(v, label) { return '<option value="' + v.replace(/"/g, "&quot;") + '">' + label.replace(/&/g, "&amp;").replace(/</g, "&lt;") + "</option>"; }
    if (appMode === "learn") ORDER.forEach(function (n, i) {
      html += opt(n, (i + 1) + ". " + n + (unlocked(n) ? "" : " (locked)") + (best[n] != null ? " · best " + best[n] + "%" : ""));
    });
    else ROUTES.forEach(function (r) {
      html += opt(r.name, r.title + (r.difficulty ? " · " + r.difficulty : "") + (best[r.name] != null ? " · best " + best[r.name] + "%" : ""));
    });
    pick.innerHTML = html; pick.value = cur;
  }
  function setMode(m) {
    appMode = m; stopPlayback();
    document.body.classList.toggle("free", m === "free");
    $("m-free").setAttribute("aria-pressed", m === "free"); $("m-learn").setAttribute("aria-pressed", m === "learn");
    $("half").disabled = m === "learn";
    if (m === "learn" && ORDER.indexOf(L.name) < 0) L.name = ORDER[0];
    fillPicker();
    if (m === "learn") { L.i = 0; enterStep(0, false); } else { $("learn").hidden = true; reset(); }
  }
  $("m-free").onclick = function () { if (appMode !== "free") setMode("free"); };
  $("m-learn").onclick = function () { if (appMode !== "learn") setMode("learn"); };
  $("pick").onchange = function () {
    if (appMode === "learn") { L.name = this.value; L.i = 0; enterStep(0, false); }
    else { freeDesign = this.value; reset(); }
  };

  // ── lessons ──────────────────────────────────────────────────────────
  function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;"); }
  function lessonStep() { return LESSONS[L.name].steps[L.i]; }
  var pre = {};
  function setPre(i) {                              // the cup as LEO's pour leaves it before step i
    var key = L.name + i, st = LESSONS[L.name].steps[i], c = pre[key];
    if (i && !c) {
      setPre(i - 1); var b = LESSONS[L.name].steps[i - 1];
      routeFrames(curRoute(), 1 / 30).forEach(function (f) { if (f.k >= b.from && f.k <= b.to) ghostSim(f, 1 / 30); });
      c = pre[key] = { f: foam.save(), fill: S.fill };
    }
    stopPlayback(); setCup(c ? c.fill : 0); if (c) foam.load(c.f);
    guideTo(st.from);
  }
  function enterStep(i, keep) {
    L.i = i; renderLearn();
    if (!unlocked(L.name)) { setCup(0.5); return; }
    if (keep && S.poured) { stopPlayback(); S.poured = false; S.rec = []; S.snap = null; $("result").hidden = true; msg(""); guideTo(bounds()[0]); } else setPre(i);
  }
  function showMe() {
    setPre(L.i);
    var st = lessonStep();
    startGhost(routeFrames(curRoute()).filter(function (f) { return f.k >= st.from && f.k <= st.to; }), function () { msg("Now you try: press on the cup and follow the dot."); });
    msg("Step " + (L.i + 1) + ": " + st.title);
  }
  function tryIt() { setPre(L.i); msg("Pour step " + (L.i + 1) + ": follow the dot."); }
  function renderLearn() {
    var el = $("learn");
    if (appMode !== "learn") { el.hidden = true; return; }
    el.hidden = false;
    var ls = LESSONS[L.name];
    if (!unlocked(L.name)) {
      var prev = ORDER[ORDER.indexOf(L.name) - 1];
      el.innerHTML = "<h3>" + esc(L.name) + " is locked</h3><p>Score at least 50% on " + esc(prev) + " to unlock it.</p>" +
        '<div class="row"><button id="lk-go">Go to ' + esc(prev) + '</button><button id="lk-skip" class="link">Skip ahead</button></div>';
      $("lk-go").onclick = function () { L.name = prev; L.i = 0; fillPicker(); enterStep(0, false); };
      $("lk-skip").onclick = function () { skipped = true; save("leoPours.skip", true); fillPicker(); enterStep(0, false); };
      return;
    }
    var st = ls.steps[L.i], last = L.i === ls.steps.length - 1;
    el.innerHTML = "<h3>Step " + (L.i + 1) + " of " + ls.steps.length + ": " + esc(st.title) +
      '<span class="chip">' + st.height + '</span><span class="chip">' + esc(st.flow) + '</span><span class="chip">' + st.seconds + " s</span></h3>" +
      (L.i === 0 ? "<p><i>" + esc(ls.goal) + "</i></p>" : "") + "<p>" + esc(st.do) + "</p>" +
      "<details" + (narrow ? "" : " open") + "><summary>What it should look like</summary><p>" + esc(st.look) + "</p><p><b>Common mistake:</b> " + esc(st.mistake) + "</p></details>" +
      '<div class="row"><button id="l-back"' + (L.i ? "" : " disabled") + '>Back</button><button id="l-show" class="primary">Show me</button><button id="l-try">Try it</button>' +
      '<button id="l-next">' + (last ? "Score the cup" : "Next") + "</button></div>";
    $("l-back").onclick = function () { enterStep(L.i - 1, false); };
    $("l-show").onclick = showMe; $("l-try").onclick = tryIt;
    $("l-next").onclick = function () { if (last) askScore(); else enterStep(L.i + 1, true); };
  }

  // ── buttons ──────────────────────────────────────────────────────────
  $("clear").onclick = reset;
  $("watch").onclick = watch;
  $("replay").onclick = replay;
  $("done").onclick = askScore;
  $("resx").onclick = function () { $("result").hidden = true; };
  $("half").onchange = function () { if (!S.poured && appMode === "free") reset(); };
  $("guide").onchange = function () { guideTo(bounds()[0]); };
  $("png").onclick = function () { var a = document.createElement("a"); a.download = "leo-pour.png"; a.href = cv.toDataURL("image/png"); a.click(); };
  var dlg = $("help");
  function openHelp() { try { dlg.showModal(); } catch (_) { dlg.setAttribute("open", ""); } }
  function closeHelp() { try { dlg.close(); } catch (_) { dlg.removeAttribute("open"); } save("leoPours.seen", true); }
  $("helpbtn").onclick = openHelp; $("helpok").onclick = closeHelp; dlg.addEventListener("close", function () { save("leoPours.seen", true); });

  // ── start ────────────────────────────────────────────────────────────
  if (!ROUTES.length) { $("watch").disabled = true; msg("routes.js is missing: run scripts/build_leo_pours.py"); }
  window.__leoPours = { S: S, foam: foam, guide: Gd, route: curRoute, bounds: bounds, score: score, watch: watch, ratio: ratio, geom: geom, setMode: setMode,
                        learn: function () { return L; }, best: function () { return best; }, N: N };
  if (embed) window.addEventListener("message", function (ev) {       // the host hands over a one-off route (e.g. reverse-engineered from a photo)
    var r = ev.data && ev.data.leoRoute; if (!r || !r.steps || !r.steps.length) return;
    r.name = r.name || "Custom"; r.title = r.title || r.name;
    if (!BY[r.name]) ROUTES.push(r);
    BY[r.name] = r; delete S.targets[r.name]; freeDesign = r.name;
    if (appMode !== "free") setMode("free"); else { fillPicker(); reset(); }
  });
  if (narrow) $("dock").insertBefore($("pick"), $("dock").firstChild);   // phones: the picker moves down beside the controls, the header stays one row
  fillPicker();
  resize();
  if (window.ResizeObserver) new ResizeObserver(resize).observe(stage); else window.addEventListener("resize", resize);
  reset();
  requestAnimationFrame(frame);
  if (!embed && !load("leoPours.seen", false)) openHelp();
  if (!embed && /^https?:$/.test(location.protocol) && "serviceWorker" in navigator) {
    var l = document.createElement("link"); l.rel = "manifest"; l.href = "manifest.webmanifest"; document.head.appendChild(l);
    navigator.serviceWorker.register("sw.js").catch(function () {});
  }
})();
