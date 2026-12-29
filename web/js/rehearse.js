/* Rehearse: the route picker, Free pour (leo_pours in an iframe), Trace on the phone and the Wiggle lab, and the camera drills Live camera
   and Upload a clip (web/video/ui.js: LeoVideo.mountDrill). The phone trainer is latte_coach/ui/touch_trainer in an iframe, spoken to through its Streamlit component protocol:
   streamlit:componentReady -> streamlit:render {args, theme}; streamlit:setComponentValue <- the trace),
   the drill report and "Log drill". Scoring lives in drill.js. */
(function () {
  "use strict";
  var LEO = window.LEO, $ = LEO.$, esc = LEO.esc, D = LEO.D;
  var CUSTOM = "__custom__", OTHER = "__other__";
  var HOLDS = { auto: "Automatic — held like a cup on a phone, flat on a laptop", "held-right": "Held like a cup, pitcher in the right hand",
                "held-left": "Held like a cup, pitcher in the left hand", flat: "Flat on the counter, handle toward you" };
  var SOURCES = [["studio", "Free pour"], ["trace", "Trace on the phone"], ["lab", "Wiggle lab"], ["live", "Live camera"], ["clip", "Upload a clip"]];
  var TEMPOS = [0.5, 0.75, 1, 1.25];
  var S = { design: "Heart", other: "", source: "studio", tempo: 0.75, cup: 80, countin: true, orient: "auto", tilt: true, hz: 3, secs: 10, mode: "marker", preset: "blue tape", flip: false };
  Object.keys(S).forEach(function (k) { S[k] = LEO.prefs.get("rehearse." + k, S[k]); });
  function save() { Object.keys(S).forEach(function (k) { LEO.prefs.set("rehearse." + k, S[k]); }); }
  var INTRO = {
    studio: "Pour it in the simulator: <b>hold to pour low</b>; add the right button, Shift or a second finger to pour high. Follow the <b>gold dot</b>: it waits if you fall behind. Watch shows you the pour first, Score compares your cup to LEO's. No milk wasted.",
    trace: "Rehearse a pour dry: <b>your phone is the cup</b>, the pitcher spout (or a finger) traces the pour. No milk wasted.",
    lab: "The wiggle lab: <b>your phone is the cup</b>; swing the spout side to side in place against the metronome to even out your rosetta rhythm.",
    live: "Drill the route with <b>a camera over an empty cup</b>: a bright tape marker on the pitcher spout is tracked and scored against the ghost spout. No milk wasted.",
    clip: "Film a dry drill top-down (an empty cup is enough), then upload the clip: the spout marker is tracked and scored against the route, with the HUD drawn over the replay."
  };
  var stopMsg = null, el = null, focusNonce = 0, camDrill = null;
  LEO.custom = LEO.custom || null;                      // {title, steps}: a route handed over by Analyze

  // a custom route comes from Analyze: route steps in route_json shape
  LEO.rehearseRoute = function (steps, title) {
    LEO.custom = { title: title || "Your pour", steps: LEO.normRoute(steps) };
    S.design = CUSTOM; LEO.go("rehearse", { route: "custom" });
  };

  function provenance(src) {
    if (!src) return "";
    var names = Array.from(new Set(src.sources || []));
    if (src.kind === "corpus") return "📚 Built from " + names.length + " published pro guide" + (names.length === 1 ? "" : "s") + " · confidence " + Math.round((src.confidence || 0) * 100) + "%";
    if (src.kind === "library") return "✍️ Hand-tuned library route.";
    if (src.kind === "photo") return "🔬 Route reconstructed from your photo.";
    return "";
  }

  // which route is chosen: {title, steps, src, key} or {error}
  function resolve() {
    if (S.design === CUSTOM) return LEO.custom ? { title: LEO.custom.title, steps: LEO.custom.steps, src: { kind: "photo" }, key: null } : { error: "No custom route yet." };
    if (S.design === OTHER) {
      var name = S.other.trim();
      if (!name) return { error: "" };
      var key = LEO.resolveDesign(name);
      if (key && !LEO.isComposite(name, key) && LEO.getRoute(key)) { var r = LEO.getRoute(key); return { title: r.title, steps: r.steps, src: r.src, key: key }; }
      if (key && LEO.getRoute(key) && LEO.compose(name)) { var c = LEO.getRoute(key); return { title: c.title, steps: c.steps, src: c.src, key: key, note: "No separate route exists for “" + name + "” in the web build yet, so this is the " + c.title + " route." }; }
      if (!LEO.compose(name)) return { error: "Couldn't compose a route for that — no pour vocabulary recognised in the name. Try naming the elements." };
      return { error: "Composing a new route from “" + name + "” needs RouteNet / the primitive grammar, which still lives in the Python app. The web build drills the library designs." };
    }
    var rt = LEO.getRoute(S.design) || LEO.getRoute("Heart");
    return { title: rt.title, steps: rt.steps, src: rt.src, key: rt.key };
  }

  function render(root, params) {
    el = root;
    if (params.route === "custom" && LEO.custom) S.design = CUSTOM;
    else if (params.design) {
      var k = LEO.resolveDesign(params.design);
      if (k && LEO.getRoute(k)) { S.design = k; if (LEO.isComposite(params.design, k)) { S.design = OTHER; S.other = params.design; } }
      else { S.design = OTHER; S.other = params.design; }
      focusNonce = Date.now() / 1000;
    }
    if (S.design !== CUSTOM && S.design !== OTHER && !LEO.getRoute(S.design)) S.design = "Heart";
    if (S.design === CUSTOM && !LEO.custom) S.design = "Heart";
    var opts = (LEO.custom ? '<option value="' + CUSTOM + '">🔬 ' + esc(LEO.custom.title) + "</option>" : "") +
      D.routeNames.map(function (n) { var d = LEO.designInfo(n) || {}; return '<option value="' + esc(n) + '">' + esc((LEO.getRoute(n) || {}).title || n) + " · " + esc(d.difficulty || "") + "</option>"; }).join("") +
      '<option value="' + OTHER + '">Other design — compose it from a name…</option>';
    root.innerHTML = '<h2>Rehearse</h2><p class="mute" id="intro"></p>' +
      '<label class="sr" for="pick">Which route are you learning?</label><select id="pick">' + opts + "</select>" +
      '<div id="otherbox" hidden style="margin-top:.6rem"><label for="othername" class="small mute">Name the design (e.g. “winged phoenix”, “double rosetta heart”)</label><input type="text" id="othername" maxlength="60"></div>' +
      '<div id="routemsg"></div><div style="margin-top:.6rem"><details class="pane" id="setpane"><summary>Drill &amp; settings</summary><div id="settings"></div></details>' +
      '<details class="pane" id="routepane"><summary>The route</summary><div id="routebody"></div></details></div>' +
      '<div id="drill"></div><div id="report"></div><section id="drilllog"></section>';
    var pick = $("#pick", root); pick.value = S.design;
    pick.onchange = function () { S.design = pick.value; save(); refresh(); };
    var on = $("#othername", root); on.value = S.other;
    on.oninput = function () { S.other = on.value; save(); clearTimeout(on._t); on._t = setTimeout(refresh, 350); };
    renderSettings(); refresh(); renderLog();
  }

  function renderSettings() {
    var box = $("#settings", el), src = S.source;
    box.innerHTML = '<p class="small mute" style="margin:.4rem 0 .2rem">How do you want to drill?</p><div class="seg" role="group" aria-label="Drill type">' +
      SOURCES.map(function (s) { return '<button data-src="' + s[0] + '" aria-pressed="' + (src === s[0]) + '">' + s[1] + "</button>"; }).join("") + "</div>" +
      '<p class="small mute" style="margin:.8rem 0 .2rem">Tempo (1.0× is real pouring speed; start slow)</p><div class="seg" role="group" aria-label="Tempo">' +
      TEMPOS.map(function (t) { return '<button data-tempo="' + t + '" aria-pressed="' + (S.tempo === t) + '">' + t + "×</button>"; }).join("") + "</div>" +
      (src === "trace" || src === "lab" ? '<label class="small mute" for="cupmm" style="display:block;margin-top:.8rem">Cup diameter: <b id="cupv">' + S.cup + '</b> mm</label><input type="range" id="cupmm" min="60" max="110" step="5" value="' + S.cup + '">' +
      '<label class="check"><input type="checkbox" id="countin"' + (S.countin ? " checked" : "") + '> Count-in before the drill</label>' : "") +
      (src === "trace" || src === "lab" ? '<label for="orient" class="small mute" style="display:block">How are you holding the phone?</label><select id="orient">' +
        Object.keys(HOLDS).map(function (k) { return '<option value="' + k + '">' + HOLDS[k] + "</option>"; }).join("") + "</select>" +
        '<label class="check"><input type="checkbox" id="tilt"' + (S.tilt ? " checked" : "") + '> Coach my cup tilt from the phone\'s sensors</label>' : "") +
      (src === "lab" ? '<label class="small mute" for="labhz" style="display:block">Metronome: <b id="hzv">' + S.hz.toFixed(2) + '</b> swings per second</label><input type="range" id="labhz" min="1.5" max="4.5" step="0.25" value="' + S.hz + '">' +
        '<label class="small mute" for="labsecs" style="display:block">Drill length: <b id="secv">' + S.secs + '</b> s</label><input type="range" id="labsecs" min="6" max="20" step="1" value="' + S.secs + '">' : "") +
      '';
    LEO.$$("[data-src]", box).forEach(function (b) { b.onclick = function () { S.source = b.dataset.src; save(); renderSettings(); refresh(); }; });
    LEO.$$("[data-tempo]", box).forEach(function (b) { b.onclick = function () { S.tempo = +b.dataset.tempo; save(); renderSettings(); refresh(); }; });
    var bind = function (id, fn) { var n = $("#" + id, box); if (n) n.oninput = n.onchange = fn; };
    bind("cupmm", function () { S.cup = +this.value; $("#cupv", box).textContent = S.cup; save(); sendRender(); });
    bind("countin", function () { S.countin = this.checked; save(); sendRender(); });
    bind("orient", function () { S.orient = this.value; save(); sendRender(); });
    bind("tilt", function () { S.tilt = this.checked; save(); sendRender(); });
    bind("labhz", function () { S.hz = +this.value; $("#hzv", box).textContent = S.hz.toFixed(2); save(); clearTimeout(box._t); box._t = setTimeout(refresh, 300); });
    bind("labsecs", function () { S.secs = +this.value; $("#secv", box).textContent = S.secs; save(); clearTimeout(box._t); box._t = setTimeout(refresh, 300); });
    if ($("#orient", box)) $("#orient", box).value = S.orient;
  }

  var cur = null, frame = null;                         // the resolved route, the live iframe
  function refresh() {
    teardown();
    $("#report", el).innerHTML = "";
    $("#otherbox", el).hidden = S.design !== OTHER;
    $("#intro", el).innerHTML = INTRO[S.source] || INTRO.studio;
    cur = resolve();
    var msg = $("#routemsg", el), drill = $("#drill", el);
    msg.innerHTML = ""; drill.innerHTML = "";
    if (cur.error !== undefined) { if (cur.error) msg.innerHTML = '<p class="err" role="alert" style="margin-top:.6rem">' + esc(cur.error) + "</p>"; $("#routebody", el).innerHTML = ""; return; }
    if (cur.note) msg.innerHTML = '<p class="note" style="margin-top:.6rem">' + esc(cur.note) + "</p>";
    renderRoutePane();
    if (S.source === "studio") mountStudio(drill);
    else if (S.source === "live" || S.source === "clip") mountCamera(drill);
    else mountTrainer(drill);
  }

  function renderRoutePane() {
    var st = cur.steps, k = 0, t = S.tempo, src = cur.src || {};
    var names = Array.from(new Set(src.kind === "corpus" ? (src.sources || []) : []));
    $("#routebody", el).innerHTML = '<p class="small mute">' + esc(provenance(src)) + "</p>" + LEO.routeSVG(st) +
      '<p class="small mute" style="text-align:center">' + esc(cur.title) + " — " + LEO.routeSeconds(st, t).toFixed(0) + " s at " + t + "×</p><ol class=\"steps\" style=\"list-style:none;padding:0\">" +
      st.map(function (s) {
        var tip = LEO.tidyCue(s.tip);
        if (LEO.isBreak(s)) return "<li>&nbsp;&nbsp;&nbsp;&nbsp;⏸ <i>" + esc(s.name.toLowerCase().replace(/\b\w/g, function (c) { return c.toUpperCase(); })) + "</i> — " + esc(tip) + "</li>";
        k++;
        return "<li><b>" + k + ". " + esc(s.name.toLowerCase().replace(/\b\w/g, function (c) { return c.toUpperCase(); })) + "</b> · " + s.height.toLowerCase() + " spout, flow " + s.flow.toLowerCase() + ", " + (s.seconds / t).toFixed(1) + " s" +
          (s.wiggle ? " · wiggle ~" + LEO.targetHz(s, t).toFixed(1) + " Hz" : "") + " — " + esc(tip) + "</li>";
      }).join("") + "</ol>" + (names.length ? '<p class="small mute"><b>Distilled from:</b> ' + names.map(esc).join(" · ") + "</p>" : "");
  }

  // ── Free pour: the LEO Pours simulator, same origin static ──
  function mountStudio(box) {
    var key = cur.key, inLib = key && (window.LEO_ROUTES || {})[key];
    var url = "leo_pours/index.html?embed=1" + (inLib && S.design !== CUSTOM ? "&design=" + encodeURIComponent(key) : "");
    box.innerHTML = '<iframe class="frame pours" id="poursframe" title="LEO Pours: pour latte art on a simulated cup" src="' + url + '" allow="fullscreen"></iframe>' +
      '<p class="small mute" style="margin-top:.5rem">The milk is simulated as a liquid: low, it floats and pushes the crema away from the jug, so a swing folds into leaves; high, it dives and cuts. Switch to <b>Trace on the phone</b> in <i>Drill &amp; settings</i> to drill the route\'s rhythm with your phone as the cup.</p>';
    frame = $("#poursframe", box);
    if (S.design === CUSTOM || !inLib) {                  // a one-off route: handed over once the simulator is up
      frame.addEventListener("load", function () { setTimeout(function () { try { frame.contentWindow.postMessage({ leoRoute: { name: cur.title, title: cur.title, difficulty: "Custom", steps: cur.steps } }, "*"); } catch (_) {} }, 150); });
    }
  }

  // ── Live camera / Upload a clip: web/video/ui.js tracks the marked spout and scores it against the route ──
  function mountCamera(box) {
    if (!window.LeoVideo || !window.LeoVideo.mountDrill) { box.innerHTML = '<p class="note">The camera drills need the video module (web/video), which did not load.</p>'; return; }
    camDrill = window.LeoVideo.mountDrill(box, { steps: cur.steps, title: cur.title, tempo: S.tempo, state: S, save: save, source: S.source,
      onReset: function () { $("#report", el).innerHTML = ""; }, onReport: function (report) { LEO.lastReport = report; renderReport(report, cur.title, false); } });
  }

  // ── Trace / Wiggle lab: the Streamlit component protocol ──
  function labSteps() {
    var n = Math.round(S.hz * S.secs), pts = [];
    for (var i = 0; i <= 2 * n; i++) pts.push([i % 2 === 0 ? 0.12 : -0.12, 0.05]);
    return [{ name: "WIGGLE LAB", primitive: "wiggle", path: pts, seconds: S.secs, tip: "one swing per tick at " + S.hz.toFixed(2) + " Hz - wrist only, no drift",
              height: "LOW", flow: "OPEN", wiggle: true, amp: 0.12, osc: n, target_hz: Math.round(n / S.secs * 1000) / 1000 }];
  }
  function trainerArgs() {
    var lab = S.source === "lab", steps = lab ? labSteps() : cur.steps, tempo = lab ? 1 : S.tempo;
    var route = steps.map(function (s) { return Object.assign({}, s, { tip: LEO.tidyCue(s.tip), target_hz: Math.round(LEO.targetHz(s, tempo) * 1000) / 1000 }); });
    return { route: route, tempo: tempo, cup_mm: S.cup, countin: S.countin ? 1 : 0, lab: lab, orient: S.orient, tilt: S.tilt ? 1 : 0, focus: focusNonce };
  }
  function sendRender() {
    if (!frame || S.source === "studio" || !frame.contentWindow) return;
    try { frame.contentWindow.postMessage({ isStreamlitMessage: true, type: "streamlit:render", args: trainerArgs(), theme: LEO.themeArgs() }, "*"); } catch (_) {}
  }
  function mountTrainer(box) {
    var lab = S.source === "lab";
    box.innerHTML = '<iframe class="frame trainer" id="trainerframe" title="' + (lab ? "Wiggle lab" : "Trace the route on the phone") + '" src="trainer/index.html"></iframe>' +
      '<details class="pane" style="margin-top:.6rem"><summary>How to hold the phone</summary><p>Hold the phone in your cup hand <b>as if it were the cup</b>: the bottom of the phone is the handle, tilted toward the pitcher. ' +
      "Trace with the pitcher spout (a steel tip registers as a touch), a stylus or a finger in the other hand; the pour runs across the screen, perpendicular to the handle. On a laptop the cup lies flat, far side at the top.</p>" +
      "<p>Press <b>Start</b>, rest the spout on the blue dot and follow the yellow ghost. Foam lands wherever your spout touches. Hit circles mark every element, the lane below shows what's coming, wiggles have a metronome beat, and you lift off the glass wherever the route says <b>stop</b> or <b>lift</b>. Tap the speaker for sound; on a laptop press <b>Demo</b> to watch the ghost pour it.</p></details>" +
      (lab ? '<p class="small mute">The rosetta lives or dies on an even wrist rhythm. Rest the spout on the dot and swing side to side <b>in place</b>, one swing per metronome tick. Aim for a rhythm score above 80 before you pour.</p>' : "");
    frame = $("#trainerframe", box);
    stopMsg = function (ev) {
      if (ev.source !== frame.contentWindow) return;
      var d = ev.data; if (!d || !d.isStreamlitMessage) return;
      if (d.type === "streamlit:componentReady") sendRender();
      else if (d.type === "streamlit:setFrameHeight") frame.style.height = Math.max(300, d.height) + "px";
      else if (d.type === "streamlit:setComponentValue") onTrace(d.value);
    };
    window.addEventListener("message", stopMsg);
  }
  function teardown() { if (stopMsg) window.removeEventListener("message", stopMsg); stopMsg = null; frame = null; if (camDrill) { camDrill.destroy(); camDrill = null; } }

  // ── the trace came back: score it ──
  function onTrace(value) {
    if (!value || !value.samples || !value.samples.length) return;
    var lab = S.source === "lab", steps = lab ? labSteps() : cur.steps, tempo = lab ? 1 : S.tempo;
    var report = LEO.drill.score(steps, tempo, value);
    LEO.lastReport = report;
    renderReport(report, lab ? "Wiggle lab" : cur.title, lab);
  }
  function renderReport(r, title, lab) {
    var box = $("#report", el), g = r.game || {}, j = g.judgements || {}, h = (r.warnings || []).map(function (w) { return '<div class="note warn">' + esc(w) + "</div>"; }).join("");
    if (r.overall === null) { box.innerHTML = h + '<div class="card"><p>' + esc(r.tips[0]) + "</p></div>"; return; }
    h += '<div class="card" id="reportcard"><p class="eyebrow">Drill report</p>';
    if (g && g.grade !== undefined) h += '<div class="grade">Grade ' + esc(g.grade || "—") + " · " + (g.score || 0).toLocaleString() + " pts</div>" +
      '<p class="small mute">accuracy ' + Math.round((g.accuracy || 0) * 100) + "% · max combo " + (g.max_combo || 0) + " · path fidelity " + Math.round(r.overall) + "/100 · " + (r.finished ? "route complete" : "stopped early") +
      "<br>perfect " + (j.perfect || 0) + " · great " + (j.great || 0) + " · good " + (j.good || 0) + " · miss " + (j.miss || 0) + (g.milk_out_step != null ? " · milk ran out at step " + (g.milk_out_step + 1) : "") + "</p>";
    else h += '<div class="grade">Path fidelity ' + Math.round(r.overall) + " / 100</div>" + (r.mode ? '<p class="small mute">spout tracked ' + Math.round(r.tracked * 100) + "% of the time · " + (r.finished ? "route complete" : "stopped early") + "</p>" : "");
    if (!r.finished) h += '<p class="small mute">Stopped before the end of the route — the steps you reached are scored below.</p>';
    var bits = [];
    if (g.cup && g.cup.coverage != null) bits.push("foam covers " + Math.round(g.cup.coverage * 100) + "% of the surface");
    if (g.tilt && g.tilt.available && g.tilt.mean_err_deg != null) bits.push("cup tilt was " + Math.round(g.tilt.mean_err_deg) + "° from the target on average");
    if (bits.length) h += '<p class="small mute">' + esc(bits.join(" · ")) + ". The simulated cup's photo grade arrives with the ML build.</p>";
    h += '<div class="row"><button class="primary" id="logdrill">Log drill</button><span class="small mute">Earns XP and keeps your streak alive.</span></div><div id="logged"></div></div>';
    h += '<div class="card"><h3>Takeaways</h3><ul>' + r.tips.map(function (t) { return "<li>" + esc(t) + "</li>"; }).join("") + "</ul></div>";
    var wig = r.steps.filter(function (s) { return s.wiggle; });
    if (wig.length) h += '<div class="card"><h3>Wiggle rhythm</h3><div class="tablewrap"><table><thead><tr><th>Step</th><th>Rate</th><th>Target</th><th>Rhythm</th><th>Leaves</th></tr></thead><tbody>' +
      wig.map(function (s) { var w = s.wiggle; return "<tr><td>" + esc(s.name) + "</td><td>" + w.hz.toFixed(1) + " Hz</td><td>" + w.target_hz.toFixed(1) + " Hz</td><td>" + (w.steadiness == null ? "—" : Math.round(w.steadiness) + "/100 (" + LEO.steadinessLabel(w.steadiness) + ")") + "</td><td>" + w.leaves + " of " + w.target_leaves + "</td></tr>"; }).join("") + "</tbody></table></div>" + labVerdict(wig[0].wiggle, lab) + "</div>";
    else if (lab) h += '<div class="note">No wiggle measured yet — keep the spout on the glass and swing side to side for the whole drill.</div>';
    h += '<details class="pane"><summary>Step by step</summary>' + traceSVG(r) + '<div class="tablewrap"><table><thead><tr><th>#</th><th>Step</th><th>Fidelity</th><th>Tracked</th><th>Notes</th></tr></thead><tbody>' +
      r.steps.filter(function (s) { return !LEO.isBreak(s); }).map(function (s) {
        var gs = ((g.steps || []).filter(function (x) { return x.index === s.index; })[0] || {}).judgements || {};
        var jn = Object.keys(gs).filter(function (k) { return gs[k]; }).map(function (k) { return k + " " + gs[k]; }).join(", ");
        return "<tr><td>" + (s.index + 1) + "</td><td>" + esc(s.name) + '</td><td>' + (s.fidelity == null ? "—" : Math.round(s.fidelity)) + (s.fidelity == null ? "" : '<div class="bar" aria-hidden="true"><i style="width:' + Math.round(s.fidelity) + '%"></i></div>') +
          "</td><td>" + Math.round(s.tracked * 100) + "%</td><td>" + esc([jn, s.note].filter(Boolean).join("; ")) + "</td></tr>";
      }).join("") + "</tbody></table></div></details>";
    box.innerHTML = h;
    $("#logdrill", box).onclick = function () {
      var btn = this; btn.disabled = true;
      var entry = LEO.drill.drillEntry(r, lab ? "Wiggle lab " + S.hz.toFixed(2) + " Hz" : cur.title, lab ? "lab" : "touch", r.mode ? { mode: r.mode } : null);
      LEO.logDrill(entry).then(function (res) {
        $("#logged", box).innerHTML = '<p style="margin-top:.6rem"><b>Logged</b> — see the Journey tab. +' + res.xp + " XP.</p>" + LEO.nextUpHTML();
        btn.hidden = true; renderLog();
      });
    };
  }
  function labVerdict(w, lab) {
    var ok = w.steadiness != null && w.steadiness >= 80 && (w.verdict === "ok" || !w.verdict);
    if (ok) return '<p class="note">Metronome-steady at the target rate — that wrist will stack even leaves. Take it to the Rosetta route.</p>';
    if (w.verdict === "slow") return '<p class="note warn">Averaging ' + w.hz.toFixed(1) + " Hz against " + w.target_hz.toFixed(1) + ": a quicker, smaller flick — keep the elbow still and let the wrist do it.</p>";
    if (w.verdict === "fast") return '<p class="note warn">Averaging ' + w.hz.toFixed(1) + " Hz against " + w.target_hz.toFixed(1) + ": slow down so every leaf has time to print.</p>";
    if (w.steadiness != null && w.steadiness < 60) return '<p class="note warn">The rate is right but it wanders — count out loud, one number per tick, and relax the grip.</p>';
    return "";
  }
  function traceSVG(r) {
    var steps = (S.source === "lab" ? labSteps() : cur.steps).filter(function (s) { return !LEO.isBreak(s); }), segs = [], seg = [];
    r.samples.forEach(function (s) { if (s[3]) seg.push(s[1].toFixed(3) + "," + s[2].toFixed(3)); else if (seg.length) { segs.push(seg); seg = []; } });
    if (seg.length) segs.push(seg);
    return '<svg class="route-svg" viewBox="-1.1 -1.1 2.2 2.2" role="img" aria-label="Your spout over the ideal route"><circle r="1" fill="var(--accent-soft)" stroke="var(--line)" stroke-width="0.03"/>' +
      steps.map(function (s) { return '<polyline points="' + s.path.map(function (p) { return p[0] + "," + p[1]; }).join(" ") + '" fill="none" stroke="var(--mute)" stroke-opacity=".55" stroke-width="0.03" stroke-linecap="round"/>'; }).join("") +
      segs.map(function (g) { return '<polyline points="' + g.join(" ") + '" fill="none" stroke="var(--accent)" stroke-width="0.02" stroke-linejoin="round"/>'; }).join("") +
      '</svg><p class="small mute" style="text-align:center">Your spout (accent) over the ideal route (grey).</p>';
  }

  // log a drill: journal + XP + celebration (also the hook the tests drive)
  LEO.logDrill = function (entry) {
    var prev = LEO.badgeIds();
    return LEO.store.addDrill(entry).then(function () {
      var xp = LEO.gamify.drillXp(entry);
      LEO.celebrate("+" + xp + " XP — drill logged!", prev);
      return { xp: xp, summary: LEO.snapshot().summary };
    });
  };

  function renderLog() {
    var drills = LEO.drills, box = $("#drilllog", el); if (!box) return;
    if (!drills.length) { box.innerHTML = ""; return; }
    var best = {};
    drills.forEach(function (d) { if (d.fidelity > (best[d.design] == null ? -1 : best[d.design])) best[d.design] = d.fidelity; });
    box.innerHTML = '<h3 style="margin-top:1.4rem">Drill log</h3><p class="small mute">Personal bests: ' + Object.keys(best).sort(function (a, b) { return best[b] - best[a]; }).map(function (k) { return "<b>" + esc(k) + "</b> " + Math.round(best[k]); }).join(" · ") +
      '</p><div class="tablewrap"><table><thead><tr><th>When</th><th>Design</th><th>Fidelity</th><th>Grade</th><th>Score</th><th>Tempo</th></tr></thead><tbody>' +
      drills.slice().reverse().slice(0, 8).map(function (d) { return "<tr><td>" + LEO.fmtDate(d.timestamp) + "</td><td>" + esc(d.design) + "</td><td>" + Math.round(d.fidelity) + "</td><td>" + esc(d.grade || "—") + "</td><td>" + (d.score || "—") + "</td><td>" + (+d.tempo).toString() + "×</td></tr>"; }).join("") + "</tbody></table></div>";
  }

  LEO.views.rehearse = { render: render, leave: function () { teardown(); } };
  LEO.rehearseState = S;
})();
