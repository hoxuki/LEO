/* ui.js — the Video and Live sections and the camera drills of Rehearse (window.LeoVideo.mountDrill).
 * Plain HTML/CSS/JS, no libraries and no workers (so it runs from file:// too). The analysis is coach.js / spout.js (bit-for-bit ports of
 * video.py / spout.py); a clip is walked by seeking a hidden <video> at 12 fps; the HUD is drawn with Canvas 2D; the annotated clip is
 * recorded with canvas.captureStream() + MediaRecorder (webm) when the browser has them. */
(function () {
  "use strict";
  var LEO = window.LEO, LV = window.LeoVideo, CV = window.LeoCV;
  if (!LEO || !LV || !CV || !LV.SpoutTrainer || !LV.PourVideoCoach) return;        // modules missing: the built-in notes stay
  var $ = LEO.$, esc = LEO.esc, O = window.LeoOsc, K = LV.core;
  var FPS = K.SAMPLE_FPS, STEP = 1 / FPS, MAX_CLIP_S = 300, LIVE_INTERVAL = 0.075, NUDGE = 0.02;   // NUDGE: a seek lands on the frame at or before the time, so aim just past it
  var pyFixed = O.pyFixed;
  var CAMERA_TIPS = ["Mount the phone or webcam <b>above the cup</b>, looking straight down (a cheap gooseneck holder works well).",
    "Keep the <b>cup handle pointing toward you</b>: the HUD assumes the far side of the cup is the top of the frame.",
    "Even lighting, plain background, camera still: lean it on the machine if you have no stand."];
  var LIVE_TIP = "On a phone, open the app over <b>https</b>: browsers only allow the camera on secure pages (or on <code>localhost</code>).";
  var SPOUT_TIP = "Wrap a small piece of bright tape (blue, green, pink, orange) just behind the spout tip; bare-pitcher tracking is far less reliable. An empty cup, or a circle drawn on paper, is enough for a dry run.";
  var POUR_LEGEND = "<ul><li><b>Amber banner</b>: the correction to make now; <b>green</b>: on target</li><li><b>Yellow crosshair</b>: where the milk should be landing</li><li><b>Orange arrow</b>: from your pour point to the target</li><li><b>Pale path</b>: ghost of the ideal pour route</li><li><b>White dot and trail</b>: your detected pour point</li><li><b>Bottom bar</b>: phase, fill %, and the wiggle rate against the design's target with a rhythm score</li></ul>";
  var DRILL_LEGEND = "<ul><li><b>Blue banner</b>: go to the pulsing start dot</li><li><b>Green banner</b>: your spout is on the ghost</li><li><b>Amber banner</b>: follow the arrow back to the ghost</li><li><b>Yellow dot</b>: the ghost spout; <b>pale lines</b>: the whole route</li><li><b>Bottom bar</b>: design, tempo, step, running fidelity</li></ul>";
  var tips = function (extra) { return '<details class="pane"><summary>Setup tips</summary><ul>' + CAMERA_TIPS.map(function (t) { return "<li>" + t + "</li>"; }).join("") + (extra || "") + "</ul></details>"; };
  var legend = function (h) { return '<details class="pane"><summary>HUD legend</summary>' + h + "</details>"; };

  // ───────────────────────── helpers ─────────────────────────
  function wiggleTargetHz(design) {                      // video.wiggle_target_hz: the design's own route, else 3 Hz
    var key = LEO.resolveDesign(design) || design, r = LEO.getRoute(key), hz = r ? LV.routeWiggleHz(r.steps, 1) : null;
    return hz || LV.DEFAULT_WIGGLE_HZ;
  }
  LV.wiggleTargetHz = wiggleTargetHz;
  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  function once(el, ok, bad, ms) {
    return new Promise(function (res, rej) {
      var to = setTimeout(function () { off(); rej(new Error("timeout")); }, ms || 15000);
      function off() { clearTimeout(to); el.removeEventListener(ok, good); el.removeEventListener(bad, fail); }
      function good() { off(); res(); } function fail() { off(); rej(new Error("error")); }
      el.addEventListener(ok, good); el.addEventListener(bad, fail);
    });
  }
  /** a hidden <video> on a file, with its real duration (a recorded webm may report Infinity) */
  function openClip(file) {
    var url = URL.createObjectURL(file), v = document.createElement("video");
    v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url;
    var clip = { v: v, url: url, w: 0, h: 0, dur: 0, close: function () { v.removeAttribute("src"); v.load(); URL.revokeObjectURL(url); } };
    return once(v, "loadedmetadata", "error", 20000).then(function () {
      if (!isFinite(v.duration)) {                          // the webm trick: seek far, the real duration arrives
        v.currentTime = 1e101;
        return once(v, "durationchange", "error", 5000).catch(function () {}).then(function () { v.currentTime = 0; return sleep(50); });
      }
    }).then(function () { return v.readyState >= 2 ? 0 : once(v, "loadeddata", "error", 8000).catch(function () {}); }).then(function () {
      clip.w = v.videoWidth; clip.h = v.videoHeight; clip.dur = isFinite(v.duration) ? v.duration : 0;
      if (!clip.w || !clip.h || !(clip.dur > 0.2)) throw new Error("empty");
      return clip;
    }, function () { clip.close(); throw new Error("open"); });
  }
  function seek(v, t) {
    return new Promise(function (res) {
      if (Math.abs(v.currentTime - t) < 0.002 && v.readyState >= 2) return res();
      var to = setTimeout(done, 4000);
      function done() { clearTimeout(to); v.removeEventListener("seeked", done); res(); }
      v.addEventListener("seeked", done); v.currentTime = t;
    });
  }
  var workCv = null, workCtx = null;
  /** the current frame of a <video> as ImageData (long side capped), optionally turned 180 degrees */
  function grab(v, flip, maxW) {
    var sw = v.videoWidth, sh = v.videoHeight, s = Math.min(1, (maxW || 1280) / sw), w = Math.round(sw * s), h = Math.round(sh * s);
    if (!workCv) { workCv = document.createElement("canvas"); workCtx = workCv.getContext("2d", { willReadFrequently: true }); }
    if (workCv.width !== w || workCv.height !== h) { workCv.width = w; workCv.height = h; }
    workCtx.setTransform(1, 0, 0, 1, 0, 0);
    if (flip) { workCtx.translate(w, h); workCtx.rotate(Math.PI); }
    workCtx.drawImage(v, 0, 0, w, h);
    workCtx.setTransform(1, 0, 0, 1, 0, 0);
    return workCtx.getImageData(0, 0, w, h);
  }
  function drawVideo(ctx, v, w, h, flip) {
    ctx.save(); if (flip) { ctx.translate(w, h); ctx.rotate(Math.PI); } ctx.drawImage(v, 0, 0, w, h); ctx.restore();
  }
  function sizeCanvas(cv, w, h) { if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; } }
  var CLIP_ERR = "Couldn't open this video in the browser. Try an MP4 (H.264) or WebM clip, or film it with the camera button.";

  /** record the annotated clip: replay the snapshots over the video, paced at the sampling rate */
  function renderAnnotated(v, snaps, draw, token, onProgress) {
    if (!window.MediaRecorder || !HTMLCanvasElement.prototype.captureStream || !snaps.length) return Promise.resolve(null);
    var mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].filter(function (m) { try { return MediaRecorder.isTypeSupported(m); } catch (_) { return false; } })[0];
    if (!mime) return Promise.resolve(null);
    var cv = document.createElement("canvas"), w = snaps[0].w, h = snaps[0].h, ctx, stream, rec, chunks = [], stopped;
    cv.width = w; cv.height = h; ctx = cv.getContext("2d");
    try { stream = cv.captureStream(FPS); rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 2500000 }); } catch (_) { return Promise.resolve(null); }
    rec.ondataavailable = function (e) { if (e.data && e.data.size) chunks.push(e.data); };
    stopped = new Promise(function (r) { rec.onstop = r; });
    rec.start(250);
    var t0 = performance.now(), k = 0;
    function next() {
      if (token.cancel || k >= snaps.length) return Promise.resolve();
      var sn = snaps[k];
      return seek(v, Math.min(sn.rec.t + NUDGE, Math.max(v.duration - 0.05, 0))).then(function () {
        ctx.drawImage(v, 0, 0, w, h); draw(ctx, sn);
        k++; if (onProgress) onProgress(k / snaps.length);
        var wait = t0 + k * STEP * 1000 - performance.now();
        return wait > 0 ? sleep(wait) : sleep(0);
      }).then(next);
    }
    return next().then(function () { return sleep(120); }).then(function () { try { rec.stop(); } catch (_) {} return stopped; }).then(function () {
      stream.getTracks().forEach(function (t) { t.stop(); });
      return token.cancel || !chunks.length ? null : new Blob(chunks, { type: "video/webm" });
    }, function () { return null; });
  }

  // ───────────────────────── the report ─────────────────────────
  function svgLine(pts, x0, x1, y0, y1, W, H, pad) {          // pts [[x, y]] -> polyline points in a W x H box
    return pts.map(function (p) { return (pad + (p[0] - x0) / Math.max(x1 - x0, 1e-9) * (W - 2 * pad)).toFixed(1) + "," + (H - pad - (p[1] - y0) / Math.max(y1 - y0, 1e-9) * (H - 2 * pad)).toFixed(1); }).join(" ");
  }
  function telemetry(frames) {
    if (frames.length < 8) return "";
    var W = 600, H = 150, P = 14, t0 = frames[0].t, t1 = frames[frames.length - 1].t || 1, maxA = Math.max.apply(null, frames.map(function (f) { return Math.max(f.flow, f.wiggle_amp) * 100; }).concat([10]));
    var marks = frames.filter(function (f, i) { return i === 0 || f.phase !== frames[i - 1].phase; });
    var rules = marks.map(function (f) { var x = P + (f.t - t0) / Math.max(t1 - t0, 1e-9) * (W - 2 * P); return '<line x1="' + x.toFixed(1) + '" x2="' + x.toFixed(1) + '" y1="' + P + '" y2="' + (H - P) + '" stroke="var(--line)" stroke-dasharray="4 3"/><text x="' + (x + 3).toFixed(1) + '" y="' + (P + 8) + '">' + f.phase + "</text>"; }).join("");
    var fill = svgLine(frames.map(function (f) { return [f.t, f.fill * 100]; }), t0, t1, 0, 100, W, H, P);
    var flow = svgLine(frames.map(function (f) { return [f.t, f.flow * 100]; }), t0, t1, 0, maxA, W, H, P), wig = svgLine(frames.map(function (f) { return [f.t, f.wiggle_amp * 100]; }), t0, t1, 0, maxA, W, H, P);
    return '<div class="card"><h3>Pour telemetry</h3><p class="small mute" style="margin:0">Foam fill % (0 to 100) over the pour, with the phase changes</p>' +
      '<svg class="chart" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Foam fill over time">' + rules + '<polyline points="' + fill + '" fill="none" stroke="var(--chart1)" stroke-width="2.5"/><text x="' + P + '" y="' + (H - 2) + '">0 s</text><text x="' + (W - 40) + '" y="' + (H - 2) + '">' + t1.toFixed(1) + " s</text></svg>" +
      '<p class="small mute" style="margin:.4rem 0 0"><span style="color:var(--chart1)">&#9644;</span> flow (% of cup in motion) &nbsp; <span style="color:var(--chart2)">&#9644;</span> wiggle (% of radius)</p>' +
      '<svg class="chart" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Flow and wiggle over time">' + rules.replace(/<text[^>]*>[^<]*<\/text>/g, "") + '<polyline points="' + flow + '" fill="none" stroke="var(--chart1)" stroke-width="2"/><polyline points="' + wig + '" fill="none" stroke="var(--chart2)" stroke-width="2"/></svg></div>';
  }
  function wiggleCard(r) {
    if (!r || !r.hz) return "";
    var tgt = r.target_hz, tiles = '<div class="metrics"><div class="metric"><span>Wiggle rate</span><b>' + pyFixed(r.hz, 1) + " Hz</b><span>" + (tgt ? (r.hz - tgt >= 0 ? "+" : "") + pyFixed(r.hz - tgt, 1) + " vs " + pyFixed(tgt, 1) + " target" : "") + "</span></div>" +
      '<div class="metric"><span>Rhythm</span><b>' + (r.steadiness == null ? "—" : Math.round(r.steadiness) + "/100") + "</b><span>" + O.steadinessLabel(r.steadiness) + "</span></div>" +
      '<div class="metric"><span>Leaves</span><b>' + (r.leaves == null ? "—" : r.target_leaves ? r.leaves + " / " + r.target_leaves : r.leaves) + "</b><span>direction reversals" + (r.target_leaves ? " vs the design" : "") + "</span></div>" +
      '<div class="metric"><span>Swing</span><b>' + (r.amp == null ? "—" : pyFixed(r.amp, 2) + " R") + "</b><span>" + (r.amp_cv == null ? "" : "&plusmn;" + Math.round(r.amp_cv * 100) + "% even") + "</span></div></div>";
    var per = r.periods || [], chart = "";
    if (per.length >= 3) {
      var W = 600, H = 150, P = 14, ms = per.map(function (p) { return p * 1000; }), lo = Math.min.apply(null, ms), hi = Math.max.apply(null, ms), band = "";
      if (tgt) { lo = Math.min(lo, 1000 / (tgt * 1.35)); hi = Math.max(hi, 1000 / (tgt * 0.75)); }
      var Y = function (v) { return (H - P - (v - lo) / Math.max(hi - lo, 1e-9) * (H - 2 * P)).toFixed(1); };
      if (tgt) band = '<rect x="' + P + '" width="' + (W - 2 * P) + '" y="' + Y(1000 / (tgt * 0.75)) + '" height="' + (Y(1000 / (tgt * 1.35)) - Y(1000 / (tgt * 0.75))).toFixed(1) + '" fill="var(--accent)" opacity=".13"/><line x1="' + P + '" x2="' + (W - P) + '" y1="' + Y(1000 / tgt) + '" y2="' + Y(1000 / tgt) + '" stroke="var(--accent)" stroke-dasharray="4 3"/>';
      chart = '<svg class="chart" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Cycle time per leaf pair">' + band + '<polyline points="' + svgLine(ms.map(function (v, i) { return [i, v]; }), 0, ms.length - 1, lo, hi, W, H, P) + '" fill="none" stroke="var(--chart2)" stroke-width="2"/></svg>' +
        '<p class="small mute">Each point is one full swing (ms); the shaded band is the rate the route asks for. A steady wiggle is a flat line inside the band.</p>';
    }
    return '<div class="card" id="wigcard"><h3>Wiggle rhythm</h3>' + tiles + chart + "</div>";
  }
  /** the session report (components.render_session_report): telemetry, wiggle panel, cue timeline, takeaways */
  function reportHTML(rep, o) {
    o = o || {};
    var h = (rep.warnings || []).map(function (w) { return '<div class="note warn">' + esc(w) + "</div>"; }).join("");
    h += telemetry(rep.frames);
    var s = rep.wiggle_summary;
    if (s) h += wiggleCard({ hz: s.frequency, target_hz: s.target_hz, steadiness: s.steadiness, leaves: s.reversals, amp: s.amplitude, amp_cv: s.amp_cv, periods: s.periods });
    h += '<div class="card" id="timeline"><h3>' + esc(o.timeline || "Coaching timeline") + "</h3>" + (rep.events.length ? rep.events.map(function (e) {
      var i = e.indexOf("  "); return '<p style="margin:.2rem 0"><span class="badge">' + esc(e.slice(i + 2).trim()) + "</span> <code>" + esc(e.slice(0, i)) + "</code></p>";
    }).join("") : '<p class="note" style="margin:0">' + esc(o.clean || "No sustained corrections fired: the pour stayed inside the target bands.") + "</p>") + "</div>";
    h += '<div class="card" id="takeaways"><h3>Session takeaways</h3><ul>' + rep.tips.map(function (t) { return "<li>" + esc(t) + "</li>"; }).join("") + "</ul></div>";
    return h;
  }
  var INTENDED = ["Heart", "Tulip", "Rosetta", "Swan", "Monk's Head"];
  function finalHTML(b, design) {                      // intended-vs-poured + the final-frame scorecard
    var r = b.results, h = "", det = r.pattern_identified, conf = r.pattern_confidence || 0;
    if (det && INTENDED.indexOf(design) >= 0) {
      if (det === design) h += '<div class="note" id="intended">The finished pour reads as a <b>' + esc(det) + "</b> (" + Math.round(conf * 100) + "% confident): exactly what you set out to pour.</div>";
      else if (conf >= 0.5) h += '<div class="note warn" id="intended">You set out to pour a <b>' + esc(design) + "</b>, but the finished pour reads as a <b>" + esc(det) + "</b> (" + Math.round(conf * 100) + "% confident). Usually the design collapsed mid-bloom: check the timeline below for where.</div>";
    }
    var keys = [["contrast_score", "Contrast"], ["definition", "Definition"], ["symmetry", "Symmetry"], ["centering", "Centering"], ["surface_coverage", "Coverage"], ["texture", "Texture"], ["sheen", "Sheen"], ["crema_quality", "Crema"]];
    h += '<div class="card" id="finalscore"><h3>Final-frame scorecard</h3><p class="small mute">The sharpest end-of-pour frame, scored by the photo engine: <b>' + Math.round(r.overall) + "/100</b>" + (b.grade ? " · " + esc(b.grade[0]) : "") + '.</p><div class="metrics">' +
      keys.filter(function (k) { return typeof r[k[0]] === "number"; }).map(function (k) { return '<div class="metric"><span>' + k[1] + "</span><b>" + Math.round(r[k[0]]) + "</b></div>"; }).join("") + "</div></div>";
    return h;
  }
  function keyframeStrip(urls) {
    return urls.length ? '<div class="gallery" id="keyframes">' + urls.map(function (u, i) { return '<figure><img src="' + u + '" alt="Annotated keyframe ' + (i + 1) + '"></figure>'; }).join("") + "</div>" : "";
  }
  function annotatedHTML(url, name) {
    return '<div class="card" id="annotated"><h3>Annotated clip</h3><video class="preview" src="' + url + '" controls playsinline muted style="width:100%"></video><p><a class="btn primary" id="dl" href="' + url + '" download="' + esc(name) + '">Download the HUD replay</a></p></div>';
  }

  // ───────────────────────── a camera (Live and the Rehearse live drill) ─────────────────────────
  /** o: {video, canvas, onError(msg), flip(), process(img, t) -> snapshot, draw(ctx, snap)}; start() / stop() */
  function CameraSession(o) {
    var stream = null, raf = 0, running = false, t0 = 0, lastT = -1, snap = null, ctx = o.canvas.getContext("2d"), nFrames = 0;
    function tick(now) {
      if (!running) return;
      raf = requestAnimationFrame(tick);
      var v = o.video;
      if (v.readyState < 2 || !v.videoWidth) return;
      var t = (now - t0) / 1000;
      if (lastT < 0 || t - lastT >= LIVE_INTERVAL) {
        try { snap = o.process(grab(v, o.flip(), 960), t); } catch (e) { running = false; o.onError("The coach hit a problem and stopped: " + (e && e.message || e)); stop(); return; }
        lastT = t; nFrames++;
      }
      if (snap) { sizeCanvas(o.canvas, snap.w, snap.h); drawVideo(ctx, v, snap.w, snap.h, o.flip()); o.draw(ctx, snap); o.hudFrames = nFrames; }
    }
    function start() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { o.onError("This page can't use the camera (it needs https or localhost)."); return Promise.resolve(false); }
      return navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" } }, audio: false }).then(function (s) {
        stream = s; o.video.srcObject = s; o.video.muted = true;
        return o.video.play().catch(function () {});
      }).then(function () {
        running = true; t0 = performance.now(); lastT = -1; snap = null; nFrames = 0; raf = requestAnimationFrame(tick);
        return true;
      }, function (e) {
        o.onError("Couldn't open the camera: " + (e && e.name === "NotAllowedError" ? "permission was denied." : (e && e.message) || "unknown error."));
        return false;
      });
    }
    function stop() {
      running = false; cancelAnimationFrame(raf);
      if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
      try { o.video.srcObject = null; } catch (_) {}
    }
    return { start: start, stop: stop, get running() { return running; }, get frames() { return nFrames; } };
  }
  /** let the user drag a box on a canvas (processed-frame pixels) -> cb([x0, y0, x1, y1]); a tap = a small centred box */
  function boxPicker(cv, cb) {
    var a = null;
    function pt(e) { var r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; }
    cv.style.touchAction = "none"; cv.style.cursor = "crosshair";
    cv.addEventListener("pointerdown", function (e) { a = pt(e); try { cv.setPointerCapture(e.pointerId); } catch (_) {} });
    cv.addEventListener("pointerup", function (e) {
      if (!a) return;
      var b = pt(e), d = Math.hypot(b[0] - a[0], b[1] - a[1]), s = Math.max(Math.round(Math.min(cv.width, cv.height) * 0.05), 8), box;
      box = d < 6 ? [a[0] - s, a[1] - s, a[0] + s, a[1] + s] : [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
      a = null; cb(box.map(Math.round));
    });
  }
  function notice(box, msg) { box.innerHTML = msg ? '<p class="err" role="alert">' + esc(msg) + "</p>" : ""; }

  // ───────────────────────── Video ─────────────────────────
  var vstate = null;
  function videoView(root) {
    var design = LEO.prefs.get("video.design", "Heart");
    if (LV.VIDEO_DESIGNS.indexOf(design) < 0) design = "Heart";
    root.innerHTML = '<h2>Video</h2><p class="mute">No time to stop and photograph during the rush? <b>Film the pour instead.</b> Pick the clip and get it back with a coaching HUD: flow cues, wiggle rate against the design\'s target, an aim arrow and a ghost of the ideal path, plus a timeline of what to fix.</p>' +
      '<label for="vdesign" class="small mute">Which design are you pouring?</label><select id="vdesign">' + LV.VIDEO_DESIGNS.map(function (d) { return "<option>" + esc(d) + "</option>"; }).join("") + "</select>" +
      '<div class="row" style="margin:.7rem 0"><label class="btn primary" for="vfile" style="cursor:pointer">Choose or record a video<input type="file" id="vfile" class="sr" accept="video/*" capture="environment"></label></div>' +
      tips() + legend(POUR_LEGEND) + '<div id="vmsg" aria-live="polite"></div><div id="vwork" hidden><progress id="vprog" max="100" value="0" style="width:100%"></progress><p class="small mute" id="vstatus"></p></div>' +
      '<canvas id="vcanvas" class="hudcv" hidden aria-label="The coaching HUD over your clip"></canvas><div id="vout"></div>';
    $("#vdesign", root).value = design;
    $("#vdesign", root).onchange = function () { LEO.prefs.set("video.design", this.value); };
    var st = vstate = { cancel: false, urls: [], clip: null };
    $("#vfile", root).onchange = function () { var f = this.files[0]; this.value = ""; if (f) run(f); };

    function setStatus(txt, frac) { $("#vwork", root).hidden = false; $("#vstatus", root).textContent = txt; if (frac != null) $("#vprog", root).value = Math.round(frac * 100); }
    function run(file) {
      st.cancel = true; if (st.clip) st.clip.close(); st.urls.forEach(function (u) { URL.revokeObjectURL(u); }); st.urls = [];
      st = vstate = { cancel: false, urls: [], clip: null };
      var mine = st, d = $("#vdesign", root).value, coach = new LV.PourVideoCoach(d, LV.VIDEO_DESIGNS.indexOf(d) >= 0 && LV.GUIDES[d].wiggle ? wiggleTargetHz(d) : null);
      var cv = $("#vcanvas", root), ctx = cv.getContext("2d"), snaps = [], keys = [], lastPhase = null;
      notice($("#vmsg", root), ""); $("#vout", root).innerHTML = ""; setStatus("Opening the clip…", 0);
      openClip(file).then(function (clip) {
        mine.clip = clip;
        var dur = Math.min(clip.dur, MAX_CLIP_S), n = Math.floor(dur * FPS), k = 0;
        cv.hidden = false;
        function next() {
          if (mine.cancel) return Promise.reject(new Error("cancel"));
          if (k > n) return Promise.resolve();
          var t = k * STEP;
          return seek(clip.v, Math.min(t + NUDGE, Math.max(clip.dur - 0.05, 0))).then(function () {
            var rec = coach.processFrame(grab(clip.v, false, 1280), t), sn = coach.snap;
            snaps.push(sn); sizeCanvas(cv, sn.w, sn.h); ctx.drawImage(clip.v, 0, 0, sn.w, sn.h); LV.drawPourHud(ctx, sn);
            if (rec.phase !== lastPhase && keys.length < 6) { keys.push(cv.toDataURL("image/jpeg", 0.6)); lastPhase = rec.phase; }
            k++; setStatus("Analysing your pour… " + Math.min(t, dur).toFixed(0) + " of " + dur.toFixed(0) + " s", k / (n + 1));
          }).then(next);
        }
        return next().then(function () { return clip; });
      }).then(function (clip) {
        keys.push(cv.toDataURL("image/jpeg", 0.6));
        var rep = coach.sessionReport(), out = $("#vout", root);
        if (clip.dur > MAX_CLIP_S) rep.warnings.push("Only the first " + MAX_CLIP_S + " seconds of the clip were analysed.");
        out.innerHTML = '<div id="finalbox"></div><div id="annbox">' + keyframeStrip(keys) + '</div><div id="vreport">' + reportHTML(rep, { timeline: "Coaching timeline" }) + "</div>";
        LV.lastVideoReport = rep; setStatus("Analysis done. " + (window.MediaRecorder ? "Rendering the annotated clip…" : ""), 1);
        var grade = Promise.resolve();
        var tf = coach.finalFrameTime();
        if (window.LeoAnalyze && window.LeoAnalyze.analyseImage && tf !== null) {
          grade = seek(clip.v, Math.min(tf, Math.max(clip.dur - 0.05, 0))).then(function () { return window.LeoAnalyze.analyseImage(grab(clip.v, false, 1600), { gate: false }); }).then(function (b) {
            if (!mine.cancel && b && b.results && !b.results.error && !b.results.not_latte && typeof b.results.overall === "number") $("#finalbox", root).innerHTML = finalHTML(b, d);
          }).catch(function () {});
        }
        return grade.then(function () {
          return renderAnnotated(clip.v, snaps, LV.drawPourHud, mine, function (f) { setStatus("Rendering the annotated clip…", f); });
        }).then(function (blob) {
          if (mine.cancel) return;
          if (blob) { var u = URL.createObjectURL(blob); mine.urls.push(u); $("#annbox", root).innerHTML = annotatedHTML(u, "pour_hud_" + d.toLowerCase().replace(/[^a-z]+/g, "_") + ".webm"); }
          $("#vwork", root).hidden = true; cv.hidden = true;
          LV.videoDone = true;
        });
      }).catch(function (e) {
        if (mine.cancel) return;
        $("#vwork", root).hidden = true; cv.hidden = true;
        notice($("#vmsg", root), e && e.message === "open" ? CLIP_ERR : "Something went wrong while analysing the clip" + (e && e.message ? " (" + e.message + ")" : "") + ". " + CLIP_ERR);
      });
    }
  }
  function videoLeave() { if (vstate) { vstate.cancel = true; if (vstate.clip) vstate.clip.close(); vstate.urls.forEach(function (u) { URL.revokeObjectURL(u); }); vstate = null; } }

  // ───────────────────────── Live ─────────────────────────
  var live = null;
  function liveView(root) {
    var design = LEO.prefs.get("live.design", "Heart");
    if (LV.VIDEO_DESIGNS.indexOf(design) < 0) design = "Heart";
    root.innerHTML = '<h2>Live</h2><p class="mute">Point a camera down at the cup and pour: the HUD coaches you <b>as you pour</b>: flow banners, the wiggle rate against the design\'s target, an aim arrow, and the ghost path for your design, live on screen.</p>' +
      '<label for="ldesign" class="small mute">Which design are you pouring?</label><select id="ldesign">' + LV.VIDEO_DESIGNS.map(function (d) { return "<option>" + esc(d) + "</option>"; }).join("") + "</select>" +
      '<label class="check"><input type="checkbox" id="lflip"> My camera is mounted upside-down (rotate the image 180&deg;)</label>' + tips("<li>" + LIVE_TIP + "</li>") + legend(POUR_LEGEND) +
      '<div class="row"><button class="primary" id="cam-on">Start camera</button><button id="cam-off" hidden>Stop camera</button></div><p class="small mute">Browsers only allow the camera on secure (https) pages, or on localhost.</p>' +
      '<div id="camerr" role="alert"></div><video id="cam" playsinline muted hidden></video><canvas id="lcanvas" class="hudcv" hidden aria-label="Live coaching HUD"></canvas><p class="small mute" id="lhint"></p><div id="lreport"></div>';
    $("#ldesign", root).value = design;
    var st = live = { design: design, coach: null, flip: false, cam: null, last: {}, root: root };
    function fresh() { st.coach = new LV.PourVideoCoach(st.design, LV.GUIDES[st.design].wiggle ? wiggleTargetHz(st.design) : null); }
    fresh();
    LV.live = { get coach() { return st.coach; }, get hudFrames() { return st.cam ? st.cam.frames : 0; }, get running() { return !!(st.cam && st.cam.running); } };
    var on = $("#cam-on", root), off = $("#cam-off", root), cv = $("#lcanvas", root);
    $("#lflip", root).onchange = function () { st.flip = this.checked; };
    $("#ldesign", root).onchange = function () {
      if (st.coach.sessionReport().frames.length) st.last[st.design] = st.coach.sessionReport();
      st.design = this.value; LEO.prefs.set("live.design", st.design); fresh(); $("#lreport", root).innerHTML = "";
      if (st.cam && st.cam.running) stopCam();
    };
    function showReport() {
      var rep = st.coach.sessionReport(), out = $("#lreport", root), old = false;
      if (!rep.frames.length) { rep = st.last[st.design]; old = !!rep; }
      if (!rep) { out.innerHTML = ""; return; }
      out.innerHTML = '<hr style="border:0;border-top:1px solid var(--line);margin:1rem 0">' + (old ? '<p class="small mute">Your last session with this design:</p>' : "") +
        reportHTML(rep, { timeline: "Session timeline", clean: "No sustained corrections fired: clean pour!" }) + '<button id="fresh">Start a fresh session</button>';
      $("#fresh", out).onclick = function () { delete st.last[st.design]; fresh(); out.innerHTML = ""; $("#lhint", root).textContent = "Press Start camera and allow camera access to begin."; };
    }
    function stopCam() {
      if (st.cam) st.cam.stop();
      off.hidden = true; on.hidden = false; cv.hidden = true; $("#lhint", root).textContent = ""; showReport();
    }
    on.onclick = function () {
      notice($("#camerr", root), "");
      if (st.coach.sessionReport().frames.length) fresh();
      $("#lreport", root).innerHTML = "";
      st.cam = CameraSession({ video: $("#cam", root), canvas: cv, flip: function () { return st.flip; },
        onError: function (m) { notice($("#camerr", root), m); },
        process: function (img, t) { st.coach.processFrame(img, t); return st.coach.snap; }, draw: LV.drawPourHud });
      st.cam.start().then(function (ok) {
        if (!ok || live !== st) { if (st.cam) st.cam.stop(); return; }
        cv.hidden = false; on.hidden = true; off.hidden = false;
        $("#lhint", root).textContent = "Live: the banner at the top is the thing to fix right now; green means you're on target. Stop the camera for the report.";
      });
    };
    off.onclick = stopCam;
    $("#lhint", root).textContent = "Press Start camera and allow camera access to begin.";
  }
  function liveLeave() { if (live && live.cam) live.cam.stop(); live = null; LV.live = null; }

  LEO.views.video = { render: videoView, leave: videoLeave };
  LEO.views.live = { render: liveView, leave: liveLeave };

  // ───────────────────────── the Rehearse drills: Live camera and Upload a clip ─────────────────────────
  /** o: {steps, title, tempo, state {mode, preset, flip}, save(), source: "live"|"clip", onReport(report), onChange()} -> {destroy()} */
  LV.mountDrill = function (box, o) {
    var S = o.state, live = o.source === "live", dead = false, trainer = null, cam = null, clip = null, urls = [], file = null, firstSnap = null, pendingBox = null, runTok = { cancel: false };
    var presets = LV.MARKER_PRESETS;
    box.innerHTML = '<div class="card"><p class="small mute" style="margin-top:0">' + (live ? "Mount the camera above the cup, looking straight down; hold the marked spout over the cup and follow the ghost. Stop the camera for the report." : "Film the drill top-down (10 to 60 s), then choose the clip. The HUD is drawn over the replay and the report follows.") + "</p>" +
      '<div class="row"><label class="small mute" for="dmode">Tracking</label><select id="dmode" style="max-width:15rem"><option value="marker">Marker on the spout</option><option value="pitcher">Bare pitcher (experimental)</option></select>' +
      '<label class="small mute" for="dpreset" id="dpl">Marker colour</label><select id="dpreset" style="max-width:12rem">' + presets.map(function (p) { return "<option>" + esc(p) + "</option>"; }).join("") + '<option value="custom" hidden>custom (calibrated)</option></select></div>' +
      '<p class="small mute" id="dhelp" style="margin:.5rem 0 0">' + SPOUT_TIP + "</p>" +
      (live ? '<label class="check"><input type="checkbox" id="dflip"> My camera is mounted upside-down (rotate 180&deg;)</label>' : "") + "</div>" +
      '<div class="row"><button class="primary" id="dgo">' + (live ? "Start camera" : "Choose a drill clip") + '</button><button id="dstop" hidden>Stop camera</button>' + (live ? '<button id="dcal" hidden>Calibrate marker colour (centre box)</button>' : "") +
      (live ? "" : '<button id="drun" hidden>Run the drill</button>') + '<input type="file" id="dfile" class="sr" accept="video/*" capture="environment"></div>' +
      '<p class="small mute" id="dnote"></p><div id="derr" role="alert"></div><div id="dwork" hidden><progress id="dprog" max="100" value="0" style="width:100%"></progress><p class="small mute" id="dstatus"></p></div>' +
      '<video id="dcam" playsinline muted hidden></video><canvas id="dcanvas" class="hudcv" hidden aria-label="Drill HUD"></canvas><div id="dann"></div>' + legend(DRILL_LEGEND);
    var $b = function (s) { return $(s, box); }, cv = $b("#dcanvas"), ctx = cv.getContext("2d"), derr = $b("#derr");
    $b("#dmode").value = S.mode || "marker"; $b("#dpreset").value = S.preset || "blue tape";
    function syncMode() { var m = $b("#dmode").value === "marker"; $b("#dpreset").hidden = !m; $b("#dpl").hidden = !m; if (live && $b("#dcal")) $b("#dcal").hidden = !m || !(cam && cam.running); }
    $b("#dmode").onchange = function () { S.mode = this.value; o.save(); syncMode(); };
    $b("#dpreset").onchange = function () { S.preset = this.value; o.save(); };
    if (live) $b("#dflip").onchange = function () { S.flip = this.checked; o.save(); };
    if (live) $b("#dflip").checked = !!S.flip;
    syncMode();
    function newTrainer() {
      var mode = $b("#dmode").value, preset = $b("#dpreset").value;
      if (preset === "custom") { preset = presets.indexOf(S.preset) >= 0 ? S.preset : "blue tape"; $b("#dpreset").value = preset; }      // a learnt colour is for one drill
      trainer = new LV.SpoutTrainer(o.steps, { title: o.title, tracker: new LV.SpoutTracker(mode, preset), tempo: o.tempo });
      LV.drill = { get trainer() { return trainer; }, get hudFrames() { return cam ? cam.frames : 0; } };
      return trainer;
    }
    function calibrated() { var p = $b("#dpreset"); p.querySelector('[value="custom"]').hidden = false; p.value = "custom"; }
    function lockSettings(lock) { $b("#dmode").disabled = lock; $b("#dpreset").disabled = lock; }

    if (live) {
      var go = $b("#dgo"), stop = $b("#dstop"), calBtn = $b("#dcal");
      function finish() {
        if (cam) cam.stop();
        stop.hidden = true; go.hidden = false; go.textContent = "New drill"; calBtn.hidden = true; lockSettings(false); cv.hidden = true; $b("#dnote").textContent = "";
        if (trainer && trainer.framesSeen) o.onReport(trainer.toRehearseReport());
      }
      boxPicker(cv, function (b) { if (trainer && cam && cam.running) { trainer.requestCalibration(b); } });
      go.onclick = function () {
        notice(derr, ""); newTrainer(); o.onReset && o.onReset();
        cam = CameraSession({ video: $b("#dcam"), canvas: cv, flip: function () { return !!S.flip; }, onError: function (m) { notice(derr, m); },
          process: function (img, t) { trainer.processFrame(img, t); return trainer.snap; }, draw: LV.drawDrillHud });
        cam.start().then(function (ok) {
          if (!ok || dead) { if (cam) cam.stop(); return; }
          cv.hidden = false; go.hidden = true; stop.hidden = false; lockSettings(true); syncMode();
          $b("#dnote").textContent = "Live: go to the blue dot, then follow the yellow ghost. Tap or drag a box on the picture round the marker to learn its colour. Stop the camera for the report.";
        });
      };
      stop.onclick = finish;
      calBtn.onclick = function () { if (trainer && cam && cam.running) { trainer.requestCalibration(); } };
      LV.drillCalibrated = function () { return !!(trainer && trainer.tracker.calibrated); };
      var poll = setInterval(function () { if (trainer && trainer.tracker.calibrated && $b("#dpreset").value !== "custom") calibrated(); }, 400);
      box._poll = poll;
    } else {
      var pick = $b("#dgo"), runBtn = $b("#drun"), fin = $b("#dfile");
      pick.onclick = function () { fin.click(); };
      var calBox = null;
      function status(txt, f) { $b("#dwork").hidden = false; $b("#dstatus").textContent = txt; if (f != null) $b("#dprog").value = Math.round(f * 100); }
      fin.onchange = function () {
        var f = fin.files[0]; fin.value = ""; if (!f) return;
        if (clip) clip.close(); notice(derr, ""); file = f; calBox = null; firstSnap = null; $b("#dann").innerHTML = "";
        openClip(f).then(function (c) {
          if (dead) { c.close(); return; }
          clip = c; return seek(c.v, 0).then(function () {
            var d = K.downscaleSize(c.w, c.h), w = d.w, h = d.h;       // the processed frame size
            cv.hidden = false; sizeCanvas(cv, w, h); ctx.drawImage(c.v, 0, 0, w, h);
            runBtn.hidden = false; $b("#dnote").textContent = "Optional: drag a box round the spout marker on this first frame to learn its colour (or pick a colour above), then run the drill.";
          });
        }).catch(function () { notice(derr, CLIP_ERR); });
      };
      boxPicker(cv, function (b) {
        if (!clip || runTok.running) return;
        calBox = b; seek(clip.v, 0).then(function () { ctx.drawImage(clip.v, 0, 0, cv.width, cv.height); ctx.strokeStyle = "rgb(255,220,60)"; ctx.lineWidth = 2; ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); });
        $b("#dnote").textContent = "Marker box set. Run the drill.";
      });
      runBtn.onclick = function () {
        if (!clip || runTok.running) return;
        runTok = { cancel: false, running: true }; var tok = runTok, c = clip, snaps = [];
        notice(derr, ""); newTrainer(); o.onReset && o.onReset(); lockSettings(true); runBtn.hidden = true;
        if (calBox) trainer.requestCalibration(calBox); else if ($b("#dmode").value === "marker" && $b("#dpreset").value === "custom") { /* a calibrated colour from before is not kept across runs */ }
        var dur = Math.min(c.dur, MAX_CLIP_S), n = Math.floor(dur * FPS), k = 0;
        function next() {
          if (tok.cancel) return Promise.reject(new Error("cancel"));
          if (k > n) return Promise.resolve();
          var t = k * STEP;
          return seek(c.v, Math.min(t + NUDGE, Math.max(c.dur - 0.05, 0))).then(function () {
            trainer.processFrame(grab(c.v, false, 1280), t); var sn = trainer.snap; snaps.push(sn);
            sizeCanvas(cv, sn.w, sn.h); ctx.drawImage(c.v, 0, 0, sn.w, sn.h); LV.drawDrillHud(ctx, sn);
            k++; status("Tracking your spout… " + Math.min(t, dur).toFixed(0) + " of " + dur.toFixed(0) + " s", k / (n + 1));
          }).then(next);
        }
        next().then(function () {
          if (trainer.tracker.calibrated) calibrated();
          o.onReport(trainer.toRehearseReport()); status("Rendering the annotated clip…", 1);
          return renderAnnotated(c.v, snaps, LV.drawDrillHud, tok, function (f) { status("Rendering the annotated clip…", f); });
        }).then(function (blob) {
          if (tok.cancel) return;
          if (blob) { var u = URL.createObjectURL(blob); urls.push(u); $b("#dann").innerHTML = annotatedHTML(u, "spout_drill_" + o.title.toLowerCase().replace(/[^a-z]+/g, "_") + ".webm"); }
        }).catch(function (e) {
          if (!tok.cancel) notice(derr, "Something went wrong while tracking the clip" + (e && e.message ? " (" + e.message + ")" : "") + ".");
        }).then(function () { tok.running = false; if (!dead) { $b("#dwork").hidden = true; cv.hidden = true; lockSettings(false); runBtn.hidden = false; } });
      };
    }
    return { destroy: function () {
      dead = true; runTok.cancel = true; if (cam) cam.stop(); if (box._poll) clearInterval(box._poll);
      if (clip) clip.close(); urls.forEach(function (u) { URL.revokeObjectURL(u); }); LV.drill = null;
    } };
  };
})();
