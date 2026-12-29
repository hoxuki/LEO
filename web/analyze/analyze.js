/* analyze.js — LEO's Analyze section as a self-contained module (classic script, no framework, no CDN, no fonts).
 *
 *   window.LeoAnalyze.mount(containerEl, { sample: "Heart"|"Tulip"|"Rosetta"|"Swan"|null,
 *                                          onSave(entry) -> Promise, onRehearse(routeSteps, title), onNav(section) })
 *   window.LeoAnalyze.analyseImage(imageData, {gate}) -> Promise<bundle>        (engine only: parity tests, other sections)
 * Two kinds of photo: a finished pour (scored), or the espresso before the milk (the crema check: pour, swirl or pull another).
 *
 * The score is shown as soon as it is ready; the re-pour of the cup fills in after it. The engine (cvkit, coach, reverse, redraw,
 * pipeline, the simulator ../trainer/foam.js and the three nets in ../ml) loads lazily on first use: in a Web Worker when the page is served over http(s); on file://
 * (Chrome cannot start a Worker there, nor fetch) on the main thread from the base64 weights_*.js that
 * scripts/build_web_analyze.py writes, or a clear "needs the app served" message when those are absent. */
(function (root) {
  "use strict";
  const SELF = document.currentScript && document.currentScript.src ? document.currentScript.src : location.href;
  const BASE = new URL(".", SELF).href, ML = new URL("../ml/", BASE).href, FOAM = new URL("../trainer/foam.js", BASE).href;
  const SERVED = /^https?:$/.test(location.protocol);

  // ------------------------------------------------------------------ engine loading
  const loaded = {};
  function loadScript(url) {
    return loaded[url] || (loaded[url] = new Promise((res, rej) => {
      const s = document.createElement("script");
      s.src = url; s.onload = () => res(); s.onerror = () => { delete loaded[url]; rej(new Error("cannot load " + url)); };
      document.head.appendChild(s);
    }));
  }
  const seq = async (urls) => { for (const u of urls) await loadScript(u); };
  const CODE = [ML + "nn.js", ML + "preprocess.js", FOAM, BASE + "cvkit.js", BASE + "coach.js", BASE + "reverse.js", BASE + "redraw.js", BASE + "pipeline.js"];
  const b64 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; };

  let enginePromise = null;
  /** -> {mode: "worker"|"main", analyse(imageData, {gate, onProgress, onGraded}) -> Promise<bundle>, crema(imageData) -> Promise<answer>}; rejects with .needsServer on file:// without weights */
  function engine() {
    if (enginePromise) return enginePromise;
    const sw = SERVED && navigator.serviceWorker, early = sw && !sw.controller;
    enginePromise = startEngine().catch((e) => { enginePromise = null; throw e; });
    if (early) enginePromise.then(() => (sw.controller ? keepModels() : sw.addEventListener("controllerchange", keepModels, { once: true })), () => {});
    return enginePromise;
  }
  /** first visit: the networks may have loaded before the service worker took over; ask again through it
   *  (the browser's HTTP cache answers) so Analyze works offline from now on */
  function keepModels() {
    ["grader.json", "grader.bin", "segmenter.json", "segmenter.bin", "inverse.json", "inverse.bin", "calibration.json"]
      .reduce((p, f) => p.then(() => fetch(ML + f)).then((r) => r.arrayBuffer()), Promise.resolve()).catch(() => {});
  }
  async function startEngine() {
    if (SERVED && root.Worker) {
      try {
        const w = new Worker(BASE + "worker.js"), pending = new Map();
        let n = 0;
        w.onmessage = (e) => {
          const m = e.data, p = pending.get(m.id);
          if (!p) return;
          if (m.progress || m.graded) { const f = m.progress ? p.onProgress : p.onGraded; if (f) f(m.progress || m.graded); return; }
          pending.delete(m.id);
          m.error ? p.rej(new Error(m.error)) : p.res(m);
        };
        const call = (msg, o = {}) => new Promise((res, rej) => { const id = ++n; pending.set(id, { res, rej, onProgress: o.onProgress, onGraded: o.onGraded }); w.postMessage(Object.assign({ id }, msg)); });
        w.onerror = (e) => { pending.forEach((p) => p.rej(new Error(e.message || "worker failed"))); pending.clear(); };
        await call({ cmd: "load", ml: ML });
        const post = (cmd, img, o) => call({ cmd, image: { data: img.data.buffer.slice(0), width: img.width, height: img.height }, gate: !o || o.gate !== false }, o).then((m) => m.bundle);
        return { mode: "worker", analyse: (img, o) => post("analyse", img, o), crema: (img) => post("crema", img) };
      } catch (e) { /* no worker after all (blocked, old browser): main thread below */ }
    }
    await seq(CODE);
    const M = {};
    let cal;
    if (SERVED) {
      for (const n of ["grader", "segmenter", "inverse"]) M[n] = await root.LeoNN.fetchModel(ML + n);
      cal = await (await fetch(ML + "calibration.json")).json();
    } else {
      try { await seq(["grader", "segmenter", "inverse", "cal"].map((n) => BASE + (n === "cal" ? "weights_cal.js" : "weights_" + n + ".js"))); }
      catch (e) { const err = new Error("Analyze needs the app served (python -m http.server, or any static host) — the network weights can't be fetched from a file:// page, and the embedded copy (web/analyze/weights_*.js, built by scripts/build_web_analyze.py) isn't here."); err.needsServer = true; throw err; }
      const W = root.LEO_WEIGHTS;
      for (const n of ["grader", "segmenter", "inverse"]) { M[n] = root.LeoNN.load(W[n].json, b64(W[n].b64)); W[n].b64 = null; }
      cal = W.cal;
    }
    const later = (f) => new Promise((res, rej) => setTimeout(() => { try { res(f()); } catch (e) { rej(e); } }, 30));
    return { mode: "main", crema: (img) => later(() => root.LeoPipeline.crema(img, M)),
      analyse: (img, o) => later(() => root.LeoPipeline.analyse(img, M, cal, { gate: o.gate !== false, progress: o.onProgress, graded: o.onGraded })) };
  }

  // ------------------------------------------------------------------ small helpers
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v) => Math.round(v * 100) + "%";
  const DESIGNS = ["Heart", "Tulip", "Rosetta", "Swan", "Monk's Head", "Other", "Failed / Unrecognisable"];
  const display = (p) => (p === "Failed" ? "Failed / Unrecognisable" : p);
  const canonical = (d) => (d && d.indexOf("Failed") === 0 ? "Failed" : d);
  const MULTI = ["Tulip", "Rosetta", "Swan"];
  const METRICS = [
    ["contrast_score", "Contrast", "☀️", "Foam vs crema lightness delta"], ["definition", "Definition", "🔍", "Edge sharpness at foam boundaries"],
    ["symmetry", "Symmetry", "⚖️", "Bilateral pattern symmetry"], ["centering", "Centering", "🎯", "Foam centroid vs cup centre"],
    ["surface_coverage", "Surface Coverage", "🟤", "% of cup filled by foam (ideal ≈ 65 %)"], ["texture", "Texture", "🫧", "Microfoam quality — bubbles & mottling"],
    ["sheen", "Sheen", "✨", "Gloss vs matte foam (lighting-sensitive)"], ["crema_quality", "Crema Quality", "🟫", "Even hazelnut crema vs pale/patchy"]];
  const CARDS = [["☀️", "Contrast", "contrast_feedback"], ["🔍", "Definition", "definition_feedback"], ["⚖️", "Symmetry", "symmetry_feedback"],
    ["🎯", "Centering", "centering_feedback"], ["🟤", "Surface Coverage", "coverage_feedback"], ["🫧", "Texture", "texture_feedback"],
    ["✨", "Sheen", "sheen_feedback"], ["🟫", "Crema Quality", "crema_feedback"]];
  const RING = { green: "#3a9d64", orange: "#dd8a1e", red: "#d24d45" };
  const scoreColor = (s) => (s >= 80 ? "green" : s >= 60 ? "orange" : "red");
  const tierWord = (s) => (s >= 80 ? "strong" : s >= 60 ? "ok" : "work on this");
  const confWord = (c) => (c == null ? "" : c >= 0.85 ? "high" : c >= 0.6 ? "fair" : "low");

  const CREMA = {                                                      // the crema check's answers
    pour: ["✅", "Good crema: pour now", "It is rich and covers the coffee, so white milk will stand out. Give the cup a gentle swirl and pour within about 30 seconds, while the crema holds."],
    swirl: ["🌀", "Swirl it, then pour", "Dark coffee shows through the crema. Swirl the cup gently to close the gaps and pour right away. If they stay open, pull a fresh shot."],
    pale: ["🟡", "Pale crema", "You can pour, but white milk will stand out less. A light roast is often this pale. Otherwise a finer grind or fresher beans can make the next shot darker."],
    none: ["⛔", "Hardly any crema", "The coffee looks nearly black, and latte art needs crema to hold its shape. Pull a fresh shot; if it comes out the same, try a finer grind or fresher beans."],
    milk: ["🥛", "That looks like milk, not espresso", "The crema check is for the espresso, before the milk goes in. If this is espresso, a bright reflection can look like milk: turn the cup out of the light and try again."] };

  function canvasOf(rgba) {
    const c = document.createElement("canvas");
    c.width = rgba.width; c.height = rgba.height;
    c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba.data), rgba.width, rgba.height), 0, 0);
    return c;
  }
  /** decode a File/Blob/URL into {data, width, height} (RGBA, longest side <= 2400) and the canvas it came from */
  async function decode(src) {
    let bmp;
    if (src instanceof Blob) bmp = await createImageBitmap(src);
    else {
      const im = new Image(); im.src = src;
      await im.decode();
      bmp = im;
    }
    const w0 = bmp.width, h0 = bmp.height, k = Math.min(1, 2400 / Math.max(w0, h0)), w = Math.max(1, Math.round(w0 * k)), h = Math.max(1, Math.round(h0 * k));
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingQuality = "high";
    g.drawImage(bmp, 0, 0, w, h);
    const d = g.getImageData(0, 0, w, h);
    return { img: { data: d.data, width: w, height: h }, canvas: c };
  }

  // ------------------------------------------------------------------ texts (from the retired Streamlit view)
  const routeCount = (recipe, view) => {
    if (!recipe || !view) return null;
    const fam = recipe.family && recipe.family.name, n = recipe.fit && recipe.fit.count;
    return MULTI.indexOf(fam) >= 0 && n ? Math.trunc(n) : null;
  };
  function countText(count, routeN) {
    if (!count || !count.value) return "";
    const unit = count.unit || "element", v = Math.trunc(count.value);
    let [lo, hi] = (count.range || [v, v]).map(Math.trunc);
    if ((lo === 1 && hi === 1) || (v === 1 && unit === "element")) return "";
    if (count.exact_ok || lo === hi) { const n = Math.trunc(routeN || v); return n + " " + unit + (n !== 1 ? "s" : ""); }
    if (routeN) { lo = Math.min(lo, routeN); hi = Math.max(hi, routeN); }
    return "about " + lo + "-" + hi + " " + unit + "s";
  }
  function physicsCount(recipe, view) {
    if (!recipe || recipe.declined) return null;
    const fam = recipe.family && recipe.family.name, count = recipe.count;
    if (!fam || fam === "Other" || fam === "Failed" || !count) return null;
    return countText(count, routeCount(recipe, view)) || (Math.trunc(count.value || 0) === 1 ? "a single element" : null);
  }
  function countPhrase(r) {
    if (r.elements_calibrated == null) return null;
    const n = Math.max(1, Math.round(r.elements_calibrated)), [lo, hi] = (r.count_range || [n, n]).map(Math.trunc), unit = r.count_unit || "element";
    if (lo === 1 && hi === 1) return "a single element";
    if (r.count_reliable || lo === hi) return "about " + n + " " + unit + (n !== 1 ? "s" : "");
    return lo + "-" + hi + " " + unit + "s";
  }
  function physicsRead(r, countTxt) {
    if (r.elements == null || r.cut_quality == null) return null;
    const cut = +r.cut_quality, what = countTxt || countPhrase(r), single = what === "a single element";
    let how;
    if (single) how = cut >= 0.8 ? "the pour ended on a clean cut (" + pct(cut) + ")" : "the finish was a little soft (" + pct(cut) + ")";
    else if (cut < 0.4) how = "the flow bled between elements (cut " + pct(cut) + ") — stop the stream completely before the next one";
    else if (cut < 0.8) how = "the cuts between elements were fair (" + pct(cut) + ")";
    else how = "the flow was cut cleanly between elements (" + pct(cut) + ")";
    return what ? "Pour physics: the model reads " + what + "; " + how + "." : "Pour physics: " + how[0].toUpperCase() + how.slice(1) + ".";
  }
  function whatWasRead(recipe, routeN) {
    const fam = recipe.family && recipe.family.name;
    if (recipe.declined && fam) return "a custom design, closest to a <b>" + esc(fam.toLowerCase()) + "</b>";
    if (fam === "Other") return "a <b>custom design</b> beyond the five classic families";
    if (fam === "Failed") return "<b>no clear design</b> yet";
    if (!fam) return "<b>pour</b>";
    const t = countText(recipe.count, routeN);
    return "<b>" + esc(fam) + "</b>" + (t ? " · " + esc(t) : "");
  }

  // ------------------------------------------------------------------ the share card (on a canvas -> PNG)
  const SC = { W: 1080, H: 1350, PAD: 56, BG: "#181310", PANEL: "#29211b", CREAM: "#ece3d6", MUTED: "#b2a596", CARAMEL: "#c8a96e", GREEN: "#3a9d64", ORANGE: "#dd8a1e", RED: "#d24d45" };
  function stepTitles(ms, n) {
    const out = [];
    for (let m of ms || []) {
      m = String(m).replace(/^\d+\.\s*/, "").trim();
      m = m.split(/\s[—-]\s|:\s|\.\s/)[0].replace(/\.$/, "");
      if (m) out.push(m);
      if (out.length >= n) break;
    }
    return out;
  }
  function scorecardCanvas(o) {
    const { W, H, PAD } = SC, c = document.createElement("canvas");
    c.width = W; c.height = H;
    const g = c.getContext("2d"), F = (px, w) => (w || "") + " " + px + 'px ui-rounded, system-ui, -apple-system, "Segoe UI", sans-serif';
    const text = (t, x, y, px, col, w, align) => { g.font = F(px, w); g.fillStyle = col; g.textAlign = align || "left"; g.fillText(t, x, y); };
    const fit = (t, px, maxW, w) => { g.font = F(px, w); if (g.measureText(t).width <= maxW) return t; while (t && g.measureText(t + "…").width > maxW) t = t.slice(0, -1); return t.trimEnd() + "…"; };
    g.fillStyle = SC.BG; g.fillRect(0, 0, W, H);
    text("LEO", PAD, 104, 96, SC.CARAMEL, "800"); text("AI latte-art coach", PAD + 4, 146, 30, SC.MUTED);
    const overall = +o.results.overall || 0;
    text(overall.toFixed(0), W - PAD - 96, 110, 96, SC.CREAM, "800", "right"); text("/100", W - PAD - 90, 110, 36, SC.CARAMEL);
    text(fit(o.grade, 32, 600), W - PAD, 150, 32, SC.CREAM, "", "right");
    const top = 190, gap = 24, side = o.recon ? Math.floor((W - 2 * PAD - gap) / 2) : 560, x0 = o.recon ? PAD : Math.floor((W - side) / 2);
    g.fillStyle = SC.PANEL; g.fillRect(PAD - 8, top - 8, W - 2 * PAD + 16, side + 66);
    const square = (cv, x, y) => { const s = Math.min(cv.width, cv.height); g.drawImage(cv, (cv.width - s) >> 1, (cv.height - s) >> 1, s, s, x, y, side, side); };
    square(o.cup, x0, top);
    text(fit(o.simulated ? o.pattern + " - simulated sample cup" : "The cup - " + o.pattern, 28, side - 10, "600"), x0 + 6, top + side + 38, 28, SC.CREAM, "600");
    if (o.recon) {
      const x1 = PAD + side + gap;
      square(o.recon, x1, top);
      text(fit("LEO’s re-pour - " + o.match.toFixed(0) + "% overlap", 28, side - 10, "600"), x1 + 6, top + side + 38, 28, SC.CREAM, "600");
    }
    const y = top + side + 110, colW = Math.floor((W - 2 * PAD) / 2) - 20, titles = stepTitles(o.steps, 6);
    let bx = PAD;
    if (titles.length) {
      text("HOW IT WAS POURED", PAD, y, 27, SC.CARAMEL, "700");
      titles.forEach((t, i) => text(fit((i + 1) + ". " + t, 27, colW, "600"), PAD, y + 50 + i * 50, 27, SC.CREAM, "600"));
      bx = PAD + colW + 40;
    }
    const bw = W - PAD - bx;
    text("HOW IT SCORED", bx, y, 27, SC.CARAMEL, "700");
    METRICS.forEach((m, i) => {
      const v = +o.results[m[0]] || 0, yy = y + 30 + i * 44, lx = bx + 150, lw = bw - 150 - 50;
      text(m[1].replace("Surface ", "").replace(" Quality", ""), bx, yy + 20, 22, SC.CREAM);
      g.fillStyle = SC.PANEL; g.fillRect(lx, yy + 6, lw, 16);
      g.fillStyle = v >= 80 ? SC.GREEN : v >= 60 ? SC.ORANGE : SC.RED; g.fillRect(lx, yy + 6, lw * Math.max(0, Math.min(v, 100)) / 100, 16);
      text(v.toFixed(0), lx + lw + 10, yy + 21, 22, SC.CREAM);
    });
    g.fillStyle = SC.PANEL; g.fillRect(PAD, H - 94, W - 2 * PAD, 2);
    text("Graded & reverse-engineered by LEO", PAD, H - 48, 30, SC.MUTED, "600");
    text(o.url, W - PAD, H - 48, 32, SC.CARAMEL, "600", "right");
    return c;
  }
  const appUrl = () => (SERVED ? location.host + (location.pathname.replace(/[^/]*$/, "")) : "LEO latte-art coach").replace(/\/$/, "");

  // ------------------------------------------------------------------ styles
  const CSS = `
.leo-az{--az-bg:var(--bg,#f6f1ea);--az-ink:var(--ink,#3b2416);--az-mute:var(--mute,#7d6555);--az-card:var(--card,#fffaf4);--az-line:var(--line,#e0d2c2);--az-acc:var(--accent,#b5652b);--az-on:var(--on-accent,#2a160a);--az-soft:var(--accent-soft,#f3e2d4);color:var(--az-ink);font:16px/1.45 ui-rounded,"SF Pro Rounded",system-ui,-apple-system,"Segoe UI",sans-serif;max-width:640px}
@media (prefers-color-scheme:dark){.leo-az{--az-bg:var(--bg,#1b120c);--az-ink:var(--ink,#f3e7da);--az-mute:var(--mute,#b9a493);--az-card:var(--card,#2a1d15);--az-line:var(--line,#4a3a2e);--az-acc:var(--accent,#d58a4c);--az-on:var(--on-accent,#24150c);--az-soft:var(--accent-soft,#3b271a)}}
.leo-az *{box-sizing:border-box}.leo-az p{margin:0 0 .7rem}.leo-az h3{font-size:1.1rem;margin:1.1rem 0 .4rem;line-height:1.25}
.leo-az .az-mute{color:var(--az-mute)}.leo-az .az-small{font-size:.86rem}
.leo-az button,.leo-az .az-btn{font:inherit;min-height:44px;padding:0 1rem;border-radius:12px;border:1px solid var(--az-line);background:var(--az-card);color:var(--az-ink);cursor:pointer;display:inline-flex;align-items:center;gap:.4rem;text-decoration:none}
.leo-az button.az-primary,.leo-az .az-btn.az-primary{background:var(--az-acc);border-color:var(--az-acc);color:var(--az-on);font-weight:700}
.leo-az button[aria-pressed=true]{border-color:var(--az-acc);box-shadow:0 0 0 2px var(--az-acc) inset}
.leo-az button:disabled{opacity:.55;cursor:default}
.leo-az :focus-visible{outline:3px solid #e8a33d;outline-offset:2px;border-radius:6px}
.leo-az .az-row{display:flex;flex-wrap:wrap;gap:.5rem;align-items:center;margin:.3rem 0 .6rem}
.leo-az .az-sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.leo-az .az-card{background:var(--az-card);border:1px solid var(--az-line);border-radius:14px;padding:12px 14px;margin:.6rem 0}
.leo-az .az-note{border-left:4px solid var(--az-acc);background:var(--az-soft);padding:.6rem .8rem;border-radius:0 12px 12px 0;margin:.6rem 0}
.leo-az .az-warn{border-left-color:#dd8a1e}.leo-az .az-err{color:#d24d45;font-weight:600}
.leo-az .az-samples{display:grid;grid-template-columns:repeat(4,minmax(0,98px));gap:8px}.leo-az .az-samples button{flex-direction:column;padding:6px;min-height:0;gap:2px}
.leo-az .az-samples img{width:100%;height:auto;aspect-ratio:1;object-fit:cover;border-radius:10px;display:block}
.leo-az .az-ringrow{display:flex;align-items:center;gap:12px;margin:2px 0 4px}
.leo-az .az-cup{flex:none;width:88px;height:88px;border-radius:14px;object-fit:cover;box-shadow:0 1px 4px #0004;display:block}
.leo-az .az-ring{flex:none;width:104px;height:104px;border-radius:50%;display:grid;place-items:center}
.leo-az .az-ring>div{width:84px;height:84px;border-radius:50%;background:var(--az-card);display:grid;place-items:center;text-align:center}
.leo-az .az-ring b{display:block;font-size:36px;line-height:1}.leo-az .az-ring small{opacity:.65;font-size:12px}
.leo-az .az-metric{margin:0 0 9px}.leo-az .az-mhead{display:flex;justify-content:space-between;gap:8px;font-size:.92rem}
.leo-az .az-bar{height:8px;border-radius:4px;background:#8080804a;margin-top:4px;overflow:hidden}.leo-az .az-bar i{display:block;height:100%;border-radius:4px}
.leo-az .az-recon{display:block;width:100%;max-width:568px;height:auto;border-radius:10px;margin:.3rem 0}
.leo-az .az-steps{list-style:none;margin:.3rem 0;padding:0}.leo-az .az-steps li{padding:.35rem 0;border-bottom:1px solid var(--az-line)}.leo-az .az-steps li:last-child{border:0}
.leo-az details{margin:.5rem 0}.leo-az summary{cursor:pointer;min-height:44px;display:flex;align-items:center;font-weight:600}
.leo-az label{display:block;font-size:.88rem;color:var(--az-mute);margin:.5rem 0 .2rem}.leo-az select,.leo-az input[type=number]{font:inherit;min-height:44px;border-radius:10px;border:1px solid var(--az-line);background:var(--az-card);color:var(--az-ink);padding:0 .6rem;width:100%}
.leo-az input[type=range]{width:100%;min-height:44px;accent-color:var(--az-acc)}
.leo-az .az-spin{width:22px;height:22px;border-radius:50%;border:3px solid var(--az-line);border-top-color:var(--az-acc);animation:azspin 1s linear infinite;flex:none}
@keyframes azspin{to{transform:rotate(360deg)}}@media (prefers-reduced-motion:reduce){.leo-az .az-spin{animation:none}}
.leo-az .az-busy{display:flex;align-items:center;gap:.7rem}.leo-az .az-thumb{max-width:260px;max-height:260px;border-radius:12px;display:block;margin:.4rem 0}`;
  let cssDone = false;
  const addCss = () => { if (cssDone) return; cssDone = true; const s = document.createElement("style"); s.textContent = CSS; document.head.appendChild(s); };

  // ------------------------------------------------------------------ the section
  function mount(box, opts) {
    opts = opts || {};
    addCss();
    const SAMPLES = ["Heart", "Tulip", "Rosetta", "Swan"];
    let state = { sample: SAMPLES.indexOf(opts.sample) >= 0 ? opts.sample : null, crema: false }, token = 0, urls = [];
    box.innerHTML = "";
    const rootEl = document.createElement("div");
    rootEl.className = "leo-az";
    box.appendChild(rootEl);
    rootEl.innerHTML = '<div class="az-pick"></div><div class="az-out" aria-live="polite"></div>';
    const pick = rootEl.querySelector(".az-pick"), out = rootEl.querySelector(".az-out");
    const goRehearse = (design) => { if (root.LEO && root.LEO.go) root.LEO.go("rehearse", { design }); else if (opts.onNav) opts.onNav("rehearse"); };
    const sampleUri = (k) => (root.LEO_SAMPLES && root.LEO_SAMPLES[k]) || "";
    const withSamples = () => (root.LEO_SAMPLES ? Promise.resolve() : loadScript(BASE + "samples.js").catch(() => {}));

    function drawPicker() {
      const samples = SAMPLES.map((k) => '<button type="button" data-sample="' + k + '" aria-pressed="' + (state.sample === k) + '"><img' + (sampleUri(k) ? ' src="' + esc(sampleUri(k)) + '"' : "") + ' alt="" width="84" height="84"><span>' + k + "</span></button>").join("");
      if (state.sample) {
        pick.innerHTML = '<div class="az-row"><div class="az-samples" role="group" aria-label="Sample cup">' + samples + '</div><button type="button" id="az-own">📷 Grade mine</button></div>';
      } else {
        const kind = (crema, text) => '<button type="button" data-crema="' + (crema ? 1 : "") + '" aria-pressed="' + (state.crema === crema) + '">' + text + "</button>";
        pick.innerHTML = '<div class="az-row" role="group" aria-label="What are you checking?">' + kind(false, "🎨 A finished pour") + kind(true, "☕ Crema check") + "</div>" +
          (state.crema ? "<p>Snap your <b>espresso before you pour</b>, straight down over the cup. LEO looks at the crema and tells you whether to pour, swirl or pull another.</p>"
            : "<p>Upload or snap a <b>top-down photo</b> of your latte. LEO scores it on eight criteria and shows how it was poured.</p>") +
          '<div class="az-row"><label class="az-btn az-primary" style="margin:0;color:var(--az-on)">Choose a photo<input class="az-sr" type="file" id="az-file" accept="image/*"></label>' +
          '<label class="az-btn" style="margin:0;color:var(--az-ink)">Take a photo<input class="az-sr" type="file" id="az-cam" accept="image/*" capture="environment"></label></div>' +
          (state.crema ? "" : '<p class="az-small az-mute" style="margin-top:.8rem">No latte to hand? Try a sample cup.</p><div class="az-samples">' + samples + "</div>");
        pick.querySelectorAll("[data-crema]").forEach((b) => { b.onclick = () => { if (state.crema !== !!b.dataset.crema) other(); }; });
        const onFile = (e) => { const f = e.target.files && e.target.files[0]; if (f) runPhoto(f, null); e.target.value = ""; };
        pick.querySelector("#az-file").onchange = onFile; pick.querySelector("#az-cam").onchange = onFile;
      }
      pick.querySelectorAll("[data-sample]").forEach((b) => { b.onclick = () => runSample(b.dataset.sample); });
      const own = pick.querySelector("#az-own");
      if (own) own.onclick = mine;
    }
    /** from a sample cup back to the visitor's own photo */
    function mine() { token++; state.sample = null; out.innerHTML = ""; drawPicker(); }
    /** to the other kind of photo: a finished pour <-> the crema check */
    function other() { state.crema = !state.crema; mine(); pick.querySelector("[aria-pressed=true]").focus(); }

    function busy(text, mainThread) {
      out.innerHTML = '<div class="az-card az-busy" role="status"><span class="az-spin"></span><div><b class="az-msg">' + esc(text) + "</b>" +
        (mainThread ? '<div class="az-small az-mute">This browser is grading on the page itself (no Web Worker here), so it may pause for a few seconds.</div>' : "") + "</div></div>";
      return (t) => { const m = out.querySelector(".az-msg"); if (m) m.textContent = t; };
    }
    function fail(e) {
      out.innerHTML = e && e.needsServer ? '<div class="az-note az-warn"><b>Analyze needs the app served.</b> ' + esc(e.message) + "</div>"
        : '<div class="az-note az-warn"><b>Couldn’t analyse this photo.</b> <span class="az-small">' + esc(e && e.message || e) + "</span></div>";
    }

    async function runSample(k) {
      const my = ++token;
      await withSamples();
      if (my !== token) return;
      state.sample = k; drawPicker();
      try { const d = await decode(sampleUri(k)); await run(my, d, k); } catch (e) { fail(e); }
    }
    async function runPhoto(file) {
      state.sample = null; drawPicker();
      const my = ++token;
      const upd = busy("Reading your photo…");
      try { const d = await decode(file); if (my === token) await look(my, d); } catch (e) { if (my === token) fail(e); }
    }
    const look = (my, d) => (state.crema ? checkCrema : run)(my, d, null).catch((e) => { if (my === token) fail(e); });
    const loading = () => busy(SERVED ? "Loading the judge (18 MB, first time only)…" : "Loading the judge (first time only)…");
    const painted = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 30)));
    async function run(my, d, sample) {
      let upd = loading();
      const t0 = Date.now();
      let eng;
      try { eng = await engine(); } catch (e) { if (my === token) fail(e); return; }
      if (my !== token) return;
      upd = busy(sample ? "Grading the sample cup…" : "Scoring your pour…", eng.mode === "main");
      await painted();
      let bundle;
      let poured = null;                                               // fills in the re-pour once the score is on screen
      const graded = (b) => { if (my === token) { poured = show(b, d, sample); upd = (t) => { const m = out.querySelector(".az-msg"); if (m) m.textContent = t; }; } };
      try { [bundle] = await Promise.all([eng.analyse(d.img, { gate: !sample, onProgress: (t) => { if (my === token) upd(t); }, onGraded: graded }), root.LeoFoam || loadScript(FOAM)]); } catch (e) { if (my === token) (poured ? poured(null, e) : fail(e)); return; }
      if (my !== token) return;
      bundle.engineMode = eng.mode; bundle.wallSeconds = (Date.now() - t0) / 1000;
      root.LeoAnalyze.last = bundle;
      if (!poured) graded(bundle);                                     // a refused photo has no score to show first
      if (poured) poured(bundle);
    }

    // ---------------------------------------------------------------- the crema check
    async function checkCrema(my, d) {
      loading();
      const eng = await engine();
      if (my !== token) return;
      busy("Looking at the crema…", eng.mode === "main");
      await painted();
      const c = await eng.crema(d.img);
      if (my !== token) return;
      const [icon, title, text] = c.error ? ["🚫", "LEO can’t read this photo", c.error] : CREMA[c.verdict];
      out.innerHTML = '<div class="az-card az-crema"><div class="az-ringrow"><span id="az-cupslot"></span><h3 style="margin:0">' + icon + " " + esc(title) + "</h3></div><p>" + esc(text) + "</p>" +
        '<p class="az-small az-mute" style="margin:0">' + (c.area ? "LEO goes by the colour inside the line. It can miss a crema that is thin, and light changes the colour, so check your shots in the same spot. " : "") + "Your photo never leaves this device, and nothing is saved.</p></div>";
      out.querySelector("#az-cupslot").replaceWith(coffeeOf(d.canvas, c.area));
      if (c.verdict === "milk") out.appendChild(again("🎨 Score it as a finished pour", d));
    }
    /** the photo around the coffee, with the oval LEO read (the whole photo when it found none) */
    function coffeeOf(photo, area) {
      const c = document.createElement("canvas"), g = c.getContext("2d"), S = 280, { width: w, height: h } = photo;
      const { x, y, rx, ry, turn } = area || { x: w / 2, y: h / 2, rx: Math.max(w, h) / 2.8 }, k = S / 2.8 / Math.max(rx, ry || 0);
      c.width = c.height = S; c.className = "az-cup"; c.style.cssText = "width:140px;height:140px;background:#2b211a";
      c.setAttribute("role", "img"); c.setAttribute("aria-label", area ? "Your espresso, with a line around the coffee LEO read" : "Your photo");
      g.setTransform(k, 0, 0, k, S / 2 - k * x, S / 2 - k * y); g.drawImage(photo, 0, 0);
      if (area) for (const [px, col] of [[7, "#24150c80"], [3, "#ffffff"]]) { g.beginPath(); g.ellipse(x, y, rx, ry, turn, 0, 2 * Math.PI); g.lineWidth = px / k; g.strokeStyle = col; g.stroke(); }
      return c;
    }
    /** a button that looks at the same photo as the other kind */
    function again(text, d) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "az-primary az-again"; b.textContent = text;
      b.onclick = () => { other(); look(token, d); };
      return b;
    }

    // ---------------------------------------------------------------- results
    /** the score, with a place kept for the re-pour -> the function that fills it: (finished bundle) or (null, error) */
    function show(b, d, sample) {
      const r = b.results;
      out.innerHTML = "";
      if (r.error) {
        const c = d.canvas; c.className = "az-thumb"; c.style.maxWidth = "260px";
        const note = document.createElement("div");
        note.className = "az-note az-warn az-error"; note.setAttribute("role", "alert");
        note.innerHTML = (r.not_latte ? "🚫 " : "") + esc(r.error);
        out.appendChild(c); out.appendChild(note);
        if (r.no_milk) out.appendChild(again("☕ Check its crema instead", d));
        return null;
      }
      const fb = b.feedback, pattern = fb.pattern_identified || r.pattern_identified || "Unknown";
      const shown = display(pattern), named = /^unknown/i.test(shown) ? null : shown, overall = r.overall;
      const [gradeLabel, gradeEmoji] = b.grade, conf = r.pattern_confidence;
      const html = [];
      if (r.engine_note) html.push('<p class="az-small az-mute">ℹ️ ' + esc(r.engine_note) + "</p>");
      let sub = "LEO’s own score from eight measurements, not a judge’s";
      if (sample) sub = "Simulated cup — poured by LEO’s simulator · " + sub;
      if (!named) sub += " · design not identified (the pattern model isn’t loaded)";
      const deg = Math.max(0, Math.min(overall, 100)) * 3.6, col = RING[scoreColor(overall)];
      html.push('<div class="az-ringrow"><span id="az-cupslot"></span><div class="az-ring" role="img" aria-label="Score ' + overall.toFixed(0) + ' out of 100" style="background:conic-gradient(' + col + " " + deg.toFixed(1) + 'deg,#8080804a 0)"><div><span><b>' + overall.toFixed(0) +
        "</b><small>/ 100</small></span></div></div><div style=\"min-width:0;flex:1 1 auto\"><div style=\"font-size:1.12rem;font-weight:700;line-height:1.25\">" + gradeEmoji + " " + esc(gradeLabel) + '</div><div style="margin-top:4px">' +
        (named ? "<b>" + esc(named) + "</b>" + (confWord(conf) ? " · " + confWord(conf) + " confidence" : "") : "") + "</div></div></div>");
      html.push('<div class="az-small az-mute" style="margin:2px 0 4px">' + esc(sub) + "</div>");
      if (conf != null && conf < 0.6) {
        const alts = (r.pattern_top2 || []).map(([p, c]) => esc(display(p)) + " " + pct(c)).join("  vs  ");
        html.push('<div class="az-note az-warn az-lowconf">🤔 Not sure of the design (' + alts + "). Confirm it below before saving.</div>");
      }
      const top = fb.top_improvement || "", fix = top ? '<div class="az-card az-fix"><div>🎯 <b>Your one fix:</b> ' + esc(top) + '</div><div class="az-row" style="margin-bottom:0"><button type="button" id="az-drill">Drill it dry</button><button type="button" id="az-guide">Read the guide</button></div></div>' : "";
      html.push(fix, '<h3 class="az-h-poured">How it was poured</h3><div id="az-pour"><div class="az-card az-busy" role="status"><span class="az-spin"></span><b class="az-msg">Reading how it was poured…</b></div></div>');
      html.push("<h3>The eight criteria</h3>", '<p class="az-small az-mute">Weakest first. Each is scored 0-100; the weighted overall is the ring above.</p>', metricList(r, fb));
      if (r.difficulty) {
        const df = r.difficulty;
        html.push('<p class="az-small az-mute">🎚️ Degree of difficulty: <b>' + (df >= 70 ? "Showpiece" : df >= 45 ? "Advanced" : df >= 20 ? "Intermediate" : "Foundational") + "</b> (" + df + "/100) — a bonus axis; simple patterns aren’t penalised for being simple.</p>");
      }
      html.push("<h3>Keep it</h3>", '<div class="az-row"><button type="button" id="az-share" class="az-primary" disabled>⇩ Download shareable scorecard</button></div><div id="az-keep"></div>');
      html.push('<p class="az-small az-mute" id="az-time">Analysed on this device; your photo never leaves it.</p>');
      out.innerHTML = html.join("");
      // images
      const cup = canvasOf(b.cup); cup.className = "az-cup"; cup.setAttribute("role", "img"); cup.setAttribute("aria-label", "The graded cup");
      out.querySelector("#az-cupslot").replaceWith(cup);
      wire(b, d, sample, shown, pattern);
      return (done, err) => {
        const recipe = done && done.recipe, view = done && done.view, phys = physicsRead(r, physicsCount(recipe, view)), pour = out.querySelector("#az-pour");
        if (err) console.error(err);
        pour.innerHTML = (view ? reconstruction(recipe, view) + routeSteps(recipe) : noRoute(recipe)) + (phys ? '<p class="az-small az-mute az-physics">💧 ' + esc(phys) + "</p>" : "");
        if (view) pour.querySelector("#az-pair").replaceWith(pairCanvas(view));
        if (done && done.timing) out.querySelector("#az-time").textContent = "Analysed on this device in " + done.timing.total.toFixed(1) + " s; your photo never leaves it.";
        wirePour({ b, recipe, view, shown, sample });
      };
    }

    /** the cup LEO poured, S px square, lying the way the photo's does */
    function repour(v, S) {
      const c = document.createElement("canvas"), g = c.getContext("2d"), R = 0.42 * S;
      c.width = c.height = S;
      g.fillStyle = "#2b211a"; g.fillRect(0, 0, S, S); g.translate(S / 2, S / 2);
      const rim = g.createRadialGradient(0, 0, R, 0, 0, R * 1.12);
      rim.addColorStop(0, "#bfb5a8"); rim.addColorStop(0.3, "#fbf8f3"); rim.addColorStop(1, "#d9d0c4");
      g.fillStyle = rim; g.beginPath(); g.arc(0, 0, R * 1.12, 0, 2 * Math.PI); g.fill();
      if (v.mirrored) g.scale(-1, 1);
      new root.LeoFoam(v.cup.n).load(v.cup).draw(g, 0, 0, R, (v.mirrored ? 1 : -1) * v.rotation * Math.PI / 180);
      return c;
    }
    function pairCanvas(view) {
      const S = view.yours.width, gap = 14, band = 52, c = document.createElement("canvas"), g = c.getContext("2d");
      c.width = S * 2 + gap; c.height = S + band; c.className = "az-recon"; c.setAttribute("role", "img"); c.setAttribute("aria-label", "Your cup next to LEO’s re-pour");
      g.fillStyle = "#181310"; g.fillRect(0, 0, c.width, c.height);
      g.font = '25px ui-rounded,system-ui,-apple-system,"Segoe UI",sans-serif'; g.fillStyle = "#ece3d6";
      g.fillText("Your cup", 16, 35); g.fillText("LEO’s re-pour", S + gap + 16, 35);
      g.drawImage(canvasOf(view.yours), 0, band); g.drawImage(repour(view, S), S + gap, band);
      return c;
    }
    function reconstruction(recipe, view) {
      const fam = recipe.family.name, count = recipe.count || {}, n = routeCount(recipe, view), unit = count.unit || "element", { plain } = view;
      return '<p class="az-recon-head">Reconstructed from the foam: ' + whatWasRead(recipe, n) + " · LEO’s re-pour" + (n ? " of " + n + " " + unit + (n !== 1 ? "s" : "") : "") + (plain ? " overlaps yours <b>" : " runs the way yours does, and the outlines overlap <b>") +
        view.match.toFixed(0) + '%</b></p><span id="az-pair"></span><div class="az-row"><button type="button" id="az-rehearse" class="az-primary">🖐 Rehearse this pour</button></div>' +
        '<p class="az-small az-mute">LEO found where your ' + esc(fam.toLowerCase()) + " sits" + (fam === "Monk's Head" ? "" : " and which way it points") + ", poured one like it in its simulator, and corrected that pour until it lay on yours. " +
        "You see it only when " + (plain ? "" : "the stripes run the way yours do and ") + "the outlines overlap at least " + view.threshold.toFixed(0) + "%." + (fam === "Tulip" ? " A tier counts when crema separates it from the next one; ripples inside a tier don’t." : "") + "</p>";
    }
    const stepList = (ms) => '<ol class="az-steps" style="list-style:none">' + (ms || []).map((m) => "<li>" + esc(m) + "</li>").join("") + "</ol>";
    function routeSteps(recipe) {
      return "<p><b>The route</b></p>" + stepList(recipe.milestones) + (recipe.route_note ? '<p class="az-small az-mute az-routenote">' + esc(recipe.route_note) + "</p>" : "");
    }
    function noRoute(recipe) {
      if (!recipe) return '<div class="az-note">Couldn’t read a pour from this photo — the pattern (or the cup) isn’t clear enough to trace. Try a sharper, top-down shot in even light.</div>';
      const fit = recipe.fit, fam = (recipe.family && recipe.family.name) || "pour";
      let verdict = recipe.verdict || "LEO read the design but couldn’t lay out a pour for it.";
      if (!fit && !recipe.declined && ["pour", "Other", "Failed"].indexOf(fam) < 0) verdict += " LEO couldn’t make out the cup’s foam clearly enough in this photo to lay out a route — these are the design’s usual steps.";
      let h = "<p>Read from the foam: " + whatWasRead(recipe) + '</p><div class="az-note az-noroute">' + esc(verdict) + "</div>";
      if (recipe.milestones && recipe.milestones.length) h += "<p><b>How this design is usually poured</b></p>" + stepList(recipe.milestones);
      if (["pour", "Other", "Failed"].indexOf(fam) < 0) h += '<div class="az-row"><button type="button" id="az-family">🖐 Rehearse the pros’ ' + esc(fam.toLowerCase()) + "</button></div>";
      return h;
    }
    function metricList(r, fb) {
      const rows = METRICS.filter((m) => r[m[0]] != null).sort((a, b) => r[a[0]] - r[b[0]]).map(([k, label, icon, tip]) => {
        const v = Math.max(0, Math.min(+r[k], 100)), col = RING[scoreColor(v)];
        return '<div class="az-metric" title="' + esc(tip) + '"><div class="az-mhead"><span>' + icon + " <b>" + esc(label) + '</b></span><span style="white-space:nowrap"><b>' + v.toFixed(0) + '</b> · <span style="color:' + col + ';font-weight:600">' + tierWord(v) +
          '</span></span></div><div class="az-bar" role="img" aria-label="' + esc(label) + " " + v.toFixed(0) + ' of 100"><i style="width:' + v.toFixed(0) + "%;background:" + col + '"></i></div></div>';
      }).join("");
      const lines = CARDS.filter((c) => fb[c[2]]).map((c) => "<p>" + c[0] + " <b>" + c[1] + "</b> — " + esc(fb[c[2]]) + "</p>").join("");
      const tips = (fb.technique_tips || []).filter((t) => t && t !== fb.top_improvement);
      return "<div>" + rows + "</div>" + (lines || tips.length ? "<details><summary>Why these scores</summary>" + lines +
        (tips.length ? "<p><b>Technique tips for next session</b></p><ul>" + tips.map((t) => "<li>" + esc(t) + "</li>").join("") + "</ul>" : "") + "</details>" : "");
    }

    // ---------------------------------------------------------------- actions
    const $ = (sel) => out.querySelector(sel), on = (sel, f) => { const e = $(sel); if (e) e.onclick = f; };
    /** what waits for the re-pour: rehearsing it, and the share card that shows it */
    function wirePour({ b, recipe, view, shown, sample }) {
      const fam = recipe && recipe.family && recipe.family.name, btn = $("#az-share");
      on("#az-rehearse", () => { if (opts.onRehearse) opts.onRehearse(recipe.steps, fam + " (from your photo)"); });
      on("#az-family", () => goRehearse(fam));
      btn.disabled = false;
      btn.onclick = () => {
        const steps = view ? recipe.steps.filter((x) => x.primitive !== "stop").map((x, k) => (k + 1) + ". " + x.name.toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase())) : (recipe && recipe.milestones) || [];
        const card = scorecardCanvas({ cup: canvasOf(view ? view.yours : b.cup), recon: view ? repour(view, 480) : null, results: b.results, grade: b.grade[0], pattern: shown,
          steps, match: view && view.match, url: appUrl(), simulated: sample });
        btn.disabled = true;
        card.toBlob((blob) => {
          btn.disabled = false;
          if (!blob) return;
          const u = URL.createObjectURL(blob); urls.push(u);
          const a = document.createElement("a");
          a.href = u; a.download = "leo_" + (shown || "latte").toLowerCase().replace(/[^a-z0-9]+/g, "_") + "_" + Math.floor(Date.now() / 1000) + ".png";
          rootEl.appendChild(a); a.click(); a.remove();
          root.LeoAnalyze.lastCard = { blob, canvas: card };
          setTimeout(() => URL.revokeObjectURL(u), 60000);
        }, "image/png");
      };
    }
    function wire(b, d, sample, shown, pattern) {
      const r = b.results;
      on("#az-drill", () => goRehearse(canonical(pattern) || "Heart"));
      on("#az-guide", () => { if (root.LEO && root.LEO.go) root.LEO.go("library", { q: canonical(pattern) || "" }); else if (opts.onNav) opts.onNav("library"); });
      const keep = $("#az-keep");
      if (sample) {
        keep.innerHTML = '<p class="az-small az-mute">Sample cups are never logged or saved.</p><div class="az-row"><button type="button" id="az-mine">📷 Grade my own latte</button>' +
          '<button type="button" id="az-pros">🖐 Rehearse the pros’ ' + esc(sample) + "</button></div>";
        keep.querySelector("#az-mine").onclick = mine;
        keep.querySelector("#az-pros").onclick = () => goRehearse(sample);
        return;
      }
      const def = DESIGNS.indexOf(shown) >= 0 ? shown : DESIGNS[0];
      keep.innerHTML = '<div class="az-card"><label for="az-design">What design is this?</label><select id="az-design">' + DESIGNS.map((x) => "<option" + (x === def ? " selected" : "") + ">" + esc(x) + "</option>").join("") + "</select>" +
        '<label for="az-rating">Your own rating (1-10): <b id="az-rv">5</b></label><input type="range" id="az-rating" min="1" max="10" value="5">' +
        '<div id="az-countbox" hidden><label for="az-count">How many tiers or leaves did you pour? (optional)</label><input type="number" id="az-count" min="0" max="20" value="0"><p class="az-small az-mute">Leave at 0 if you’re not sure. Tulip tiers count every stacked drop, the base included. Your count is saved with the pour.</p></div>' +
        '<p class="az-small az-mute">Saved pours earn XP, build your Progress history and stay on this device.</p><button type="button" id="az-save" class="az-primary">Save pour</button><p class="az-err" id="az-saveerr" role="alert"></p></div>';
      const sel = $("#az-design"), rate = $("#az-rating"), cnt = $("#az-countbox");
      const syncCount = () => { cnt.hidden = MULTI.indexOf(canonical(sel.value)) < 0; };
      sel.onchange = syncCount; syncCount();
      rate.oninput = () => { $("#az-rv").textContent = rate.value; };
      $("#az-save").onclick = async () => {
        const btn = $("#az-save");
        if (!opts.onSave) return;
        btn.disabled = true; $("#az-saveerr").textContent = "";
        const label = canonical(sel.value) || "Other";
        const entry = { timestamp: Math.floor(Date.now() / 1000), design: label, pattern: label, rating: +rate.value, overall: r.overall };
        METRICS.forEach((m) => { entry[m[0]] = r[m[0]]; });
        const poured = Math.trunc(+$("#az-count").value || 0);
        if (poured && MULTI.indexOf(label) >= 0) entry.count_poured = poured;
        try {
          entry.photo = await new Promise((res) => { const s = Math.min(1, 800 / Math.max(d.canvas.width, d.canvas.height)), c = document.createElement("canvas"); c.width = Math.round(d.canvas.width * s); c.height = Math.round(d.canvas.height * s); c.getContext("2d").drawImage(d.canvas, 0, 0, c.width, c.height); c.toBlob(res, "image/jpeg", 0.85); });
          const rec = await opts.onSave(entry);
          keep.innerHTML = '<div class="az-note az-saved">Saved ✓ — ' + esc(sel.value) + " at " + r.overall + "/100. It’s in your journal" + (rec && rec.xp ? " (+" + rec.xp + " XP)" : "") + ".</div>";
        } catch (e) { btn.disabled = false; $("#az-saveerr").textContent = "Couldn’t save this pour: " + (e && e.message || e); }
      };
    }

    drawPicker();
    withSamples().then(drawPicker);
    if (state.sample) runSample(state.sample);
    return { destroy() { token++; urls.forEach((u) => URL.revokeObjectURL(u)); box.innerHTML = ""; } };
  }

  root.LeoAnalyze = {
    mount, engine,
    /** engine only: ImageData-like {data RGBA, width, height} -> bundle (results, feedback, cup, recipe, view, timing) */
    analyseImage: (img, o) => engine().then((e) => e.analyse(img, o || {})),
    cremaOf: (img) => engine().then((e) => e.crema(img)),
    decode, physicsRead, physicsCount, whatWasRead,        // exposed for the tests
  };
})(window);
