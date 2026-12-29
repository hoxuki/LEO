/* Analyze, Video and Live sections, plus the first-visit pitch screen.

   Module boundary for the ML phase: web/analyze/analyze.js (loaded by main.js when data/modules.js lists
   it) exposes
       window.LeoAnalyze.mount(containerEl, { sample: "Heart"|"Tulip"|"Rosetta"|"Swan"|null,
                                              onSave(entry) -> Promise, onRehearse(routeSteps, title), onNav(section) })
   When it is absent this file shows the real UI skeleton (sample cups, upload / camera input, preview)
   with a "coming in the next build" note. Video and Live are web/video/ui.js. */
(function () {
  "use strict";
  var LEO = window.LEO, $ = LEO.$, esc = LEO.esc, D = LEO.D;
  var urls = [];

  function heroVisible() {
    var s = LEO.snapshot();
    return !s.entries.length && !s.drills.length && !LEO.prefs.get("heroDismissed", false);
  }
  function dismissHero() { LEO.prefs.set("heroDismissed", true); }

  function hero(root) {
    root.innerHTML = '<div class="card"><div class="hero"><div><p class="eyebrow">AI latte-art coach</p><h2>Snap a latte. See exactly how it was poured.</h2>' +
      "<p>LEO scores your cup on eight criteria, from contrast to crema, reverse-engineers the pour step by step, and lets you rehearse it on your phone before you spend a drop of milk.</p>" +
      '<div class="hero-row"><button class="primary" id="h-sample">Try it on a sample cup</button><button id="h-own">Grade my own latte</button></div>' +
      '<button class="link" id="h-rehearse">Or rehearse a heart on your phone →</button></div>' +
      '<figure style="margin:0"><picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/sample_tulip.jpg"><img src="assets/hero_tulip.webp" width="360" height="360" alt="A tulip poured step by step in LEO\'s simulator"></picture><figcaption>A tulip, poured step by step in LEO\'s simulator.</figcaption></figure></div></div>' +
      '<p class="row"><span class="badge">Eight scores · one thing to fix</span><span class="badge">Reverse-engineered · cup → pour steps</span><span class="badge">Rehearse dry · your phone is the cup</span></p>' +
      '<p class="small mute">Pour routes distilled from published pro guides, some by world champions. Works offline once installed; your pours never leave this device.</p>';
    $("#h-sample", root).onclick = function () { dismissHero(); LEO.go("analyze", { sample: "Heart" }); };
    $("#h-own", root).onclick = function () { dismissHero(); LEO.route(); };
    $("#h-rehearse", root).onclick = function () { dismissHero(); LEO.go("rehearse", { design: "Heart" }); };
  }

  function fileSkeleton(opts) {
    return '<label class="btn primary" for="f-in" style="cursor:pointer">' + opts.label + '<input type="file" id="f-in" class="sr" accept="' + opts.accept + '"' + (opts.capture ? ' capture="' + opts.capture + '"' : "") + "></label>";
  }
  function setPreview(box, file, video) {
    urls.forEach(function (u) { URL.revokeObjectURL(u); }); urls = [];
    var u = URL.createObjectURL(file); urls.push(u);
    box.innerHTML = video ? '<video class="preview" src="' + u + '" controls playsinline></video>' : '<img class="preview" src="' + u + '" alt="Your photo">';
  }
  var NOTE = '<div class="note"><b>Coming in the next build.</b> Grading, the pattern name, the one fix and the reverse-engineered pour run in a neural network that is being ported to run inside this page. Until then your photo is only previewed here; nothing is uploaded.</div>';

  function placeholder(root, sample) {
    var name = sample && D.samples[sample] ? sample : null;
    root.innerHTML = '<h2>Analyze</h2><p class="mute">Photograph your latte top-down and upload it (or snap it).</p>' +
      '<div class="row">' + fileSkeleton({ label: "Snap or choose a photo", accept: "image/*", capture: "environment" }) + "</div>" +
      '<p class="small mute" style="margin:.8rem 0 .3rem">No cup to hand? Try a sample.</p><div class="samples">' + Object.keys(D.samples).map(function (k) {
        return '<button data-sample="' + k + '" aria-pressed="' + (k === name) + '"><img src="' + D.samples[k] + '" alt="" width="96" height="96"><span>' + k + "</span></button>"; }).join("") + "</div>" +
      '<div id="prev" style="margin:1rem 0">' + (name ? '<img class="preview" src="' + D.samples[name] + '" alt="Sample ' + esc(name) + ' cup">' : "") + "</div>" + NOTE;
    $("#f-in", root).onchange = function () { if (this.files[0]) setPreview($("#prev", root), this.files[0]); };
    LEO.$$("[data-sample]", root).forEach(function (b) { b.onclick = function () { LEO.go("analyze", { sample: b.dataset.sample }); }; });
  }

  function analyzeView(root, params) {
    if (!params.sample && heroVisible()) return hero(root);
    if (window.LeoAnalyze && window.LeoAnalyze.mount) {
      var box = document.createElement("div"), nxt = document.createElement("div");
      root.appendChild(box); root.appendChild(nxt);
      window.LeoAnalyze.mount(box, {
        sample: params.sample && D.samples[params.sample] ? params.sample : null,
        onSave: function (entry) {
          var prev = LEO.badgeIds();
          return LEO.store.addPour(entry).then(function (rec) {
            var xp = LEO.gamify.entryXp(rec);
            LEO.celebrate("+" + xp + " XP — pour saved!", prev);
            nxt.innerHTML = '<p><b>Saved</b> — see Progress and Journey.</p>' + LEO.nextUpHTML();
            return { id: rec.id, xp: xp, summary: LEO.snapshot().summary };
          });
        },
        onRehearse: function (steps, title) { LEO.rehearseRoute(steps, title); },
        onNav: function (section) { LEO.go(section); }
      });
      return;
    }
    placeholder(root, params.sample);
  }

  // Video and Live are web/video/ui.js (loaded through data/modules.js); this is what shows when that module is missing
  function missing(title) {
    return function (root) { root.innerHTML = "<h2>" + title + '</h2><div class="note">The coaching module for this section did not load (web/video). Reload the page; if it persists, the build is incomplete.</div>'; };
  }

  LEO.views.analyze = { render: analyzeView, leave: function () { urls.forEach(function (u) { URL.revokeObjectURL(u); }); urls = []; } };
  LEO.views.video = { render: missing("Video") };
  LEO.views.live = { render: missing("Live") };
})();
