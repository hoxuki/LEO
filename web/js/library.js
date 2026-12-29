/* Library: the design gallery and the Pour Tutor (latte_coach/ui/pour_tutor/tutor.js, copied at build
   time, drives the gallery and the step-by-step pages from data exported by scripts/build_web.py), the
   pros' principles and milk prep. Search follows tutorials.search_tutorials, including the composite
   check ("winged phoenix" is a new design, not the library entry) and the honest refusal.

   Composing a NEW route (RouteNet / the primitive grammar) stays in Python. In the web build a
   composite name falls back to the closest library design (what the Python app does without RouteNet),
   a name with grammar vocabulary but no library design gets the grammar's recipe as text, and a name
   with no pour vocabulary is refused. */
(function () {
  "use strict";
  var LEO = window.LEO, $ = LEO.$, esc = LEO.esc, D = LEO.D;
  var openKey = null, query = "", lastQ = "", host = null;

  function loadTutor(key) {
    window.LEO_TUTORS = window.LEO_TUTORS || {};
    if (window.LEO_TUTORS[key]) return Promise.resolve(window.LEO_TUTORS[key]);
    var info = LEO.designInfo(key);
    return new Promise(function (res, rej) {
      var s = document.createElement("script");
      s.src = "data/tutor/" + info.slug + ".js"; s.onload = function () { res(window.LEO_TUTORS[key]); }; s.onerror = function () { rej(new Error("tutor data missing")); };
      document.head.appendChild(s);
    });
  }
  function mount(data, triggers) {
    var h = $(".pt-host", host); if (!h) return;
    data.theme = LEO.theme.resolved();
    window.LeoTutor({ data: data, parentElement: host, setTriggerValue: function (name, v) { if (triggers[name]) triggers[name](v); } });
  }
  function gallery(keys) {
    var by = {}; keys.forEach(function (k) { by[k] = 1; });
    var groups = D.levels.concat(Array.from(new Set(D.designs.map(function (d) { return d.difficulty; }))).filter(function (l) { return D.levels.indexOf(l) < 0; })).map(function (lv) {
      var items = D.designs.filter(function (d) { return d.difficulty === lv && by[d.key]; }).sort(function (a, b) { return keys.indexOf(a.key) - keys.indexOf(b.key); })
        .map(function (d) { return { key: d.key, name: d.name, svg: window.LEO_THUMBS[d.key] || "" }; });
      return items.length ? { level: lv, blurb: D.blurb[lv] || "", items: items } : null;
    }).filter(Boolean);
    return { mode: "gallery", groups: groups };
  }

  function show() {
    var q = query.trim(), key = q ? LEO.resolveDesign(q) : null, composite = !!q && !!key && LEO.isComposite(q, key);
    if (q !== lastQ) { lastQ = q; openKey = q && key && !composite ? key : null; }
    var matches = LEO.search(q), body = $("#libbody"), note = $("#libnote");
    note.innerHTML = ""; body.innerHTML = '<div class="pt-host"></div>'; host = body;
    if (openKey && LEO.designInfo(openKey)) return openTutor(openKey, note);
    if (composite || (q && !matches.length)) return composed(q, key, note);
    if (q) note.innerHTML = '<p class="small mute">' + matches.length + " design(s) match “" + esc(q) + "”.</p>";
    mount(gallery(matches), { open: function (k) { openKey = k; show(); } });
  }
  function openTutor(key, note, title, extra) {
    loadTutor(key).then(function (data) {
      mount(Object.assign({}, data, extra || {}), {
        close: function () { openKey = null; query = lastQ = ""; $("#libsearch").value = ""; show(); },
        rehearse: function (k) { LEO.go("rehearse", { design: k }); }
      });
    }, function () { note.innerHTML = '<p class="err">No drillable route for this design yet.</p>'; });
  }
  function composed(q, key, note) {
    var tut = LEO.compose(q);
    if (!tut) { note.innerHTML = '<p class="err" role="alert">Couldn\'t compose a guide for that — no pour vocabulary recognised in the name. Try naming the elements (e.g. “winged tulip”, “double rosetta”, “bear”).</p>'; return; }
    if (key && LEO.designInfo(key)) {
      note.innerHTML = '<p class="note">Nothing composes “' + esc(q) + "” in the web build yet (that needs RouteNet, which lives in the Python app), so here is the closest design in the library.</p>";
      openKey = key; return openTutor(key, note);
    }
    var steps = tut.prims.map(function (p, i) { return "<li><b>" + esc(D.primTitles[p] || p) + "</b> — " + esc(D.primHow[p] || "") + "</li>"; }).join("");
    $("#libbody").innerHTML = '<div class="card"><p class="eyebrow">Composed walkthrough</p><h2>' + esc(tut.name) + '</h2><p class="mute">Composed from pour primitives: ' + esc(tut.desc.join("; ")) + '.</p><ol class="steps">' + steps +
      '</ol><p class="small mute">Complete flow stops between elements — composite designs live or die on clean stop-starts. A drillable route for a brand-new design needs the Python app\'s RouteNet.</p></div>';
  }

  function principles() {
    var P = D.principles; if (!P.length) return "";
    return '<details class="pane"><summary>🧠 How the pros think — ' + P.length + " principles distilled from " + D.corpusN + " published routes</summary>" +
      P.map(function (p) { return "<p><b>" + esc(p.rule) + "</b>" + (p.why ? " — " + esc(p.why) : "") + (p.supported_by.length ? '<br><span class="small mute">seen in: ' + p.supported_by.map(esc).join(", ") + "</span>" : "") + "</p>"; }).join("") + "</details>";
  }

  function render(root, params) {
    if (params.q != null) { query = params.q; lastQ = ""; }
    root.innerHTML = '<h2>Library</h2><p class="mute">Pick a design and pour it with the tutor: one step at a time, with the cup as it should look after each one.</p>' +
      '<label class="sr" for="libsearch">Search designs</label><input type="search" id="libsearch" placeholder="Search designs (e.g. rabbit, pull through, symmetry)" value="' + esc(query) + '">' +
      '<div id="libnote" style="margin-top:.6rem"></div><div id="libwrap"><div id="libbody"><div class="pt-host"></div></div></div>' +
      '<hr style="border:0;border-top:1px solid var(--line);margin:1.4rem 0">' + principles() +
      '<details class="pane"><summary>🥛 Milk prep — the foundation for every pattern</summary><ul>' + D.milkPrep.map(function (s) { return "<li>" + esc(s) + "</li>"; }).join("") + "</ul></details>";
    host = $("#libbody", root);
    var inp = $("#libsearch", root), t;
    inp.oninput = function () { query = inp.value; clearTimeout(t); t = setTimeout(function () { host = $("#libbody"); show(); }, 200); };
    show();
  }
  LEO.views.library = { render: render };
})();
