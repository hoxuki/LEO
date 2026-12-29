/* The shell: theme, header chip + profile popover, hash routing between the seven sections,
   toasts and the "next up" card. */
(function () {
  "use strict";
  var LEO = window.LEO, $ = LEO.$, esc = LEO.esc;

  // ── theme: follows the system; the profile popover can force light or dark ──
  var mq = window.matchMedia ? matchMedia("(prefers-color-scheme: dark)") : null;
  LEO.theme = {
    pref: function () { return LEO.prefs.get("theme", "auto"); },
    resolved: function () { var p = LEO.theme.pref(); return p === "auto" ? (mq && mq.matches ? "dark" : "light") : p; },
    apply: function () {
      var p = LEO.theme.pref(), r = document.documentElement;
      if (p === "auto") r.removeAttribute("data-theme"); else r.setAttribute("data-theme", p);
      $$themeSeg();
      LEO.emit("theme");
    },
    set: function (p) { LEO.prefs.set("theme", p); LEO.theme.apply(); }
  };
  function $$themeSeg() {
    LEO.$$("#themeseg button").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.theme === LEO.theme.pref())); });
  }
  if (mq && mq.addEventListener) mq.addEventListener("change", function () { LEO.emit("theme"); });
  // the colours the trainer iframe (a Streamlit component) wants
  LEO.themeArgs = function () {
    var cs = getComputedStyle(document.documentElement), v = function (n) { return cs.getPropertyValue(n).trim(); };
    return { base: LEO.theme.resolved(), backgroundColor: v("--bg"), textColor: v("--ink"), primaryColor: v("--accent"), secondaryBackgroundColor: v("--card") };
  };

  // ── toast ──
  var toastT = 0;
  LEO.toast = function (msg) {
    var t = $("#toast"); t.textContent = msg; t.hidden = false;
    clearTimeout(toastT); toastT = setTimeout(function () { t.hidden = true; }, 4500);
  };

  // ── sections ──
  var ICON = {
    analyze: '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
    rehearse: '<path d="M4 20c4-1 4-9 8-9s4 6 8 3"/><circle cx="19" cy="6" r="2"/>',
    library: '<path d="M4 5c3-1 6-1 8 1 2-2 5-2 8-1v13c-3-1-6-1-8 1-2-2-5-2-8-1z"/><path d="M12 6v13"/>',
    journey: '<circle cx="12" cy="9" r="5"/><path d="M9 13l-2 7 5-3 5 3-2-7"/>',
    progress: '<path d="M4 19V5M4 19h16"/><path d="M7 15l4-4 3 3 5-6"/>',
    video: '<rect x="3" y="6" width="13" height="12" rx="2"/><path d="M16 11l5-3v8l-5-3z"/>',
    live: '<circle cx="12" cy="12" r="2.5"/><path d="M7 7a7 7 0 0 0 0 10M17 7a7 7 0 0 1 0 10"/>'
  };
  LEO.sections = [["analyze", "Analyze"], ["rehearse", "Rehearse"], ["library", "Library"], ["journey", "Journey"], ["progress", "Progress"], ["video", "Video"], ["live", "Live"]];
  var cur = null;

  function parseHash() {
    var h = location.hash.replace(/^#/, ""), i = h.indexOf("?"), id = i < 0 ? h : h.slice(0, i), params = {};
    if (i >= 0) h.slice(i + 1).split("&").forEach(function (kv) { var p = kv.split("="); if (p[0]) params[decodeURIComponent(p[0])] = decodeURIComponent((p[1] || "").replace(/\+/g, " ")); });
    if (!LEO.views[id]) id = "analyze";
    return { id: id, params: params };
  }
  // LEO.go("rehearse", {design: "Heart"}) -> #rehearse?design=Heart
  LEO.go = function (id, params) {
    var q = params ? Object.keys(params).filter(function (k) { return params[k] != null; }).map(function (k) { return encodeURIComponent(k) + "=" + encodeURIComponent(params[k]); }).join("&") : "";
    var h = "#" + id + (q ? "?" + q : "");
    if (location.hash === h) route(); else location.hash = h;
  };
  function route() {
    var r = parseHash(), view = $("#view");
    if (cur && LEO.views[cur].leave) { try { LEO.views[cur].leave(); } catch (_) {} }
    cur = r.id;
    LEO.$$("#tabs a").forEach(function (a) { if (a.dataset.id === r.id) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
    view.innerHTML = "";
    document.title = "LEO · " + (LEO.sections.filter(function (s) { return s[0] === r.id; })[0] || ["", "LEO"])[1];
    LEO.views[r.id].render(view, r.params);
    if (!r.params.keepscroll) window.scrollTo(0, 0);
  }
  LEO.route = route;
  LEO.current = function () { return cur; };

  function buildTabs() {
    $("#tabs").innerHTML = LEO.sections.map(function (s) {
      return '<a href="#' + s[0] + '" data-id="' + s[0] + '"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + ICON[s[0]] + "</svg><span>" + s[1] + "</span></a>";
    }).join("");
  }

  // ── header ──
  function renderHeader() {
    var s = LEO.snapshot().summary, chip = $("#xpchip");
    if (s.pours + s.drills === 0) chip.hidden = true;              // a visitor with nothing logged sees no row of zeros
    else {
      chip.hidden = false;
      chip.textContent = (s.streaks.current ? "🔥" + s.streaks.current + " · " : "") + s.xp + " XP";
      chip.title = "Level " + s.level.number + " — " + s.level.name + " · " + s.pours + " pours · " + s.drills + " drills";
    }
    var name = LEO.prefs.get("barista", "");
    $("#profname").textContent = name || "Your name";
    $("#profbtn").setAttribute("aria-label", "Profile: " + (name || "set your name"));
    $("#proflevel").textContent = s.pours + s.drills ? "Level " + s.level.number + " — " + s.level.name + " · " + s.xp + " XP" : "Nothing logged yet.";
  }

  // ── toasts for XP and new badges (only after a save or a logged drill) ──
  LEO.celebrate = function (msg, prevBadgeIds) {
    var parts = [msg], now = LEO.snapshot().summary.badges, fresh = now.filter(function (b) { return prevBadgeIds.indexOf(b.id) < 0; });
    if (fresh.length) parts.push("New badge" + (fresh.length > 1 ? "s" : "") + ": " + fresh.slice(0, 2).map(function (b) { return b.emoji + " " + b.name; }).join(", "));
    LEO.toast(parts.join("\n"));
  };
  LEO.badgeIds = function () { return LEO.snapshot().summary.badges.map(function (b) { return b.id; }); };

  // ── next up (after a save, after a drill, top of Journey) ──
  LEO.nextUpHTML = function () {
    var snap = LEO.snapshot(), s = snap.summary, step = s.path.filter(function (p) { return p.active; })[0];
    var wk = snap.entries.length ? LEO.gamify.weakest(snap.entries)[0] : null, design = step && step.design ? step.design : "Rosetta";
    return '<div class="card soft next-up">' +
      (step ? "<p><b>Next up on the Path:</b> " + step.emoji + " <b>" + esc(step.title) + "</b> — " + esc(step.brief) + "</p>" : "<p><b>The Path is complete — the mane is yours.</b> 🦁</p>") +
      (wk ? '<p class="small mute">Weakest metric lately: <b>' + esc(LEO.D.metricLabels[wk[0]] || wk[0]) + "</b> at " + Math.round(wk[1]) + "/100 — the Progress tab builds a practice week around it.</p>" : "") +
      '<div class="row"><button data-go="rehearse" data-design="' + esc(design) + '">Drill it dry</button><button data-go="analyze">Grade a pour</button>' +
      '<button data-go="library" data-q="' + esc(design) + '">Read the guide</button></div></div>';
  };

  document.addEventListener("click", function (e) {
    var b = e.target.closest("[data-go]");
    if (b) { e.preventDefault(); var p = {}; if (b.dataset.design) p.design = b.dataset.design; if (b.dataset.q) p.q = b.dataset.q; LEO.go(b.dataset.go, p); return; }
    var pp = $("#profpop");
    if (!pp.hidden && !e.target.closest(".profile")) closeProfile();
  });
  function closeProfile() { $("#profpop").hidden = true; $("#profbtn").setAttribute("aria-expanded", "false"); }

  LEO.initShell = function () {
    buildTabs();
    $("#ver").textContent = "v" + (LEO.D.version || "");
    LEO.theme.apply();
    var pb = $("#profbtn"), pop = $("#profpop"), inp = $("#barista");
    inp.value = LEO.prefs.get("barista", "");
    pb.onclick = function () { pop.hidden = !pop.hidden; pb.setAttribute("aria-expanded", String(!pop.hidden)); if (!pop.hidden) inp.focus(); };
    pop.addEventListener("keydown", function (e) { if (e.key === "Escape") { closeProfile(); pb.focus(); } });
    inp.addEventListener("input", function () { LEO.prefs.set("barista", inp.value.trim()); renderHeader(); });
    LEO.$$("#themeseg button").forEach(function (b) { b.onclick = function () { LEO.theme.set(b.dataset.theme); }; });
    $("#xpchip").onclick = function () { LEO.go("journey"); };
    LEO.on("change", renderHeader);
    window.addEventListener("hashchange", route);
    renderHeader();
  };
})();
