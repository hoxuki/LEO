/* Progress: the journal. Headline stats, trend charts (inline SVG), the 7-day practice plan, the pour gallery
   with photos, the drill log and backup/restore as one JSON file (plus the Streamlit app's CSV on import). */
(function () {
  "use strict";
  var LEO = window.LEO, $ = LEO.$, esc = LEO.esc, ML = LEO.D.metricLabels, urls = [];
  var pickDesign = "All designs", pickMetric = "texture", galleryN = 6, plan = null;

  function scoreColor(v) { return v >= 70 ? "var(--good)" : v >= 50 ? "var(--warn)" : "var(--bad)"; }
  // a line chart over time, 0..100; points carry a tooltip <title>
  function chart(points, color, label) {
    var W = 600, H = 220, L = 34, R = 10, T = 10, B = 26, t0 = points[0].t, t1 = points[points.length - 1].t, span = Math.max(t1 - t0, 1);
    var x = function (t) { return L + (points.length > 1 ? (t - t0) / span : 0.5) * (W - L - R); }, y = function (v) { return T + (1 - v / 100) * (H - T - B); };
    var g = [0, 25, 50, 75, 100].map(function (v) { return '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + y(v) + '" y2="' + y(v) + '"/><text x="' + (L - 6) + '" y="' + (y(v) + 4) + '" text-anchor="end">' + v + "</text>"; }).join("");
    var date = function (t) { return LEO.fmtDate(t).slice(0, 6); };
    var xl = [points[0], points[Math.floor((points.length - 1) / 2)], points[points.length - 1]].map(function (p, i) { return '<text x="' + x(p.t) + '" y="' + (H - 6) + '" text-anchor="' + (i === 0 ? "start" : i === 2 ? "end" : "middle") + '">' + date(p.t) + "</text>"; }).join("");
    return '<svg class="chart" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(label) + '"><g class="grid">' + g + "</g>" + xl +
      '<polyline fill="none" stroke="' + color + '" stroke-width="2.5" stroke-linejoin="round" points="' + points.map(function (p) { return x(p.t).toFixed(1) + "," + y(p.v).toFixed(1); }).join(" ") + '"/>' +
      points.map(function (p) { return '<circle cx="' + x(p.t).toFixed(1) + '" cy="' + y(p.v).toFixed(1) + '" r="4" fill="' + color + '"><title>' + esc(LEO.fmtDate(p.t, true) + " · " + (p.d || "") + " · " + Math.round(p.v)) + "</title></circle>"; }).join("") + "</svg>";
  }
  function download(name, text, type) {
    var a = document.createElement("a"), u = URL.createObjectURL(new Blob([text], { type: type }));
    a.href = u; a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(function () { URL.revokeObjectURL(u); }, 2000);
  }
  function backupHTML() {
    return '<h3 style="margin-top:1.4rem">Backup</h3><p class="small mute">Your journal lives only on this device (' + (LEO.store.persistent() ? "IndexedDB" : "memory: this browser blocks storage, so export before closing") + '). Export it as one JSON file, photos included, and import it on another device.</p>' +
      '<div class="row"><button id="exp">Export journal (JSON)</button><label class="btn" for="imp" style="cursor:pointer">Import a backup<input type="file" id="imp" accept=".json,.csv,application/json,text/csv" class="sr"></label></div><p class="small" id="impmsg" role="status"></p>';
  }
  function bindBackup(root) {
    $("#exp", root).onclick = function () { LEO.store.exportJSON().then(function (o) { download("leo-journal.json", JSON.stringify(o), "application/json"); }); };
    $("#imp", root).onchange = function () {
      var f = this.files[0]; if (!f) return;
      var fr = new FileReader(), msg = $("#impmsg", root);
      fr.onload = function () {
        var p = /\.csv$/i.test(f.name) ? LEO.store.importCSV(String(fr.result)) : (function () { try { return LEO.store.importJSON(JSON.parse(String(fr.result))); } catch (e) { return Promise.reject(e); } })();
        p.then(function (r) { msg.textContent = "Restored " + r.pours + " pour" + (r.pours === 1 ? "" : "s") + " and " + r.drills + " drill" + (r.drills === 1 ? "" : "s") + "."; setTimeout(function () { LEO.route(); }, 900); },
               function (e) { msg.innerHTML = '<span class="err">Couldn\'t read that file: ' + esc(e.message) + "</span>"; });
      };
      fr.readAsText(f);
    };
  }

  function render(root) {
    urls.forEach(function (u) { URL.revokeObjectURL(u); }); urls = [];
    var entries = LEO.pours, h = '<h2>Progress</h2><p class="mute">Every cup you grade shows up here. Saved pours keep their photo, so you can watch yourself improve cup by cup — and the coach builds your practice week from your weakest metrics.</p>';
    if (!entries.length) {
      root.innerHTML = h + '<div class="card soft"><p><b>No pours yet.</b></p><p>Grade a latte in the Analyze tab and it appears here — or restore a backup below.</p><button class="primary" data-go="analyze">Grade a latte</button></div>' + (LEO.drills.length ? drillLog() : "") + backupHTML();
      bindBackup(root); return;
    }
    var st = LEO.gamify.summarize(entries);
    h += '<div class="metrics"><div class="metric"><b>' + st.count + '</b><span>Pours logged</span></div><div class="metric"><b>' + Math.round(st.best) + '/100</b><span>Personal best · ' + esc(st.best_design) +
      '</span></div><div class="metric"><b>' + Math.round(st.last5_avg) + '/100</b><span>Last 5 pours (avg)' + (st.delta == null ? "" : " · " + (st.delta >= 0 ? "+" : "") + st.delta.toFixed(1) + " vs previous 5") + "</span></div></div>";
    if (st.weakest.length) h += '<p style="margin-top:.8rem"><b>Weakest lately:</b> ' + st.weakest.map(function (w) { return '<span class="badge" style="color:' + scoreColor(w[1]) + '">' + esc(ML[w[0]]) + " " + Math.round(w[1]) + "</span>"; }).join(" ") + "</p>";
    var designs = ["All designs"].concat(Array.from(new Set(entries.map(function (e) { return e.design; }).filter(Boolean))).sort());
    if (designs.indexOf(pickDesign) < 0) pickDesign = "All designs";
    h += '<div class="pills" role="group" aria-label="Design">' + designs.map(function (d) { return '<button data-d="' + esc(d) + '" aria-pressed="' + (d === pickDesign) + '">' + esc(d) + "</button>"; }).join("") + "</div>";
    var rows = entries.filter(function (e) { return pickDesign === "All designs" || e.design === pickDesign; });
    if (rows.length < 3) h += '<p class="small mute">Your trend lines appear from 3 pours on — ' + rows.length + " so far" + (pickDesign !== "All designs" ? " for this design" : "") + ".</p>";
    else {
      h += '<div class="card"><h3>Overall score</h3>' + chart(rows.map(function (e) { return { t: e.timestamp, v: e.overall, d: e.design }; }), "var(--chart1)", "Overall score over time") + "</div>";
      h += '<div class="pills" role="group" aria-label="Drill into a metric">' + LEO.D.metrics.map(function (m) { return '<button data-m="' + m + '" aria-pressed="' + (m === pickMetric) + '">' + ML[m] + "</button>"; }).join("") + "</div>";
      var mr = rows.filter(function (e) { return LEO.num(e[pickMetric]) !== null; });
      if (mr.length >= 3) h += '<div class="card"><h3>' + ML[pickMetric] + "</h3>" + chart(mr.map(function (e) { return { t: e.timestamp, v: e[pickMetric], d: e.design }; }), "var(--chart2)", ML[pickMetric] + " over time") + "</div>";
    }
    h += '<h3 style="margin-top:1.4rem">Your practice week</h3><button id="mkplan">Generate my 7-day plan from these pours</button><div id="plan"></div>';
    var saved = entries.slice().reverse().filter(function (e) { return e.photo; });
    h += '<h3 style="margin-top:1.4rem">Pour history</h3>';
    if (!saved.length) h += '<p class="small mute">Saved pours (with photos) appear here — hit Save pour in the Analyze tab after analyzing.</p>';
    else h += '<div class="gallery">' + saved.slice(0, galleryN).map(function (e) {
      var u = URL.createObjectURL(e.photo); urls.push(u);
      return '<figure><img src="' + u + '" alt="' + esc((e.design || "Pour") + ", " + Math.round(e.overall) + " out of 100") + '"><figcaption class="small"><b>' + esc(e.design || "—") + "</b> · " + Math.round(e.overall) + "/100" +
        (e.rating ? " · self-rated " + Math.round(e.rating) + "/10" : "") + "<br>" + LEO.fmtDate(e.timestamp, true) + '<br><button class="link" data-del="' + e.id + '">Remove</button></figcaption></figure>';
    }).join("") + "</div>" + (saved.length > galleryN ? '<p><button id="more">Show more (' + (saved.length - galleryN) + " older)</button></p>" : "");
    h += (LEO.drills.length ? drillLog() : "") + backupHTML();
    root.innerHTML = h;
    LEO.$$("[data-d]", root).forEach(function (b) { b.onclick = function () { pickDesign = b.dataset.d; render(root); }; });
    LEO.$$("[data-m]", root).forEach(function (b) { b.onclick = function () { pickMetric = b.dataset.m; render(root); }; });
    $("#mkplan", root).onclick = function () {
      plan = LEO.gamify.buildPlan(entries); $("#plan", root).innerHTML = planHTML(plan);
    };
    if (plan) $("#plan", root).innerHTML = planHTML(LEO.gamify.buildPlan(entries));
    var more = $("#more", root); if (more) more.onclick = function () { galleryN += 6; render(root); };
    LEO.$$("[data-del]", root).forEach(function (b) {
      b.onclick = function () {
        if (b.dataset.sure) LEO.store.deletePour(+b.dataset.del).then(function () { render(root); });
        else { b.dataset.sure = 1; b.textContent = "Remove for good"; }
      };
    });
    bindBackup(root);
  }
  function planHTML(p) {
    return p.map(function (d) {
      return '<details class="pane"><summary>Day ' + d.day + ": " + esc(d.name) + " · " + esc(d.label) + (d.current != null ? " — currently " + Math.round(d.current) + "/100" : "") + "</summary><p>" + esc(d.drill) + '</p><p class="small mute">Why: ' + esc(d.why) + "</p></details>";
    }).join("");
  }
  function drillLog() {
    var best = {}; LEO.drills.forEach(function (d) { if (d.fidelity > (best[d.design] == null ? -1 : best[d.design])) best[d.design] = d.fidelity; });
    return '<h3 style="margin-top:1.4rem">Drill log</h3><p class="small mute">Personal bests: ' + Object.keys(best).sort(function (a, b) { return best[b] - best[a]; }).map(function (k) { return "<b>" + esc(k) + "</b> " + Math.round(best[k]); }).join(" · ") +
      '</p><div class="tablewrap"><table><thead><tr><th>When</th><th>Design</th><th>Fidelity</th><th>Grade</th><th>Tempo</th></tr></thead><tbody>' +
      LEO.drills.slice().reverse().slice(0, 8).map(function (d) { return "<tr><td>" + LEO.fmtDate(d.timestamp) + "</td><td>" + esc(d.design) + "</td><td>" + Math.round(d.fidelity) + "</td><td>" + esc(d.grade || "—") + "</td><td>" + d.tempo + "×</td></tr>"; }).join("") + "</tbody></table></div>";
  }
  LEO.views.progress = { render: render, leave: function () { urls.forEach(function (u) { URL.revokeObjectURL(u); }); urls = []; } };
})();
