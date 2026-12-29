/* Journey: level + XP, streaks, badges (earned, then the three closest) and the Path to the Lion. */
(function () {
  "use strict";
  var LEO = window.LEO, $ = LEO.$, esc = LEO.esc;
  var GUIDE = [
    ["Analyze", "Photograph your latte top-down and upload it (or snap it). LEO scores it on eight criteria, names the pattern, gives you one fix, and reverse-engineers the pour into steps you can rehearse. Hit Save pour to log it — that's how you earn XP."],
    ["Rehearse", "Rehearse a design dry: pour it in the simulator, hold the phone like the cup and trace the ghost spout like a rhythm game, or drill the rosetta wiggle against a metronome. Logged drills earn XP and keep the streak alive without spending milk."],
    ["Library", "Step-by-step guides from the Monk's Head to the Lion, distilled from published pro guides."],
    ["Journey", "Earn XP for every saved pour (better pours earn more) and every drill, keep the streak alive, collect badges, and climb the Path to the Lion."],
    ["Progress", "Your journal: trends per metric and design, personal bests, the photo gallery of every saved pour, and a 7-day practice plan built from your weakest metrics."],
    ["Video", "Film a pour and get it back with a coaching HUD burned in."],
    ["Live", "The same HUD in real time over your camera, while you pour."]
  ];
  function guide(open) {
    return '<details class="pane"' + (open ? " open" : "") + "><summary>🧭 New here? The 60-second tour</summary><p><b>The loop is simple:</b> pour a latte → grade it → save it → rehearse what was weakest → pour again.</p>" +
      GUIDE.map(function (g) { return "<p><b>" + g[0] + "</b> — " + esc(g[1]) + "</p>"; }).join("") + '<p class="small mute">Tip: add your barista name from the profile button at the top so pours are yours.</p></details>';
  }
  function bcard(b, got, note) {
    return '<div class="bcard' + (got ? "" : " locked") + '"><div class="e" aria-hidden="true">' + b.emoji + "</div><b>" + esc(b.name) + "</b><small>" + esc(b.hint) + (note && !got ? " · <b>" + note + "</b>" : "") + "</small></div>";
  }
  function pathLine(i, s) {
    var icon = s.done ? "✅" : s.active ? "▶️" : "🔒", cls = s.done ? "done" : s.active ? "active" : "lock";
    return '<li class="' + cls + '"><span aria-hidden="true">' + icon + "</span><span>" + s.emoji + " <b>Step " + i + " — " + esc(s.title) + "</b>: " + esc(s.brief) + "</span></li>";
  }
  function render(root) {
    var snap = LEO.snapshot(), s = snap.summary, lvl = s.level, fresh = s.pours + s.drills === 0, h = "";
    h += "<h2>Journey</h2>";
    if (fresh) h += '<div class="card soft"><p><b>Your journey starts with one cup.</b></p><p>Grade a latte and press Save pour, or rehearse a route dry — both earn XP, start a streak and unlock badges.</p><button class="primary" data-go="rehearse">Rehearse a route dry</button></div>' + guide(true);
    else h += LEO.nextUpHTML();
    h += '<div class="level"><div class="lion" aria-hidden="true">🦁</div><h2>Level ' + lvl.number + " · " + esc(lvl.name) + "</h2></div>";
    var pct = Math.round(LEO.clamp(lvl.progress, 0, 1) * 100);
    h += '<div class="bar xpbar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="' + pct + '" aria-label="Progress to the next level"><i style="width:' + pct + '%"></i></div>';
    h += '<p class="mute" style="text-align:center">' + (lvl.next_at != null ? s.xp + " XP · " + (lvl.next_at - s.xp) + " XP to Level " + (lvl.number + 1) + " — " + esc(lvl.next_name) : s.xp + " XP · the mane is yours. 🦁") + "</p>";
    var cur = s.streaks.current, best = s.streaks.best;
    h += '<p class="small mute" style="text-align:center">' + (cur ? "🔥 " + cur + "-day streak · best " + best : "🔥 Log a pour or drill today to start a streak") + " · 🎖️ " + s.badges.length + "/" + s.badges_total + " badges · " +
      s.pours + " pour" + (s.pours !== 1 ? "s" : "") + " · " + s.drills + " drill" + (s.drills !== 1 ? "s" : "") + "</p>";
    // badges: earned first, then the three closest
    var earnedIds = s.badges.map(function (b) { return b.id; }), all = LEO.D.gamify.badges;
    var earned = all.filter(function (b) { return earnedIds.indexOf(b.id) >= 0; }), locked = all.filter(function (b) { return earnedIds.indexOf(b.id) < 0; });
    var prog = function (b) { return LEO.gamify.badgeProgress(b.id, s, snap.entries, snap.drills); };
    var ranked = locked.slice().sort(function (a, b) { return prog(b)[0] - prog(a)[0]; }), near = ranked.slice(0, 3), rest = ranked.slice(3);
    h += '<h3 style="margin-top:1.2rem">Badges</h3>';
    if (earned.length) h += '<div class="badges">' + earned.map(function (b) { return bcard(b, true); }).join("") + "</div>";
    if (near.length) h += '<p class="small mute" style="margin:.8rem 0 .3rem">' + (earned.length ? "Closest to unlocking" : "Your first badges") + '</p><div class="badges">' + near.map(function (b) { return bcard(b, false, prog(b)[1]); }).join("") + "</div>";
    if (rest.length) h += '<details class="pane" style="margin-top:.8rem"><summary>All ' + s.badges_total + ' badges</summary><div class="badges">' + rest.map(function (b) { return bcard(b, false, prog(b)[1]); }).join("") + "</div></details>";
    // the path
    var P = s.path, active = P.findIndex(function (p) { return p.active; }); if (active < 0) active = P.length;
    var shown = [], hidden = [];
    P.forEach(function (p, i) { (p.done || i <= active + 2 ? shown : hidden).push(i); });
    h += '<h3 style="margin-top:1.4rem">The Path to the Lion</h3><p class="small mute">Master each design to advance. The path ends where the app got its name.</p><ul class="path">' + shown.map(function (i) { return pathLine(i + 1, P[i]); }).join("") + "</ul>";
    if (hidden.length) h += '<details class="pane"><summary>The rest of the path (' + hidden.length + ' steps)</summary><ul class="path">' + hidden.map(function (i) { return pathLine(i + 1, P[i]); }).join("") + "</ul></details>";
    if (!fresh) h += guide(false);
    root.innerHTML = h;
  }
  LEO.views.journey = { render: render };
})();
