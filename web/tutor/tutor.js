// LEO Pour Tutor (streamlit components v2): the Library's gallery of
// illustrated cups, or one design's step-by-step tutor. Python hands over
// everything as data (SVGs included); stepping never reruns the app.
// Triggers back to Python: open(key), close(true), rehearse(key).

const memory = {};          // design key -> the page last shown (survives reruns)
let lastKey = null;

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

window.LeoTutor = function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const host = parentElement.querySelector(".pt-host");
  if (!host || !data) return;
  host.dataset.theme = data.theme || "light";
  if (host.__stop) host.__stop();
  host.__stop = null;
  if (data.mode === "tutor") tutor(host, data, setTriggerValue);
  else gallery(host, data, setTriggerValue);
  return () => { if (host.__stop) host.__stop(); };
}

// ── gallery ──────────────────────────────────────────────────────────────
function gallery(host, data, trigger) {
  lastKey = null;
  host.innerHTML = `<div class="pt-gallery">${(data.groups || []).map((g) => `
    <section class="pt-group" aria-label="${esc(g.level)} designs">
      <header><h3>${esc(g.level)}</h3><span>${esc(g.blurb)}</span></header>
      <div class="pt-grid">${g.items.map((it) => `
        <button type="button" class="pt-card" data-key="${esc(it.key)}"
                aria-label="${esc(it.name)}: open the step-by-step tutor">
          <span class="pt-thumb">${it.svg}</span><span class="pt-name">${esc(it.name)}</span>
        </button>`).join("")}</div>
    </section>`).join("")}</div>`;
  host.querySelector(".pt-gallery").addEventListener("click", (e) => {
    const card = e.target.closest(".pt-card");
    if (card) trigger("open", card.dataset.key);
  });
}

// ── tutor ────────────────────────────────────────────────────────────────
function tutor(host, t, trigger) {
  const n = t.steps.length, last = n + 1;               // pages: 0 overview, 1..n steps, n+1 finish
  const fresh = lastKey !== t.key;
  lastKey = t.key;
  let page = Math.min(memory[t.key] || 0, last), timer = null;
  host.innerHTML = `
    <article class="pt-tutor" aria-label="${esc(t.title)}: step-by-step tutor">
      <div class="pt-top">
        <button type="button" class="pt-back">← All designs</button>
        <span class="pt-level">${esc(t.level)}</span>
      </div>
      <ol class="pt-progress">${Array.from({ length: last + 1 }, (_, i) => `
        <li><button type="button" data-i="${i}" aria-label="${esc(i === 0 ? "Overview"
          : i === last ? "Finish" : `Step ${i}: ${t.steps[i - 1].title}`)}"></button></li>`).join("")}</ol>
      <div class="pt-stage">
        <figure class="pt-figure"><div class="pt-cup"></div><figcaption></figcaption></figure>
        <div class="pt-panel" aria-live="polite"></div>
      </div>
      <nav class="pt-nav" aria-label="Tutor steps">
        <button type="button" class="pt-prev">‹ Back</button>
        <button type="button" class="pt-play" aria-pressed="false">▶ Play</button>
        <button type="button" class="pt-next pt-primary">Next ›</button>
      </nav>
    </article>`;
  const $ = (s) => host.querySelector(s);
  const cup = $(".pt-cup"), cap = $("figcaption"), panel = $(".pt-panel");
  const prev = $(".pt-prev"), next = $(".pt-next"), play = $(".pt-play");
  const bars = [...host.querySelectorAll(".pt-progress button")];

  function overview() {
    return `<p class="pt-eyebrow">Pour tutor</p>
      <h2>${esc(t.title)}</h2>
      <p class="pt-lead">${esc(t.summary)}</p>
      <ul class="pt-meta"><li>⏱ ~${t.seconds} s pour</li><li>${n} steps</li>
        ${t.uses.length ? `<li>${t.uses.map(esc).join(" · ")}</li>` : ""}</ul>
      ${t.more ? `<details><summary>Why this works</summary><p>${esc(t.more)}</p></details>` : ""}
      <p class="pt-hint">Each step shows the cup as you see it, once that step is poured. The
        dark line is the spout's path: a ring is where to drop, the arrow is the way to move.</p>`;
  }
  function step(i) {
    const s = t.steps[i - 1];
    return `<p class="pt-eyebrow">Step ${i} of ${n}</p>
      <h2>${esc(s.title)}</h2>
      <p class="pt-lead">${esc(s.tip)}</p>
      <ul class="pt-chips">${s.chips.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>
      <p class="pt-how">${esc(s.how)}</p>
      ${s.then ? `<p class="pt-then">${esc(s.then)}</p>` : ""}
      ${s.why ? `<p class="pt-why"><b>Why:</b> ${esc(s.why)}</p>` : ""}`;
  }
  function finish() {
    const src = t.sources.length ? `<p class="pt-sources">${esc(t.sources_label)}: ${t.sources.map((x) =>
      x.url ? `<a href="${esc(x.url)}" target="_blank" rel="noopener">${esc(x.site)}</a>` : esc(x.site)).join(", ")}</p>` : "";
    return `<p class="pt-eyebrow">Finished</p>
      <h2>That's the ${esc(t.title)}</h2>
      ${t.key_variable ? `<p class="pt-key"><b>The one thing that matters</b>${esc(t.key_variable)}</p>` : ""}
      ${t.mistakes.length ? `<h3>Common mistakes</h3><ul class="pt-mistakes">${t.mistakes.map((m) => `<li>${esc(m)}</li>`).join("")}</ul>` : ""}
      <div class="pt-actions">
        <button type="button" class="pt-rehearse pt-primary">Rehearse it on your phone</button>
        <button type="button" class="pt-restart">Start over</button>
      </div>
      ${t.guide.length ? `<details><summary>The whole guide in words</summary><ul class="pt-guide">${t.guide.map((m) => `<li>${esc(m)}</li>`).join("")}</ul></details>` : ""}
      ${t.reasoning.length ? `<details><summary>How the pros think about this pour</summary><ul>${t.reasoning.map((m) => `<li>${esc(m)}</li>`).join("")}</ul></details>` : ""}
      ${src}`;
  }

  function show(i, user) {
    if (user) stopPlay();
    page = Math.max(0, Math.min(i, last));
    memory[t.key] = page;
    cup.innerHTML = page >= 1 && page <= n ? t.steps[page - 1].svg : t.final;
    const guest = t.turned ? ", the way your guest sees it" : "";
    cap.textContent = page === 0 ? `What you'll pour${guest}` : page === last
      ? `The finished cup${guest}, poured by LEO's simulator` : `The cup after step ${page}, as you see it`;
    panel.innerHTML = page === 0 ? overview() : page === last ? finish() : step(page);
    bars.forEach((b, k) => {
      b.parentElement.className = k < page ? "done" : k === page ? "now" : "";
      b.setAttribute("aria-current", k === page ? "step" : "false");
    });
    prev.disabled = page === 0;
    next.hidden = page === last;
    next.textContent = page === 0 ? "Start ›" : page === n ? "Finish ›" : "Next ›";
    play.hidden = page === last;
    const re = panel.querySelector(".pt-rehearse");
    if (re) re.onclick = () => trigger("rehearse", t.key);
    const rs = panel.querySelector(".pt-restart");
    if (rs) rs.onclick = () => show(1, true);
  }
  function stopPlay() {
    clearInterval(timer);
    timer = null;
    play.textContent = "▶ Play";
    play.setAttribute("aria-pressed", "false");
  }
  play.onclick = () => {
    if (timer) return stopPlay();
    if (page >= n) show(0);
    play.textContent = "❚❚ Pause";
    play.setAttribute("aria-pressed", "true");
    show(page + 1);
    timer = setInterval(() => (page >= last - 1 ? (show(last), stopPlay()) : show(page + 1)), 2400);
  };
  prev.onclick = () => show(page - 1, true);
  next.onclick = () => show(page + 1, true);
  $(".pt-back").onclick = () => trigger("close", true);
  bars.forEach((b) => { b.onclick = () => show(+b.dataset.i, true); });
  $(".pt-tutor").addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { show(page + 1, true); e.preventDefault(); }
    if (e.key === "ArrowLeft") { show(page - 1, true); e.preventDefault(); }
  });
  let x0 = null;                                        // swipe the cup to step
  const fig = $(".pt-figure");
  fig.addEventListener("pointerdown", (e) => { x0 = e.clientX; });
  fig.addEventListener("pointerup", (e) => {
    if (x0 !== null && Math.abs(e.clientX - x0) > 40) show(page + (e.clientX < x0 ? 1 : -1), true);
    x0 = null;
  });
  host.__stop = stopPlay;
  show(page);
  if (fresh) host.scrollIntoView({ block: "start", behavior: reduced() ? "auto" : "smooth" });
}
;
