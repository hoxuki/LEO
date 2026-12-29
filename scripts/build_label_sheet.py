"""Build the page on which the owner checks the labels of the openly licensed photos, and merge the answers back.

    python -I scripts/build_label_sheet.py                          # write data/open_photos/label_sheet.html
    python -I scripts/build_label_sheet.py --apply <answers.json>   # merge the saved answers into open_photos.csv

The page opens straight from disk and makes no network requests. Only --apply sets checked=1. Titles and author names
come from the internet: everything that reaches the page is HTML-escaped, and only http(s) addresses become links.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "latte_coach" / "model" / "benchmarks" / "open_photos.csv"
OUT = ROOT / "data" / "open_photos"
PAGE, REJECTED = OUT / "label_sheet.html", OUT / "rejected.csv"

FAMILIES = ["Heart", "Tulip", "Rosetta", "Swan", "Monk's Head", "Other"]
ORDER = ["Swan", "Rosetta", "Tulip", "Heart", "Monk's Head", "Other"]
WINGS = {0: "No side leaves", 1: "On one side", 2: "On both sides"}
VIEWS = {"top": "Straight down", "oblique": "At an angle", "side": "From the side"}
POINTS = ["base_x", "base_y", "tip_x", "tip_y", "head_x", "head_y", "wing_x", "wing_y"]
BOOLS = ["ambiguous", "leave_out", "marks_wrong"]

STYLE = """
:root{color-scheme:light dark;--line:#8886;--accent:#1a7f37}
body{font:17px/1.45 system-ui,sans-serif;margin:0}
header{position:sticky;top:0;z-index:1;background:Canvas;border-bottom:1px solid var(--line);padding:.6rem 1rem;
 display:flex;gap:1rem;align-items:center;flex-wrap:wrap}
header p{margin:0;flex:1 1 30rem}
#count{font-weight:700;white-space:nowrap}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(34rem,100%),1fr));gap:1rem;padding:1rem}
article{border:2px solid var(--line);border-radius:.6rem;padding:.8rem}
article.done{border-color:var(--accent)}
h2{font-size:1.05rem;margin:0 0 .5rem}
.pic{position:relative;overflow:hidden;margin:0 auto}
.pic img{position:absolute;max-width:none}
.pic svg{position:absolute;inset:0;width:100%;height:100%}
.credit{font-size:.85rem;overflow-wrap:anywhere}
.fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.5rem .8rem;margin:.6rem 0}
.fields label{display:block}
.fields select,.fields input[type=number]{display:block;width:100%;box-sizing:border-box;font:inherit;padding:.25rem}
.fields .tick{grid-column:1/-1}
small{display:block;opacity:.75}
button{font:inherit;padding:.45rem 1rem;cursor:pointer}
.ok{width:100%}
article.done .ok{background:var(--accent);color:#fff;border:0;border-radius:.3rem}
:focus-visible{outline:3px solid Highlight;outline-offset:2px}
#warn{color:#c22;font-weight:700}
"""

SCRIPT = """
const KEY = 'leo-open-photo-answers', cards = [...document.querySelectorAll('article')];
const warn = () => document.getElementById('warn').hidden = false;
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { warn(); }
const hints = {Rosetta: 'leaf rows on one side', Tulip: 'tiers, counting the heart on top', Swan: 'leaves in the wing',
  Heart: 'a heart is 1', "Monk's Head": "a monk's head is 1", Other: 'put 1 if there is nothing to count'};
const field = (card, name) => card.querySelector('[name=' + name + ']');
function read(card) {
  const a = {};
  for (const el of card.querySelectorAll('[name]'))
    a[el.name] = el.type === 'checkbox' ? el.checked : el.type === 'number' || el.name === 'wings' ? Number(el.value) : el.value;
  return a;
}
function paint(card) {
  const done = card.dataset.id in saved || card.dataset.checked === '1';
  card.classList.toggle('done', done);
  card.querySelector('.ok').textContent = done ? 'Checked' : 'Looks right';
  card.querySelector('.hint').textContent = hints[field(card, 'family').value];
  document.getElementById('count').textContent =
    document.querySelectorAll('article.done').length + ' of ' + cards.length + ' checked';
}
function keep(card) {
  if (!field(card, 'count').checkValidity()) { field(card, 'count').reportValidity(); return; }
  saved[card.dataset.id] = read(card);
  try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) { warn(); }
  paint(card);
}
for (const card of cards) {
  for (const [name, value] of Object.entries(saved[card.dataset.id] || {})) {
    const el = field(card, name);
    if (el) el[el.type === 'checkbox' ? 'checked' : 'value'] = value;
  }
  card.addEventListener('change', () => keep(card));
  card.querySelector('.ok').addEventListener('click', () => keep(card));
  paint(card);
}
document.getElementById('save').addEventListener('click', () => {
  const out = {};
  for (const card of cards) if (card.dataset.id in saved) out[card.dataset.id] = saved[card.dataset.id];
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
  link.download = 'label_answers.json';
  link.click();
});
"""


def read_csv(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def link(url: str, label: str) -> str:
    if not re.match(r"https?://", url or ""):
        return esc(label)
    return f'<a href="{esc(url)}" target="_blank" rel="noreferrer">{esc(label)}</a>'


def options(choices: dict, current) -> str:
    return "".join(f'<option value="{esc(k)}"{" selected" if str(k) == str(current) else ""}>{esc(v)}</option>'
                   for k, v in choices.items())


def overlay(r: dict, W: int, H: int, size: float) -> str:
    """The design points, drawn in photo pixels. ``size`` is the longer side of the shown area."""
    def pt(name):
        return (float(r[name + "_x"]) * W, float(r[name + "_y"]) * H) if r[name + "_x"] else None

    base, tip, head, wing = pt("base"), pt("tip"), pt("head"), pt("wing")
    if not base:
        return ""
    s, out = size / 100, []

    def dot(p, colour, label):
        out.append(f'<circle cx="{p[0]:.0f}" cy="{p[1]:.0f}" r="{1.3 * s:.1f}" fill="{colour}" stroke="#000" '
                   f'stroke-width="{.3 * s:.1f}"/><text x="{p[0] + 2 * s:.0f}" y="{p[1] + s:.0f}" font-size="{4 * s:.0f}" '
                   f'fill="#fff" stroke="#000" stroke-width="{.8 * s:.1f}" paint-order="stroke">{label}</text>')

    if tip:
        dx, dy = tip[0] - base[0], tip[1] - base[1]
        n = (dx * dx + dy * dy) ** .5 or 1
        ux, uy = dx / n * 4 * s, dy / n * 4 * s
        head_path = f"M{tip[0] - ux - uy * .6:.0f} {tip[1] - uy + ux * .6:.0f}L{tip[0]:.0f} {tip[1]:.0f}" \
                    f"L{tip[0] - ux + uy * .6:.0f} {tip[1] - uy - ux * .6:.0f}"
        d = f"M{base[0]:.0f} {base[1]:.0f}L{tip[0]:.0f} {tip[1]:.0f}{head_path}"
        out += [f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w * s:.1f}" stroke-linecap="round"/>'
                for c, w in (("#000", 1.3), ("#3f6", .6))]
        dot(base, "#f3c", "start")
    else:
        for p, colour, label in ((base, "#f3c", "base"), (head, "#3f6", "head"), (wing, "#3cf", "wing")):
            if p:
                dot(p, colour, label)
    return "".join(out)


def card(r: dict) -> str:
    i = r["id"]
    if not re.fullmatch(r"[0-9a-f]{12}", i):
        raise SystemExit(f"bad id in {CSV.name}: {i!r}")
    photo = next(iter(sorted((OUT / "raw").glob(i + ".*"))), None)
    img = cv2.imread(str(photo)) if photo else None
    if img is None:
        raise SystemExit(f"photo {i} is missing from {OUT / 'raw'}; run scripts/fetch_open_photos.py")
    H, W = img.shape[:2]
    x0, y0, x1, y1 = map(float, (r["crop"] or "0 0 1 1").split())
    w, h = (x1 - x0) * W, (y1 - y0) * H
    what = {"Rosetta": "a rosetta, with an arrow up the leaf", "Swan": "a swan, with its base, head and wing marked"}
    alt = f"Latte art photo {i}: {what.get(r['family'], 'labelled ' + r['family'])}"
    marks = overlay(r, W, H, max(w, h))
    wrong = ('<label class="tick"><input type="checkbox" name="marks_wrong"> The arrow or marks are in the wrong place'
             "</label>" if marks else "")
    ticked = " checked" if r["ambiguous"] == "1" else ""
    title = re.sub(r"^File:", "", r["title"])
    return f"""<article data-id="{i}" data-checked="{esc(r['checked'])}" aria-labelledby="h{i}">
<h2 id="h{i}">{esc(r['family'])}: {esc(r['subtype'])}</h2>
<div class="pic" style="aspect-ratio:{w:.0f}/{h:.0f};max-width:min(100%,{50 * w / h:.1f}vh)">
<img src="raw/{photo.name}" alt="{esc(alt)}" style="width:{W / w:.3%};left:{-x0 * W / w:.3%};top:{-y0 * H / h:.3%}">
<svg viewBox="{x0 * W:.0f} {y0 * H:.0f} {w:.0f} {h:.0f}" aria-hidden="true">{marks}</svg></div>
<p class="credit">Photo: {link(r['page'], title)} by {esc(r['author'])}, {link(r['licence_url'], r['licence'])}.
{link(r['page'], 'Source page')}</p>
<div class="fields">
<label>Design<select name="family">{options({f: f for f in FAMILIES}, r['family'])}</select></label>
<label>How many<input type="number" name="count" min="1" max="30" step="1" required value="{esc(r['count'])}">
<small class="hint"></small></label>
<label>Leaves poured down the sides<select name="wings">{options(WINGS, r['wings'])}</select></label>
<label>Camera angle<select name="view">{options(VIEWS, r['view'])}</select></label>
<label class="tick"><input type="checkbox" name="ambiguous"{ticked}> Hard to say which design it is</label>
{wrong}
<label class="tick"><input type="checkbox" name="leave_out"> Leave this photo out</label>
</div>
<button type="button" class="ok">Looks right</button>
</article>"""


def build() -> str:
    rows = sorted(read_csv(CSV), key=lambda r: ORDER.index(r["family"]))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Check the latte art labels</title><style>{STYLE}</style></head><body>
<header><p>For each photo, press <b>Looks right</b> or fix what is wrong: these answers are how we find out whether LEO
reads real pours correctly. When you are done, press Save and send the file back.</p>
<span id="count" role="status"></span><button type="button" id="save">Save my answers</button>
<span id="warn" hidden>This browser will not remember your answers: press Save before closing.</span></header>
<main>{"".join(card(r) for r in rows)}</main>
<script>{SCRIPT}</script></body></html>
"""


def check(answers, known: set, left_out: set) -> None:
    """Refuse the whole file at the first thing that is not exactly what the page saves."""
    def bad(msg):
        raise SystemExit(f"answers refused, nothing was written: {msg}")

    if not isinstance(answers, dict):
        bad("the file is not a set of answers")
    allowed = {"family": FAMILIES, "wings": list(WINGS), "view": list(VIEWS), "count": range(1, 31),
               **{k: [False, True] for k in BOOLS}}
    for i, a in answers.items():
        if i not in known and not (i in left_out and isinstance(a, dict) and a.get("leave_out") is True):
            bad(f"unknown photo id {i!r}")
        if not isinstance(a, dict):
            bad(f"{i}: not a set of fields")
        for k, v in a.items():
            if k not in allowed:
                bad(f"{i}: unknown field {k!r}")
            kind = bool if k in BOOLS else int if k in ("count", "wings") else str
            if type(v) is not kind or v not in allowed[k]:
                bad(f"{i}: impossible value for {k}: {v!r}")


def apply(path: Path) -> None:
    try:
        answers = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read the answers: {exc}")
    rows = read_csv(CSV)
    rejected = read_csv(REJECTED) if REJECTED.exists() else []
    check(answers, {r["id"] for r in rows}, {r["id"] for r in rejected})
    kept, out, changed = [], [], 0
    for r in rows:
        a = answers.get(r["id"])
        if a is None:
            kept.append(r)
            continue
        if a.get("leave_out"):
            out.append({"id": r["id"], "reason": "left out by the owner"})
            continue
        before = dict(r)
        notes = []
        if a.get("family", r["family"]) != r["family"]:
            notes.append(f"owner changed the design from {r['family']}")
            r.update(subtype=a["family"].lower(), head="", **dict.fromkeys(POINTS, ""))
        if a.get("marks_wrong"):
            notes.append("owner: the design points were wrong")
            r.update(dict.fromkeys(POINTS, ""))
        for k in ("family", "count", "wings", "view"):
            if k in a:
                r[k] = str(a[k])
        if "ambiguous" in a:
            r["ambiguous"] = str(int(a["ambiguous"]))
        changed += r != before
        r["note"] = "; ".join(x for x in [r["note"], *notes] if x)
        r["checked"] = "1"
        kept.append(r)
    if out:
        with open(REJECTED, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, ["id", "reason"], lineterminator="\n")
            w.writeheader()
            w.writerows(rejected + out)
    tmp = CSV.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(kept)
    tmp.replace(CSV)
    print(f"{len(answers)} answers: {changed} photos changed, {len(out)} left out, "
          f"{sum(r['checked'] == '1' for r in kept)} of {len(kept)} now checked")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", type=Path, metavar="ANSWERS.JSON")
    a = ap.parse_args()
    if a.apply:
        apply(a.apply)
    PAGE.write_text(build(), encoding="utf-8", newline="\n")
    print(f"wrote {PAGE}")


if __name__ == "__main__":
    sys.exit(main())
