"""Time LEO web's photo analysis stage by stage: the served app, headless Chromium, the real Web Worker.

    python scripts/bench_web_analyze.py --save before.json
    python scripts/bench_web_analyze.py --against before.json

Laptops change speed with power and heat: time both versions in one sitting (--web <old checkout>/web).

Photos: the four sample cups plus up to 9 real pours from data/pours (when present). One untimed warm-up pass, then
--rounds passes over all photos; each photo keeps its median. Close other programs first: a busy CPU doubles the numbers.
"""
from __future__ import annotations

import argparse
import base64
import functools
import http.server
import json
import statistics as st
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("segmenter", "cv_segment", "grade", "inverse", "reverse", "view", "total")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a, **k):
        pass


def photos() -> dict:
    files = sorted((ROOT / "latte_coach" / "ui" / "assets").glob("sample_*.jpg"))
    files += sorted((ROOT / "data" / "pours" / "images").glob("*.jpg"))[::33][:9]
    return {f.stem: "data:image/jpeg;base64," + base64.b64encode(f.read_bytes()).decode() for f in files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--web", default=str(ROOT / "web"), help="another build of web/ to time, e.g. from a git worktree")
    ap.add_argument("--save")
    ap.add_argument("--against")
    a = ap.parse_args()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=a.web))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    imgs = photos()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page()
        pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html#library")
        pg.wait_for_function("window.__leoReady === true")
        res = pg.evaluate("""async ([imgs, rounds]) => {
            const eng = await LeoAnalyze.engine(), runs = {}, reads = {};
            const px = {};
            for (const k in imgs) px[k] = (await LeoAnalyze.decode(imgs[k])).img;
            for (let r = -1; r < rounds; r++) for (const k in px) {
                const b = await eng.analyse(px[k], { gate: false });
                if (r >= 0) (runs[k] = runs[k] || []).push(b.timing);
                const q = b.results, f = (b.recipe || {}).fit || {};
                reads[k] = [q.pattern_identified || q.error || null, q.overall == null ? null : +q.overall.toFixed(2), f.iou == null ? null : +f.iou.toFixed(4)];
            }
            return { mode: eng.mode, runs, reads };
        }""", [imgs, a.rounds])
        browser.close()
    srv.shutdown()
    med = {k: {s: 1000 * st.median(t.get(s, 0) for t in ts) for s in STAGES} for k, ts in res["runs"].items()}
    mean = {s: st.mean(m[s] for m in med.values()) for s in STAGES}
    out = {"mode": res["mode"], "photos": len(med), "mean_ms": mean, "per_photo_ms": med, "reads": res["reads"]}
    if a.save:
        Path(a.save).write_text(json.dumps(out, indent=1), encoding="utf-8")
    old = json.loads(Path(a.against).read_text(encoding="utf-8")) if a.against else None
    print(f"{len(med)} photos, {a.rounds} rounds, engine: {res['mode']}")
    for s in STAGES:
        line = f"  {s:<11}{mean[s]:8.0f} ms"
        if old:
            line += f"   was {old['mean_ms'][s]:6.0f} ms   {old['mean_ms'][s] / max(mean[s], 0.5):.1f}x"
        print(line)
    print(f"  slowest photo {max(m['total'] for m in med.values()):.0f} ms")
    if old:
        diff = {k: (old["reads"].get(k), v) for k, v in out["reads"].items() if old["reads"].get(k) != v}
        print("  results identical (pattern, overall score, fit)" if not diff else f"  results differ: {diff}")


if __name__ == "__main__":
    main()
