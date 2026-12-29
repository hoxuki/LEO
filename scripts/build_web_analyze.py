"""Build-time exports for web/analyze (the static Analyze module).

Writes, next to web/analyze/analyze.js:
  weights_grader.js / weights_segmenter.js / weights_inverse.js / weights_cal.js
      the three networks (op graph JSON + base64 of the fp16 .bin) and calibration.json as plain <script>-loadable
      files, so Analyze also runs from file:// (fetch() is blocked there). ~25 MB in all; loaded lazily, only when
      Analyze runs on a file:// page. Served pages fetch web/ml/*.json|bin directly and never load these.
  samples.js
      the four simulated sample cups (latte_coach/ui/assets/sample_*.jpg) as data: URIs, so they decode on file://
      without tainting the canvas.

    python scripts/build_web_analyze.py            # (re)build whatever is older than its source
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ML, OUT = ROOT / "web" / "ml", ROOT / "web" / "analyze"
ASSETS = ROOT / "latte_coach" / "ui" / "assets"
SAMPLES = {"Heart": "sample_heart.jpg", "Tulip": "sample_tulip.jpg", "Rosetta": "sample_rosetta.jpg", "Swan": "sample_swan.jpg"}


def _stale(out: Path, *srcs: Path) -> bool:
    return not out.exists() or any(s.stat().st_mtime > out.stat().st_mtime for s in srcs)


def build(force: bool = False) -> list:
    written = []
    for name in ("grader", "segmenter", "inverse"):
        j, b, out = ML / f"{name}.json", ML / f"{name}.bin", OUT / f"weights_{name}.js"
        if force or _stale(out, j, b):
            manifest = json.loads(j.read_text(encoding="utf8"))
            text = ("(window.LEO_WEIGHTS=window.LEO_WEIGHTS||{})[%s]={json:%s,b64:\"%s\"};\n"
                    % (json.dumps(name), json.dumps(manifest, separators=(",", ":")),
                       base64.b64encode(b.read_bytes()).decode("ascii")))
            out.write_text(text, encoding="utf8", newline="\n")
            written.append(out)
    cal, out = ML / "calibration.json", OUT / "weights_cal.js"
    if force or _stale(out, cal):
        out.write_text("(window.LEO_WEIGHTS=window.LEO_WEIGHTS||{}).cal=%s;\n"
                       % json.dumps(json.loads(cal.read_text(encoding="utf8")), separators=(",", ":")),
                       encoding="utf8", newline="\n")
        written.append(out)
    srcs = [ASSETS / f for f in SAMPLES.values()]
    out = OUT / "samples.js"
    if force or _stale(out, *srcs):
        uris = {k: "data:image/jpeg;base64," + base64.b64encode((ASSETS / f).read_bytes()).decode("ascii")
                for k, f in SAMPLES.items()}
        out.write_text("window.LEO_SAMPLES=%s;\n" % json.dumps(uris), encoding="utf8", newline="\n")
        written.append(out)
    return written


if __name__ == "__main__":
    for p in build(force="--force" in sys.argv):
        print("wrote", p.relative_to(ROOT), f"{p.stat().st_size / 1e6:.1f} MB")
