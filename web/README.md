# LEO web

The latte-art coach as a static web app: plain HTML, CSS and JavaScript. No frameworks, no CDNs, no web fonts, no npm, no server. All data stays on the device: the journal (pours with photos, drills) is in IndexedDB, small preferences in localStorage.

## Run it

- Double-click `index.html`. It works straight from disk (data ships as `.js` files, so nothing needs `fetch`). On a fresh clone, Analyze and the Video final-frame grade also need `python scripts/build_web_analyze.py` run once first; served over http they do not.
- Or serve the folder: `python -m http.server` in `web/`, open the printed address. Over http(s) the app is an installable, offline PWA (manifest + `sw.js`). The first visit caches the app, about 4 MB; the networks (18 MB) are cached the first time Analyze runs, so Analyze works offline after one use.
- Any static host works. GitHub Pages: `.github/workflows/ci.yml` runs the tests on every push and, on `main`, publishes `web/` once they pass. The publish step is skipped until you enable Pages (Settings, Pages, Source: GitHub Actions).

## Rebuild the data

Python is needed at build time only, with Playwright and its Chromium: the pictures of the cups are poured on the practice simulator, which is JavaScript.

    PYTHONUTF8=1 python scripts/build_web.py            # everything (about a minute: the pour tutor is simulated per design)
    PYTHONUTF8=1 python scripts/build_web.py --no-mark  # keep the existing LEO wordmark
    PYTHONUTF8=1 python scripts/build_web.py --quick    # only files under web/ or leo_pours/ changed: a few seconds, no pictures

It exports `data/core.js` (designs, aliases, search text, gamify constants, principles, practice-plan drills), `data/routes.js` (every design's route, as the trainer wants it), `data/thumbs.js`, one `data/tutor/<design>.js` per design (the step-by-step cups, poured on the practice simulator), copies the shared assets, the trainer (`trainer/`), the pour tutor component (`tutor/`) and LEO Pours (`leo_pours/`), makes the "LEO" foam wordmark the way `scripts/build_leo_pours.py` makes "LEO Pours", writes `data/modules.js` (optional modules such as `analyze/analyze.js`, listed only if present) and generates `sw.js` (cache version = hash of every file). Re-run it after changing any file in `web/` so installed copies refresh.

Hand-written: `index.html`, `app.css`, `manifest.webmanifest`, `js/*.js`. Generated: `data/`, `assets/`, `leo_pours/`, `trainer/`, `tutor/`, `sw.js`. In `ml/` the `.json` and `.bin` files are generated (`scripts/export_web_models.py`); in `analyze/`, `samples.js` and `weights_*.js` are (`scripts/build_web_analyze.py`; the weights are a gitignored copy for opening the app from disk). `video/` is hand-written.

## What is in this build

| Section | State |
|---|---|
| Header, streak/XP chip (once something is logged), profile popover, light/dark (system, with a manual override), hash routing, bottom tab bar on phones / top tabs on desktop, toasts, "next up" cards | done |
| First-visit pitch screen (a tulip being poured, "Try it on a sample cup") | done |
| Rehearse: route picker, tempo, cup size, count-in, hold orientation, tilt, route preview with steps, drill log | done |
| Rehearse, Free pour | done: `leo_pours/` in an iframe, design preselected with `?design=`; a one-off route (from Analyze) is handed over by `postMessage` |
| Rehearse, Trace on the phone and Wiggle lab | done: `trainer/index.html` in an iframe, driven through its Streamlit protocol from `js/rehearse.js`; the trace is scored by `js/drill.js` |
| Library: gallery, Pour Tutor, search, principles, milk prep | done, composing new routes is limited (below) |
| Journey: levels, badges, streaks, Path to the Lion; Progress: stats, SVG trend charts, 7-day plan, photo gallery, drill log | done |
| Journal backup: export / import one JSON file (photos inline); the Streamlit CSV backup also imports | done |
| Analyze: sample cups, upload / camera, the is-it-a-latte check, scores, the recovered pour, hand-off to Rehearse; the crema check (the espresso before the pour) | done: `analyze/`, with the networks in `ml/` run in a Web Worker |
| Video (coaching HUD, report, annotated clip), Live (the HUD over the camera), Rehearse's Live camera and Upload a clip drills | done: `video/` |
| PWA | done |

### Ported from Python, and how faithfully

- `js/gamify.js` is a faithful port of `latte_coach/gamify.py` (XP, levels, streaks, all 17 badges, the Path) and of `journal.summarize / weakest_metrics / build_plan`. Python's round-half-even is reproduced. The constants are exported from the Python module itself. A test compares it with Python on fixed histories.
- `js/drill.js` ports `SpoutTrainer.replay_touch`: forced step/progress replay, ghost position by arc length, fidelity, lifted-fraction scoring of stop/lift steps, the tracked cap, hold drift, time-weighted overall, tip list. A test checks that the overall and every per-step fidelity equal the Python replay of the same trace. Simplified: wiggle rate/rhythm/leaves come from the trainer's own detector instead of `oscillation.analyze_oscillation`, so the wiggle amplitude and drift-speed notes are not produced. Not ported: the simulated-cup picture and its photo grade.
- Library search follows `tutorials.search_tutorials` and `resolve_design`, including the composite check and the honest "Couldn't compose" refusal. Composing a new route needs RouteNet and the primitive grammar, which stay in Python: in the web build a composite name ("winged phoenix") shows the closest library design, a name with grammar words but no design shows the recipe as text, and a name with no pour vocabulary is refused.
- Tutor pictures, steps and sources are exported from `latte_coach/ui/tutor.py`; the component is `latte_coach/ui/pour_tutor/tutor.js` copied and wrapped as a classic script.

## Analyze contract

`analyze/analyze.js` exposes `window.LeoAnalyze.mount(containerEl, {sample, onSave(entry), onRehearse(routeSteps, title, jet), onNav(section)})`. `onSave` takes `{overall, pattern/design, rating?, photo (Blob or data URL), timestamp?, contrast, definition, symmetry, centering, coverage, texture, sheen, crema}` (engine keys such as `contrast_score` and `surface_coverage` also work), saves it, awards XP and returns a promise. `onRehearse` opens Rehearse with that route (Free pour and the trace trainer both take it).

## Layout

    index.html  app.css  manifest.webmanifest  sw.js(generated)
    js/        util store gamify shell drill rehearse library journey progress analyze main
    data/      generated .js data (LEO_DATA, LEO_ROUTES, LEO_THUMBS, tutor/<design>.js)
    assets/    icons, wordmark, the first screen's animation, sample cups
    ml/        the three networks and the JavaScript that runs them
    analyze/   photo grading, pour reverse-engineering and the crema check
    video/     Video, Live and the camera drills
    leo_pours/ trainer/ tutor/   copies made by the build
