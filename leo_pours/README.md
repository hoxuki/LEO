# LEO Pours

A latte-art pouring simulator that runs entirely in your browser. Plain HTML, CSS and JavaScript: no frameworks, no CDNs, no web fonts, nothing to install.

## Run it

- Double-click `index.html`. It works straight from disk.
- Or serve the folder: `python -m http.server` in `leo_pours/`, then open the address it prints. Over http(s) the app is installable (a PWA) and works offline after the first load.
- Any static host works: copy the folder to GitHub Pages, Netlify, an S3 bucket.

## Play

- **Free pour**: pick any design and follow the gold dot. It pours the route with you, waits when you fall behind, and tells you what comes next. Watch shows LEO pouring it first. Score compares your cup to LEO's: the shape, wherever it sits in the cup, and the lines between the leaves. Untick Guide to pour whatever you like.
- **Learn**: Monk's Head, then Heart, then Tulip. Each step has a card; Show me pours that step live, Try it lets you pour. A lesson unlocks after a 50% score on the one before (or use Skip ahead).
- Fast wiggles are slowed to a pace a mouse or a finger can follow (a barista's wrist does 3 or 4 swings a second), with wider swings.
- The cup fills as you pour and no foam floats until it is about half full. Pour past the brim and it spills over the rim and costs points when scored.

Controls: mouse hold = pour low, Shift or right button = high, wheel = flow; touch one finger = low, a second finger = high; pen pressure = height (harder = lower); Space pours at the pointer, arrows move it, 1 to 0 set the flow.

## How the milk works

`foam.js` treats the surface as a thin sheet of liquid seen from above, and works out how it moves many times a second:

- **Low**, the milk floats. Every drop takes up room, so it pushes everything around it outward, and the stream shoves the surface away from the jug. That shove is what folds a side-to-side swing into leaves. Held still, foam pools under the spout and softens the shove, so the milk blooms round.
- **High**, the stream dives. It pulls the surface under and draws it along in a thin line: the final cut.
- White foam is thick: it holds its shape and moves as one piece, while thin coffee swirls. The crema's pattern is carried along with the current, so you can see it flow.
- Each time you set the jug down, the splash brings up a little coffee first. That is the brown line between a tulip's layers.

The app measures the device when it opens and uses the finest grid that still runs smoothly (192, 256 or 384 cells across the cup). Drawing uses WebGL2, with a plain fallback where there is none or it is too slow (no graphics chip).

The routes come from LEO's library. For seven designs, where to pour and for how long was tuned for this simulator (`TUNED` in `latte_coach/guides/__init__.py`).

## Rebuild

`foam.js`, `routes.js`, the icons and the wordmark are generated:

    PYTHONUTF8=1 python scripts/build_leo_pours.py

(needs numpy, OpenCV and Pillow to build; the app needs nothing). `foam.js` is a byte copy of `latte_coach/ui/touch_trainer/foam.js`; edit it there. `index.html`, `app.css`, `app.js`, `manifest.webmanifest` and `sw.js` are hand-written. After changing any app file, bump `VERSION` in `sw.js` so installed copies refresh.
