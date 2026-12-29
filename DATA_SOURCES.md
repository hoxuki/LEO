# Training Data Sources

The shipped checkpoint (`latte_coach/model/weights/latte_net.pt`) is trained
from three streams. The images themselves are **not** redistributed in this
repository — only the trained weights. Everything below is rebuildable from
scratch with two commands (see README → *Training your own model*).

## 1. Open datasets (fetched by `scripts/fetch_datasets.py`)

| Source | Author | License | Classes used |
|---|---|---|---|
| [kerembuekrue/LatteArtClassifier](https://github.com/kerembuekrue/LatteArtClassifier) | Kerem Bükrü | MIT | Heart, Tulip, Rosetta, Swan |
| [mong-head/classification_latte_art](https://github.com/mong-head/classification_latte_art) | Yujin Bae | MIT | Heart, Tulip, Rosetta + `wrong_art/` → **Failed** |

Pattern class labels come from the datasets' folder structure (the numeric
folders in the first repo were mapped by visual inspection: 0=Heart,
1=Tulip, 2=Rosetta, 3=Swan — both sets were web-scraped by their authors,
so expect some label noise). Metric scores are weak-labelled by this repo's
CV engine (`latte_coach.model.bootstrap`), which also gates out ungradable
images (blur / no detectable cup) and drops byte-identical duplicates.

The optional `--scrape` mode pulls extra images from web image search;
those are unlicensed web images for personal model-training use only and
are kept outside `data/raw` until reviewed by hand.

## 2. Synthetic pours (`latte_coach.model.synthetic`)

Procedurally rendered top-down pours for **all seven classes** — including
Monk's Head, Other, and Failed, which the open datasets barely cover. The
generator controls the foam mask exactly, so metric labels are computed by
the CV engine's own scoring formulas **with ground-truth masks** (no
segmentation error): a quality knob degrades centering, symmetry, edge
definition, contrast, texture (bubbles), sheen, and crema evenness the way
real mistakes do, and the labels track it exactly.

## 3. Your own pours (`data/journal/`)

The Python package's local store (`latte_coach/store.py`) keeps a pour's
photo, design label, self-rating and scores in `data/journal/`. An earlier
version of the app wrote it; the web app keeps pours in the browser and does
not write there. `latte_coach.model.retrain` folds such a journal in
(oversampled 3× against weak labels) and promotes the new checkpoint only
if validation improves.

## 4. Physics-simulated pours (`latte_coach.model.synthetic --physics`)

The procedural set draws what a pour looks like; the physics set **pours
it**. Each sample plays a real route — the hand-tuned Spout Trainer
choreography or the pros' corpus guide for that design — through the
surface-flow model in `latte_coach/pour_sim.py` (foam injection at a low
spout, radial outflow that pushes the previous tier away, drag under a
moving stream, levelling drift, diffusion; semi-Lagrangian advection on a
192×192 grid, ~0.4 s per pour) and photographs the result: crema colour and
mottle, foam whiteness, cup size and position, vignette, a mild
rotation/perspective, sensor noise, soft focus and JPEG artefacts are all
randomised.

What varies is what a barista varies. A quality knob narrows or widens the
pour parameters around the route's own numbers: flow ×0.6–1.4, stop/lift
timing ×0.5–1.5, flow bleeding through the stops 0–0.3, tempo 0.8–1.2,
wiggle amplitude, oscillation count and rate jitter (uneven swings), an
off-centre offset, a slow drift and hand wander. Class mapping:

| Class | Routes poured |
|---|---|
| Heart, Tulip, Rosetta, Swan, Monk's Head | the library route and the corpus guide of that design |
| Other | every other design with a route (Bear, Rabbit, Double Rosetta, Winged Tulip, Phoenix, Peacock, Cat, Owl, Slosetta, Wave Tulip, …; Wave Heart and Stacked Hearts at half weight because they pour almost like a Heart and a Tulip) |
| Failed | any route **poured badly**: flow bleeding 0.5–1.0 through every stop, flow ×0.3 or ×2.0, spout heights swapped on some steps, a wandering hand |

Labels are the same exact metric labels as the procedural set — the CV
engine's own formulas on the simulator's foam mask, placed on the photo
with the cup geometry — plus two **physics labels** every row carries and
the network now learns (regression outputs 10 and 11):

- `elements` — distinct pouring elements that survive in the cup: flood +
  pushed drops for a tulip, oscillations (leaf pairs) for a rosetta, 1 for
  a heart or a monk's head, 3 for a swan, one per pouring step otherwise.
  Bleeding ≥ 0.5 or a flooding flow merges the stack into one; a step
  poured at the wrong height loses its element. Normalised as elements/8,
  clipped.
- `cut_quality` — 1 − bleed: how cleanly the flow was cut between elements.

Rows from the real and procedural sets have no physics labels; the
training loss masks those two targets per row, so they train the nine
outputs they do have. At inference the physics-aware head reports
`elements` and `cut_quality`, `HybridCoach` passes them through, and the
reverse-engineer uses them — on real photos only after the recalibration
described under *Perception and reverse engineering* (the raw count reads
low on real cups, and "flow bled between elements" now needs a cut
quality below 0.4). The shipped 9-output checkpoint still loads (the head
is sized from the checkpoint).

Generated set: **1120 samples, 160 per class across all seven classes**
(`--per-class 160 --seed 7`, 522 s on a laptop CPU, ~0.47 s per pour
including the photo and its labels).

Known limits of the set (from an adversarial review of the images against
their labels):

- **Rosetta leaves do not render.** The wiggle's lateral swings are a few
  grid cells wide at 192×192 and the semi-Lagrangian advection smooths
  them, so a simulated rosetta is an elongated teardrop with a stem. The
  class is still distinctive, but its `elements` label (leaf pairs, 9–21,
  saturating at 8) sits over a blob rather than countable leaves. Tulip
  tiers, the swan's wing/neck/head and the monk's head do render.
- The photo grader rejects ~30% of the physics images as blurry (the same
  rate as the procedural set), so those rows train the network only.
- The CV engine's own coverage/symmetry measured on the rendered photo
  differ from the exact labels by roughly +9/−14 points systematically
  (mask threshold vs render transfer); the labels are the simulator's
  ground truth and are used as is.
- Some "Failed" rows are a bled or overflowed Heart route that still
  reads as a good heart: a little label noise against the Heart class.

## 5. Seam-model route pours (`python -m latte_coach.model.synthetic --routes 6000`)

The inverse-pour set (`data/synthetic_routes`, not committed). Every
sample is a route POURED through `latte_coach/model/seam_sim.py` — the
surface-flow model plus one advected field, the foam's injection time,
which says which pour element every patch of foam came from. The render
presses a crema seam wherever foam of two elements touches, as dark as the
cut between them was clean (a bled stop leaves none), so tulip tiers and
rosetta leaves come out as separate crescents instead of one blob.
Acceptance, measured before generating: 67% of parametric tulips (2–9
tiers, n = 73) render as many visible tiers as the route poured (the
single-field model: about 1%), and rosettas show separated leaves by eye.
Extra cost: one more remap and blur per frame (a pour takes 0.5–0.9 s at
192 cells).

- **Families**, 1000 samples each: Heart (plain and ripple), Tulip (2–9
  tiers, 0–2 wings), Rosetta (4–16 leaf rows, 0–2 wings, optional heart
  cap), Swan (3–9 wing leaf rows, one or two wings), Monk's Head, and
  Other (library and corpus routes of 14 non-canonical designs). About
  20% of canonical samples pour a library/corpus route of that family
  (Winged Tulip, Stacked Hearts, Wave Tulip, Slosetta, Wave Heart).
- **Decorrelated nuisance variables.** Total milk (flow scale 0.6–1.4),
  the seconds spent on the drops (3.5–7.5 s for ALL the tulip's drops
  together), the design's extent along the cup and the wiggle amplitude
  are drawn independently of the count, so foam area and extent cannot
  stand in for a count (the physics set allowed that shortcut). Cup tilt
  and levelling (start 10–30°, level at 50–95% of the pour), tempo, stop
  timing, bleed, hand wander and drift vary as in the physics set; the
  photo is taken from any side (a uniform 0–360° turn) plus the physics
  set's camera, crema, foam and noise randomisation.
- **Labels** (`labels.csv` in the standard layout plus the new
  `ROUTE_COLUMNS` of `dataset.py`: `family`, `count_intended`,
  `count_visible`, `wings`, `axis_x`, `axis_y`): the count the route
  poured and the count still visible (elements covering ≥ 0.3% of the
  cup, a swing ≥ 0.15%, merged across a bled stop), the design axis in the
  photo (base → cap), plus `masks/` (exact 0/1/2 masks), `elems/` (element
  id maps) and `routes/` (the route as `spout.route_json`, the per-element
  layout along the axis, and every pour parameter). Counts are classes
  1–16: the old `ELEMENTS_SCALE = 8` clip does not apply.
- A second, separately seeded set of 900 (`data/synthetic_routes_seg`)
  supplies seam-model content to the segmenter's scenes, so the inverse
  network never sees a route photo the segmenter trained on.

The fluid-current sets (local only, not committed, regenerable): after
the surface current (`latte_coach/fluid.py`) replaced the instantaneous
drag, the inverse net and the grader were retrained on re-poured data.

- `data/synthetic_routes_fluid` — 6000 route pours for the inverse net:
  `python -m latte_coach.model.synthetic --routes 6000 --seed 11 --workers 12 --out data/synthetic_routes_fluid`
  (then `python -m latte_coach.model.inverse --prepare --root data/synthetic_routes_fluid`
  and `--train --root data/synthetic_routes_fluid`; the old net is kept as
  `inverse_net_v1.pt`).
- `data/synthetic_physics_fluid` — 1120 physics-poured cups for the grader:
  `python -m latte_coach.model.synthetic --physics --out data/synthetic_physics_fluid --per-class 160 --seed 7`,
  then `train.py` as in section 4 with `--data data/pours data/synthetic data/synthetic_physics_fluid`
  and `--init` the previous `latte_net.pt` (kept as `latte_net_v3.pt`).

## 6. Segmentation scenes (`python -m latte_coach.model.segdata --n 4000`)

`data/seg_synth` (not committed): 4000 composite 224 px scenes for the
learned segmenter. The liquid (crema + foam with EXACT masks) comes from
the procedural generator (35%), the physics generator (30%) and the
seam-model route pours of section 5 (35%) — both older generators gained a
`masks=` hook that returns their exact masks without changing a byte of
their images, rows or random streams (checked against the committed
generators, every class). Around it, `segdata.py` draws the places real
latte photos are taken: wood, beans, marble, granite, checked cloth, drip
trays, gradients and corners cut from real pour photos (never from the
benchmark photos), white/dark/coloured saucers, the cup rim with lighting,
a specular arc and the pale inner-wall crescent, handles, spoons, hands
over the rim, a lighter crema halo, stock-photo bands, letterbox bars,
oblique views, colour casts, blur, noise and JPEG. Label 0 is everything
that is not the liquid surface (rim, saucer, table, hands).

## 7. The real benchmark (`latte_coach/model/benchmarks/`)

Built before anything new was trained, and the only place real-photo
claims are scored (`python -m latte_coach.model.benchmark`):

- `real_pours.csv` — 90 real pours labelled by eye: family, tier / leaf
  count (tulip tiers incl. the heart cap; rosetta leaf rows on one side;
  swan wing leaf rows), wings, head, pull-through, view, an `ambiguous`
  flag (tulip-vs-rosetta calls) and the image's md5. 69 are the
  pool-split-2 held-out pours no shipped network trained on; 21 more
  tulips and rosettas from the training split carry counts (no network
  ever trained on a real count). Two eye calls disagree with the dataset
  label (a "Failed" that is a clear heart; a "Tulip" that is a rosetta).
  Its last column, `layers`, holds a tulip's tiers as the app counts them
  since 2026-12-29: the base and every drop on it that crema separates
  from the next. (The older column counted the ripples inside a tier too.)
  17 of the 30 were counted without LEO's answer in view.
- `design_points.csv` — where each of the 89 hearts, tulips, rosettas and
  swans lies: its base and tip (a swan's base, head and wing tip), placed
  by eye as fractions of the photo. It tells whether a re-pour points the
  right way, which an overlap cannot: two round shapes overlap well at any
  angle. The hearts and tulips were added on 2026-12-29, before LEO's
  answers for them were seen.
- The eyes in this section were an AI model's, looking at each photo; no
  barista has checked them yet.
- `real_masks.json` + `scripts/build_benchmark_masks.py` — 30 hand-guided
  3-class masks (8 hearts, 8 tulips, 8 rosettas, 6 swans; beans, saucers,
  marble, hands, drip trays, oblique shots), written to
  `data/benchmark/masks/`. Per photo the annotator traced the liquid's
  ellipse on a grid, snapped it to the crema/rim edge where that helped,
  tuned a foam threshold on a whiteness channel and forced polygons where
  needed, reviewing every mask on an overlay. Neither the CV grader nor any
  network produced them.
- `elements_calibration.json`, `count_policy.json` — what the benchmark
  decided (section *Perception and reverse engineering* below).

Every count number is reported beside the best constant (the median of
the scored set): a count source that does not beat it on MAE is shown to
the user as a range, never as an exact "N-tier" claim.

## 8. Competition-style set (LOCAL ONLY, `scripts/build_champion_set.py`)

250 images scraped with `ddgs` for queries such as "world latte art
championship", "WBC latte art", "free pour latte art competition",
"winged tulip latte art top down" and "swan rosetta latte art",
de-duplicated with a 64-bit perceptual hash against each other and
against every image in `data/pours`, then reviewed by hand: 48 single
cups kept and labelled (23 tulips, mostly winged; 10 swans; 5 rosettas;
10 free-pour animals and etched pieces beyond the pour grammar) in
`data/scraped/champion/labels.csv`. **These images are copyrighted.** They
live under the git-ignored `data/`, are used only for the separate
"champion" evaluation column, and are never trained into any weights —
the shipped segmenter and inverse network are trained on generated data
only.

## 9. Openly licensed photos (`latte_coach/model/benchmarks/open_photos.csv`)

Real cups to **measure** on: the older sets hold few rosettas and swans,
with repeats. No network trains on these photos. The sizes and marks of the
re-pour were set partly on them, so for the re-pour they are practice
photos, not a test.

- **Policy:** CC0, public domain and CC BY only. CC BY-SA is left out for
  now, as are NC and ND.
- **Source:** Wikimedia Commons categories. The downloader also asks
  Openverse, which has contributed no photo so far.
- **What is kept:** 120 of 213 downloads (a free-poured design that can be
  read; one photo per cup where a repeat was spotted): 48 Tulip, 40
  Rosetta, 24 Heart, 3 Swan, 5 Other, no Monk's Head. Licences: 62 CC BY
  2.0, 43 CC0, 8 public domain, 5 CC BY 4.0, 2 CC BY 3.0. The Coffee Fest
  competition shots show similar designs in matching cups, so a few may be
  the same pour twice.
- **Labels:** drafts, read by eye by an AI model, with the conventions of
  section 7 plus design points (rosetta base and tip; swan base, head and
  wing) as fractions of the photo. A row counts as checked (`checked` = 1)
  only after the owner's answers are applied; until then do not quote a
  score on it as verified.
- **Not in the repo:** the photos stay in `data/open_photos/` (gitignored).
  The CSV holds labels, md5 and credits.
- **Credits:** `title`, `author`, `licence`, `licence_url` and `page` in
  the CSV. CC BY requires that credit wherever a photo is shown.

```
python -I scripts/fetch_open_photos.py          # download what is new
python -I scripts/build_label_sheet.py          # data/open_photos/label_sheet.html
python -I scripts/build_label_sheet.py --apply label_answers.json
```

A fresh download is not guaranteed to be identical: the categories change,
and photos originally 960 px wide or narrower are now fetched at 500 px (or
skipped), so their id and md5 will differ from a row made from the full
original. Keep the local folder; each row's `page` leads to its source.

## 10. Espresso photos (`latte_coach/model/benchmarks/espresso_photos.csv`)

What the web app's **crema check** (`crema` in `web/analyze/pipeline.js`,
2026-12-30) was set and tried on: 164 photos of one cup of coffee, from
Wikimedia Commons and Openverse (mostly Flickr), under the same licence
policy as section 9. No network was trained for it: the shipped segmenter
finds the coffee, then a few limits on its colour decide.

- **Labels** (`crema`): by eye, by an AI model, before any answer of the
  check on that photo was seen. No barista has checked them. *good*;
  *pale* (blond); *broken* (dark coffee shows, or only a thin film);
  *none*; *milk* (a milk drink); *unusable* (side view, cut off).
- **Two batches** (`batch`): the limits were set on batch 1. Batch 2 was
  downloaded afterwards to try them on photos they had not seen.

What it says, in a browser ("retake" = LEO can't read this photo):

| Photos | Batch 1 (limits set on it) | Batch 2, first try |
|---|---|---|
| good | 33: 27 pour, 5 retake, 1 pale | 14: 10 pour, 3 retake, 1 milk |
| pale | 9: 6 pale, 2 pour, 1 milk | 2: 1 pale, 1 milk |
| broken | 6: 4 swirl, 1 pale, 1 pour | 7: 4 pour, 2 retake, 1 swirl |
| none | 9: 5 none, 3 retake, 1 pour | 15: 6 none, 6 retake, 3 swirl |
| milk | 25: 15 milk, 4 retake, 3 pale, 3 pour | 12: 10 milk, 1 pale, 1 pour |
| unusable | 27: 24 retake, 2 milk, 1 pale | 5: 4 retake, 1 pour |

After that first try two limits moved: black coffee under a soft light is
dark grey, not black, and 6% of bare coffee is now enough for "swirl" (it
was 8%). That turned one *broken* into swirl and one *none* into none, so
batch 2 is no longer an unseen test. Any later change needs new photos.

What to expect from it:

- No good espresso was told to swirl or to pull another, and one of the 24
  without crema was told to pour.
- It misses thin crema: 4 of the 13 broken ones are still told to pour. A
  thin brown film has the colour of crema.
- A bright reflection can read as milk, and black tea as crema.
- Colours are taken as the browser shows them, with the photo's own colour
  profile applied. OpenCV ignores that profile, so set limits in the
  browser, not in Python.

The photos are not in the repo (`data/espresso_photos/`, gitignored). Each
row has the credit, the page and the file's address; saved under its `file`
name in `data/espresso_photos/raw/`, the photos are used by the test "on
real espressos the crema check …", which prints this table with today's
limits.

## Baseline v1 (2026-07-03) — superseded

271 weak-labelled samples (Heart 76 · Rosetta 89 · Tulip 98 · Swan 8),
EfficientNet-B0, 96.4% val pattern accuracy. Swan under-represented; no
Monk's Head / Other / Failed data; scores distilled from the CV engine only.

## Baseline v2 (2026-08-31)

- **Real**: 311 weak-labelled samples after quality gates
  (Heart 71 · Rosetta 89 · Tulip 98 · Swan 50 · Failed 3)
- **Synthetic**: 1050 samples, 150 per class across all seven classes,
  exact score labels
- EfficientNet-B0, 12 epochs (2 frozen), 80/20 split, best-val checkpoint
- **Validation: 97.8% pattern accuracy over all seven classes, 9.1 pts
  score MAE** (v1 on the same split: 38.8% — it never saw Monk's Head,
  Other, Failed, or synthetic imagery). Promotion gate: candidate val_loss
  0.132 vs v1's 1.805.

To reproduce:

```bash
python scripts/fetch_datasets.py --bootstrap
python -m latte_coach.model.synthetic --out data/synthetic --per-class 150 --seed 42
python -m latte_coach.model.train --data data/pours data/synthetic --epochs 12 --freeze-epochs 2
```

## Baseline v3 (2026-09-21, physics-aware)

Adds the physics-simulated set (section 4) and the two physics outputs;
warm-started from v2 so the real-pour features it already had are kept.

- **Real**: the same 311 weak-labelled pours as v2
- **Synthetic**: the same 1050 procedural pours as v2
- **Physics**: 1120 simulated pours, 160 per class, exact score labels +
  `elements` + `cut_quality`
- EfficientNet-B0, 11 regression outputs, `--init` from v2, 8 epochs (2
  with the backbone frozen), best-val checkpoint (epoch 5)
- Split: `--pool-split 2` — pours + synthetic are split exactly as v2 split
  them, so v2's held-out images stay held out, and the physics set is split
  on its own. Every number below is on images neither model trained on.

| held-out set | v2 (shipped before) | v3 (shipped now) |
|---|---|---|
| real pours (69) — pattern accuracy | 92.8% | 91.3% (one more Heart→Rosetta) |
| procedural synthetic (204) | 99.5% | 99.5% |
| physics-simulated (224) | 39.7% | 92.0% |
| all (497) | 71.6% | 95.0% |
| score MAE, 9 shared outputs | 11.0 pts | 7.6 pts |
| physics MAE (elements/8, cut quality) | — | 11.0 pts |
| validation loss | 1.270 | 0.172 |

Two cold-start runs (ImageNet weights, all three roots pooled, 10 and 12
epochs, the second with the real pours shown 3× per epoch) reached 96% and
94% overall but lost 7–10 points on real pours; the warm start kept them.

To reproduce:

```bash
python -m latte_coach.model.synthetic --physics --out data/synthetic_physics --per-class 160 --seed 7
python -m latte_coach.model.train --data data/pours data/synthetic data/synthetic_physics --epochs 8 --freeze-epochs 2 --batch-size 16 --pool-split 2 --init latte_coach/model/weights/latte_net_v2.pt --checkpoint latte_coach/model/weights/candidate.pt
```

Promote by copying `candidate.pt` over `latte_net.pt` (the app loads either
head width). The previous weights are kept locally as `latte_net_v2.pt`;
that file is not in git — `.gitignore` ignores `latte_coach/model/weights/*`
and un-ignores the four shipped checkpoints by name (`latte_net.pt`,
`route_net.pt`, `foam_seg.pt`, `inverse_net.pt`), so candidates and
`latte_net_v2.pt` stay local — and on a fresh clone you warm-start from the
shipped `latte_net.pt` instead.

## Perception and reverse engineering (2026-09-27)

`latte_net.pt` is **not** retrained this round (it stays v3; on the
pool-split-2 held-out set it still reads 91.3% real-pour accuracy and 7.6
pts score MAE, re-measured). Two new, separate models sit beside it, and
v3's physics outputs are recalibrated for real photos.

### Learned foam segmenter (`weights/foam_seg.pt`, 7.5 MB fp16)

EfficientNet-B0 `features[:8]` (initialised from v3's backbone) + a light
FPN decoder, 3 classes (outside / crema / foam), 192 px, flip TTA. Trained
6 epochs on the 4000 scenes of section 6 (17 min at 8 threads; held-out
synthetic foam IoU 0.768), on generated data only.

| on the 30 hand-drawn real masks | CV grader (Hough + Otsu) | learned segmenter |
|---|---|---|
| cup IoU | 0.721 | **0.898** |
| foam IoU | 0.578 | **0.725** |
| mean | 0.639 | **0.812** |

Accepted: it beats the CV mask on the metric of record. On all 311 real
pours the share of implausible masks (foam coverage > 0.75 or > 60% of the
rim ring called foam) drops from 52% to 0%; median foam coverage from
0.67 to 0.30. ~0.1 s per photo at 2 threads.

### v3's physics outputs on real photos (`calibration.py`)

- **"Flow bled"** now needs cut quality < 0.4 (was 0.6): v3 put 48% of
  real pours below 0.6 (71% of the benchmark's crisp tulips and rosettas)
  and 5% below 0.4.
- **Element count**, per NN class, leave-one-out on the benchmark (exact /
  within one / MAE):

| real benchmark | shipped count | v3 raw | best constant | recalibrated v3 (LOO) |
|---|---|---|---|---|
| tulips (30, eye mean 5.1) | 10% / 27% / 2.30 | 3% / 23% / 2.23 | 23% / 90% / 0.93 | **33% / 87% / 0.87** |
| rosettas (29, eye mean 10.3) | 0% / 0% / 6.69 | 0% / 0% / 6.86 | **21% / 55% / 1.38** | 14% / 48% / 1.59 |
| swans (15, eye mean 4.5) | 13% / 13% / 2.47 | 13% / 20% / 2.27 | **47% / 87% / 0.73** | 7% / 73% / 1.27 |

  Only the tulip map beats the constant (r = 0.32 between v3's output and
  the eye count); rosettas and swans fall back to the constant and are
  shown as a range (8–13 leaf rows, 3–6 wing leaves).
  These tulip labels count ripples. Against the `layers` of section 7
  (mean 4.0) the refitted map only ties with the constant 4 (MAE 0.60
  each).

### The inverse-pour network (`weights/inverse_net.pt`, 3.1 MB fp16)

A 1.6 M-parameter CNN on the segmenter's rectified crema/foam
probabilities + a grey thumbnail (112 px): family, visible and poured
count (classes 1–16), wings, design axis and 16 element slots. Trained 36
epochs (12 min at 8 threads) on section 5 with the segmenter run on the
simulated PHOTOS (70%) or exact masks (30%), mask noise and rotation /
mirror augmentation. Held-out simulated pours (15%, split by id hash; the
checkpoint was chosen on this split's loss, so these are mildly
optimistic):

| held-out simulated (visible count) | inverse net | 6-scalar area/extent shortcut | constant |
|---|---|---|---|
| family accuracy (872 pours) | 96.9% | — | — |
| tulips (158, all ≥ 2 visible) | **47.5% / 86% / 0.68** | 27.2% / 57% / 1.56 | 19.0% / 61% / 1.49 |
| rosettas (153) | **36.6% / 73% / 1.17** | 28.8% / 54% / 2.10 | 7.8% / 22% / 2.77 |
| swans (154) | **44.8% / 78% / 0.82** | 37.0% / 68% / 1.02 | 15.6% / 57% / 1.62 |

The net beats the shortcut by 20 points on tulips (the bar was 15); on
rosettas and swans by 8. Rebuilding a route from its output gives the
right primitive sequence 85% of the time; the re-poured route's IoU with
the exact foam (median) is 0.67 heart, 0.74 monk's head, 0.41 tulip,
0.23 rosetta, 0.27 swan.

On REAL photos it does not pass the promotion gate, so it is not folded
into LatteNet and does not set the count or the family: family accuracy 43% on the
held-out real pours (v3: 91%); counts 17% / 77% / 1.07 on tulips (constant
0.93), 7% / 17% / 3.24 on rosettas (it sees ~5 leaf rows where eyes count
~10), 33% / 87% / 0.80 on swans (constant 0.73). On the local competition
set its tulip count is 57% / 91% / 0.52 against that set's own median
(52% / 87% / 0.65) and v3 raw (13% / 70% / 1.35).

Until December 2026 the app laid its route out on this network's design
axis and element slots. Neither held up on real photos. Poured against the
hand-drawn foam of 8 cups each, a route at the slots was no better than the
design's plain template (median IoU gain -0.013 heart, +0.004 tulip, 0.000
rosetta), so the slots were never presented as measured. And about half of
the hearts and tulips LEO showed pointed clearly the wrong way (by eye, 6
of 14 and 13 of 26). The app now measures direction and outline in the
foam itself (below). What is left of the network: it names a design the
grader could not, and an "Other" above 90% declines the re-pour.

**Model-only numbers are not the app's numbers.** The held-out table above
is the network alone, on simulated cups. The whole app reads such cups much
worse (151 fresh ones, September: the design named right on 20%), because
LatteNet, which does the naming, takes more than half of these renders for
failed pours. On real photos LatteNet is the better reader.

### Names, counts and the re-pour (2026-12-29)

`web/analyze/reverse.js` names, counts and explains; `web/analyze/redraw.js`
pours the cup again, on `foam.js`, the simulator people practise on. The
re-pour is JavaScript only.

- **Name:** v3's pattern call for the five canonical designs; "Other" gets a
  custom-design text (never a Monk's Head).
- **What a tier is,** in the app, the Library's names and the benchmark's
  `layers`: the base and every drop on it that crema separates from the
  next. The corpus Tulip pours four, and the Library calls it the 4-Tier
  Tulip. Ripples inside a tier do not count.
- **Count:** a range for every design of more than one element. A tulip LEO
  could pour again gets the tiers read in the photo, one either way. Any
  other cup gets the usual number (`count_policy.json`): tulips 4 (3-5),
  rosettas 10 leaf rows (8-13), swans 4 wing leaves (3-6). An exact count
  may be claimed only for a source whose real MAE is below 0.9x the
  constant's AND that holds up on other cups: none, today.
- **Declined outright:** a pattern call below 60% confidence, or an inverse
  "Other" above 90%.
- **Not a latte at all:** before grading, the learned segmenter must find a
  cup with foam on at least 3% of it (every one of 104 real pours: cup
  found, foam ≥ 8%; a page of text, a screenshot of the app and a noise
  JPEG: no cup; a black coffee: 0% foam). Otherwise the app asks for a
  retake.

How a cup is poured again:

1. **Where it lies.** A heart, a tulip and a rosetta mirror about a line,
   and the stripes beside that line meet on it in V's. `stem` tries every
   3° and 37 positions, keeps the line with the best mirror image and
   V's, and the V's say which end is the point. A swan (`swans`) may stand
   upright or as turned by the curve of its stripes, head left or right:
   each is poured once and the best match goes on.
2. **What to aim at.** The filled outline's ends, width and milk. For a
   tulip, its tiers: the white bands on both sides of the line (`layers`).
   For a heart, whether it is rippled or plain white (`rippled`).
3. **The pour.** Each design has a recipe with a few free numbers (seconds,
   places, width of the swing). Pour it, compare the outlines, correct:
   three rounds on 96 cells. The shown cup is poured on 192. Flow, height
   and seconds stay suggestions: a photo does not show them.
4. **The check** (`MARKS`). The filled outlines must overlap, and the
   stripes must run the same way (-1 to 1): 0.6 and 0.4 for hearts and
   tulips, 0.5 and 0.4 for rosettas and swans. A Monk's Head has no stripes
   (outline 0.75), nor has a plain white heart (outline 0.8).

The recipes and the marks were set on 335 practice photos that are not in
the benchmark: 220 from `data/pours` and the 115 hearts, tulips, rosettas
and swans of section 9.

| the benchmark, given the right name | heart (15) | tulip (30) | rosetta (29) | swan (15) |
|---|---|---|---|---|
| re-pour shown | 12 | 30 | 26 | 10 |
| outlines overlap (median) | 0.80 | 0.83 | 0.81 | 0.70 |
| direction, median error | 2° | 2° | 2° | 6° |
| direction within 20° | 14 | 30 | 29 | 12 |
| stripes the same way (median, -1 to 1) | +0.66 | +0.72 | +0.71 | +0.56 |
| shown and looks like the photo, by eye | 11 | 30 | 26 (two roughly) | 9 |
| shown before (December 2026) | 14 | 26 | 21 | 5 |

`benchmark --drawings` ran twice on this method. In between, the last drop
of a tulip and a rosetta grew and the final cut now starts inside it (and
deeper inside a heart), because practice photos showed an open V where the
small heart belongs. The first run had shown 13 / 30 / 25 / 10. The heart
that dropped out is a near miss (overlap 0.78); the marks stayed as they
were.

| tulip tiers, 30 real photos | exact | within one | MAE |
|---|---|---|---|
| read in the photo | 23 | 29 | 0.27 |
| always 4 | 18 | 27 | 0.60 |

(LatteNet's refitted count: MAE 0.60, the inverse net's: 1.07. On the 17
tulips counted without LEO's answer in view: 14 and 16. On the
23 tulips of section 8, whose labels count ripples too, the photo reading
is no better than a constant: MAE 0.83 against 0.65. So the app shows a
range.)

**With LEO naming the design itself:**

| | cups | right re-pour shown | a wrong design's shown | none |
|---|---|---|---|---|
| benchmark pours kept out of training | 68 | 54 | 2 | 12 |
| openly licensed photos, cropped to the cup | 115 | 52 | 16 | 47 |

The name decides this. LatteNet names 63 of the 68 right, but only 67 of the
115 (hearts 15 of 24, tulips 34 of 48, rosettas 16 of 40); most often it
calls a design a tulip that is not one.

**The check trusts the name.** Given a wrong one on purpose, benchmark cups
still pass often: all 30 tulips as rosettas, 25 of 29 rosettas as tulips,
24 tulips and 10 rosettas as hearts. Nor does the better match settle it:
poured both ways, 216 practice tulips and rosettas could not be told apart
(AUC 0.55). A better name needs a better grader.

Time on a Core 7 laptop in Chromium, 13 photos: the score after 0.4 s, the
re-pour after 1.5 s (slowest 2.3 s). The older re-pour took 0.6 s in all.

To reproduce (no network weights needed besides the shipped
`latte_net.pt` for the segmenter's initialisation):

```bash
python -m latte_coach.model.synthetic --routes 900 --seed 23 --out data/synthetic_routes_seg --workers 12
python -m latte_coach.model.synthetic --routes 6000 --seed 11 --workers 12
python -m latte_coach.model.segdata --out data/seg_synth --n 4000 --workers 8
OMP_NUM_THREADS=8 python -m latte_coach.model.segmenter --train --data data/seg_synth --epochs 6
OMP_NUM_THREADS=8 python -m latte_coach.model.inverse --prepare --seg latte_coach/model/weights/foam_seg_candidate.pt
OMP_NUM_THREADS=8 python -m latte_coach.model.inverse --train --epochs 36
python scripts/build_benchmark_masks.py && python -m latte_coach.model.benchmark
```

Promote by copying `foam_seg_candidate.pt` / `inverse_net_candidate.pt`
over `foam_seg.pt` / `inverse_net.pt`. The four shipped checkpoints are
un-ignored by name in `.gitignore` (`latte_coach/model/weights/*` plus a
`!` line each), so a promoted file is tracked as it is and candidates stay
ignored; a NEW shipped checkpoint needs its own `!` line there.

## Pro guide corpus (`latte_coach/guides/corpus.json`)

The Spout Trainer's routes and the Pour Library's guides are **distilled
from published professional step-by-step guides**, not invented. A research
pass read two or more reputable guides per design (roaster training blogs,
Barista Hustle, La Marzocco, Perfect Daily Grind, championship baristas'
tutorials), paraphrased the consensus into the app's pour primitives with
cup coordinates, timings and the pros' reasoning, and recorded every source.
An independent verification pass re-read the sources for every design and
corrected 7 routes; a synthesis pass then checked the whole corpus for
convention errors and **dropped nine designs** whose routes it could not
verify or found to contradict the pros' own conventions (Dragon, Elephant,
Squirrel, Butterfly, Framed Rosetta, Double Rosetta, Lion, Phoenix, Fish) —
those keep the app's hand-tuned routes where one exists. The 19
that remain drive the library and the trainer; no source text is
reproduced (cues are paraphrased) and each record links its sources.
Confidence is lower where written guides are few, or where a source (a paid
lesson, a video) could only be used in part. The
same pass distilled 14 principles pros follow (`principles.json`, shown
in the Pour Library).

Seven designs (Heart, Tulip, Rosetta, Slosetta, Swan, Heart in a Heart,
Winged Tulip) keep the pros' steps and words, but where and for how long
each step pours is set by us, so that the design comes out on the practice
simulator (`guides.TUNED`, 2026-12-29). The networks' training pictures use
the pros' own numbers.

Most-cited sources: Barista Hustle (23), YouTube (19), Latte Art Guide (13), Artisti Coffee Roasters (11), Flair Espresso (9), Perfect Daily Grind (8), Prima Coffee Equipment (7), La Marzocco Home (5), Lattiz (5), latteartguide.com (5), Mikael Jasin (4), Bazan Coffee (4), Howcast (3), Crema Coffee Roasters (3), Barista Life (3), MaxiCoffee Coffee Spirit (3).

| Design | Tier | Steps | Sources | Status | Confidence |
|---|---|---|---|---|---|
| Bear | Intermediate | 12 | 13 | verified | 0.80 |
| Cat | Beginner | 9 | 13 | verified | 0.60 |
| Heart | Beginner | 6 | 14 | verified | 0.75 |
| Heart in a Heart | Advanced | 6 | 18 | corrected | 0.55 |
| Monk's Head | Beginner | 4 | 12 | corrected | 0.80 |
| Owl | Showpiece | 25 | 5 | verified | 0.55 |
| Peacock | Showpiece | 12 | 9 | corrected | 0.55 |
| Rabbit | Intermediate | 8 | 10 | verified | 0.78 |
| Reverse Tulip | Advanced | 15 | 10 | verified | 0.55 |
| Rosetta | Intermediate | 9 | 17 | verified | 0.70 |
| Rosetta in a Tulip | Advanced | 10 | 14 | corrected | 0.60 |
| Seahorse | Advanced | 23 | 8 | verified | 0.55 |
| Slosetta | Intermediate | 10 | 8 | verified | 0.85 |
| Stacked Hearts | Intermediate | 7 | 10 | corrected | 0.55 |
| Swan | Advanced | 10 | 17 | verified | 0.80 |
| Tulip | Intermediate | 13 | 15 | verified | 0.55 |
| Wave Heart | Advanced | 8 | 10 | corrected | 0.55 |
| Wave Tulip | Intermediate | 15 | 17 | corrected | 0.55 |
| Winged Tulip | Advanced | 10 | 14 | verified | 0.80 |

Eight designs have **hand-tuned routes** instead (Tomato, Rose, Rosetta
Swirl, Wreath Tulip, Two Swans, Elephant, Giraffe, Snail): written guides
for them are scarce or video-only, so they are composed from the same
primitives, and their library entries list **technique references**
(Barista Hustle, Green Plantation, Prima Coffee, Something's Brewing,
Perfect Daily Grind, BeanScene), labelled as such in the tutor rather than
as distilled guides.

RouteNet (`latte_coach/model/weights/route_net.pt`, `python -m
latte_coach.model.train_routes --include-library`) is trained on these
routes plus the hand-tuned ones for designs the corpus lacks; see
`latte_coach/model/routes.py`.
