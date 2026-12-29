# 🦁 LEO: latte art coach

*Master the pour. Earn your mane.*

**[Open LEO](https://hoxuki.github.io/LEO/)** on your phone or computer. There is nothing to install.

LEO is a latte art coach that runs in your browser. Give it a top-down photo of your cup: it scores the pour, works out a
way it could have been poured, and pours that route again in a simulator beside your photo. Then you can rehearse the
route on your phone before you spend a drop of milk.

![Two pairs of pictures. Left pair: a cup with a white four-layer tulip, and LEO's re-pour, a similar tulip. Right pair: a cup with a white leaf-shaped rosetta, and LEO's re-pour, a similar rosetta.](docs/images/repour.jpg)

*The Tulip and Rosetta sample cups, each beside its re-pour, as the app shows them. The sample cups were themselves
poured by the simulator, so they are easy cases. Real photos are harder: see [How good is it](#how-good-is-it).*

The app is the [`web/`](web/) folder: plain HTML and JavaScript, no server, no account.

**Contents:** [Try it](#try-it) · [What you can do](#what-you-can-do-with-it) ·
[Set up your own copy](#set-up-your-own-copy) · [How it works](#how-it-works) · [Project map](#project-map) ·
[The networks](#the-three-networks) · [How good is it](#how-good-is-it) · [Data](#data-and-licences) ·
[Privacy](#privacy-and-security) · [Limits](#known-limits) · [Troubleshooting](#troubleshooting)

New to latte art? Read the [beginner's pour guide](docs/pour_guide/README.md) (Monk's Head, Heart, Tulip, with animations).

## Try it

Open <https://hoxuki.github.io/LEO/>. On a phone you can add it to the home screen, and it then works offline too.

To run it on your own computer instead, you need [Git](https://git-scm.com/) and [Python 3](https://www.python.org/).
Nothing to install with them: Python's built-in web server shows the app.

```
git clone https://github.com/hoxuki/LEO.git
cd LEO/web
python -m http.server 8000
```

On macOS and Linux type `python3` instead of `python`. Open <http://localhost:8000> and choose **Try it on a sample cup**.
Press Ctrl+C in the terminal to stop the server.

## What you can do with it

| Section | What it does |
|---|---|
| **Analyze** | Take or pick a top-down photo. LEO checks that it is a latte, scores it on eight criteria (contrast, definition, symmetry, centering, coverage, texture, sheen, crema), names the design, gives one thing to fix, and shows how it could have been poured when its re-pour is close enough. You can download a scorecard and save the pour. **Crema check**, in the same place, looks at the espresso before you pour: pour now, swirl it first, or pull another. |
| **Rehearse** | Learn a route before you pour it. Five ways: **Free pour** (a simulated cup: follow the gold dot; hold to pour low, Shift or right button to pour high), **Trace on the phone** (the phone is the cup, follow a ghost spout), **Wiggle lab** (practise an even wrist swing to a metronome), **Live camera** and **Upload a clip** (a marker taped to your spout is tracked). |
| **Library** | 32 designs from Monk's Head to showpieces, each with a step-by-step tutor: the cup after every step, the spout's path, height, flow and time. |
| **Journey** | XP, levels, daily streaks, badges and a ladder of designs to master. |
| **Progress** | Your saved pours with photos, trend charts, a 7-day practice plan, and backup to a file. |
| **Video** | Upload a clip of a pour and get it back with coaching drawn on it (flow, wiggle rate, where to aim), plus a report. |
| **Live** | The same coaching over your camera while you pour. |

## Set up your own copy

A **fork** is your own copy of the project on GitHub. A **clone** is a copy of a repository on your computer.

| Step | You get | You need |
|---|---|---|
| [1. Fork and clone](#1-fork-and-clone) | The code on your computer | A GitHub account, Git |
| [2. Run it](#2-run-it-on-your-computer-and-phone) | The app on your computer and phone | Python 3 |
| [3. Put it online](#3-put-it-online-with-github-pages) | Your own `https` address | Nothing more |
| [4. Developer setup](#4-developer-setup) | Builds and tests | Python 3.11 or 3.12, a few GB of disk |
| [5. Run the tests](#5-run-the-tests) | A check before you publish | Step 4 |
| [6. Change something](#6-change-something-and-publish-it) | Your first edit, live | Step 4 |
| [7. Make it yours](#7-make-it-yours) | Your name, colours, icon | Step 4 |
| [8. Stay up to date](#8-keep-your-fork-up-to-date) | New work from the original | |

Steps 1 to 3 are enough to have your own copy online.

### 1. Fork and clone

1. On the project's GitHub page, press **Fork** (top right). If GitHub offers to copy only the default branch, that is
   enough.
2. In a terminal, in the folder where you keep projects (same commands on every system):

```
git clone https://github.com/<your-name>/LEO.git
cd LEO
```

Replace `<your-name>` with your GitHub user name.

**It worked when** `LEO` holds `web`, `latte_coach`, `scripts` and `tests`.

### 2. Run it on your computer and phone

In the `LEO` folder:

```
cd web
python -m http.server 8000
```

(macOS and Linux: `python3 -m http.server 8000`.) Open <http://localhost:8000>. If the server stops with an error, use
another number, such as 8080, in both places.

**It worked when** **Try it on a sample cup** shows a score ring and, under "How it was poured", the cup beside its
re-pour. The first photo takes longer, because the networks (the trained models) load then.

**Do not double-click `index.html`** for normal use. Most of the app opens that way, but Analyze then says it needs the
app served.

**On a phone in the same Wi-Fi:** leave the server running, find your computer's address, and open
`http://<that address>:8000` on the phone.

| System | Command that shows the address |
|---|---|
| Windows | `ipconfig` (the "IPv4 Address" of your Wi-Fi adapter) |
| macOS | `ipconfig getifaddr en0` |
| Linux | `hostname -I` |

If Windows asks about the firewall, allow Python on private networks. If you work in WSL (Linux inside Windows), run the
server from PowerShell, because a phone cannot reach a WSL server without extra network setup.

Over plain `http://` on a phone, Analyze, the sample cups, the Library and tracing work. Browsers only allow these on
`https` (or on `localhost`, your own computer):

- the camera in **Live** and in Rehearse's **Live camera**;
- installing the app to the home screen and using it offline;
- the tilt sensor that coaches how you hold the cup.

Step 3 gives you `https`.

### 3. Put it online with GitHub Pages

**GitHub Pages** hosts your files as a website. **GitHub Actions** runs scripts on GitHub's computers. This project has
one such script, a *workflow*, in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

1. In your fork, open the **Actions** tab and confirm that you want to enable workflows. A new fork
   [does not run them until you do](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows).
2. Open **Settings > Pages > Build and deployment**, and set **Source** to **GitHub Actions**
   ([GitHub's guide](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)).
   Do not add a suggested workflow: you have one.
3. Start the workflow. Either push a commit to `main` (step 6), or in the **Actions** tab pick **Tests and web deploy**
   and press **Run workflow** on `main`.

The workflow does two jobs:

| Job | When | What |
|---|---|---|
| `test` | every push, any branch | installs the requirements and Chromium, runs all tests |
| `deploy` | only on `main`, only if `test` passed and Pages is enabled | publishes the `web/` folder as it is in the repository. Nothing is built on GitHub |

**It worked when** both jobs are green. The address is shown on the `deploy` job and in **Settings > Pages**. It looks
like `https://<your-name>.github.io/LEO/`.

| If | Then |
|---|---|
| nothing appears in the Actions tab | do 1, then 3 |
| **Settings > Pages** asks you to upgrade | your copy is private. GitHub's free plan publishes public repositories only: make it public, or use a paid plan |
| `deploy` is skipped | Pages was not enabled when the run started, or the branch is not `main`. Do 2, then start the workflow again |
| `test` fails | nothing is published. Open the job and search its log for `FAIL` |

### 4. Developer setup

You only need this to change what the app is built from, or to run the tests.

- **Python 3.11 or 3.12.** GitHub runs the tests on 3.12.
- **Disk:** about 1 to 2 GB for the Python packages (Linux needs more than Windows) and up to 1 GB for the test browser.
- **Time:** a few minutes, mostly downloads.
- **Node.js** is optional. Some tests compare the JavaScript with the Python through Node and skip without it. The
  benchmark of LEO's drawings needs it.

A **virtual environment** is a private folder of Python packages (`.venv`), so this project does not touch your other
Python programs. In the `LEO` folder:

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt playwright
playwright install chromium
$env:PYTHONUTF8 = "1"
```

**macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt playwright
playwright install chromium
```

**Linux** (Ubuntu and Debian need the first line once; it asks for your password)

```bash
sudo apt install git python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt playwright
playwright install chromium
```

`playwright` drives a real browser without a window. The tests use it, and so does the build: it pours the app's pictures
on the simulator, which is JavaScript.

**It worked when** your prompt starts with `(.venv)` and `python -c "import cv2, torch; print('ok')"` prints `ok`.

| If | Then |
|---|---|
| PowerShell says running scripts is disabled | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, then activate again |
| Linux: Chromium will not start, the tests skip with "chromium not available" | `playwright install-deps chromium` (asks for your password) |

In every **new terminal**, activate the environment again (the second line of your block). On Windows also set
`$env:PYTHONUTF8 = "1"` again: it makes Python read and write text as UTF-8, which the scripts expect.

### 5. Run the tests

In the `LEO` folder, with the environment active (same command on every system):

```
python tests/run_tests.py
```

Each test prints `PASS`, `SKIP` with a reason, or `FAIL`. There are over 100. Expect 3 to 10 minutes on a laptop
(longer when the private photos are present). The last line counts them.

**It worked when** the last line says `0 failed`.

Some tests **skip** on a fresh clone. That is fine: they need real photos in `data/`, which is not in the repository (see
[Data and licences](#data-and-licences)). Without Node.js, the tests that need it skip too. Because of this, run the tests
on a computer that has the photos before you change how photos are graded.

ffmpeg messages such as `moov atom not found` are harmless: some tests feed it broken files on purpose.

### 6. Change something and publish it

Example: reword one tip of the Heart guide.

1. Open `latte_coach/guides/corpus.json`. Search for `roll the cup level as the white disc grows`. Change that `cue` text,
   for example to `Open the flow and hold the spout still while the white circle grows`. Keep a cue under 89 characters:
   longer ones may be shown cut off.
2. Rebuild the app's data. In the `LEO` folder, with the environment active:

```
python scripts/build_web.py --no-mark
```

`--no-mark` keeps the current logo picture. This takes about a minute. If you only changed files under `web/` or
`leo_pours/`, use `--quick` instead: a few seconds, because no picture has to be poured again.

3. Check it. Start the server (step 2), open **Library**, choose **Heart**, press **Start** and go to the **Drop & flood**
   step. Reload twice if you still see the old text.
4. Run `git status`. You should see your file, `web/data/core.js`, `web/data/routes.js`, `web/data/tutor/heart.js` and
   `web/sw.js`. You may see more files in `web/data/tutor/` too: another computer can draw a few coordinates slightly
   differently. That is normal, and you commit them with your change. On Windows, `git status` can list every generated
   file and warn about `CRLF` (line endings); Git still commits only real changes.
5. Publish. In the `LEO` folder:

```
git add latte_coach/guides/corpus.json web
git commit -m "Reword a Heart tip"
git push
```

Git may first ask for your name and e-mail (`git config --global user.name "..."` and `user.email`), and GitHub for a
sign-in.

**Why `web/sw.js` changes.** It is the *service worker*: a script that keeps a copy of the app in the browser, so it works
offline. It holds a fingerprint of all the app's files. A new fingerprint tells installed copies to fetch the new set and
drop the old one. So run `build_web.py` after **any** change under `web/`, `latte_coach/` or `leo_pours/`, including
hand-written files, and commit what it changed.

### 7. Make it yours

Edit, run `python scripts/build_web.py --no-mark`, check, commit, push. (The sample cups, the first screen's animation and
the Library's pictures have a build of their own: `python -m latte_coach.ui.demo`. Run it first if you change how a design
is poured.)

| What | Where |
|---|---|
| App name | `web/index.html` (title, description, footer), `web/manifest.webmanifest` (`name`, `short_name`) |
| Tagline | `web/index.html`, `web/manifest.webmanifest`, `scripts/build_web.py` |
| Logo at the top | a picture of the word "LEO" drawn by `build_wordmark()` in `scripts/build_web.py`; change the word, then run the build **without** `--no-mark` |
| Colours | the `--bg`, `--accent` and other variables at the top of `web/app.css` (light, dark, and follow-the-system blocks); `theme-color` in `web/index.html`; the colours in `web/manifest.webmanifest`. Free pour has its own `leo_pours/app.css` |
| Icons | the `favicon.png`, `apple-touch-icon.png` and `icon-*.png` files in `leo_pours/` (the build copies them into `web/assets/`) |
| Screen texts | `web/js/*.js`, `web/analyze/analyze.js`, `web/video/ui.js` |
| Coaching sentences | `web/analyze/coach.js` **and** `latte_coach/feedback.py` (the tests check that they agree) |
| Design guides | `latte_coach/guides/corpus.json` (designs from published guides), `latte_coach/spout.py` (hand-made routes), `latte_coach/tutorials.py`. For seven designs, where and how long each step pours is set in `TUNED` in `latte_coach/guides/__init__.py`, by step number: change it with the guide |

The tests expect the name `LEO` and the tagline. If you change either, change the matching lines in `tests/run_tests.py`
(search for `man["name"]` and `core["tagline"]`), or your next publish stops at the `test` job.

Do not edit `web/data/`, `web/leo_pours/`, `web/trainer/`, `web/tutor/` or `web/sw.js` by hand: the build overwrites them.

### 8. Keep your fork up to date

**On GitHub:** on your fork's page, open **Sync fork** above the file list, then **Update branch**
([GitHub's guide](https://docs.github.com/en/pull-requests/how-tos/work-with-forks/syncing-a-fork)). Then, on your
computer: `git pull`.

**Or in a terminal,** in the `LEO` folder:

```
git remote add upstream https://github.com/hoxuki/LEO.git
git fetch upstream
git switch main
git merge upstream/main
git push
```

(The first line is needed once.) If Git reports a conflict in a generated file (`web/data/`, `web/sw.js`), settle the
conflicts in the hand-written files first, run `python scripts/build_web.py --no-mark`, then `git add` the result.

## How it works

```mermaid
flowchart TD
    P[Your photo] --> S[Segmenter network:<br/>cup, coffee, milk foam]
    S -->|no cup or no foam| R[Ask for a retake]
    S --> G[Grade: image measurements<br/>+ grader network names the design]
    S --> F[Cup turned into a flat square picture]
    F --> D[Measure the design:<br/>direction, outline, layers]
    G --> B[Build a route: a list of pour steps]
    D --> B
    B --> M[Simulator pours the route]
    M -->|compare with the photo, correct:<br/>three rounds| B
    M --> C{Close enough<br/>to the photo?}
    C -->|yes| V[Show photo beside re-pour,<br/>offer Rehearse]
    C -->|no| N[Say what was read,<br/>offer the usual route]
```

All of this runs on your device, in a background thread of the browser.

| Stage | What it does | Measured or guessed |
|---|---|---|
| **Cup check** | The segmenter marks each pixel as outside, coffee or foam. Foam on less than 3% of the cup, or no cup, gives a retake message. Code: `web/analyze/pipeline.js` | Network output |
| **Crema check** | For a photo of the espresso before the milk. The segmenter finds the coffee; then LEO measures how much of it is bare black coffee, and how near its colour is to milk. Code: `crema` in `web/analyze/pipeline.js` | A rule of thumb about colour, tried on real photos ([results](DATA_SOURCES.md#10-espresso-photos-latte_coachmodelbenchmarksespresso_photoscsv)) |
| **Grade** | Classic image measurements give the eight scores. The grader network names the design. Code: `web/analyze/coach.js` | Scores are measured from the pixels. What counts, and how much, is LEO's own choice, not a competition's rules |
| **Design and count** | The design name picks the kind of route. A tulip's tiers are counted from the white bands beside its centre line. A rosetta's leaves and a swan's are not counted: LEO gives the usual number. All are shown as a range. Code: `web/analyze/redraw.js`, `reverse.js` | Tiers: read from the photo, sometimes one off. Leaves: a fixed guess |
| **Where it sits** | Hearts, tulips and rosettas are mirror images about a centre line, with stripes that meet on it in a V. `redraw.js` tries every direction and keeps the best one. A swan is tried both ways up and with its head on either side. Then the outline is measured | Measured from the foam |
| **The route** | Pour steps: where, height, flow, seconds. The simulator pours them, LEO compares the outline with yours and corrects the route, three times | Shape follows your foam. Flow, height and time are suggestions: a still photo cannot show them |
| **Simulator** | The one you practise on in Rehearse: milk lands, pushes older foam away, and the current carries the pattern along. Code: `web/trainer/foam.js` ([how the milk works](leo_pours/README.md#how-the-milk-works)) | A model that looks and behaves like milk on coffee. It is not checked against a real cup |
| **The check** | The outline of the re-pour must overlap yours, and its stripes must run the way yours do (`MARKS`, per design). A Monk's Head and a plain white heart have no stripes: there the outline has to do it alone | It compares the drawing with your foam. It trusts the design's name and does not check the count |
| **The trainer** | Rehearse plays the route and scores your trace step by step. | Scores your movement, not real milk |

The inverse-pour network has a small part left: it names a design the grader could not, and helps to say when a design is
none of LEO's five. LEO used to take the direction from it, and about half of the tulips came out pointing the wrong way.

The networks were written and trained in Python with PyTorch. `scripts/export_web_models.py` converts them for the
browser, and the tests check that JavaScript and Python give the same answers ([web/ml/README.md](web/ml/README.md)).

## Project map

| Path | What is there |
|---|---|
| `web/` | The app ([web/README.md](web/README.md)) |
| `web/index.html`, `web/app.css`, `web/js/` | Hand-written page, styles and screens |
| `web/analyze/` | Photo grading and re-pouring |
| `web/video/` | Video, Live and the camera drills |
| `web/ml/` | The three networks and the code that runs them |
| `web/data/`, `web/sw.js` | Generated by the build |
| `leo_pours/` | LEO Pours, the free-pour simulator as its own small app ([leo_pours/README.md](leo_pours/README.md)) |
| `latte_coach/` | The Python package: what the web data is built from, and the reference for the JavaScript |
| `latte_coach/coach.py`, `feedback.py` | Image measurements and coaching sentences |
| `latte_coach/reverse.py` | Names a design, counts its elements, puts a pour into words. Drawing a photo again is JavaScript only: `web/analyze/redraw.js` |
| `latte_coach/ui/touch_trainer/foam.js` | The simulator. You pour on it in Rehearse and LEO Pours, Analyze draws its re-pours with it, and the build pours every picture of a cup in the app and the guide with it (`latte_coach/ui/pours.py`). JavaScript only |
| `latte_coach/pour_sim.py`, `fluid.py`, `model/seam_sim.py` | Older simulators, kept for the networks' training pictures (and the crema of the wordmark) |
| `latte_coach/spout.py`, `guides/`, `tutorials.py` | Routes and guides |
| `latte_coach/model/` | Network definitions, data generators, training, benchmark, shipped `weights/` |
| `latte_coach/model/weights/route_net.pt` | A small fourth model (RouteNet) that writes a route for a design that has none. Python only |
| `latte_coach/cloud.py`, `integrations/` | Google Drive backup from an earlier version. The web app does not use it |
| `scripts/` | Build, export, training data and benchmark tools |
| `tests/run_tests.py` | The whole test suite, no test framework |
| `docs/pour_guide/` | Beginner's guide with animations (`scripts/make_pour_guide.py`) |
| `data/` | Your photos and training sets. Not in the repository |

## The three networks

| Network | What it does | Size (PyTorch file) | Built from | Trained on |
|---|---|---|---|---|
| Grader `latte_net.pt` | Names the design, predicts scores and element count | 16 MB, 4 million numbers | EfficientNet-B0, a public image model, plus new outputs | Open datasets (machine-labelled), drawn pours, simulated pours |
| Segmenter `foam_seg.pt` | Cup, coffee and foam per pixel | 7.5 MB, 3.7 million | The first layers of EfficientNet-B0 and a small decoder | Generated scenes only |
| Inverse-pour `inverse_net.pt` | Design family, count, direction, positions. Only the family is still used | 3 MB, 1.6 million | A small convolutional network | Simulated pours only |

The history and data of each are in [DATA_SOURCES.md](DATA_SOURCES.md).

### Training your own model

You do not need this to run or publish the app. It needs the developer setup and several GB more disk. Run everything in
the `LEO` folder with the environment active (on Windows set `$env:PYTHONUTF8 = "1"`). The commands are the same on every
system. All of them write new files beside the shipped weights, so nothing changes until you copy a file over.

**Grader.** Fetch the open datasets, make two generated sets, train:

```
python scripts/fetch_datasets.py --bootstrap
python -m latte_coach.model.synthetic --out data/synthetic --per-class 150 --seed 42
python -m latte_coach.model.synthetic --physics --out data/synthetic_physics_fluid --per-class 160 --seed 7
python -m latte_coach.model.train --data data/pours data/synthetic data/synthetic_physics_fluid --epochs 8 --freeze-epochs 2 --batch-size 16 --pool-split 2 --init latte_coach/model/weights/latte_net.pt --checkpoint latte_coach/model/weights/candidate.pt
```

Always give `--checkpoint`: without it, training overwrites the shipped `latte_net.pt`. `--init` starts from the shipped
weights. `--pool-split 2` keeps the shipped model's test images out of training.

**Segmenter and inverse-pour** (about 35 minutes of data and 30 of training on a 16-core laptop):

```
python -m latte_coach.model.synthetic --routes 900 --seed 23 --out data/synthetic_routes_seg --workers 12
python -m latte_coach.model.synthetic --routes 6000 --seed 11 --out data/synthetic_routes_fluid --workers 12
python -m latte_coach.model.segdata --out data/seg_synth --n 4000 --workers 8
python -m latte_coach.model.segmenter --train --data data/seg_synth --epochs 6
python -m latte_coach.model.inverse --prepare --root data/synthetic_routes_fluid --seg latte_coach/model/weights/foam_seg_candidate.pt
python -m latte_coach.model.inverse --train --root data/synthetic_routes_fluid --epochs 36
```

Set `--workers` to your number of processor cores or fewer.

**Judge a new network before using it.** The benchmark is real cups labelled by hand. Its photos come from the open
datasets, so fetch them first (`fetch_datasets.py --bootstrap`).

```
python scripts/build_benchmark_masks.py
python -m latte_coach.model.segmenter --eval latte_coach/model/weights/foam_seg_candidate.pt
python -m latte_coach.model.benchmark
python -m latte_coach.model.benchmark --drawings
```

- Segmenter: keep it only if it beats both the classic mask and the shipped segmenter on the hand-drawn masks.
- Grader and inverse-pour: copy the candidate over the shipped file, run the benchmark, and compare with
  [How good is it](#how-good-is-it). To go back: `git checkout -- latte_coach/model/weights`.
- A count may be shown as exact only if it beats the best fixed guess (`model/benchmarks/count_policy.json`).

**Then give it to the web app:**

```
python scripts/export_web_models.py
python scripts/build_web.py --no-mark
python scripts/build_web_analyze.py
python tests/run_tests.py
```

`build_web.py` matters here: browsers keep the networks until the fingerprint in `sw.js` changes.

`latte_coach.model.retrain` can fold your own rated pours into the grader, but it reads a CSV and a photo folder
(`--history-csv`, `--images-dir`). The web app exports a JSON file, and nothing converts it yet.

## How good is it

Short version: the scores are a coach's opinion. When LEO names the design right, its re-pour lies the way your pour does
and looks like it, swans least often. The name is the weak point: on photos from elsewhere it is right for 67 of 115 cups.
Counts are rough. The right answers (names, counts, points, "by eye") were marked by an AI model looking at each photo, not
by a barista. Details and history: [DATA_SOURCES.md](DATA_SOURCES.md).

| What | Result | Measured on |
|---|---|---|
| Design named correctly (grader) | 91.3% | 69 real pours kept out of training |
| Finding the cup / the foam (overlap with a hand-drawn mask, 1 = perfect) | 0.90 / 0.73 | 30 real cups |
| Re-pour shown: heart / tulip / rosetta / swan | 12 of 15 / 30 of 30 / 26 of 29 / 10 of 15 | 89 of 90 real, labelled pours, LEO being told the right name |
| Points the right way (within 20°) | 14 of 15 / 30 of 30 / 29 of 29 / 12 of 15 | the same cups, shown or not. Typical error 2°, swans 6° |
| Shown re-pours that look like the photo | 11 of 12 / 30 of 30 / 26 of 26 / 9 of 10 | by eye, side by side; two of the rosettas only roughly |
| Tulip tiers read from the photo: exact / within one | 23 / 29 of 30 | the 30 tulips. Always answering "4" gets 18 / 27 |
| From start to finish: LEO names the design itself, and shows the right re-pour / one of a wrong design | 54 / 2 of 68 | real pours kept out of training |
| The same on photos from elsewhere | 52 / 16 of 115 | openly licensed photos, cropped to the cup. The re-pour was partly tuned on them, the naming was not |
| Named right there: heart / tulip / rosetta | 15 of 24 / 34 of 48 / 16 of 40 | the same photos |
| Time per photo | the score after 0.4 s, the re-pour after 1.5 s (average; slowest 2.3 s) | 13 photos, a Core 7 laptop, in Chromium. A phone was not timed |

The labels of the openly licensed photos are drafts, and not all checked by a person yet.

## Data and licences

| In the repository | Not in the repository |
|---|---|
| Code, under the [MIT licence](LICENSE) (copyright 2026 Hozuki) | Training photos and generated sets (`data/`): large, and rebuilt by the scripts |
| The trained weights | Scraped web pictures: copyrighted, for local testing only, never trained on |
| Labels and credits for the benchmark photos (`latte_coach/model/benchmarks/`) | The benchmark photos themselves |
| Sample cups and animations, all made by the simulator | Candidate and older weights |

**Credits.** Training images: [LatteArtClassifier](https://github.com/kerembuekrue/LatteArtClassifier) by Kerem Bükrü and
[classification_latte_art](https://github.com/mong-head/classification_latte_art) by Yujin Bae, both MIT; their authors
collected the pictures from the web. Test photos:
Wikimedia Commons, credited one by one in `open_photos.csv`. Pour guides: published professional guides, paraphrased, with
links to each source in `latte_coach/guides/corpus.json`.

**Rule for new photos:** add only CC0, public domain or CC BY pictures, and record the author, licence and page. CC BY
requires that credit wherever the photo is shown. Never commit a photo from `data/`.

## Privacy and security

- Your photos are processed in your browser. The app uploads nothing and calls no other service. It has no account, no
  analytics and no tracking.
- Saved pours, drills and settings stay in that browser's storage on that device. Clearing the site's data deletes them:
  use **Progress > Export journal** to keep a copy.
- The website host (GitHub Pages) sees ordinary web requests for the app's files. Source links in the
  Library open other sites only when you press them.
- Browser storage is shared by everything on one web address. All GitHub Pages sites of one account share
  `<your-name>.github.io`.
- Never commit secrets. `.gitignore` already excludes `.streamlit/secrets.toml`, used by the Drive backup.

## Known limits

- **A re-pour is one way to pour your design, not a copy of your cup.** Its direction, size, outline and tiers follow your
  foam. Curled rosetta wings and the finer ripples do not come back.
- **The name is often wrong on photos unlike the training set,** rosettas most of all (16 of 40 named right).
- **The check trusts the name.** On the test cups, all 30 tulips would also pass as rosettas, and 25 of 29 rosettas as tulips:
  both are a stack of V-shaped stripes. If the name is wrong, so is the pour.
- **Swans** are the hardest: a third are not shown.
- **The crema check goes by colour.** On 47 photos of good espressos it never asked for a new shot, but it told 4 of 13
  broken or thin cremas to pour. A bright reflection can look like milk to it.
- **Tier and leaf counts are ranges**, not counts.
- Photos must be taken from above with the whole cup in view. Free-pour animals, etched and layered pieces get no route.
- The grader learned its scores mostly from the classic image measurements, not from judges.
- The web Library cannot make up a new design from its name; it shows the closest one or a written recipe.
- Tried in phone-sized browser windows, not on a range of real phones.

## Troubleshooting

| Problem | Fix |
|---|---|
| The server stops with `PermissionError` or `Address already in use` | Something else holds port 8000, or Windows reserves it. Use another number: `python -m http.server 8080`, then open `http://localhost:8080` |
| Analyze says it needs the app served | You opened the file from disk. Use the web server (step 2) |
| You still see the old version after an update | Reload twice. If it stays, clear the site's data in the browser settings (this also deletes your journal: export it first) |
| No camera or tilt on the phone | They need `https` or `localhost`. Publish with GitHub Pages (step 3) |
| The phone cannot open the address | Same Wi-Fi? Firewall allowed? Server running in Windows, not WSL? |
| `python` is not found | Use `python3` (macOS, Linux). On Windows reinstall Python with "Add to PATH" ticked |
| Nothing runs in your fork's Actions tab, or `deploy` is skipped | See step 3 |
| A text encoding error or garbled characters on Windows | `$env:PYTHONUTF8 = "1"` and run again |
| Odd errors from OpenCV after you installed other packages | This project needs OpenCV below 5: run `python -m pip install -r requirements.txt` again |
| Tests say `SKIP` | Expected without `data/`, or without Node.js |
| Tests say `playwright not installed` or `chromium not available` | Step 4: `python -m pip install playwright`, `playwright install chromium` |

## Contributing

Open an issue or a pull request. Before you do:

1. Run `python tests/run_tests.py`.
2. If you changed anything the app is built from, run `python scripts/build_web.py --no-mark` and commit the result.
3. If you changed Python that has a JavaScript twin (grading, naming and counting a design), change both. The simulator
   (`foam.js`) and the re-pour (`redraw.js`) have no twin.
4. A quality claim needs a number and what it was measured on. Do not add photos you do not have the right to share.

Licence: [MIT](LICENSE).
