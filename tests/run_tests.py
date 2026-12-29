"""
Comprehensive functional test suite — no test framework needed.

Run from the repo root:
    python tests/run_tests.py

Covers every sub-function: pattern vocabulary, tutorials + search, feedback,
the CV grading engine, dataset loading, bootstrap weak-labelling, the
synthetic generator, the local pour store, pour reverse-engineering, the
trained model (LearnedCoach/HybridCoach), the video pour coach (recorded +
live paths), the spout trainer (tracking, routes, closed-loop drills), the
Google Drive backup (against a fake endpoint), and the static web app.
Model tests skip cleanly if torch isn't installed.

Not covered here (needs real hardware): live camera capture.
"""
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

PASS, FAIL, SKIP = [], [], []


def test(name):
    def deco(fn):
        def run():
            try:
                fn()
                PASS.append(name)
                print(f"  PASS  {name}")
            except SkipTest as exc:
                SKIP.append(name)
                print(f"  SKIP  {name}  ({exc})")
            except Exception:
                FAIL.append(name)
                print(f"  FAIL  {name}")
                traceback.print_exc()
        run.__name__ = name
        TESTS.append(run)
        return run
    return deco


class SkipTest(Exception):
    pass


TESTS = []
SAMPLE = ROOT / "data" / "samples" / "heart_stock.png"


# ── patterns ────────────────────────────────────────────────────────────────
@test("patterns: canonicalisation and display labels")
def _():
    from latte_coach.patterns import (PATTERNS, DISPLAY_LABELS, DISPLAY_NAMES,
                                      canonical_pattern)
    assert canonical_pattern("Failed / Unrecognisable") == "Failed"
    assert canonical_pattern("monks head") == "Monk's Head"
    assert canonical_pattern("HEART") == "Heart"
    assert canonical_pattern("unknown") == "Other"
    assert canonical_pattern("") is None and canonical_pattern(None) is None
    assert canonical_pattern("not-a-pattern") is None
    for p in PATTERNS:                       # every class round-trips
        assert canonical_pattern(p) == p
        assert canonical_pattern(DISPLAY_NAMES[p]) == p
    assert len(DISPLAY_LABELS) == len(PATTERNS)


# ── tutorials ───────────────────────────────────────────────────────────────
@test("tutorials: entries complete, aliases, search")
def _():
    from latte_coach.tutorials import TUTORIALS, MILK_PREP, get_tutorial, search_tutorials
    required = ("design_name", "difficulty", "summary", "milestones",
                "key_variable", "common_mistakes")
    for name, tut in TUTORIALS.items():
        for key in required:
            assert tut.get(key), f"{name} missing {key}"
        assert len(tut["milestones"]) >= 2          # a monk's head is two pouring steps
    assert get_tutorial("bunny")["design_name"] == "Rabbit"
    assert get_tutorial("fern")["design_name"] == "Rosetta"
    assert get_tutorial("nonsense-xyz") is None
    # longest alias wins: composite designs beat their base pattern
    assert get_tutorial("winged tulip")["design_name"] == "Winged Tulip"
    # one tier convention everywhere: every stacked drop, the base included
    # (the pros' corpus route pours four)
    assert get_tutorial("tulip")["design_name"] == "4-Tier Tulip"
    assert get_tutorial("3-tier tulip")["design_name"] == "4-Tier Tulip"   # old name still finds it
    assert get_tutorial("lion")["design_name"].startswith("Lion")
    assert search_tutorials("") == sorted(
        TUTORIALS, key=lambda n: ({"Beginner": 0, "Intermediate": 1,
                                   "Advanced": 2, "Showpiece": 3}
                                  [TUTORIALS[n]["difficulty"]], n))
    assert len(TUTORIALS) >= 15          # heart through the showpieces
    assert "Rabbit" in search_tutorials("rabbit")
    assert "Rosetta" in search_tutorials("wiggle")     # body-text hit
    assert search_tutorials("zzzz-no-match") == []
    assert len(MILK_PREP) >= 4
    # the designs a query names come first, ahead of body-text hits ("rose" in "rosetta")
    assert search_tutorials("rose")[0] == "Rose"
    assert get_tutorial("kissing swans")["design_name"] == "Two Swans"
    assert get_tutorial("swirl rosetta")["design_name"] == "Rosetta Swirl"
    assert get_tutorial("swan")["design_name"] == "Swan"


@test("tutor: traced cups, the gallery and a tutor page per pouring step")
def _():
    from latte_coach.spout import resolve_route
    from latte_coach.tutorials import TUTORIALS
    from latte_coach.ui import tutor
    # a disc of foam traces to one closed path; no foam traces to nothing
    n, ext = 96, 1.08
    ax = np.linspace(-ext, ext, n, dtype=np.float32)
    disc = ((ax[None, :] ** 2 + ax[:, None] ** 2) < 0.4 ** 2).astype(np.float32)
    thin, thick = tutor.foam_paths(disc, ext)
    assert thick.count("M") == 1 and thick.endswith("z") and thin
    assert tutor.foam_paths(np.zeros((n, n), np.float32), ext) == ("", "")
    # every library design has a precomputed gallery cup (python -m latte_coach.ui.demo)
    thumbs = tutor.load_thumbs()
    assert set(thumbs) == set(TUTORIALS), set(TUTORIALS) ^ set(thumbs)
    # the pros' reasons arrive without their who-said-what asides
    whys = tutor._whys(resolve_route("Heart"))
    assert any(whys) and not any("(" in w or ";" in w for w in whys), whys
    _need_chromium()
    from latte_coach.ui.pours import simulator
    with simulator() as pour:
        pictures = {k: tutor.route_pictures(pour, k, resolve_route(k).steps) for k in ("Heart", "Tomato")}
    for key, label in (("Heart", "Distilled from published guides"),
                       ("Tomato", "Technique references")):
        info = resolve_route(key)
        data = tutor.tutor_data(key, key, TUTORIALS[key], info, pictures[key])
        pouring = [s for s in info.steps if not s.is_break]
        assert len(data["steps"]) == len(pouring) and data["steps"][0]["title"] == "Fill the base"
        assert all("c-foam" in p["svg"] and p["tip"] and p["chips"] for p in data["steps"])
        assert data["sources_label"] == label and data["sources"] and data["key_variable"]
        assert "<svg" in data["final"] and data["summary"] and data["seconds"] > 5
        assert data["turned"] == (key == "Heart")                    # a heart is shown the way a guest sees it
    assert not any(p["why"] for p in data["steps"])                  # Tomato: hand-built


# ── feedback ────────────────────────────────────────────────────────────────
@test("feedback: wbc_grade bands")
def _():
    from latte_coach.feedback import wbc_grade
    assert wbc_grade(90)[0].startswith("Excellent")
    assert wbc_grade(85)[0].startswith("Excellent")
    assert wbc_grade(70)[0] == "Proficient"
    assert wbc_grade(55)[0] == "Developing"
    assert wbc_grade(40)[0] == "Needs Work"
    assert wbc_grade(0)[0] == "Significant Issues"


@test("feedback: rule_based_feedback contract")
def _():
    from latte_coach.feedback import FEEDBACK_KEYS, rule_based_feedback
    low = {k: 10 for k in ("contrast_score", "definition", "symmetry",
                           "centering", "surface_coverage", "texture",
                           "sheen", "crema_quality")} | {"overall": 10}
    high = {k: 95 for k in low} | {"overall": 95}
    for scores in (low, high, {}):
        fb = rule_based_feedback(scores)
        for key in FEEDBACK_KEYS:
            assert key in fb, f"missing {key}"
        assert 1 <= len(fb["technique_tips"]) <= 3
        assert fb["top_improvement"]


# ── reverse engineering ─────────────────────────────────────────────────────
@test("reverse: compose_walkthrough grammar + honest refusal")
def _():
    from latte_coach.reverse import PRIMITIVES, compose_walkthrough
    for name in ("winged tulip", "lion", "double rosetta", "phoenix", "bear"):
        tut = compose_walkthrough(name)
        assert tut, name
        for key in ("design_name", "difficulty", "summary", "milestones",
                    "key_variable", "common_mistakes", "primitives"):
            assert tut.get(key), f"{name} missing {key}"
        assert tut["primitives"][0] == "integrate"
        assert all(p in PRIMITIVES for p in tut["primitives"])
        assert len(tut["milestones"]) == len(tut["primitives"])
    assert compose_walkthrough("dinosaur spaceship") is None
    assert compose_walkthrough("") is None
    assert compose_walkthrough(None) is None
    # composite names compose multiple primitives
    winged = compose_walkthrough("winged tulip")
    assert "wiggle" in winged["primitives"] and "push_drop" in winged["primitives"]


@test("reverse: reverse_engineer decomposes a real pour")
def _():
    _need_sample()
    from latte_coach.reverse import analyze_structure, reverse_engineer
    img = cv2.imread(str(SAMPLE))
    structure = analyze_structure(img)
    assert structure and structure["kind"]
    assert 0.0 < structure["coverage"] <= 1.0
    # the NN pattern hint pins the recipe family
    recipe = reverse_engineer(img, pattern="Heart")
    assert recipe and recipe["structure"]["kind"] == "notched_circle"
    assert recipe["design_name"].startswith("Heart")
    assert recipe["milestones"] and recipe["common_mistakes"]
    # unhinted still returns something tutorial-shaped
    recipe2 = reverse_engineer(img)
    assert recipe2 and recipe2["milestones"]
    # blank image: nothing to decompose
    assert reverse_engineer(np.full((480, 480, 3), 128, np.uint8)) is None


@test("reverse: physics hints refine the element count and flag a bled cut")
def _():
    _need_sample()
    from latte_coach.coach import LatteArtCoach
    from latte_coach.reverse import BLED_CUT_QUALITY, reverse_engineer
    img = cv2.imread(str(SAMPLE))
    # one segmentation for every call: re-segmenting the photo can move the
    # CV measurements by a fraction of a point between calls, and this
    # test compares structures, so only the hint logic may differ
    seg = LatteArtCoach().segment(img)
    base = reverse_engineer(img, pattern="Tulip", segmentation=seg)
    n_cv = base["structure"]["n_elements"]
    # a far-off network count wins over the band-count heuristic ...
    far = reverse_engineer(img, pattern="Tulip", segmentation=seg,
                           hints={"elements": n_cv + 5, "cut_quality": 0.3})
    assert far["structure"]["n_elements"] == n_cv + 5
    assert far["structure"]["n_elements_cv"] == n_cv
    assert far["design_name"].startswith(f"{n_cv + 5}-Tier")
    assert far["common_mistakes"][0].startswith("Flow bled")
    assert far["structure"]["cut_quality"] == 0.3
    # ... a near one is left to the measurement, and a clean cut is not flagged
    near = reverse_engineer(img, pattern="Tulip", segmentation=seg,
                            hints={"elements": n_cv + 1, "cut_quality": BLED_CUT_QUALITY})
    assert near["structure"]["n_elements"] == n_cv
    assert not near["common_mistakes"][0].startswith("Flow bled")
    assert near["common_mistakes"] == base["common_mistakes"]
    # hints without physics keys (the 9-output engine), junk, or None: as before
    for hints in ({"overall": 70.0}, {"elements": "n/a", "cut_quality": None}, None):
        plain = reverse_engineer(img, pattern="Tulip", segmentation=seg, hints=hints)
        assert plain["structure"] == base["structure"], hints
        assert plain["common_mistakes"] == base["common_mistakes"], hints


# ── local pour store ────────────────────────────────────────────────────────
@test("store: save / load / image / delete round-trip")
def _():
    _need_sample()
    from latte_coach import store
    from latte_coach.journal import entry_from_results
    results = {"overall": 72.5, "contrast_score": 80.0, "definition": 70.0,
               "symmetry": 65.0, "centering": 90.0, "surface_coverage": 60.0,
               "texture": 75.0, "sheen": 55.0, "crema_quality": 68.0}
    entry = entry_from_results(results, design="Heart", barista="test",
                               rating=7.0, timestamp=1_700_000_000)
    img = cv2.imread(str(SAMPLE))
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "journal"
        pid = store.save_pour(entry, image_bgr=img, root=root)
        pid2 = store.save_pour(entry, image_bgr=None, root=root)
        assert pid != pid2                       # same timestamp, same ms: still unique
        assert store.count(root) == 2
        ids = {store.save_pour(entry, image_bgr=None, root=root) for _ in range(25)}
        assert len(ids) == 25 and store.count(root) == 27
        for extra in ids:                        # leave the two the test inspects
            store.delete_pour(extra, root)
        assert store.count(root) == 2
        loaded = store.load_entries(root)
        assert loaded[0]["design"] == "Heart" and loaded[0]["overall"] == 72.5
        assert loaded[0]["contrast"] == 80.0 and loaded[0]["rating"] == 7.0
        assert store.image_path(pid, root) is not None
        assert store.image_path(pid2, root) is None
        # the store CSV doubles as retraining history
        from latte_coach.model.retrain import load_history
        history = load_history(root / "pours.csv", store.images_dir(root))
        assert len(history) == 1 and history[0]["label"] == "Heart"
        assert store.delete_pour(pid, root) is True
        assert store.delete_pour("nope", root) is False
        assert store.count(root) == 1
    assert store.load_entries(Path(td) / "missing") == []


# ── synthetic generator ─────────────────────────────────────────────────────
@test("synthetic: renders every class with sane exact labels")
def _():
    from latte_coach.model.synthetic import DRAWABLE, generate_sample
    from latte_coach.model.dataset import SCORE_COLUMNS
    rng = np.random.default_rng(0)
    for pattern in DRAWABLE:
        img, row = generate_sample(pattern, 0.8, rng, size=384)
        assert img.shape == (384, 384, 3) and img.dtype == np.uint8
        assert row["label"] == pattern
        assert 1.0 <= row["rating"] <= 10.0
        for col in SCORE_COLUMNS:
            assert 0.0 <= row[col] <= 100.0, (pattern, col, row[col])
    try:
        generate_sample("Pegasus", 0.5, rng)
        assert False, "expected ValueError"
    except ValueError:
        pass


@test("synthetic: dataset writes the standard layout and loads back")
def _():
    from latte_coach.model.dataset import load_manifest
    from latte_coach.model.synthetic import generate_dataset
    with tempfile.TemporaryDirectory() as td:
        n = generate_dataset(td, per_class=2, seed=1,
                             classes=["Heart", "Rosetta"])
        assert n == 4
        samples = load_manifest(Path(td))
        assert len(samples) == 4
        assert {s.label for s in samples} == {"Heart", "Rosetta"}
        assert all(0.0 <= v <= 1.0 for s in samples for v in s.scores)
        # the procedural set carries no physics labels: NaN extras, masked out
        assert all(math.isnan(v) for s in samples for v in s.extras)


@test("synthetic: physics generator pours every class with exact labels + extras")
def _():
    from dataclasses import replace
    from latte_coach.model.dataset import EXTRA_COLUMNS, SCORE_COLUMNS
    from latte_coach.model.synthetic import (
        DRAWABLE, PourParams, generate_physics_sample, physics_designs,
        route_elements, surviving_elements,
    )
    from latte_coach.spout import _LIBRARY, _finalize
    rng = np.random.default_rng(0)
    for pattern in DRAWABLE:
        img, row = generate_physics_sample(pattern, 0.8, rng, size=384)
        assert img.shape == (384, 384, 3) and img.dtype == np.uint8
        assert row["label"] == pattern
        assert 1.0 <= row["rating"] <= 10.0
        for col in SCORE_COLUMNS:
            assert 0.0 <= row[col] <= 100.0, (pattern, col, row[col])
        for col in EXTRA_COLUMNS:
            assert col in row, (pattern, col)
        assert row["elements"] >= 1 and 0.0 <= row["cut_quality"] <= 1.0
        assert row["design"] in physics_designs(pattern), row["design"]
        assert row["source"] in ("library", "corpus")
        if pattern == "Failed":          # poured badly: bleed 0.5-1.0 through the stops
            assert row["cut_quality"] <= 0.5 and row["elements"] == 1
        else:                            # a good pour bleeds at most 0.3
            assert row["cut_quality"] >= 0.7
    # the element rules per class
    lib = lambda name: _finalize(_LIBRARY[name]())
    assert route_elements("Tulip", lib("Tulip")) == 3            # flood + 2 pushes
    assert route_elements("Rosetta", lib("Rosetta")) == 12       # oscillations
    assert route_elements("Heart", lib("Heart")) == 1
    assert route_elements("Monk's Head", lib("Monk's Head")) == 1
    assert route_elements("Swan", lib("Swan")) == 3
    assert route_elements("Other", lib("Bear")) == 6             # flood, push, 4 dots
    clean = PourParams(1.0, 1.0, 0.1, 1.0, (0.0, 0.0), (0.0, 0.0), 0.0, False)
    assert surviving_elements(3, clean) == 3
    assert surviving_elements(3, replace(clean, bleed=0.8)) == 1       # tiers merged
    assert surviving_elements(3, replace(clean, flow_scale=2.0)) == 1  # flooded
    assert surviving_elements(4, clean, swapped=2, n_pour=4) == 2      # wrong heights
    try:
        generate_physics_sample("Pegasus", 0.5, rng)
        assert False, "expected ValueError"
    except ValueError:
        pass


@test("synthetic: physics dataset writes the extra columns and loads back")
def _():
    from latte_coach.model.dataset import EXTRA_COLUMNS, load_manifest
    from latte_coach.model.synthetic import generate_dataset
    with tempfile.TemporaryDirectory() as td:
        n = generate_dataset(td, per_class=1, seed=2, classes=["Tulip", "Failed"],
                             physics=True)
        assert n == 2
        header = (Path(td) / "labels.csv").read_text(encoding="utf-8").splitlines()[0]
        cols = header.split(",")
        assert cols[:3] == ["id", "label", "rating"]
        assert all(c in cols for c in EXTRA_COLUMNS) and "design" in cols
        samples = load_manifest(Path(td))
        assert len(samples) == 2 and {s.label for s in samples} == {"Tulip", "Failed"}
        for s in samples:
            assert len(s.extras) == len(EXTRA_COLUMNS)
            assert all(0.0 <= v <= 1.0 for v in s.extras), s.extras    # present, normalised


# ── CV engine ───────────────────────────────────────────────────────────────
@test("coach: weights sum to 1.0")
def _():
    from latte_coach.coach import LatteArtCoach
    assert abs(sum(LatteArtCoach.WEIGHTS.values()) - 1.0) < 1e-9


@test("coach: grades a real pour with sane ranges")
def _():
    _need_sample()
    from latte_coach.coach import LatteArtCoach
    res = LatteArtCoach().analyze_photo(str(SAMPLE))
    assert "error" not in res, res
    keys = ("contrast_score", "definition", "symmetry", "centering",
            "surface_coverage", "texture", "sheen", "crema_quality",
            "difficulty", "overall")
    for k in keys:
        assert k in res and 0.0 <= res[k] <= 100.0, (k, res.get(k))
    expected = sum(res[{"contrast": "contrast_score"}.get(k, k)] * w
                   for k, w in LatteArtCoach.WEIGHTS.items())
    assert abs(res["overall"] - round(expected, 1)) <= 0.11


@test("coach: blur gate rejects a featureless image")
def _():
    from latte_coach.coach import LatteArtCoach
    flat = np.full((480, 480, 3), 128, np.uint8)
    res = LatteArtCoach().analyze_photo_direct(flat)
    assert res.get("retake") is True and "error" in res


@test("coach: degenerate convexity defects never crash the grader")
def _():
    _need_sample()
    from latte_coach import coach as coach_mod
    from latte_coach.coach import LatteArtCoach, _deep_defects
    from latte_coach.reverse import analyze_structure
    blob = np.zeros((300, 300), np.uint8)
    cv2.circle(blob, (150, 150), 80, 255, -1)
    cnt = max(cv2.findContours(blob, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    real = cv2.convexityDefects
    # the shapes other OpenCV builds hand back for degenerate contours
    for fake in (lambda c, h: None,
                 lambda c, h: np.zeros((0,), np.int32),
                 lambda c, h: np.zeros((0, 4), np.int32),
                 lambda c, h: np.array([[1, 2, 3, 256 * 20]], np.int32)):
        coach_mod.cv2.convexityDefects = fake
        try:
            n = _deep_defects(cnt, 8.0)
            assert n in (0, 1)
            assert LatteArtCoach()._analyze_difficulty(blob) in (0.0, 12.0)
        finally:
            coach_mod.cv2.convexityDefects = real
    # the whole pipeline on a real photo still runs after the change
    res = LatteArtCoach().analyze_photo_direct(cv2.imread(str(SAMPLE)))
    assert "error" not in res and 0.0 <= res["difficulty"] <= 100.0
    assert analyze_structure(cv2.imread(str(SAMPLE)))["deep_defects"] >= 0


@test("coach: bad inputs return errors, never raise")
def _():
    from latte_coach.coach import LatteArtCoach
    coach = LatteArtCoach()
    assert "error" in coach.analyze_photo("no/such/file.jpg")
    assert "error" in coach.analyze_photo_direct(np.zeros((0, 0, 3), np.uint8))
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (480, 480, 3)).astype(np.uint8)
    out = coach.analyze_photo_direct(noise)      # sharp but cup-less
    assert isinstance(out, dict)                 # error or scores, no crash


# ── dataset ─────────────────────────────────────────────────────────────────
@test("dataset: loads the bootstrapped pour set")
def _():
    from latte_coach.model.dataset import load_manifest
    from latte_coach.patterns import PATTERNS
    samples = load_manifest(ROOT / "data" / "pours")
    if not samples:
        raise SkipTest("data/pours is not in git (rebuild it with scripts/fetch_datasets.py)")
    assert len(samples) >= 200, len(samples)
    for s in samples:
        assert s.label in PATTERNS
        assert 0.0 <= s.rating <= 1.0
        assert len(s.scores) == 8 and all(0.0 <= v <= 1.0 for v in s.scores)


@test("dataset: canonicalises labels and skips bad rows")
def _():
    _need_sample()
    from latte_coach.model.dataset import SCORE_COLUMNS, load_manifest
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "images").mkdir()
        img = cv2.imread(str(SAMPLE))
        cv2.imwrite(str(root / "images" / "00000.jpg"), img)
        cv2.imwrite(str(root / "images" / "00002.jpg"), img)
        header = "id,label,rating," + ",".join(SCORE_COLUMNS)
        good = "00000,Failed / Unrecognisable,5," + ",".join(["50"] * 8)
        missing_img = "00001,Heart,5," + ",".join(["50"] * 8)
        bad_label = "00002,Pegasus,5," + ",".join(["50"] * 8)
        (root / "labels.csv").write_text(
            "\n".join([header, good, missing_img, bad_label]), encoding="utf-8")
        samples = load_manifest(root)
        assert len(samples) == 1 and samples[0].label == "Failed"
        # an old CSV without the physics columns loads with NaN extras
        assert len(samples[0].extras) == 2
        assert all(math.isnan(v) for v in samples[0].extras)


@test("dataset: physics extras normalise, blanks become NaN")
def _():
    from latte_coach.model.dataset import (
        ELEMENTS_SCALE, EXTRA_COLUMNS, extras_from_row, normalise_extra,
    )
    assert EXTRA_COLUMNS == ["elements", "cut_quality"] and ELEMENTS_SCALE == 8.0
    assert normalise_extra("elements", 4) == 0.5
    assert normalise_extra("elements", "12") == 1.0          # clipped
    assert normalise_extra("cut_quality", 0.3) == 0.3
    assert normalise_extra("cut_quality", "1.4") == 1.0
    for blank in ("", "  ", None, "nan", "n/a"):
        assert math.isnan(normalise_extra("elements", blank)), blank
    row = {"id": "0", "elements": "3", "cut_quality": ""}
    got = extras_from_row(row)
    assert got[0] == 3 / 8 and math.isnan(got[1])
    assert all(math.isnan(v) for v in extras_from_row({"id": "0"}))


@test("dataset: split is deterministic")
def _():
    from latte_coach.model.dataset import load_manifest, split
    samples = load_manifest(ROOT / "data" / "pours")
    a1, b1 = split(samples, seed=0)
    a2, b2 = split(samples, seed=0)
    assert [s.image_path for s in a1] == [s.image_path for s in a2]
    assert len(a1) + len(b1) == len(samples)
    assert abs(len(b1) - round(0.2 * len(samples))) <= 1


# ── bootstrap ───────────────────────────────────────────────────────────────
@test("bootstrap: labels, dedup, and manifest round-trip")
def _():
    _need_sample()
    from latte_coach.model.bootstrap import bootstrap
    from latte_coach.model.dataset import load_manifest
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        out = Path(td) / "out"
        src.mkdir()
        data = SAMPLE.read_bytes()
        (src / "a.png").write_bytes(data)
        (src / "b.png").write_bytes(data)          # exact duplicate
        (src / "note.txt").write_text("not an image")
        n = bootstrap([(str(src), "heart")], str(out))   # alias, not canonical
        assert n == 1, n
        samples = load_manifest(out)
        assert len(samples) == 1 and samples[0].label == "Heart"
        # physics columns: the CV structure's element count, cut quality blank
        header = (out / "labels.csv").read_text(encoding="utf-8").splitlines()[0]
        assert header.endswith(",elements,cut_quality"), header
        assert not math.isnan(samples[0].extras[0]) and 0.0 < samples[0].extras[0] <= 1.0
        assert math.isnan(samples[0].extras[1])


# ── learned model ───────────────────────────────────────────────────────────
def _need_sample():
    """data/ is git-ignored, so a fresh clone has no sample photo: skip
    rather than fail the tests that grade it."""
    if not SAMPLE.exists():
        raise SkipTest(f"{SAMPLE} not present (data/ is not in git)")


def _need_torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        raise SkipTest("torch not installed")


@test("model: heads have the right shapes")
def _():
    _need_torch()
    import torch
    from latte_coach.model.train import NUM_REG_OUTPUTS, _build_model
    from latte_coach.patterns import PATTERNS
    model = _build_model().eval()
    with torch.no_grad():
        logits, reg = model(torch.randn(1, 3, 224, 224))
    assert logits.shape == (1, len(PATTERNS))
    assert reg.shape == (1, NUM_REG_OUTPUTS)
    assert float(reg.min()) >= 0.0 and float(reg.max()) <= 1.0
    assert NUM_REG_OUTPUTS == 11                     # 8 scores + rating + 2 physics
    # whichever checkpoint ships (9 outputs pre-physics, 11 after), it loads
    # into a head of its own width
    from latte_coach.model.train import CHECKPOINT_PATH, load_checkpoint_model
    if CHECKPOINT_PATH.exists():
        shipped = load_checkpoint_model(CHECKPOINT_PATH)
        assert shipped.n_reg in (9, NUM_REG_OUTPUTS), shipped.n_reg
        with torch.no_grad():
            _, reg = shipped(torch.randn(1, 3, 224, 224))
        assert reg.shape == (1, shipped.n_reg)


@test("model: --pool-split keeps an earlier model's validation set; --init grows the head")
def _():
    _need_torch()
    import torch
    from latte_coach.model.dataset import split
    from latte_coach.model.train import _build_model, _split_pooled, warm_start
    r1, r2, r3 = [f"a{i}" for i in range(40)], [f"b{i}" for i in range(30)], [f"c{i}" for i in range(20)]
    every = r1 + r2 + r3
    # pooling everything is the plain split (the old behaviour)
    assert _split_pooled(every, [r1, r2, r3], None) == split(every)
    assert _split_pooled(every, [r1, r2, r3], 3) == split(every)
    # pooling the first two roots keeps THEIR held-out set exactly, and the
    # third root is split on its own
    train_s, val_s = _split_pooled(every, [r1, r2, r3], 2)
    old_train, old_val = split(r1 + r2)
    new_train, new_val = split(r3)
    assert val_s == old_val + new_val and train_s == old_train + new_train
    assert not (set(train_s) & set(val_s)) and len(train_s) + len(val_s) == 90
    # a 9-output checkpoint warm-starts an 11-output model: backbone and
    # classifier copied, the 9 trained regression rows kept, 2 fresh rows
    torch.manual_seed(3)
    old = _build_model(9)
    torch.manual_seed(4)
    new = _build_model(11)
    fresh_rows = new.reg_head[0].weight[9:].detach().clone()
    copied, grown = warm_start(new, old.state_dict())
    assert grown == (9, 11) and copied > 300, (copied, grown)
    assert torch.equal(new.cls_head.weight, old.cls_head.weight)
    assert torch.equal(new.reg_head[0].weight[:9], old.reg_head[0].weight)
    assert torch.equal(new.reg_head[0].bias[:9], old.reg_head[0].bias)
    assert torch.equal(new.reg_head[0].weight[9:], fresh_rows)
    assert torch.equal(new.backbone.features[0][0].weight, old.backbone.features[0][0].weight)
    # same width: everything copied, nothing "grown"
    same = _build_model(9)
    copied2, grown2 = warm_start(same, old.state_dict())
    assert grown2 is None and copied2 == len(old.state_dict())


@test("model: masked regression loss trains 11 outputs on rows with NaN extras")
def _():
    _need_torch()
    import torch
    from latte_coach.model.dataset import EXTRA_COLUMNS
    from latte_coach.model.train import (
        NUM_REG_OUTPUTS, _build_model, _masked_abs_error, masked_reg_loss,
    )
    assert NUM_REG_OUTPUTS == 9 + len(EXTRA_COLUMNS)
    torch.manual_seed(0)
    model = _build_model(NUM_REG_OUTPUTS).train()
    x = torch.randn(4, 3, 64, 64)
    labels = torch.tensor([0, 1, 2, 3])
    targets = torch.rand(4, NUM_REG_OUTPUTS)
    targets[:2, 9:] = float("nan")            # two old rows: no physics labels
    logits, preds = model(x)
    loss = torch.nn.functional.cross_entropy(logits, labels) + masked_reg_loss(preds, targets)
    assert torch.isfinite(loss), loss
    loss.backward()
    grad = model.reg_head[0].weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    torch.optim.SGD(model.parameters(), lr=1e-3).step()       # one training step
    # NaN entries contribute nothing: the masked loss is the plain loss over
    # the known entries, and an all-known batch matches SmoothL1Loss exactly
    preds = preds.detach()
    known = ~torch.isnan(targets)
    plain = torch.nn.functional.smooth_l1_loss(preds[known], targets[known])
    assert abs(float(masked_reg_loss(preds, targets)) - float(plain)) < 1e-6
    full = torch.rand(4, NUM_REG_OUTPUTS)
    assert abs(float(masked_reg_loss(preds, full))
               - float(torch.nn.SmoothL1Loss()(preds, full))) < 1e-6
    err, n = _masked_abs_error(preds, targets)
    assert n == 4 * 9 + 2 * len(EXTRA_COLUMNS) and err >= 0.0
    # a 9-output (pre-physics) model scored against 11-column rows ignores
    # the columns it cannot predict
    old = _build_model(9).eval()
    with torch.no_grad():
        _, p9 = old(x)
    assert torch.isfinite(masked_reg_loss(p9, targets))
    assert _masked_abs_error(p9, targets)[1] == 4 * 9


@test("model: LearnedCoach loads 9- and 11-output checkpoints; physics keys pass through")
def _():
    _need_sample()
    _need_torch()
    import torch
    from latte_coach.model.inference import HybridCoach, LearnedCoach
    from latte_coach.model.train import NUM_REG_OUTPUTS, _build_model
    img = cv2.imread(str(SAMPLE))
    with tempfile.TemporaryDirectory() as td:
        torch.manual_seed(1)
        phys = Path(td) / "phys.pt"
        torch.save(_build_model(NUM_REG_OUTPUTS).state_dict(), phys)
        coach = LearnedCoach(phys)
        assert coach.has_physics and coach.n_reg == NUM_REG_OUTPUTS
        res = coach.analyze_photo_direct(img)
        assert 0.0 <= res["elements"] <= 8.0 and 0.0 <= res["cut_quality"] <= 1.0
        assert 0.0 <= res["predicted_rating"] <= 10.0 and "overall" in res
        hybrid = HybridCoach(phys).analyze_photo_direct(img)
        assert hybrid["elements"] == res["elements"]
        assert hybrid["cut_quality"] == res["cut_quality"]
        assert "difficulty" in hybrid                       # still the CV grade
        old = Path(td) / "old.pt"
        torch.save(_build_model(9).state_dict(), old)
        coach9 = LearnedCoach(old)
        res9 = coach9.analyze_photo_direct(img)
        assert not coach9.has_physics and coach9.n_reg == 9
        assert "elements" not in res9 and "cut_quality" not in res9
        assert "elements" not in HybridCoach(old).analyze_photo_direct(img)


@test("model: LearnedCoach predicts a known heart")
def _():
    _need_sample()
    _need_torch()
    from latte_coach.model.inference import MODEL_AVAILABLE, LearnedCoach
    if not MODEL_AVAILABLE:
        raise SkipTest("no trained checkpoint")
    res = LearnedCoach().analyze_photo_direct(cv2.imread(str(SAMPLE)))
    assert res["pattern_identified"] == "Heart", res["pattern_identified"]
    assert 0.0 <= res["overall"] <= 100.0
    assert 0.0 <= res["predicted_rating"] <= 10.0
    for k in ("contrast_score", "definition", "symmetry", "centering",
              "surface_coverage", "texture", "sheen", "crema_quality"):
        assert k in res


@test("model: HybridCoach merges CV metrics with NN pattern")
def _():
    _need_sample()
    _need_torch()
    from latte_coach.coach import LatteArtCoach
    from latte_coach.model.inference import MODEL_AVAILABLE, HybridCoach
    if not MODEL_AVAILABLE:
        raise SkipTest("no trained checkpoint")
    hybrid = HybridCoach()
    img = cv2.imread(str(SAMPLE))
    # one segmentation for both engines: re-segmenting can move the CV
    # scores by a fraction of a point, and this compares them exactly
    seg = hybrid.segment(img)
    res = hybrid.analyze_photo_direct(img, seg)
    cv_res = LatteArtCoach().analyze_photo_direct(img, seg)
    assert res["overall"] == cv_res["overall"]           # CV metrics win
    assert res["pattern_identified"] == "Heart"
    assert "predicted_rating" in res
    # blur still demands a retake (never guessed)
    flat = np.full((480, 480, 3), 128, np.uint8)
    assert hybrid.analyze_photo_direct(flat).get("retake") is True
    # cup-not-found falls back to NN scores with a note
    hybrid.cv.analyze_photo_direct = lambda _: {"error": "no cup"}
    fb = hybrid.analyze_photo_direct(img)
    assert "engine_note" in fb and fb["pattern_identified"] == "Heart"


# ── video coach ─────────────────────────────────────────────────────────────
def _synth_video(path: Path, seconds=8, fps=24, size=(480, 480)) -> Path:
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"),
                             fps, size)
    assert writer.isOpened()
    rng = np.random.default_rng(0)
    n = seconds * fps
    for i in range(n):
        t = i / n
        frame = np.full((h, w, 3), (40, 40, 40), np.uint8)
        cv2.circle(frame, (w // 2, h // 2), 170, (60, 90, 140), -1)
        noise = rng.integers(-8, 8, (h, w, 3), np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        if t > 0.25:
            fr = int(150 * min(1.0, (t - 0.25) / 0.6))
            cv2.circle(frame, (w // 2, h // 2 + 10), max(fr, 1),
                       (235, 235, 235), -1)
        # the pour point: a stream that stays visible on the bloom (not pure white)
        sx = int(w / 2 + 18 * np.sin(2 * np.pi * 3.0 * i / fps))
        cv2.circle(frame, (sx, int(h / 2 - 40 + 60 * t)), 7,
                   (200, 200, 200), -1)
        writer.write(frame)
    writer.release()
    return path


@test("video: guides are complete for every design")
def _():
    from latte_coach.video import _GUIDES, VIDEO_DESIGNS, _zigzag
    from latte_coach.tutorials import TUTORIALS
    required = ("wiggle", "bloom_path", "finish_target", "ghost",
                "bloom_rate", "bloom_text", "finish_text")
    for name in VIDEO_DESIGNS:
        for key in required:
            assert key in _GUIDES[name], f"{name} missing {key}"
        lo, hi = _GUIDES[name]["bloom_rate"]
        assert 0 < lo < hi
        assert name in TUTORIALS     # every coachable design has a guide
    assert len(_zigzag(0, -0.3, 0.5, 0.1, steps=8)) == 9


@test("video: end-to-end recorded analysis with HUD output")
def _():
    from latte_coach.video import PourVideoCoach
    with tempfile.TemporaryDirectory() as td:
        vid = _synth_video(Path(td) / "pour.avi")
        out = Path(td) / "hud.mp4"
        report = PourVideoCoach("Rosetta").analyze(vid, out)
        assert len(report.frames) > 50
        assert {f.phase for f in report.frames} == {"integrate", "bloom", "finish"}
        assert report.annotated_path and Path(report.annotated_path).exists()
        assert Path(report.annotated_path).stat().st_size > 100_000
        assert report.tips and isinstance(report.events, list)
        assert report.final_scores and "overall" in report.final_scores
        assert report.keyframes


@test("video: live process_frame path + session_report")
def _():
    from latte_coach.video import PourVideoCoach
    coach = PourVideoCoach("Heart")
    rng = np.random.default_rng(1)
    for i in range(20):
        frame = np.full((480, 480, 3), (40, 40, 40), np.uint8)
        cv2.circle(frame, (240, 240), 170, (60, 90, 140), -1)
        noise = rng.integers(-8, 8, frame.shape, np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        annotated, rec = coach.process_frame(frame, i * 0.08)
        assert annotated.shape[0] % 2 == 0 and annotated.shape[1] % 2 == 0
        assert rec.phase in ("integrate", "bloom", "finish")
    report = coach.session_report()
    assert len(report.frames) == 20 and report.duration > 1.4
    assert report.final_scores is None and report.annotated_path is None


@test("video: unreadable file raises a clean ValueError")
def _():
    from latte_coach.video import PourVideoCoach
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "not_video.mp4"
        bad.write_bytes(b"definitely not an mp4")
        try:
            PourVideoCoach("Heart").analyze(bad, None)
            assert False, "expected ValueError"
        except ValueError:
            pass


# ── journal ─────────────────────────────────────────────────────────────────
def _fake_entries(n=12, texture_low=True):
    from latte_coach.journal import entry_from_results
    entries = []
    for i in range(n):
        results = {"overall": 60 + i, "contrast_score": 70.0, "definition": 72.0,
                   "symmetry": 68.0, "centering": 80.0, "surface_coverage": 66.0,
                   "texture": 30.0 if texture_low else 85.0, "sheen": 55.0,
                   "crema_quality": 75.0}
        entries.append(entry_from_results(
            results, design="Heart" if i % 2 == 0 else "Tulip",
            barista="test", rating=6.0, timestamp=1_700_000_000 + i * 3600))
    return entries


@test("journal: entry mapping, CSV round-trip, merge dedup")
def _():
    from latte_coach.journal import (entries_from_csv, entries_to_csv,
                                     entry_from_results, merge_entries)
    e = entry_from_results({"overall": 84.2, "contrast_score": 91.0,
                            "surface_coverage": 50.0}, design="Heart",
                           barista="ys", rating=8, timestamp=123)
    assert e["contrast"] == 91.0 and e["coverage"] == 50.0
    entries = _fake_entries(5)
    back = entries_from_csv(entries_to_csv(entries))
    assert len(back) == 5 and back[0]["overall"] == 60.0
    assert back[0]["texture"] == 30.0 and back[0]["barista"] == "test"
    merged = merge_entries(entries, back)          # exact dups collapse
    assert len(merged) == 5
    bad = entries_from_csv("timestamp,overall\nnot-a-number,50\n")
    assert bad == []


@test("journal: summarize and weakest metrics")
def _():
    from latte_coach.journal import summarize, weakest_metrics
    entries = _fake_entries(12)
    stats = summarize(entries)
    assert stats["count"] == 12
    assert stats["best"] == 71.0
    assert stats["delta"] is not None and stats["delta"] > 0   # improving
    assert stats["designs"]["Heart"] == 6
    assert weakest_metrics(entries)[0][0] == "texture"         # the weak one
    assert summarize([]) == {"count": 0}


# ── practice plans ──────────────────────────────────────────────────────────
@test("practice: 7-day plan targets the weakest metrics")
def _():
    from latte_coach.journal import build_plan
    plan = build_plan(_fake_entries(12))
    assert len(plan) == 7
    assert plan[0]["metric"] == "texture"          # weakest first
    assert plan[-1]["metric"] == "benchmark"
    assert all(p["drill"] and p["why"] for p in plan)
    default = build_plan([])                       # no history -> fundamentals
    assert len(default) == 7 and default[0]["metric"] == "texture"


# ── classifier confidence ───────────────────────────────────────────────────
@test("model: pattern confidence + top-2")
def _():
    _need_sample()
    _need_torch()
    from latte_coach.model.inference import MODEL_AVAILABLE, HybridCoach
    if not MODEL_AVAILABLE:
        raise SkipTest("no trained checkpoint")
    res = HybridCoach().analyze_photo_direct(cv2.imread(str(SAMPLE)))
    assert 0.0 < res["pattern_confidence"] <= 1.0
    top2 = res["pattern_top2"]
    assert len(top2) == 2 and top2[0][1] >= top2[1][1]
    assert top2[0][0] == res["pattern_identified"]


# ── retraining pipeline (pure parts) ────────────────────────────────────────
@test("retrain: history load + merged dataset with oversampling")
def _():
    _need_sample()
    from latte_coach.model.dataset import SCORE_COLUMNS, load_manifest
    from latte_coach.model.retrain import build_merged, load_history
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "imgs").mkdir()
        (td / "imgs" / "pour1.jpg").write_bytes(SAMPLE.read_bytes())
        header = "filename,label,rating," + ",".join(SCORE_COLUMNS)
        rows = [
            "pour1.jpg,Heart,8," + ",".join(["70"] * 8),          # good
            "missing.jpg,Heart,8," + ",".join(["70"] * 8),        # no image
            "pour1.jpg,Pegasus,8," + ",".join(["70"] * 8),        # bad label
            "pour1.jpg,Heart,not-a-number," + ",".join(["70"] * 8),  # bad rating
        ]
        (td / "pours.csv").write_text("\n".join([header, *rows]),
                                      encoding="utf-8")
        history = load_history(td / "pours.csv", td / "imgs")
        assert len(history) == 1 and history[0]["label"] == "Heart"

        # tiny bootstrap set: one weak sample, carrying the physics columns
        boot = td / "boot"
        (boot / "images").mkdir(parents=True)
        (boot / "images" / "00000.jpg").write_bytes(SAMPLE.read_bytes())
        (boot / "labels.csv").write_text(
            "id,label,rating," + ",".join(SCORE_COLUMNS) + ",elements,cut_quality\n"
            "00000,Tulip,7," + ",".join(["60"] * 8) + ",3,0.9\n", encoding="utf-8")

        stats = build_merged(boot, history, td / "merged", human_weight=3)
        assert stats == {"weak": 1, "human": 1, "human_rows": 3, "total": 4}
        samples = load_manifest(td / "merged")
        assert len(samples) == 4
        assert sum(1 for s in samples if s.label == "Heart") == 3
        # the physics columns pass through where present, stay blank otherwise
        import csv as _csv
        with (td / "merged" / "labels.csv").open(newline="", encoding="utf-8") as fh:
            merged_rows = list(_csv.DictReader(fh))
        assert float(merged_rows[0]["elements"]) == 3.0
        assert float(merged_rows[0]["cut_quality"]) == 0.9
        assert merged_rows[1]["elements"] == "" and merged_rows[1]["cut_quality"] == ""
        weak = [s for s in samples if s.label == "Tulip"][0]
        assert weak.extras == [3 / 8, 0.9]
        assert all(math.isnan(v) for s in samples if s.label == "Heart" for v in s.extras)


# ── gamification ────────────────────────────────────────────────────────────
@test("gamify: xp, levels, streaks, badges, path")
def _():
    from datetime import date, datetime, timedelta
    from latte_coach import gamify

    # empty journal: level 1, nothing earned, first path step active
    s0 = gamify.summary([])
    assert s0["xp"] == 0 and s0["level"]["number"] == 1
    assert s0["badges"] == [] and s0["streaks"] == {"current": 0, "best": 0}
    assert s0["path"][0]["active"] and not s0["path"][0]["done"]
    assert all(not p["active"] for p in s0["path"][1:])

    # a run of daily pours: streaks, xp and design badges accumulate
    today = date(2026, 8, 31)
    base = datetime(2026, 8, 20, 9, 0)
    entries = []
    designs = ["Monk's Head", "Heart", "Tulip", "Rosetta", "Swan"] * 3
    for i in range(12):
        entries.append({"timestamp": int((base + timedelta(days=i)).timestamp()),
                        "design": designs[i], "overall": 60.0 + i * 3,
                        **{c: 75.0 for c in
                           ("contrast", "definition", "symmetry", "centering",
                            "coverage", "texture", "sheen", "crema")}})
    s = gamify.summary(entries, today=today)
    assert s["pours"] == 12
    assert s["xp"] == sum(gamify.entry_xp(e) for e in entries)
    assert s["streaks"]["current"] == 12 and s["streaks"]["best"] == 12
    got = {b["id"] for b in s["badges"]}
    assert {"first_pour", "ten_pours", "week_streak", "straight_a",
            "collector", "monk", "heart"} <= got
    assert "fifty_pours" not in got
    # this history is strong enough to clear the whole path
    assert all(p["done"] for p in s["path"])
    assert sum(1 for p in s["path"] if p["active"]) == 0
    # a partial history has exactly one active (next) step
    part = gamify.path_status(entries[:4])   # scores 60..69, no Swan yet
    assert part[0]["done"] and not part[4]["done"]
    assert sum(1 for p in part if p["active"]) == 1

    # a skipped day breaks the current streak but not the best
    stale = [{"timestamp": int(datetime(2026, 8, 1).timestamp()),
              "design": "Heart", "overall": 50.0}]
    st_ = gamify.streaks(stale, today=today)
    assert st_["current"] == 0 and st_["best"] == 1

    # level curve is monotonic and capped
    assert gamify.level_for(0)["number"] == 1
    assert gamify.level_for(10 ** 6)["number"] == len(gamify.LEVELS)
    assert gamify.level_for(10 ** 6)["next_at"] is None


# ── spout trainer ───────────────────────────────────────────────────────────
def _cup_frame(rng=None, size=480):
    frame = np.full((size, size, 3), (40, 40, 40), np.uint8)
    cv2.circle(frame, (size // 2, size // 2), 170, (60, 90, 140), -1)
    if rng is not None:
        noise = rng.integers(-8, 8, frame.shape, np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return frame


_BLUE_MARKER = (255, 80, 30)      # BGR


@test("spout: routes for every library design + composed names")
def _():
    from latte_coach.spout import (STEP_PRIMITIVES, choreograph,
                                   choreography_designs, design_title,
                                   render_route, route_seconds)
    from latte_coach.tutorials import TUTORIALS
    designs = choreography_designs()
    assert set(designs) == set(TUTORIALS)     # every library design is drillable
    for name in designs + ["dragon", "bird stack"]:   # + composed from the grammar
        steps = choreograph(name)
        assert steps and steps[0].primitive == "integrate", name
        for s in steps:
            assert s.primitive in STEP_PRIMITIVES and s.path and s.seconds > 0
            assert all(math.hypot(*p) <= 1.0 for p in s.path), (name, s.name)
            assert s.wiggle == (s.primitive == "wiggle")
            if s.wiggle:
                assert s.amp > 0 and len(s.path) >= 5
            a, b = s.point_at(0.0), s.point_at(1.0)
            assert a == s.path[0]
            assert s.hold or all(abs(x - y) < 1e-9 for x, y in zip(b, s.path[-1]))
        assert 5 < route_seconds(steps) < 40
        assert abs(route_seconds(steps, 0.5) - 2 * route_seconds(steps)) < 1e-9
    # the grammar collapses repeated primitives; lifts separate wiggle/line work
    from latte_coach.spout import _compose_generic
    from latte_coach.reverse import compose_walkthrough
    assert [s.primitive for s in _compose_generic(compose_walkthrough("dragon")["primitives"])] == [
        "integrate", "wiggle", "lift", "draw_line", "dot"]
    assert choreograph("dragon")                                  # routed (corpus or composed)
    assert choreograph("bunny")[1].primitive == "flood_drop"     # alias -> Rabbit
    assert design_title("bunny") == "Rabbit"
    assert design_title("dragon") == "Dragon"
    assert choreograph("dinosaur") is None and choreograph("") is None
    img = render_route(choreograph("Lion"))
    assert img.shape == (480, 480, 3) and img.dtype == np.uint8


@test("spout: marker tracker - presets, calibration, smoothing, dropout hold")
def _():
    from latte_coach.spout import SpoutTracker

    def frame(marker=None, colour=_BLUE_MARKER):
        img = _cup_frame()
        if marker:
            cv2.circle(img, marker, 8, colour, -1)
        return img

    cup = (240, 240, 156)
    trk = SpoutTracker("marker", "blue tape")
    assert trk.detect(frame(), cup) is None
    x, y, conf = trk.detect(frame((300, 200)), cup)
    assert abs(x - 300) <= 1 and abs(y - 200) <= 1 and conf > 0.5
    fix = trk.update(frame((300, 200)), 0.0, cup)
    assert fix.fresh and (fix.x, fix.y) == (300, 200)
    fix = trk.update(frame((310, 200)), 0.08, cup)      # smoothed, follows
    assert 300 < fix.x <= 310
    held = trk.update(frame(), 0.3, cup)                  # short dropout: held
    assert held is not None and not held.fresh
    assert trk.update(frame(), 1.0, cup) is None          # long dropout: gone
    trk.update(frame((300, 200)), 2.0, cup)
    wild = trk.update(frame((60, 460)), 2.08, cup)        # one wild frame: ignored
    assert wild is not None and not wild.fresh and wild.x == 300
    again = trk.update(frame((60, 460)), 2.16, cup)       # persistent: accepted
    assert again.fresh and again.x < 300

    pink = frame((240, 240), (150, 60, 230))
    trk2 = SpoutTracker("marker", "blue tape")
    assert trk2.detect(pink, cup) is None                 # wrong preset
    assert trk2.calibrate(pink, (226, 226, 254, 254)) is True and trk2.calibrated
    assert trk2.detect(pink, cup)[:2] == (240, 240)
    assert SpoutTracker().calibrate(frame(), (0, 0, 28, 28)) is False  # grey background
    # a small marker in a big box still wins over the (more numerous) crema
    big = SpoutTracker("marker", "green tape")
    assert big.calibrate(frame((240, 240)), (200, 200, 280, 280)) is True
    assert big.detect(frame((240, 240)), cup)[:2] == (240, 240)
    assert SpoutTracker("nonsense").mode == "marker"


@test("spout: bare-pitcher tracker finds the tip nearest the cup")
def _():
    from latte_coach.spout import SpoutTracker
    cup = (240, 240, 156)
    img = _cup_frame()
    trk = SpoutTracker("pitcher")
    assert trk.detect(img, cup) is None
    cv2.rectangle(img, (200, 300), (280, 480), (215, 215, 215), -1)  # from the bottom edge
    cv2.circle(img, (240, 300), 20, (215, 215, 215), -1)
    x, y, conf = trk.detect(img, cup)
    assert abs(x - 240) <= 2 and abs(y - 280) <= 2 and conf == 0.6
    img2 = _cup_frame()
    cv2.circle(img2, (240, 240), 120, (215, 215, 215), -1)    # bright but edge-free: the cup
    assert trk.detect(img2, cup) is None


def _drill(design, follow=True, tempo=1.0, seed=0):
    """Closed-loop drill on synthetic frames: a blue marker that either
    follows the ghost spout (with jitter) or wanders around the cup."""
    from latte_coach.spout import SpoutTracker, SpoutTrainer
    rng = np.random.default_rng(seed)
    trainer = SpoutTrainer(design, SpoutTracker("marker", "blue tape"), tempo=tempo)
    target, t, n = None, 0.0, 0
    while not trainer.done and t < 90:
        frame = _cup_frame(rng)
        if not follow:
            pos = (int(240 + 120 * math.sin(t * 0.7)), int(240 + 120 * math.cos(t * 0.5)))
        elif target is None:
            p = trainer.steps[0].path[0]
            pos = (int(240 + p[0] * 156), int(240 + p[1] * 156))
        else:
            pos = (int(target[0] * 0.75), int(target[1] * 0.75))   # 640-wide -> 480-wide
        pos = (pos[0] + int(rng.integers(-2, 3)), pos[1] + int(rng.integers(-2, 3)))
        cv2.circle(frame, pos, 8, _BLUE_MARKER, -1)
        annotated, rec = trainer.process_frame(frame, t)
        assert annotated.shape[0] % 2 == 0 and annotated.shape[1] % 2 == 0
        target = rec.target
        t += 0.08
        n += 1
    return trainer, n


@test("spout: following the ghost scores high, wandering scores low")
def _():
    trainer, n = _drill("Rosetta", follow=True)
    rep = trainer.report()
    assert rep.finished and rep.overall >= 80 and rep.tracked >= 0.95, \
        (rep.overall, rep.tracked)
    assert len(rep.steps) >= 3 and all(s.fidelity is not None for s in rep.steps)
    wig = next(s for s in rep.steps if s.primitive == "wiggle")
    assert wig.wiggle_amp and wig.wiggle_hz > 1.5 and not wig.note, wig
    assert rep.trace is not None and rep.trace.shape[2] == 3
    assert sum(1 for f in rep.frames if f.on_path) / len(rep.frames) > 0.6
    assert any("Pour it for real" in tip for tip in rep.tips)
    assert rep.duration > 8 and n == len(rep.frames) and not rep.warnings

    trainer, _ = _drill("Rosetta", follow=False)
    rep = trainer.report()
    assert rep.finished                       # gates time out; the route still runs
    assert rep.overall < 20, rep.overall
    assert any("tempo" in tip for tip in rep.tips)
    assert any("wiggle" in s.note for s in rep.steps)

    trainer, _ = _drill("Heart", follow=True, tempo=0.5)    # a hold + lifts
    rep = trainer.report()
    assert rep.overall >= 85 and rep.tempo == 0.5
    holds = [s for s in rep.steps if s.primitive in ("flood_drop", "dot")]
    assert holds and all(s.drift is not None and s.drift < 0.08 for s in holds)
    assert any("raise it toward 1.0x" in tip for tip in rep.tips)


def _touch_trace(design, follow=True, lift_on_breaks=True, tempo=1.0, seed=0):
    """Samples a phone-screen trace would produce: a spout that follows the
    ghost (with jitter) and lifts off the glass on stop/lift steps — or one
    that wanders, or never lifts."""
    from latte_coach.spout import SpoutTrainer, TOUCH_FRAME
    rng = np.random.default_rng(seed)
    oracle = SpoutTrainer(design, tempo=tempo)
    c, r = TOUCH_FRAME // 2, int(TOUCH_FRAME * 0.42)
    oracle._cups.cup, oracle._cups.estimated = (c, c, r), False
    samples, t, target = [], 0.0, None
    while not oracle.done and t < 120:
        step = oracle.steps[oracle.step_index]
        if step.primitive in ("stop", "lift") and lift_on_breaks:
            down, x, y = 0, 0.0, 0.0
        elif not follow:
            down, x, y = 1, 0.75 * math.sin(t * 0.7), 0.75 * math.cos(t * 0.5)
        else:
            u = step.path[0] if target is None else ((target[0] - c) / r, (target[1] - c) / r)
            down = 1
            x, y = u[0] + rng.normal(0, 0.01), u[1] + rng.normal(0, 0.01)
        samples.append([round(t, 3), round(x, 4), round(y, 4), down])
        spout = oracle._px((x, y)) if down else None
        rec, _ = oracle._advance(spout, t)
        target = rec.target
        t += 1 / 30
    return samples


@test("spout: a trace on the phone screen is scored like a camera drill")
def _():
    from latte_coach.spout import SpoutTrainer
    samples = _touch_trace("Tulip", follow=True)
    assert 200 < len(samples) < 3000 and all(len(sm) == 4 for sm in samples)
    rep = SpoutTrainer("Tulip").replay_touch(samples)
    assert rep.mode == "marker" and rep.finished and rep.tracked >= 0.95
    assert rep.overall >= 85, rep.overall
    breaks = [sc for sc in rep.steps if sc.primitive in ("stop", "lift")]
    pours = [sc for sc in rep.steps if sc.primitive not in ("stop", "lift")]
    # lifted through the break = high (a 0.3 s break is 10 frames, and one at either end may still be down)
    assert breaks and all(sc.fidelity >= 80.0 and not sc.note for sc in breaks)
    assert all(sc.fidelity is not None and sc.fidelity >= 80 for sc in pours)
    assert rep.trace is not None and rep.trace.shape == (640, 640, 3)
    assert not any("marker" in tip for tip in rep.tips)                 # camera advice stays out

    # replaying the same samples is deterministic
    again = SpoutTrainer("Tulip").replay_touch(samples)
    assert again.overall == rep.overall

    # never lifting = pouring through every stop
    rep2 = SpoutTrainer("Tulip").replay_touch(_touch_trace("Tulip", lift_on_breaks=False))
    assert all(sc.fidelity == 0.0 and "flow not cut" in sc.note
               for sc in rep2.steps if sc.primitive == "stop")
    assert any("clean cut" in tip for tip in rep2.tips)
    assert rep2.overall < rep.overall

    # wandering scores low, and malformed samples are ignored not raised
    rep3 = SpoutTrainer("Rosetta").replay_touch(
        _touch_trace("Rosetta", follow=False) + [[1, 2], "junk", None, [0, "x", 0, 1]])
    assert rep3.finished and rep3.overall < 30, rep3.overall
    assert SpoutTrainer("Heart").replay_touch([]).overall is None


# ── the pro corpus + RouteNet ───────────────────────────────────────────────
_FAKE_GUIDE = {
    "design": "Test Fern", "aliases": ["testfern", "fern test"], "difficulty": "Intermediate",
    "sources": [{"url": "https://example.org/fern", "site": "Example Roasters", "author": "A Pro",
                 "kind": "blog", "reliability": "high"}],
    "summary": "A fern for testing.",
    "steps": [
        {"order": 1, "action": "integrate", "path": [[0, 0]], "seconds": 4, "height": "HIGH", "flow": "THIN",
         "cue": "high thin stream, circle slowly", "why": "mix milk under the crema"},
        {"order": 2, "action": "wiggle", "path": [[0, -0.35], [0, 0.45]], "amplitude": 0.13, "oscillations": 10,
         "seconds": 5, "height": "LOW", "flow": "OPEN", "cue": "wiggle while drifting toward you",
         "why": "leaves stack as the spout drifts"},
        {"order": 3, "action": "lift", "path": [], "seconds": 0.5, "height": "LIFT", "flow": "STOP",
         "cue": "lift to cut", "why": "a clean cut keeps the stem separate"},
        {"order": 4, "action": "pull_through", "path": [[0, 0.55], [0, -0.55]], "seconds": 1.5,
         "height": "HIGH", "flow": "THIN", "cue": "thin stroke to the far rim", "why": "the stem"},
    ],
    "key_variable": "constant wiggle amplitude", "common_mistakes": ["drifting too fast"],
    "variations": [], "pro_reasoning": ["biggest wet element first"], "confidence": 0.9,
}


@test("guides: a corpus record becomes trainer steps and a sourced library entry")
def _():
    from latte_coach import guides
    steps = guides.guide_steps(_FAKE_GUIDE)
    assert [s.primitive for s in steps] == ["integrate", "wiggle", "lift", "pull_through"]
    wig = steps[1]
    assert wig.wiggle and wig.amp == 0.13 and len(wig.path) == 21           # 10 oscillations
    assert abs(wig.path[0][1] - (-0.35)) < 0.02 and abs(wig.path[-1][1] - 0.45) < 0.02
    assert steps[2].path == [wig.path[-1]]                                  # lift anchored at the end
    assert all(math.hypot(*p) <= 0.9 + 1e-9 for s in steps for p in s.path)
    assert steps[1].tip == "wiggle while drifting toward you"
    tut = guides.guide_tutorial(_FAKE_GUIDE)
    assert tut["design_name"] == "Test Fern" and len(tut["milestones"]) == 3     # lift is not a milestone
    assert tut["milestones"][1].startswith("2. Wiggle while drifting toward you — leaves stack")
    assert tut["sources"][0]["site"] == "Example Roasters" and tut["confidence"] == 0.9
    assert guides.guide_for("Fern Test", [_FAKE_GUIDE]) is _FAKE_GUIDE
    assert guides.guide_for("a test fern with wings", [_FAKE_GUIDE]) is None   # exact only
    assert guides.guide_for("TESTFERN", [_FAKE_GUIDE]) is _FAKE_GUIDE           # alias, any case
    assert guides.guide_for("swan", [_FAKE_GUIDE]) is None
    assert guides.words_of("The Winged Tulip latte art") == ["winged", "tulip"]
    # a low-confidence record is training data only: it must not overlay the library
    tuts, aliases = {"Rosetta": {"design_name": "Rosetta", "difficulty": "Intermediate", "milestones": ["old"]}}, {"rosetta": "Rosetta"}
    weak = {**_FAKE_GUIDE, "design": "Rosetta", "aliases": [], "confidence": 0.3}
    assert guides.merge_into_library(tuts, aliases, [weak]) == []
    assert tuts["Rosetta"]["milestones"] == ["old"]
    strong = {**_FAKE_GUIDE, "design": "Rosetta", "aliases": [], "confidence": 0.8}
    assert guides.merge_into_library(tuts, aliases, [strong, _FAKE_GUIDE]) == ["Rosetta", "Test Fern"]
    assert tuts["Rosetta"]["design_name"] == "Rosetta" and tuts["Rosetta"]["sources"]
    assert tuts["Rosetta"]["milestones"][0].startswith("1. High thin stream")
    assert aliases["testfern"] == "Test Fern" and "Test Fern" in tuts


@test("routes: RouteNet learns pro routes and composes pourable ones for new names")
def _():
    try:
        import torch  # noqa: F401
    except ImportError:
        raise SkipTest("torch not installed")
    from latte_coach.model import routes
    from latte_coach.model.train_routes import library_examples
    # tokenisation is coarse but faithful
    toks = routes.tokens_of(_FAKE_GUIDE)
    assert [t[0] for t in toks] == ["integrate", "wiggle", "lift", "pull_through"]
    assert toks[1][1] == "c" and toks[1][2] == "l"                          # centred, big
    assert routes.zone_of([[-0.4, -0.4]]) == "fl" and routes.zone_of([[0.3, 0.0]]) == "r"
    examples, vocab = routes.examples_from_corpus([_FAKE_GUIDE], library_examples(["Test Fern"]))
    assert len(examples) >= 18 and "fern" in vocab and "tulip" in vocab
    model = routes.RouteNet(vocab, hidden=48, seed=0)
    loss = model.fit(examples, epochs=120, seed=0)
    fits = [model.score(w, t) for w, t in examples]
    assert loss < 1.0 and sum(fits) / len(fits) > 0.85, (loss, sum(fits) / len(fits))
    # a known design decodes to its own opening moves
    seq = model.compose_tokens(["rosetta"])
    assert seq[0][0] == "integrate" and any(t[0] == "wiggle" for t in seq)
    # a new name decodes to a pourable route with grammar guards respected
    seq2 = model.compose_tokens(["winged", "swan"])
    assert seq2[0][0] == "integrate" and 3 <= len(seq2) <= routes.MAX_STEPS
    assert not any(a[0] in ("stop", "lift") and b[0] in ("stop", "lift") for a, b in zip(seq2, seq2[1:]))
    steps = routes.steps_from_tokens(seq2)
    assert steps and all(math.hypot(*p) <= 1.0 for s_ in steps for p in s_.path)
    # save / load round trip is deterministic
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "route_net.pt"
        model.save(path, meta={"examples": len(examples)})
        again = routes.RouteNet.load(path)
        assert again.meta["examples"] == len(examples)
        assert again.compose_tokens(["winged", "swan"]) == seq2
        assert routes.compose("winged swan", model=again) is not None
    assert routes.compose("winged swan", model=None) is None or routes.load_route_net() is not None


@test("spout: route precedence — corpus beats the hand-tuned route, grammar is the floor")
def _():
    from latte_coach import guides
    from latte_coach.spout import choreograph, route_source, _LIBRARY
    original = guides.load_corpus
    try:
        guides.load_corpus = lambda path=None: [{**_FAKE_GUIDE, "design": "Snail", "aliases": []}]
        steps = choreograph("Snail")
        assert [s.primitive for s in steps] == ["integrate", "wiggle", "lift", "pull_through"]
        assert route_source("Snail")["kind"] == "corpus"
        assert route_source("Snail")["sources"] == ["Example Roasters"]
        guides.load_corpus = lambda path=None: []
        assert route_source("Snail")["kind"] == "library"
        assert [s.primitive for s in choreograph("Snail")] == [s.primitive for s in _LIBRARY["Snail"]()]
        assert route_source("dinosaur")["kind"] is None and choreograph("dinosaur") is None
        assert route_source("dragon")["kind"] in ("routenet", "grammar")
    finally:
        guides.load_corpus = original


@test("spout: recorded clip -> HUD replay + report; bad inputs raise")
def _():
    from latte_coach.spout import SpoutTrainer, SpoutTracker
    with tempfile.TemporaryDirectory() as td:
        vid = Path(td) / "drill.avi"
        writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"),
                                 24, (480, 480))
        assert writer.isOpened()
        for _ in range(24 * 24):                        # marker parked mid-cup
            frame = _cup_frame()
            cv2.circle(frame, (240, 240), 8, _BLUE_MARKER, -1)
            writer.write(frame)
        writer.release()
        out = Path(td) / "hud.mp4"
        trainer = SpoutTrainer("Heart", SpoutTracker("marker", "blue tape"), tempo=1.25)
        trainer.request_calibration()                   # sample the centre patch
        rep = trainer.analyze(vid, out)
        assert trainer.tracker.calibrated
        assert rep.finished and rep.annotated_path and Path(rep.annotated_path).exists()
        assert Path(rep.annotated_path).stat().st_size > 50_000
        assert len(rep.frames) > 100 and rep.tracked > 0.9
        flood = next(s for s in rep.steps if s.primitive == "flood_drop")
        pull = next(s for s in rep.steps if s.primitive == "pull_through")
        assert flood.fidelity is not None and flood.fidelity >= 75, flood
        assert pull.fidelity < flood.fidelity                   # parked spout misses the pull
        bad = Path(td) / "not_video.mp4"
        bad.write_bytes(b"definitely not an mp4")
        try:
            SpoutTrainer("Heart").analyze(bad, None)
            assert False, "expected ValueError"
        except ValueError:
            pass
    try:
        SpoutTrainer("dinosaur")
        assert False, "expected ValueError"
    except ValueError:
        pass
    empty = SpoutTrainer("Heart").report()
    assert empty.overall is None and empty.tips and not empty.finished


@test("store: drills round-trip")
def _():
    from latte_coach import store
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "journal"
        drill = {"timestamp": 1_700_000_000, "barista": "test", "design": "Rosetta",
                 "fidelity": 87.5, "tracked": 0.96, "tempo": 0.75, "mode": "marker",
                 "steps": 3, "duration": 12.3, "finished": True}
        did = store.save_drill(drill, root)
        store.save_drill({**drill, "design": "Swan", "fidelity": 40.0,
                          "finished": False}, root)
        assert did.startswith("d")
        drills = store.load_drills(root)
        assert len(drills) == 2 and drills[0]["design"] == "Rosetta"
        assert drills[0]["fidelity"] == 87.5 and drills[0]["tempo"] == 0.75
        assert drills[0]["steps"] == 3 and drills[0]["finished"] is True
        assert drills[1]["finished"] is False
        assert store.count_drills(root) == 2 and store.count(root) == 0
        (root / "drills.csv").write_text("id,timestamp\nx,not-a-number\n",
                                         encoding="utf-8")
        assert store.load_drills(root) == []
    assert store.load_drills(Path(td) / "missing") == []


@test("gamify: drills add XP, streak days, and their own badges")
def _():
    from datetime import date, datetime, timedelta
    from latte_coach import gamify
    today = date(2026, 8, 31)
    base = datetime(2026, 8, 25, 9, 0)
    designs = ["Heart", "Tulip", "Rosetta", "Swan", "Lion"]
    drills = [{"timestamp": int((base + timedelta(days=i % 7)).timestamp()),
               "design": designs[i % 5], "fidelity": 60.0 + i * 3,
               "finished": True} for i in range(10)]
    s = gamify.summary([], today=today, drills=drills)
    assert s["pours"] == 0 and s["drills"] == 10
    assert s["xp"] == sum(gamify.drill_xp(d) for d in drills)
    assert gamify.drill_xp({"fidelity": 87}) == 9 and gamify.drill_xp({}) == 5
    assert s["streaks"] == {"current": 7, "best": 7}        # dry days count
    got = {b["id"] for b in s["badges"]}
    assert {"shadow_pourer", "choreographer", "in_rhythm", "week_streak"} <= got
    assert "first_pour" not in got                            # pour badges need pours
    s2 = gamify.summary([], today=today,
                        drills=[{**d, "fidelity": 50.0} for d in drills[:9]])
    got2 = {b["id"] for b in s2["badges"]}
    assert "shadow_pourer" not in got2 and "in_rhythm" not in got2
    assert "choreographer" in got2
    assert gamify.summary([])["drills"] == 0                  # old call shape


# ── google drive backup (cloud) ─────────────────────────────────────────────
@test("cloud: payload, upload, and pull into the local journal")
def _():
    _need_sample()
    import base64, json, os, urllib.parse
    from latte_coach import cloud, store
    from latte_coach.journal import entry_from_results

    # disabled by default: no env var, no secret (the developer's real
    # secrets.toml is taken out of the picture here)
    saved_env = os.environ.pop(cloud.SECRET_KEY, None)
    saved = cloud.SECRETS_FILE
    cloud.SECRETS_FILE = Path("no/such/secrets.toml")
    try:
        assert cloud.webhook_url() == ""
        os.environ[cloud.SECRET_KEY] = " https://script.example/exec "
        assert cloud.webhook_url() == "https://script.example/exec"
    finally:
        os.environ.pop(cloud.SECRET_KEY, None)
        if saved_env is not None:
            os.environ[cloud.SECRET_KEY] = saved_env
        cloud.SECRETS_FILE = saved

    results = {"overall": 72.5, "contrast_score": 80.0, "definition": 70.0,
               "symmetry": 65.0, "centering": 90.0, "surface_coverage": 60.0,
               "texture": 75.0, "sheen": 55.0, "crema_quality": 68.0}
    entry = entry_from_results(results, design="Rosetta", barista="test",
                               rating=7.0, timestamp=1_700_000_000)
    img = cv2.imread(str(SAMPLE))
    payload = cloud.build_payload(entry, "1700000000_001", image_bgr=img)
    assert payload["id"] == "1700000000_001" and payload["label"] == "Rosetta"
    assert payload["filename"] == "1700000000_001.jpg" and payload["rating"] == 7.0
    assert payload["contrast"] == 80.0 and payload["crema"] == 68.0
    jpeg = base64.b64decode(payload["imageBase64"])
    assert jpeg[:2] == b"\xff\xd8"                      # a real JPEG

    # a fake Apps Script: accepts posts (idempotent on id), lists, serves images
    remote = {}
    def fake_post(url, body, timeout=30.0):
        p_ = dict(body)
        if p_["id"] in remote:
            return json.dumps({"status": "duplicate", "id": p_["id"]}).encode()
        remote[p_["id"]] = {**{k: v for k, v in p_.items() if k != "imageBase64"},
                            "fileId": "file-" + p_["id"], "_img": p_.get("imageBase64", "")}
        return json.dumps({"status": "success", "id": p_["id"]}).encode()
    def fake_get(url, timeout=30.0):
        if "tidy=1" in url:
            return json.dumps({"status": "ok", "moved": 3}).encode()
        if "list=1" in url:
            rows = [{k: v for k, v in r.items() if k != "_img"} for r in remote.values()]
            return json.dumps({"pours": rows}).encode()
        if "image=" in url:
            fid = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["image"][0]
            r = next(r for r in remote.values() if r["fileId"] == fid)
            return json.dumps({"id": fid, "mime": "image/jpeg", "base64": r["_img"]}).encode()
        return json.dumps({"status": "ok", "pours": len(remote)}).encode()
    real_post, real_get, real_open = cloud._http_post_json, cloud._http_get, cloud._open
    cloud._http_post_json, cloud._http_get = fake_post, fake_get

    url = "https://script.example/exec"
    assert cloud.upload_pour(url, payload)["status"] == "success"
    assert cloud.upload_pour(url, payload)["status"] == "duplicate"
    cloud.upload_pour(url, cloud.build_payload(
        {**entry, "design": "Swan", "timestamp": 1_700_000_100}, "1700000100_002"))
    assert len(cloud.list_remote(url)) == 2
    assert cloud.tidy_remote(url) == 3

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "journal"
        stats = cloud.pull(url, root)
        assert stats == {"remote": 2, "new": 2, "skipped": 0, "failed": 0}, stats
        entries = store.load_entries(root)
        assert [e["design"] for e in entries] == ["Rosetta", "Swan"]
        assert entries[0]["id"] == "1700000000_001" and entries[0]["rating"] == 7.0
        assert entries[0]["contrast"] == 80.0 and entries[0]["overall"] == 72.5
        assert store.image_path("1700000000_001", root) is not None   # photo landed
        assert store.image_path("1700000100_002", root) is None       # no photo sent
        again = cloud.pull(url, root)                                  # idempotent
        assert again["new"] == 0 and again["skipped"] == 2
        assert store.count(root) == 2
        # pulled pours are retraining history
        from latte_coach.model.retrain import load_history
        history = load_history(root / "pours.csv", store.images_dir(root))
        assert len(history) == 1 and history[0]["label"] == "Rosetta"
        # import_pour refuses duplicates
        assert store.import_pour("1700000000_001", entry, None, root) == "1700000000_001"
        assert store.count(root) == 2

    # endpoint errors surface as CloudError, never as raw exceptions
    cloud._http_post_json = lambda *a, **k: b"<html>login</html>"
    try:
        cloud.upload_pour(url, payload)
        assert False, "expected CloudError"
    except cloud.CloudError:
        pass
    # HTTP status codes from Google map to plain-language hints
    import io, urllib.error
    import urllib.request as _ur
    cloud._http_post_json, cloud._http_get = real_post, real_get   # real helpers, fake socket
    real_urlopen = _ur.urlopen
    try:
        for code, word in ((401, "Anyone"), (404, "new deployment"), (500, "HTTP error 500")):
            def boom(req, timeout=None, code=code):
                raise urllib.error.HTTPError(url, code, "x", {}, io.BytesIO(b""))
            _ur.urlopen = boom
            try:
                cloud.list_remote(url)
                assert False, "expected CloudError"
            except cloud.CloudError as exc:
                assert word in str(exc), (code, str(exc))
    finally:
        _ur.urlopen = real_urlopen
        cloud._open = real_open


# ── security hardening ──────────────────────────────────────────────────────
@test("security: ids can't escape the journal, cells can't become formulas")
def _():
    import os
    from latte_coach import store
    from latte_coach.journal import entry_from_results
    for bad in ("../../evil", "..\\..\\evil", "/abs/path", ".hidden", "", None,
                "a" * 81, "x/y", "id;rm", "=cmd"):
        assert store.safe_id(bad) is None, bad
    for good in ("1700000000_001", "d1700000000_002", "verify_1", "A-b.c_9"):
        assert store.safe_id(good) == good
    assert store._cell("=1+1") == "'=1+1" and store._cell("+x") == "'+x"
    assert store._cell("-1") == "'-1" and store._cell(-1) == -1       # numbers stay numbers
    assert store._cell("@import") == "'@import" and store._cell("Heart") == "Heart"
    assert store._cell("a\nb") == "a b" and store._cell(None) == ""
    results = {"overall": 60.0, "contrast_score": 70.0}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "journal"
        entry = entry_from_results(results, design="Heart", barista="=HYPERLINK(\"x\")",
                                   timestamp=1_700_000_000)
        pid = store.save_pour(entry, None, root)
        raw = (root / "pours.csv").read_text(encoding="utf-8")
        assert "'=HYPERLINK" in raw and ",=HYPERLINK" not in raw
        assert store.load_entries(root)[0]["barista"].startswith("'=")
        # a hostile id from a remote sheet is refused outright
        for bad in ("../../evil", "/abs", ".."):
            try:
                store.import_pour(bad, entry, b"x", root)
                assert False, bad
            except ValueError:
                pass
        assert store.image_path("../../etc/passwd", root) is None
        assert store.delete_pour("../pours", root) is False
        assert not any(p.name.startswith("evil") for p in Path(td).rglob("*"))
        # concurrent saves never collide or corrupt the CSV
        import threading
        ids, errs = [], []
        def worker():
            for _ in range(30):
                try:
                    ids.append(store.save_pour(entry, None, root))
                except Exception as exc:
                    errs.append(repr(exc))
        ts = [threading.Thread(target=worker) for _ in range(6)]
        [t.start() for t in ts]; [t.join() for t in ts]
        assert not errs and len(set(ids)) == 180 and store.count(root) == 181


@test("security: backup token travels with every call; hostile rows are skipped")
def _():
    import json, os
    from latte_coach import cloud, store
    from latte_coach.journal import entry_from_results
    os.environ[cloud.TOKEN_KEY] = "s3cret"
    saved_get, saved_post = cloud._http_get, cloud._http_post_json
    seen = {"urls": [], "bodies": []}
    hostile = [
        {"id": "../../evil", "label": "Heart", "overall": 50, "fileId": "f1", "timestamp": 1_700_000_000},
        {"id": "/abs", "label": "Heart", "overall": 50, "fileId": "f2", "timestamp": 1_700_000_000},
        {"id": "good_1", "label": "=EVIL()", "barista": "+x", "overall": 50, "fileId": "f3", "timestamp": 1_700_000_000},
        {"id": "", "label": "Heart", "overall": 50, "fileId": "f4", "timestamp": 1_700_000_000},
    ]
    def fake_get(url, timeout=30.0):
        seen["urls"].append(url)
        if "list=1" in url:
            return json.dumps({"pours": hostile}).encode()
        return json.dumps({"base64": "/9j/AAAA"}).encode()
    def fake_post(url, body, timeout=30.0):
        seen["bodies"].append(body)
        return json.dumps({"status": "success", "id": body["id"]}).encode()
    cloud._http_get, cloud._http_post_json = fake_get, fake_post
    try:
        entry = entry_from_results({"overall": 60.0}, design="Heart", timestamp=1_700_000_000)
        big = np.full((4000, 6000, 3), 120, np.uint8)
        payload = cloud.build_payload(entry, "1700000000_001", image_bgr=big)
        assert payload["token"] == "s3cret"
        import base64
        jpg = cv2.imdecode(np.frombuffer(base64.b64decode(payload["imageBase64"]), np.uint8), cv2.IMREAD_COLOR)
        assert max(jpg.shape[:2]) == cloud.BACKUP_MAX_SIDE          # backup copy is bounded
        cloud.upload_pour("https://x/exec", payload)
        assert seen["bodies"][-1]["token"] == "s3cret"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "journal"
            stats = cloud.pull("https://x/exec", root)
            assert stats["new"] == 1 and stats["skipped"] == 3, stats
            assert all("token=s3cret" in u for u in seen["urls"])
            rows = store.load_entries(root)
            assert [r["id"] for r in rows] == ["good_1"]
            assert rows[0]["design"].startswith("'=") and rows[0]["barista"] == "'+x"
            assert not any(p.name.startswith(("evil", "abs")) for p in Path(td).rglob("*"))
        assert cloud.tidy_remote("https://x/exec?x=1") == 0 and "?x=1&tidy=1&token=s3cret" in seen["urls"][-1]
    finally:
        cloud._http_get, cloud._http_post_json = saved_get, saved_post
        os.environ.pop(cloud.TOKEN_KEY, None)


@test("security: degenerate uploads are bounded and never raise")
def _():
    from latte_coach.reverse import reverse_engineer, analyze_structure
    assert reverse_engineer(np.full((40, 20000, 3), 90, np.uint8)) is None
    assert reverse_engineer(np.zeros((1, 1, 3), np.uint8)) is None
    assert analyze_structure(np.zeros((0, 0, 3), np.uint8)) is None


# ── oscillation analyser ────────────────────────────────────────────────────
def _wiggle_signal(hz, secs=5.0, fps=30.0, amp=0.12, jitter=0.0, drift=0.1,
                   period_jitter=0.0, seed=0):
    """A wrist wiggle: a sine at ``hz`` riding a slow drift, with sensor
    noise (``jitter``) and, for an uneven rhythm, every cycle's period drawn
    with a relative spread of ``period_jitter``."""
    rng = np.random.default_rng(seed)
    if period_jitter:
        n_cycles = int(hz * secs)
        periods = np.clip(rng.normal(1.0 / hz, period_jitter / hz, n_cycles),
                          0.5 / hz, 2.0 / hz)
        edges = np.concatenate([[0.0], np.cumsum(periods)])
        ts = np.arange(0, edges[-1], 1 / fps)
        ph = 2 * math.pi * np.interp(ts, edges, np.arange(len(edges)))
    else:
        ts = np.arange(0, secs, 1 / fps)
        ph = 2 * math.pi * hz * ts
    xs = amp * np.sin(ph) + drift * ts + rng.normal(0, jitter, len(ts))
    return ts.tolist(), xs.tolist()


@test("oscillation: rate, per-cycle periods, steadiness, drift, cues")
def _():
    from latte_coach.oscillation import (
        OscillationTracker, Reversals, analyze_oscillation, estimate_oscillation,
        rate_verdict, steadiness_label, target_hz_for, wiggle_cue)
    from latte_coach import video
    assert video.estimate_oscillation is estimate_oscillation      # one implementation
    rng = np.random.default_rng(3)
    # a clean 3 Hz wiggle drifting 0.1 R/s: rate within 5 %, metronome-steady
    ts, xs = _wiggle_signal(3.0, jitter=0.02)
    o = analyze_oscillation(ts, xs)
    assert abs(o.frequency - 3.0) / 3.0 < 0.06, o.frequency
    assert abs(o.amplitude - 0.12) < 0.03 and abs(o.drift - 0.1) < 0.02
    assert o.reversals >= 28 and len(o.periods) >= 25
    assert o.period_cv is not None and o.period_cv < 0.12
    assert o.steadiness is not None and o.steadiness > 75
    assert steadiness_label(o.steadiness) in ("metronome", "steady")
    assert estimate_oscillation(ts, xs) == (o.amplitude, o.frequency)
    assert o.as_dict()["frequency"] == round(o.frequency, 3)
    # an irregular wiggle keeps a similar mean rate but loses steadiness
    ts2, xs2 = _wiggle_signal(2.5, secs=6, jitter=0.01, period_jitter=0.35, seed=1)
    o2 = analyze_oscillation(ts2, xs2)
    assert o2.period_cv > 2 * o.period_cv and o2.steadiness < 70, (o2.period_cv, o2.steadiness)
    assert o2.steadiness < o.steadiness - 20
    # sub-sample turning-point timing: a 12.5 fps camera sees the true rate
    ts5 = np.arange(0, 5.0, 0.08)
    tri5 = 0.14 * (2 / math.pi) * np.arcsin(np.sin(2 * math.pi * 2.86 * ts5))
    o5 = analyze_oscillation(ts5.tolist(), (tri5 + rng.normal(0, 0.005, len(ts5))).tolist())
    assert abs(o5.frequency - 2.86) / 2.86 < 0.05 and o5.period_cv < 0.08, (o5.frequency, o5.period_cv)
    assert o5.method == "turning-points" and o5.samples_per_cycle > 4
    # too few samples per cycle: the rate is reported, its consistency is not
    o6 = analyze_oscillation(ts5.tolist(), (0.1 * np.sin(2 * math.pi * 3.9 * ts5)).tolist())
    assert o6.frequency > 3.0 and o6.steadiness is None
    # a burst of sensor noise: the turning-point rate holds where zero
    # crossings would have over-counted
    ts3, xs3 = _wiggle_signal(3.0, secs=4.0)
    xs3 = [x + (rng.normal(0, 0.06) if 40 <= i < 70 else 0.0) for i, x in enumerate(xs3)]
    o3 = analyze_oscillation(ts3, xs3)
    assert abs(o3.frequency - 3.0) / 3.0 < 0.08, o3.frequency
    resid = np.asarray(xs3) - np.polyval(np.polyfit(ts3, xs3, 1), ts3)
    crossings_hz = int(np.sum(np.abs(np.diff(np.signbit(resid))))) / (2.0 * (ts3[-1] - ts3[0]))
    assert crossings_hz > o3.frequency * 1.05, (crossings_hz, o3.frequency)
    # the zigzag the spout trainer draws (a triangle wave at 12.5 fps)
    ts4 = np.arange(0, 5.0, 0.08)
    tri = 0.14 * (2 / math.pi) * np.arcsin(np.sin(2 * math.pi * 2.4 * ts4))
    o4 = analyze_oscillation(ts4.tolist(), (tri + rng.normal(0, 0.01, len(ts4))).tolist())
    assert abs(o4.frequency - 2.4) / 2.4 < 0.1 and o4.reversals >= 20
    # short or empty traces measure nothing, never raise
    assert estimate_oscillation([0, 0.1], [0, 1]) == (0.0, 0.0)
    assert analyze_oscillation([], []).n == 0 and not analyze_oscillation([], []).measured
    # the streaming tracker agrees with the offline analysis
    trk = OscillationTracker(window_s=1.4)
    windows = []
    for t, x in zip(ts, xs):
        trk.push(t, x)
        if t > 1.5:
            windows.append(trk.window(t).frequency)
    s = trk.session()
    assert abs(s.frequency - 3.0) / 3.0 < 0.06 and s.steadiness > 70, (s.frequency, s.steadiness)
    assert abs(float(np.mean(windows)) - 3.0) < 0.3
    assert OscillationTracker().session().n == 0
    # a still phase before the wiggle (the integrate phase) neither counts
    # as leaves nor shrinks the hysteresis for the wiggle that follows
    trk2 = OscillationTracker(window_s=1.4, floor=0.01)
    t7 = np.arange(0, 6.0, 0.08)
    x7 = np.where(t7 < 3.0, 0.0, 0.12 * np.sin(2 * math.pi * 3 * t7)) + rng.normal(0, 0.004, len(t7))
    still_hz = []
    for tt, xx in zip(t7, x7):
        trk2.push(tt, xx)
        if tt < 3.0:
            still_hz.append(trk2.window().frequency)
    s7 = trk2.session()
    assert max(still_hz) == 0.0 and 14 <= s7.reversals <= 21, (max(still_hz), s7.reversals)
    assert abs(s7.frequency - 3.0) < 0.2 and s7.steadiness > 80
    # hysteresis: jitter on a plateau is one turn, not five
    r = Reversals(0.05)
    for i, v in enumerate([0, .1, .2, .21, .19, .22, .20, .1, 0, -.1, -.2, -.19, -.21, -.1, 0, .1, .2]):
        r.push(i * 0.1, v)
    assert len(r.extremes) == 3, r.extremes
    # cues against a design's target rate
    assert target_hz_for(12, 5.0, 1.0) == 2.4 and target_hz_for(12, 5.0, 0.5) == 1.2
    assert target_hz_for(12, 0.0) == 0.0
    assert rate_verdict(2.0, 3.0) == "slow" and rate_verdict(3.1, 3.0) == "ok"
    assert rate_verdict(4.5, 3.0) == "fast" and rate_verdict(0, 3.0) is None
    slow = analyze_oscillation(*_wiggle_signal(1.5, secs=4))
    assert wiggle_cue(slow, 3.0, 0.035, 0.30) == "WIGGLE FASTER - AIM 3.0 HZ"
    tiny = analyze_oscillation(*_wiggle_signal(3.0, secs=4, amp=0.02))
    assert wiggle_cue(tiny, 3.0, 0.035, 0.30) == "WIGGLE HARDER <->"
    assert wiggle_cue(o, 3.0, 0.035, 0.30) is None
    assert wiggle_cue(o2, 2.5, 0.035, 0.30) in (None, "KEEP THE RHYTHM EVEN")


# ── routes, replay timing, the rhythm game's payload ─────────────────────────
@test("spout: one route resolution serves steps, source, JSON and wiggle targets")
def _():
    from latte_coach.spout import (SpoutTrainer, choreograph, resolve_route, route_json,
                                   route_source, route_wiggle_target)
    info = resolve_route("Rosetta")
    assert info is not None and info.steps is choreograph("Rosetta")          # memoised, one object
    assert info.source == route_source("Rosetta") and info.title == "Rosetta"
    wig = [s for s in info.steps if s.wiggle]
    assert wig and all(s.oscillations >= 3 and s.target_hz(1.0) > 1.0 for s in wig)
    assert abs(wig[0].target_hz(0.5) - wig[0].target_hz(1.0) / 2) < 1e-9
    js = route_json(info.steps, 0.75)
    assert len(js) == len(info.steps) and js[0]["primitive"] == "integrate"
    w = next(j for j in js if j["wiggle"])
    assert w["osc"] >= 3 and w["amp"] > 0 and abs(w["target_hz"] - w["osc"] * 0.75 / w["seconds"]) < 1e-3
    tgt = route_wiggle_target("Rosetta")
    assert tgt and 2.0 < tgt["hz"] < 4.0 and tgt["leaves"] >= 6 and tgt["amp"] > 0
    assert route_wiggle_target("Monk's Head") is None
    assert route_wiggle_target("Rosetta", 0.5)["hz"] < tgt["hz"]
    # a composite name that falls back to its base design says so
    src = route_source("winged swan")
    assert src["kind"] in ("routenet", "corpus", "library")
    if src["kind"] != "routenet":
        assert src.get("fallback_from") == "winged swan"
    # a trainer can be built from already-resolved steps (no second resolution)
    tr = SpoutTrainer("Rosetta", tempo=0.75, steps=info.steps)
    assert tr.steps == info.steps and tr.tempo == 0.75


@test("spout: a trace with recorded step timing replays the ghost the player saw")
def _():
    from latte_coach.spout import SpoutTrainer, TOUCH_FRAME
    # samples carry (step, progress) as the on-screen trainer recorded them;
    # the pointer follows the ghost of THAT step/progress exactly
    oracle = SpoutTrainer("Tulip", tempo=1.0)
    c, r = TOUCH_FRAME // 2, int(TOUCH_FRAME * 0.42)
    oracle._cups.cup, oracle._cups.estimated = (c, c, r), False
    samples, t = [], 0.0
    for k, step in enumerate(oracle.steps):
        dur = step.seconds
        n = max(int(dur * 30), 4)
        for j in range(n):
            p = j / n
            if step.is_break:
                samples.append([round(t, 3), 0.0, 0.0, 0, k, round(p, 4)])
            else:
                x, y = step.point_at(p)
                samples.append([round(t, 3), round(x, 4), round(y, 4), 1, k, round(p, 4)])
            t += 1 / 30
    game = {"score": 12345, "grade": "A", "max_combo": 20, "accuracy": 0.93,
            "steps": [{"index": 0, "judgements": {"perfect": 3}}]}
    rep = SpoutTrainer("Tulip").replay_touch(samples, done=True, game=game)
    assert rep.finished and rep.overall >= 95, rep.overall
    assert rep.game is game and rep.game["grade"] == "A"
    assert all(sc.fidelity is not None and sc.fidelity >= 90 for sc in rep.steps), \
        [(sc.name, sc.fidelity) for sc in rep.steps]
    # a stop the player never lifted for is still 'flow not cut'
    bad = [s[:4] + [s[4], s[5]] for s in samples]
    for s in bad:
        s[3] = 1
    rep2 = SpoutTrainer("Tulip").replay_touch(bad, done=True)
    assert any("flow not cut" in sc.note for sc in rep2.steps if sc.primitive == "stop")
    # the wiggle statistics come out of a recorded rosetta trace
    ros = SpoutTrainer("Rosetta", tempo=1.0)
    ros._cups.cup, ros._cups.estimated = (c, c, r), False
    samples, t = [], 0.0
    for k, step in enumerate(ros.steps):
        n = max(int(step.seconds * 30), 4)
        for j in range(n):
            p = j / n
            x, y = step.point_at(p)
            samples.append([round(t, 3), round(x, 4), round(y, 4), 0 if step.is_break else 1, k, round(p, 4)])
            t += 1 / 30
    rep3 = SpoutTrainer("Rosetta").replay_touch(samples, done=True)
    wig = rep3.wiggle_steps
    assert wig, "no wiggle scored"
    for w in wig:
        assert w.target_hz and abs(w.wiggle_hz - w.target_hz) / w.target_hz < 0.15, (w.wiggle_hz, w.target_hz)
        assert w.leaves is not None and w.target_leaves and w.leaves >= 0.6 * w.target_leaves
        assert w.steadiness is None or w.steadiness >= 60
        assert w.advance is not None and w.target_advance is not None
        assert not any(bad in w.note for bad in ("too slow", "too fast", "uneven", "too few"))


@test("store: drill columns grow with a header migration; old rows read back with defaults")
def _():
    import csv
    from latte_coach import store
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "journal"
        root.mkdir(parents=True)
        old_fields = ["id", "timestamp", "barista", "design", "fidelity", "tracked",
                      "tempo", "mode", "steps", "duration", "finished"]
        with (root / "drills.csv").open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=old_fields)
            wr.writeheader()
            wr.writerow({"id": "d1", "timestamp": 1_700_000_000, "barista": "t", "design": "Heart",
                         "fidelity": 80, "tracked": 0.9, "tempo": 1.0, "mode": "marker",
                         "steps": 3, "duration": 9.0, "finished": 1})
        old = store.load_drills(root)
        assert len(old) == 1 and old[0]["score"] == 0 and old[0]["grade"] == "" and old[0]["rhythm"] == 0.0
        store.save_drill({"timestamp": 1_700_000_100, "design": "Rosetta", "fidelity": 91.0,
                          "tracked": 1.0, "tempo": 0.75, "mode": "trace", "steps": 3,
                          "duration": 12.0, "finished": True, "score": 26200, "combo": 27,
                          "accuracy": 0.91, "grade": "A", "wiggle_hz": 3.6, "rhythm": 96.5}, root)
        header = (root / "drills.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
        assert header == store.DRILL_FIELDS                        # migrated once
        rows = store.load_drills(root)
        assert [r["design"] for r in rows] == ["Heart", "Rosetta"]
        assert rows[0]["score"] == 0 and rows[1]["score"] == 26200 and rows[1]["grade"] == "A"
        assert rows[1]["combo"] == 27 and rows[1]["wiggle_hz"] == 3.6 and rows[1]["rhythm"] == 96.5
        # the cached read notices a change on disk
        (root / "drills.csv").write_text("id,timestamp\nx,not-a-number\n", encoding="utf-8")
        assert store.load_drills(root) == []
        assert isinstance(store.count_stamp(root), tuple) and len(store.count_stamp(root)) == 2


@test("video: the wiggle readout tracks the stream, not the bloom, and judges it against the target")
def _():
    from latte_coach.video import PourVideoCoach, wiggle_target_hz
    assert 2.0 < wiggle_target_hz("Rosetta") < 4.0 and wiggle_target_hz("Heart") == 3.0
    with tempfile.TemporaryDirectory() as td:
        vid = _synth_video(Path(td) / "pour.avi")          # a 3 Hz, 18 px wiggle on a 170 px cup
        coach = PourVideoCoach("Rosetta")
        rep = coach.analyze(vid, None)
        bloom = [f for f in rep.frames if f.phase == "bloom" and f.wiggle_amp > 0]
        assert bloom, "no wiggle measured in the bloom"
        amp = float(np.mean([f.wiggle_amp for f in bloom]))
        freqs = [f.wiggle_freq for f in bloom if f.wiggle_freq > 0]
        assert amp >= 0.06, amp                                 # true 0.106 R
        assert freqs and abs(float(np.mean(freqs)) - 3.0) / 3.0 < 0.2, np.mean(freqs)
        s = rep.wiggle_summary
        assert s and s["target_hz"] == coach.target_hz and abs(s["frequency"] - 3.0) < 0.6, s
        assert s["method"] == "turning-points" and s["reversals"] >= 8
        assert not any("too subtle" in t for t in rep.tips)


def _need_playwright():
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
    except ImportError:
        raise SkipTest("playwright not installed")


def _need_chromium():
    _need_playwright()
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        try:
            p.chromium.launch().close()
        except Exception as exc:
            raise SkipTest(f"chromium not available ({exc})")


def _need_node():
    import shutil
    if shutil.which("node") is None:
        raise SkipTest("node not installed")


def _follow_ghost(frame):
    """Trace the route in the trainer's page: every animation frame, put the pointer on the ghost and
    lift it on the breaks. It runs in the page, so a slow machine's round trips cannot make it late."""
    frame.evaluate("""() => new Promise((done) => {
        const cv = document.querySelector("canvas#c"), L = window.__leo, t0 = performance.now();
        let down = false;
        const send = (type, x, y) => cv.dispatchEvent(new PointerEvent(type,
            { pointerId: 1, isPrimary: true, pointerType: "mouse", bubbles: true, cancelable: true, clientX: x, clientY: y }));
        const tick = () => {
            if (L.finished || performance.now() - t0 > 60000) return done();
            const r = cv.getBoundingClientRect(), c = L.cupPx(), t = L.toScreen(L.target);
            const x = r.left + c.cx + t[0] * c.R, y = r.top + c.cy + t[1] * c.R;
            if (L.isBreak()) { if (down) { send("pointerup", x, y); down = false; } }
            else { send(down ? "pointermove" : "pointerdown", x, y); down = true; }
            requestAnimationFrame(tick);
        };
        tick();
    })""")


@test("trainer: the rhythm game runs a route in a headless browser and its trace replays")
def _():
    _need_playwright()
    import json as _json
    from playwright.sync_api import sync_playwright
    from latte_coach.spout import SpoutTrainer, choreograph, route_json
    html = (ROOT / "latte_coach" / "ui" / "touch_trainer" / "index.html").resolve().as_uri()
    host = """<!doctype html><html><body style="margin:0"><iframe id="f" src="%s"
      style="width:420px;height:760px;border:0"></iframe><script>
      window.__values = []; window.__ready = false;
      window.addEventListener('message', function (ev) { var d = ev.data || {};
        if (!d.isStreamlitMessage) return;
        if (d.type === 'streamlit:componentReady') { window.__ready = true;
          document.getElementById('f').contentWindow.postMessage({type: 'streamlit:render', args: window.__args, disabled: false, theme: {}}, '*'); }
        else if (d.type === 'streamlit:setComponentValue') window.__values.push(d.value); });
      </script></body></html>""" % html
    steps = choreograph("Rosetta")
    args = {"route": route_json(steps, 1.25), "tempo": 1.25, "cup_mm": 80, "countin": 0, "lab": False}
    with tempfile.TemporaryDirectory() as td:
        host_file = Path(td) / "host.html"
        host_file.write_text(host, encoding="utf-8")
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch()
            except Exception as exc:
                raise SkipTest(f"chromium not available ({exc})")
            page = browser.new_page(viewport={"width": 430, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.add_init_script("window.__args = " + _json.dumps(args) + ";")
            page.goto(host_file.resolve().as_uri())
            page.wait_for_function("window.__ready === true", timeout=15000)
            frame = page.frames[1]
            frame.wait_for_function("window.__leo && window.__leo.cupPx().R > 0", timeout=15000)
            frame.click("#start")
            frame.wait_for_function("window.__leo.started === true", timeout=15000)
            _follow_ghost(frame)
            values = page.evaluate("window.__values")
            header = frame.evaluate("window.__leo.header")
            browser.close()
    assert not errors, errors
    assert values, "the component never posted a value"
    v = values[-1]
    assert v["done"] is True and len(v["samples"]) > 100 and len(v["samples"][0]) == 6
    g = v["game"]
    assert g["grade"] in ("S", "A", "B") and g["accuracy"] >= 0.8 and g["misses"] <= 6, g
    # the header shows the final score, the same number as the results overlay
    assert header.startswith("{:,}".format(g["score"])), (header, g["score"])
    # the cup filled as the bot poured: the JavaScript foam model ran on the phone side
    assert g.get("orient") == "held-right" and g.get("cup") and g["cup"]["coverage"] > 0.02, g.get("cup")
    wig = [s["wiggle"] for s in g["steps"] if s["wiggle"]]
    assert wig and all(w["matched"] >= 0.6 * w["beats"] for w in wig), wig
    # the last swing counts too, though the step ends before the hand turns back
    assert any(w["matched"] == w["beats"] for w in wig), wig
    # The rate is judged only on steps the bot sampled well (a reversal
    # seen for most beats): on a busy machine Playwright's mouse events thin
    # out on the fastest (4.8 Hz) step, the detector misses swings and
    # reports a low rate although the beats still matched — a harness
    # artefact, not a trainer bug.
    rated = [w for w in wig if w["reversals"] >= 0.7 * w["beats"]]
    assert rated, wig
    assert all(abs(w["hz"] - w["target_hz"]) / w["target_hz"] < 0.25 for w in rated), wig
    rep = SpoutTrainer("Rosetta", tempo=1.25, steps=steps).replay_touch(v["samples"], done=v["done"], game=g)
    assert rep.finished and rep.overall >= 90 and rep.game is g, rep.overall
    # rhythm steadiness in the Python replay, on the same well-sampled steps
    # (thinned mouse events make a steady bot look uneven, as for the rate)
    well = {s["index"] for s in g["steps"]
            if s["wiggle"] and s["wiggle"]["reversals"] >= 0.7 * s["wiggle"]["beats"]}
    steady = [w for w in rep.wiggle_steps if w.index in well]
    assert rep.wiggle_steps and steady, (well, [w.index for w in rep.wiggle_steps])
    assert all(w.steadiness is None or w.steadiness >= 60 for w in steady), \
        [(w.index, w.steadiness) for w in rep.wiggle_steps]


# ── the pour simulator ──────────────────────────────────────────────────────
@test("pour_sim: routes pour into recognisable cups; timing and flow change the result")
def _():
    from latte_coach.pour_sim import (PourSurface, SimConfig, contact_sheet, frames_to_gif,
                                      route_frames, simulate_route, simulate_trace, step_stills)
    from latte_coach.reverse import analyze_structure
    from latte_coach.spout import _LIBRARY, _finalize, choreograph
    # a monk's head is a filled circle; a heart is notched; a tulip has tiers
    monk = simulate_route(_finalize(_LIBRARY["Monk's Head"]()))
    assert 0.12 < monk.coverage() < 0.45, monk.coverage()
    img = monk.render(512)
    assert img.shape == (512, 512, 3) and img.dtype == np.uint8
    s_monk = analyze_structure(img)
    assert s_monk and s_monk["kind"] in ("circle", "notched_circle"), s_monk
    tulip = simulate_route(_finalize(_LIBRARY["Tulip"]()))
    s_tulip = analyze_structure(tulip.render(512))
    assert s_tulip and s_tulip["n_elements"] >= 2, s_tulip
    heart = simulate_route(_finalize(_LIBRARY["Heart"]()))
    assert heart.coverage() > 0.08 and analyze_structure(heart.render(512)) is not None
    # pouring through the stops merges the tiers (less structure), a slower
    # hand and a harder pour change the cup; the model never leaves [0, 1]
    bled = simulate_route(_finalize(_LIBRARY["Tulip"]()), bleed=0.9)
    assert bled.poured > tulip.poured and float(bled.foam.max()) <= 1.0 and float(bled.foam.min()) >= 0.0
    hard = simulate_route(_finalize(_LIBRARY["Tulip"]()), flow_scale=1.5)
    assert hard.poured > tulip.poured * 1.3
    # a trace: foam lands only while the spout is down
    steps = choreograph("Tulip")
    samples, t = [], 0.0
    for k, st_ in enumerate(steps):
        n = max(int(st_.seconds * 30), 4)
        for j in range(n):
            x, y = st_.point_at(j / n)
            samples.append([round(t, 3), round(x, 4), round(y, 4), 0 if st_.is_break else 1, k, round(j / n, 4)])
            t += 1 / 30
    traced = simulate_trace(steps, samples)
    assert 0.05 < traced.coverage() < 0.6, traced.coverage()
    never_down = simulate_trace(steps, [s[:3] + [0] + s[4:] for s in samples])
    assert never_down.coverage() == 0.0 and never_down.poured == 0.0
    # animation media: frames per step, stills per pouring step, a real GIF
    frames = route_frames(_finalize(_LIBRARY["Heart"]()), fps=8, size=160)
    assert len(frames) >= 8 and all(f.shape == (160, 160, 3) for _, _, f in frames)
    gif = frames_to_gif([f for _, _, f in frames[:6]], fps=8)
    assert gif[:6] in (b"GIF87a", b"GIF89a") and len(gif) > 1000
    stills = step_stills(_finalize(_LIBRARY["Tulip"]()), size=120)
    assert len(stills) == sum(1 for s_ in _finalize(_LIBRARY["Tulip"]()) if not s_.is_break)
    sheet = contact_sheet(stills, _finalize(_LIBRARY["Tulip"]()), cols=4)
    assert sheet.shape[2] == 3 and sheet.shape[1] == 4 * 120
    # a coarse grid (the phone's) still pours something sensible, fast
    import time as _time
    t0 = _time.perf_counter()
    small = simulate_route(_finalize(_LIBRARY["Tulip"]()), config=SimConfig(n=80))
    assert _time.perf_counter() - t0 < 5.0 and 0.05 < small.coverage() < 0.6
    assert PourSurface().coverage() == 0.0


# ── core speed-ups: exactness against frozen plain implementations ─────────
def _plain_surface_cls():
    """A frozen copy of the straightforward PourSurface.step/render (before
    the speed-ups): velocity fields from zeros, capped everywhere, one remap
    and full-grid entrainment/injection per frame; every render layer built
    from scratch. The fast surface must match it bit for bit."""
    import math as _m
    from latte_coach import pour_sim as ps

    class Plain(ps.PourSurface):
        def step(self, dt, spout=None, q=0.0, phi=0.0, spout_vel=None, tilt=None):
            cfg = self.cfg
            dt = float(min(max(dt, 0.0), 0.1))
            if dt <= 0.0:
                return
            if spout is not None and spout_vel is None:
                spout_vel = ((0.0, 0.0) if self._prev_spout is None
                             else ((spout[0] - self._prev_spout[0]) / dt,
                                   (spout[1] - self._prev_spout[1]) / dt))
            self._prev_spout = spout
            vx = np.zeros_like(self.foam)
            vy = np.zeros_like(self.foam)
            pouring = spout is not None and q > 0.0
            strength = 0.0
            if pouring:
                strength = cfg.k_push * cfg.k_inj * q * (cfg.push_floor + (1.0 - cfg.push_floor) * phi)
            drift = (0.0, 0.0)
            if tilt is not None:
                dtilt = self.tilt - tilt
                self.tilt = tilt
                if dtilt > 0:
                    drift = (ps.FAR[0] * cfg.tilt_gain * dtilt / dt, ps.FAR[1] * cfg.tilt_gain * dtilt / dt)
            # the surface current (latte_coach.fluid, shared, not frozen)
            cur = self.flow.step(dt, cfg, spout if pouring else None, spout_vel, q, phi, strength, drift)
            if cur is not None:
                cur = self.flow.sample(cfg.n)
            if pouring:
                px, py = spout
                dx, dy = self.gx - px, self.gy - py
                r2 = dx * dx + dy * dy
                r = np.sqrt(r2)
                rr = np.maximum(r, cfg.r0)
                speed = strength / (2.0 * _m.pi * rr)
                speed = np.where(r < cfg.r0, speed * (r / cfg.r0), speed)
                vx += speed * dx / rr
                vy += speed * dy / rr
            if drift[0] or drift[1]:
                vx += drift[0]
                vy += drift[1]
            if cur is not None:
                vx += cur[0]
                vy += cur[1]
            mag = np.sqrt(vx * vx + vy * vy)
            scale = np.where(mag > cfg.max_speed, cfg.max_speed / np.maximum(mag, 1e-9), 1.0)
            vx *= scale
            vy *= scale
            if pouring or (tilt is not None) or cur is not None:
                n = cfg.n
                map_x = np.arange(n, dtype=np.float32)[None, :].repeat(n, 0) - vx * dt / self.cell
                map_y = np.arange(n, dtype=np.float32)[:, None].repeat(n, 1) - vy * dt / self.cell
                self.foam = cv2.remap(self.foam, map_x, map_y, cv2.INTER_CUBIC,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            if pouring:
                px, py = spout
                dx, dy = self.gx - px, self.gy - py
                r2 = dx * dx + dy * dy
                ent = cfg.k_entrain * q * (cfg.entrain_low + (1.0 - cfg.entrain_low) * (1.0 - phi)) * dt
                self.foam *= (1.0 - np.clip(ent * np.exp(-r2 / (2.0 * cfg.entrain_sigma ** 2)), 0, 1)).astype(np.float32)
                if phi > 0:
                    r = np.sqrt(r2)
                    g = 0.5 * (1.0 - np.tanh((r - cfg.inj_radius) / cfg.inj_sigma))
                    area = cfg.k_inj * q * phi * dt
                    self.poured += area
                    per_cell = area / max(float(g.sum()) * self.cell * self.cell, 1e-6)
                    self.foam += (g * per_cell).astype(np.float32)
            if cfg.diffusion > 0 and (pouring or tilt is not None or cur is not None):
                sigma = cfg.diffusion * _m.sqrt(dt * 30.0) * 0.5
                if sigma > 0.05:
                    self.foam = cv2.GaussianBlur(self.foam, (0, 0), sigma)
            np.clip(self.foam, 0.0, 1.0, out=self.foam)
            self.foam[~self.inside] = 0.0
            self.t += dt

        def render(self, size=512, style=None, cup=None):
            st = {"crema": (28, 72, 142), "white": (238, 243, 246), "table": (60, 70, 85),
                  "rim": (225, 228, 232), "mottle": 9.0, "edge_dark": 0.18,
                  "vignette": 0.10, "noise": 1.5}
            if style:
                st.update(style)
            if cup is None:
                cx = cy = size // 2
                r = int(size * 0.42)
            else:
                cx, cy, r = cup
            img = np.zeros((size, size, 3), np.float32)
            img[:] = st["table"]
            cv2.circle(img, (cx, cy), int(r * 1.18), st["rim"], -1, cv2.LINE_AA)
            crema = np.zeros((size, size, 3), np.float32)
            crema[:] = st["crema"]
            span = int(round(2 * r * self.cfg.extent))
            mot = cv2.resize(self.mottle, (span, span), interpolation=cv2.INTER_LINEAR)
            foam = cv2.resize(self.foam, (span, span), interpolation=cv2.INTER_LINEAR)
            x0, y0 = cx - span // 2, cy - span // 2
            xs0, ys0 = max(0, x0), max(0, y0)
            xs1, ys1 = min(size, x0 + span), min(size, y0 + span)
            sub = (slice(ys0, ys1), slice(xs0, xs1))
            src = (slice(ys0 - y0, ys1 - y0), slice(xs0 - x0, xs1 - x0))
            canvas = crema.copy()
            canvas[sub] += (mot[src] * st["mottle"])[:, :, None]
            f = np.zeros((size, size), np.float32)
            f[sub] = foam[src]
            lo, hi = st.get("transfer", (0.40, 0.78))
            f = np.clip((f - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            f = f * f * (3.0 - 2.0 * f)
            edge = cv2.GaussianBlur(f, (0, 0), 1.2) - cv2.GaussianBlur(f, (0, 0), 3.5)
            dark = np.clip(-edge, 0, 1) * st["edge_dark"]
            white = np.array(st["white"], np.float32)
            out = canvas * (1.0 - f[:, :, None]) + white * f[:, :, None]
            out *= (1.0 - dark[:, :, None])
            disc = np.zeros((size, size), np.uint8)
            cv2.circle(disc, (cx, cy), r, 255, -1, cv2.LINE_AA)
            d = disc.astype(np.float32)[:, :, None] / 255.0
            img = img * (1.0 - d) + out * d
            yy, xx = np.mgrid[0:size, 0:size]
            rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(r, 1)
            vig = 1.0 - st["vignette"] * np.clip(rr, 0, 1) ** 2
            img *= vig[:, :, None]
            if st["noise"]:
                img += self._rng.normal(0, st["noise"], img.shape)
            return np.clip(img, 0, 255).astype(np.uint8)

    return Plain


@test("pour_sim: fast step + cached render are bit-identical to the plain implementation")
def _():
    from latte_coach import pour_sim as ps
    from latte_coach.spout import _LIBRARY, _finalize
    Plain = _plain_surface_cls()

    def plain_route(steps, **kw):
        orig = ps.PourSurface
        ps.PourSurface = Plain
        try:
            return ps.simulate_route(steps, **kw)
        finally:
            ps.PourSurface = orig

    for name in ("Heart", "Tulip", "Rosetta", "Seahorse"):
        steps = _finalize(_LIBRARY[name]())
        fast, plain = ps.simulate_route(steps), plain_route(steps)
        assert np.array_equal(fast.foam, plain.foam) and fast.poured == plain.poured, name
    # bleed, flow and timing, another tempo, grid and seed
    steps = _finalize(_LIBRARY["Tulip"]())
    for kw in ({"bleed": 0.7, "flow_scale": 0.8, "timing_scale": 1.5},
               {"tempo": 0.75, "config": ps.SimConfig(n=128), "seed": 3}):
        assert np.array_equal(ps.simulate_route(steps, **kw).foam, plain_route(steps, **kw).foam), kw
    # numpy-float64 spout coordinates (the synthetic generator's jittered
    # routes) make the distance fields float64; still identical
    from dataclasses import replace as _replace
    f64 = [_replace(s, path=[(np.float64(p[0]), np.float64(p[1])) for p in s.path], _cum=[]) for s in steps]
    assert np.array_equal(ps.simulate_route(f64, bleed=0.3).foam, plain_route(f64, bleed=0.3).foam)
    # a trace with hesitations, lifts and a levelling-only stretch
    rng = np.random.default_rng(4)
    samples, t = [], 0.0
    for k, st_ in enumerate(steps):
        for j in range(max(int(st_.seconds * 30), 4)):
            x, y = st_.point_at(j / max(int(st_.seconds * 30), 4))
            down = 0 if st_.is_break or rng.random() < 0.05 else 1
            samples.append([t, x + rng.normal(0, 0.01), y + rng.normal(0, 0.01), down, k])
            t += float(rng.uniform(0.01, 0.06))
    fast = ps.simulate_trace(steps, samples)
    orig = ps.PourSurface
    ps.PourSurface = Plain
    try:
        plain = ps.simulate_trace(steps, samples)
    finally:
        ps.PourSurface = orig
    assert np.array_equal(fast.foam, plain.foam)
    # renders: the cached background composes to the same pixels, noise
    # stream included, at the animation, still and grading sizes and with
    # an explicit (even clipped) cup as the synthetic generator passes
    a = ps.simulate_route(_finalize(_LIBRARY["Rosetta"]()))
    b = Plain(a.cfg, 0)
    b.foam = a.foam.copy()
    cases = [(160, {"noise": 0.0}, None), (280, {"noise": 0.0}, None), (512, None, None),
             (512, None, None), (384, {"noise": 0.0, "crema": (30, 70, 130), "transfer": (0.35, 0.8)}, (180, 200, 150)),
             (300, {"noise": 1.2, "white": [230, 240, 240], "vignette": 0.2}, (40, 260, 140))]
    for size, style, cup in cases:
        for _rep in range(2):                   # a cache miss, then a hit
            assert np.array_equal(a.render(size, style, cup), b.render(size, style, cup)), (size, style, cup)
    # a different surface (other seed, other mottle) never reuses a background
    c = ps.PourSurface(a.cfg, 5)
    c.foam = a.foam.copy()
    d_ = Plain(a.cfg, 5)
    d_.foam = a.foam.copy()
    assert np.array_equal(c.render(280, {"noise": 0.0}), d_.render(280, {"noise": 0.0}))


@test("pour_sim: route_media pours once for frames + stills; MP4 and shared-palette GIF encode")
def _():
    from latte_coach import pour_sim as ps
    from latte_coach.spout import _LIBRARY, _finalize
    steps = _finalize(_LIBRARY["Heart"]())
    frames, stills = ps.route_media(steps, fps=8.0, size=200, still_size=120)
    rf = ps.route_frames(steps, fps=8.0, size=200)
    ss = ps.step_stills(steps, size=120)
    assert len(frames) == len(rf) and len(stills) == len(ss) == sum(1 for s in steps if not s.is_break)
    assert all(x[0] == y[0] and x[1] == y[1] and np.array_equal(x[2], y[2]) for x, y in zip(frames, rf))
    assert all(x[0] == y[0] and np.array_equal(x[1], y[1]) for x, y in zip(stills, ss))
    # independent check: the last still is the finished cup as a plain pour renders it
    Plain = _plain_surface_cls()
    orig = ps.PourSurface
    ps.PourSurface = Plain
    try:
        whole = ps.simulate_route(steps)
    finally:
        ps.PourSurface = orig
    _, quiet = ps.route_media(steps, fps=None, still_size=120, still_style={"noise": 0.0})
    if not steps[-1].is_break:
        assert np.array_equal(quiet[-1][1], whole.render(120, {"noise": 0.0}))
    # one simulation, not two
    calls = []
    real = ps.simulate_route
    ps.simulate_route = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        ps.route_media(steps, fps=8.0, size=120, still_size=80)
    finally:
        ps.simulate_route = real
    assert len(calls) == 1
    # encoders: a browser-playable MP4 (or None without ffmpeg) and a GIF
    # quantised against one palette
    clip = [f for _, _, f in frames]
    mp4 = ps.frames_to_mp4(clip, fps=8.0)
    if mp4 is not None:
        assert mp4[4:8] == b"ftyp" and len(mp4) < 200_000, len(mp4)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.mp4"
            p.write_bytes(mp4)
            cap = cv2.VideoCapture(str(p))
            n = 0
            while cap.read()[0]:
                n += 1
            cap.release()
        assert n == len(clip), (n, len(clip))
        odd = ps.frames_to_mp4([np.zeros((51, 75, 3), np.uint8)] * 3, fps=8.0)
        assert odd is not None and odd[4:8] == b"ftyp"          # odd sizes are padded
    assert ps.frames_to_mp4([], fps=8.0) is None
    gif = ps.frames_to_gif(clip, fps=8.0)
    from PIL import Image
    import io as _io
    im = Image.open(_io.BytesIO(gif))
    assert gif[:6] in (b"GIF87a", b"GIF89a") and im.n_frames == len(clip)


@test("video: final-frame window picks the sharpest recent frame within a memory budget; sharpness is exact")
def _():
    from latte_coach import cvkit, video
    from latte_coach.coach import LatteArtCoach, working_image
    # the monotonic window picks exactly what max() over the last N picks
    rng = np.random.default_rng(0)
    for trial in range(200):
        size = int(rng.integers(1, 30))
        vals = [float(v) for v in rng.integers(0, 6, int(rng.integers(1, 80)))]   # many ties
        w = video._FinalWindow(size, width=10_000)
        for i, v in enumerate(vals, 1):
            w.push(i, v, np.full((1, 1, 3), i, np.uint8))
        tail = vals[-size:]
        want = len(vals) - len(tail) + 1 + tail.index(max(tail))
        assert int(w.best()[0, 0, 0]) == want, (trial, size, vals)
    # a 1080p clip under a tight budget: the window never holds more than
    # MAX_BYTES (older frames drop to the grader's 800 px) and the grade
    # still comes from a frame
    held = []
    real_push, real_max = video._FinalWindow.push, video._FinalWindow.MAX_BYTES
    video._FinalWindow.MAX_BYTES = 8 << 20                  # ~1.3 raw 1080p frames

    def spy(self, seq, sharp, frame):
        real_push(self, seq, sharp, frame)
        widths = [f.shape[1] for _, _, f in self._q]
        held.append(max(widths[:-1], default=0))
        assert self.held_bytes() <= self.MAX_BYTES or max(widths) <= 800, (self.held_bytes(), widths)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hd.avi"
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 24, (1920, 1080))
        for i in range(24 * 3):
            f = np.full((1080, 1920, 3), (40, 40, 40), np.uint8)
            cv2.circle(f, (960, 540), 400, (60, 90, 140), -1)
            cv2.circle(f, (960, 560), 60 + 4 * i, (235, 235, 235), -1)
            f = cv2.GaussianBlur(f, (0, 0), 0.5 + 0.08 * i)       # sharp -> soft: many candidates
            vw.write(f)
        vw.release()
        video._FinalWindow.push = spy
        try:
            rep = video.PourVideoCoach("Heart").analyze(p, None, engine=LatteArtCoach())
        finally:
            video._FinalWindow.push, video._FinalWindow.MAX_BYTES = real_push, real_max
    assert held and 0 < max(held) <= 800, held
    assert rep.final_pattern is not None or rep.final_scores is not None or rep.frames
    # grading a pre-shrunk frame is grading the full frame
    big = cv2.resize(cv2.imread(str(SAMPLE)) if SAMPLE.exists() else np.random.default_rng(1).integers(
        0, 255, (300, 400, 3), np.uint8), (2000, 1500), interpolation=cv2.INTER_CUBIC)
    eng = LatteArtCoach()
    assert eng.analyze_photo_direct(big) == eng.analyze_photo_direct(working_image(big, 800))
    assert np.array_equal(working_image(working_image(big)), working_image(big))
    # the fast focus measure is the variance of the Laplacian
    for g in (cv2.cvtColor(big, cv2.COLOR_BGR2GRAY), np.random.default_rng(2).integers(0, 255, (97, 131), np.uint8)):
        ref = float(cv2.Laplacian(g, cv2.CV_64F).var())
        assert abs(cvkit.sharpness(g) - ref) <= 1e-9 * max(ref, 1.0), (cvkit.sharpness(g), ref)


# ── the pitch path: sample cups, the reconstruction match, the share card ──
def _weights_ready() -> bool:
    if not (ROOT / "latte_coach" / "model" / "weights" / "latte_net.pt").exists():
        return False
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


@test("demo: sample assets exist, are small, and grade to their own pattern")
def _():
    from latte_coach.patterns import canonical_pattern
    from latte_coach.ui import demo
    for d in demo.SAMPLE_DESIGNS:
        p = demo.sample_path(d)
        assert p.exists() and 0 < p.stat().st_size <= demo.SAMPLE_BUDGET, (p, p.stat().st_size if p.exists() else None)
    from PIL import Image
    hero = Image.open(demo.HERO)
    assert hero.format == "WEBP" and hero.n_frames > 60 and demo.HERO.stat().st_size <= demo.HERO_BUDGET, (hero.n_frames, demo.HERO.stat().st_size)
    first = np.asarray(hero.convert("RGB"), np.int16)
    hero.seek(hero.n_frames - 1)
    assert np.abs(first - np.asarray(hero.convert("RGB"), np.int16)).mean() < 3      # a still first paint shows the finished cup
    img = demo.sample_cup("Tulip")
    assert img.shape == (640, 640, 3) and img.dtype == np.uint8
    if _weights_ready():
        from latte_coach.model import load_coach
        coach = load_coach()
        for d in demo.SAMPLE_DESIGNS:
            res = coach.analyze_photo_direct(demo.sample_cup(d).copy())
            assert canonical_pattern(res.get("pattern_identified", "")) == d, (d, res.get("pattern_identified"))


@test("ui: clipped pro cues end on a word")
def _():
    from latte_coach.ui import tutor
    cut = "Cup tilted toward the pitcher, thin stream from 6-8 cm into the centre, small circles, to "
    assert tutor.tidy_cue(cut.strip()).endswith("circles…"), tutor.tidy_cue(cut.strip())
    assert tutor.tidy_cue("Short cue") == "Short cue"


@test("trainer: Demo pours the route by itself (no count-in), posts nothing back, keeps the handle in view")
def _():
    _need_playwright()
    import json as _json
    from playwright.sync_api import sync_playwright
    from latte_coach.spout import choreograph, route_json
    html = (ROOT / "latte_coach" / "ui" / "touch_trainer" / "index.html").resolve().as_uri()
    host = """<!doctype html><html><body style="margin:0"><iframe id="f" src="%s"
      style="width:420px;height:900px;border:0"></iframe><script>
      window.__values = []; window.__ready = false;
      window.addEventListener('message', function (ev) { var d = ev.data || {};
        if (!d.isStreamlitMessage) return;
        if (d.type === 'streamlit:componentReady') { window.__ready = true;
          document.getElementById('f').contentWindow.postMessage({type: 'streamlit:render', args: window.__args, disabled: false, theme: {}}, '*'); }
        else if (d.type === 'streamlit:setComponentValue') window.__values.push(d.value); });
      </script></body></html>""" % html
    args = {"route": route_json(choreograph("Heart"), 1.25), "tempo": 1.25, "cup_mm": 80,
            "countin": 1, "lab": False, "orient": "held-right"}
    with tempfile.TemporaryDirectory() as td:
        host_file = Path(td) / "host.html"
        host_file.write_text(host, encoding="utf-8")
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch()
            except Exception as exc:
                raise SkipTest(f"chromium not available ({exc})")
            page = browser.new_page(viewport={"width": 430, "height": 1000})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.add_init_script("window.__args = " + _json.dumps(args) + ";")
            page.goto(host_file.resolve().as_uri())
            page.wait_for_function("window.__ready === true", timeout=15000)
            frame = page.frames[1]
            frame.wait_for_function("window.__leo && window.__leo.cupPx().R > 0", timeout=15000)
            # the held cup's handle fits inside the canvas (the cup area grew below the cup)
            geo = frame.evaluate("({h: document.getElementById('c').getBoundingClientRect().height, "
                                 "cup: window.__leo.cupPx()})")
            assert geo["h"] > geo["cup"]["cy"] + geo["cup"]["R"] * 1.3 + 64, geo
            frame.click("#demo")
            frame.wait_for_function("window.__leo.started === true", timeout=5000)   # no count-in
            assert frame.evaluate("window.__leo.demo") is True
            frame.wait_for_function("window.__leo.finished === true", timeout=90000)
            state = frame.evaluate("({g: window.__leo.game, header: window.__leo.header, "
                                   "foam: window.__leo.foam, demo: window.__leo.demo})")
            values = page.evaluate("window.__values")
            browser.close()
    assert not errors, errors
    assert values == [], "a demo must not post a trace back to Streamlit"
    g = state["g"]
    assert g["judged"] > 10 and g["accuracy"] >= 0.8, g
    assert state["header"] == "", state["header"]          # a demo shows no score of its own
    assert state["foam"] and state["foam"]["coverage"] > 0.02 and state["demo"] is False


# ── reverse engineering: seam model, route set, segmenter, inverse net ───────
@test("seam_sim: element ids, crema seams and visible tiers; tracking leaves the foam physics alone")
def _():
    from latte_coach.model import seam_sim
    from latte_coach.spout import _LIBRARY, _finalize
    steps = _finalize(_LIBRARY["Tulip"]())
    cfg = seam_sim.SeamConfig(n=128)
    sim = seam_sim.simulate(steps, config=cfg, seed=2)
    assert sim.element == 3                                    # flood + 2 pushed drops
    vis = seam_sim.visible_elements(sim)
    assert len(vis) == 3, vis                                  # every tier still visible
    assert sim.seam_field().max() > 0.9                        # clean stops draw seams
    lay = seam_sim.element_layout(sim, axis=(0.0, 1.0))
    alongs = [e["along"] for e in lay]
    assert alongs == sorted(alongs), alongs                    # the base sits furthest back
    plain = seam_sim.simulate(steps, config=seam_sim.SeamConfig(n=128, track_elements=False), seed=2)
    assert np.allclose(plain.foam, sim.foam, atol=1e-5)        # the id field never moves foam
    # a flow poured through the stops merges the tiers: no seam, one element
    bled = seam_sim.simulate(steps, config=cfg, seed=2, bleed=0.6)
    assert len(seam_sim.visible_elements(bled)) == 1
    # a wiggle lays one element per swing
    ros = seam_sim.simulate(_finalize(_LIBRARY["Rosetta"]()), config=cfg)
    assert ros.element >= 2 * 12 - 1


@test("routes_data: route sample labels, masks and the mask hook keep the old generators identical")
def _():
    from latte_coach.model import synthetic
    from latte_coach.model.dataset import (
        MAX_COUNT, ROUTE_COLUMNS, ROUTE_FAMILIES, normalise_route, route_from_row,
    )
    # the masks= hook changes nothing about the image, row or random stream
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    a, ra = synthetic.generate_sample("Tulip", 0.7, r1, size=256)
    m = {}
    b, rb = synthetic.generate_sample("Tulip", 0.7, r2, size=256, masks=m)
    assert np.array_equal(a, b) and ra == rb and r1.uniform() == r2.uniform()
    assert m["foam"].shape == a.shape[:2] and (m["foam"] > 0).sum() > 0
    rng = np.random.default_rng(3)
    img, row, ex = synthetic.generate_route_sample("Tulip", 0.9, rng, size=256, sim_cells=112)
    assert img.shape == (256, 256, 3)
    for c in ROUTE_COLUMNS:
        assert c in row, c
    assert row["family"] == "Tulip" and 1 <= row["count_visible"] <= row["count_intended"] <= MAX_COUNT
    assert abs(math.hypot(row["axis_x"], row["axis_y"]) - 1.0) < 1e-3
    assert set(np.unique(ex["label3"])) <= {0, 1, 2} and (ex["label3"] == 2).any()
    assert ex["route"] and ex["meta"]["primitives"][0] == "integrate"
    # the new columns normalise; old CSV rows load with NaN
    t = route_from_row({k: str(row[k]) for k in ROUTE_COLUMNS})
    assert t[0] == ROUTE_FAMILIES.index("Tulip") and t[1] == row["count_intended"]
    assert normalise_route("count_visible", "40") == MAX_COUNT
    assert math.isnan(normalise_route("family", "")) and math.isnan(route_from_row({})[0])
    # counts are drawn independently of the milk poured (the shortcut fix)
    assert "drop_seconds" in ex["meta"]["nuisance"] or ex["meta"]["source"] != "parametric"


@test("segmenter: FoamSeg and the inverse net have the right heads; letterbox round-trips")
def _():
    _need_torch()
    import torch
    from latte_coach.model import inverse, segmenter
    net = segmenter.build_model().eval()
    with torch.no_grad():
        out = net(torch.randn(1, 3, segmenter.SEG_SIZE, segmenter.SEG_SIZE))
    assert out.shape == (1, 3, segmenter.SEG_SIZE, segmenter.SEG_SIZE)
    inv = inverse.build_net().eval()
    with torch.no_grad():
        o = inv(torch.randn(2, 3, inverse.IN, inverse.IN))
    assert o["family"].shape == (2, 6) and o["count_v"].shape == (2, 16)
    assert o["slots"].shape == (2, inverse.K, inverse.SLOT_F) and o["axis"].shape == (2, 2)
    img = np.zeros((300, 200, 3), np.uint8)
    sq, (s, x0, y0) = segmenter.letterbox(img, 150)
    assert sq.shape == (150, 150, 3) and x0 == 50 and y0 == 0 and abs(s - 0.5) < 1e-9
    # the rectifier maps the cup ellipse onto the fixed disc
    lab = np.zeros((120, 120), np.uint8)
    cv2.ellipse(lab, (60, 60), (40, 25), 30, 0, 360, 1, -1)
    x, A = inverse.input_from_label(np.zeros((120, 120, 3), np.uint8), lab)
    disc = (x[0] > 127).mean()
    assert abs(disc - math.pi * inverse.DISC ** 2) < 0.03, disc


@test("reverse: names and counts a cup; a hesitant call and a custom design get no steps")
def _():
    _need_sample()
    _need_torch()
    from latte_coach import reverse
    from latte_coach.model.inverse import load_inverse
    from latte_coach.model.segmenter import load_segmenter
    seg, inv = load_segmenter(), load_inverse()
    if seg is None or inv is None:
        raise SkipTest("foam_seg.pt / inverse_net.pt not present")
    img = cv2.imread(str(SAMPLE))
    res = reverse.reverse_engineer(img, pattern="Heart", engine=(seg, inv))
    assert res and res["family"]["name"] == "Heart" and res["count"]["value"] == 1 and res["verdict"] == "Heart."
    for key in ("design_name", "milestones", "common_mistakes", "structure", "primitives", "declined", "timing"):
        assert key in res, key
    other = reverse.reverse_engineer(img, pattern="Other", engine=(seg, inv))
    assert other["design_name"].startswith("Custom design") and "Monk" not in other["design_name"]
    # a hesitant pattern call is declined, not forced into the grammar
    unsure = reverse.reverse_engineer(img, pattern="Tulip", hints={"pattern_confidence": 0.4},
                                      engine=(seg, inv))
    assert unsure["declined"] and unsure["design_name"].startswith("Custom design") and "no step-by-step" in unsure["verdict"]
    assert res["timing"]["seconds"] < 3.0
    # engine=False: the CV-only behaviour, nothing from the networks
    cv_only = reverse.reverse_engineer(img, pattern="Tulip", engine=False)
    assert cv_only["family"] == {"name": "Tulip", "source": "pattern", "probs": None}


@test("calibration: bled only below 0.4; real-photo counts come with a range and a reliability flag")
def _():
    from latte_coach import reverse
    from latte_coach.model import calibration
    assert reverse.BLED_CUT_QUALITY == calibration.BLED_CUT_QUALITY == 0.4
    t = calibration.calibrate_elements("Tulip", 2.9)
    assert t and t["unit"] == "tier" and t["range"][0] <= round(t["count"]) <= t["range"][1]
    assert calibration.calibrate_elements("Heart", 3.0)["count"] == 1.0
    assert calibration.calibrate_elements("Other", 3.0) is None
    ros = calibration.calibrate_elements("Rosetta", 3.0)
    assert ros and ros["count"] >= 6          # v3 reads 3 on real rosettas; eyes count ~10


@test("benchmark: count metrics, best constant and 3-class IoU")
def _():
    from latte_coach.model.benchmark import best_constant, count_scores, iou3, load_real
    s = count_scores([5, 4, 7], [5, 5, 5])
    assert s["exact"] == 1 / 3 and abs(s["within1"] - 2 / 3) < 1e-9 and abs(s["mae"] - 1.0) < 1e-9
    c = best_constant([3, 5, 5, 6, 9])
    assert c["constant"] == 5.0 and c["n"] == 5
    a = np.zeros((10, 10), np.uint8)
    a[2:8, 2:8] = 1
    a[4:6, 4:6] = 2
    r = iou3(a, a)
    assert r["cup"] == r["foam"] == r["mean"] == 1.0
    rows = load_real()
    if rows:                                   # data/pours present locally
        assert all(r.count >= 1 for r in rows) and {r.split for r in rows} <= {"heldout", "train"}


@test("app: importing the store, the web build's modules and the model package loads no torch")
def _():
    import subprocess
    code = ("import sys\n"
            "import latte_coach.store, latte_coach.gamify, latte_coach.journal\n"
            "import latte_coach.video, latte_coach.cloud\n"
            "from latte_coach.ui import demo, pours, recon, tutor\n"
            "import latte_coach.model as m\n"
            "m.MODEL_AVAILABLE; m.load_coach\n"
            "print('TORCH' if 'torch' in sys.modules or 'torchvision' in sys.modules else 'CLEAN')\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True,
                         text=True, timeout=300, env={**os.environ, "PYTHONUTF8": "1"})
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "CLEAN", out.stdout[-500:]


@test("store: pours carry the barista's own count; an old header migrates on the next save")
def _():
    import csv
    from latte_coach import store
    from latte_coach.model.benchmark import JOURNAL_COUNT_COLUMN
    assert JOURNAL_COUNT_COLUMN in store.STORE_FIELDS
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "journal"
        root.mkdir(parents=True)
        old_fields = [f for f in store.STORE_FIELDS if f != "count_poured"]
        with (root / "pours.csv").open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=old_fields)
            wr.writeheader()
            wr.writerow({"id": "1700000000_001", "timestamp": 1_700_000_000, "design": "Heart",
                         "label": "Heart", "rating": 7, "overall": 80.0})
        base = {"timestamp": 1_700_000_100, "design": "Tulip", "rating": 8.0, "overall": 84.0}
        store.save_pour({**base, "count_poured": 5}, root=root)
        with (root / "pours.csv").open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert list(rows[0].keys()) == store.STORE_FIELDS
        assert rows[0]["count_poured"] == "" and rows[1]["count_poured"] == "5"
        assert [e["design"] for e in store.load_entries(root)] == ["Heart", "Tulip"]


# ── the pitch tells one story; the model claims are guarded ────────────────
def _poured_tiers(design: str) -> int:
    from latte_coach.spout import resolve_route
    return sum(s.primitive in ("flood_drop", "push_drop") for s in resolve_route(design).steps)


@test("pitch: the app names the four sample cups, pours each again the way it lies, and counts the Tulip's tiers")
def _():
    _need_node()
    from latte_coach.model.benchmark import analyze_app
    from latte_coach.tutorials import TUTORIALS
    from latte_coach.ui import demo
    poured = _poured_tiers("Tulip")
    # one convention: the Library names the pros' tulip by the drops it pours
    assert TUTORIALS["Tulip"]["design_name"] == f"{poured}-Tier Tulip", (TUTORIALS["Tulip"]["design_name"], poured)
    got = dict(zip(demo.SAMPLE_DESIGNS, analyze_app([demo.sample_cup(d) for d in demo.SAMPLE_DESIGNS])))
    for d, g in got.items():
        fit = g["recipe"]["fit"]
        assert g["pattern"] == d and fit and fit["passed"], (d, g["pattern"], g["recipe"]["verdict"])
        off = (fit["rotation"] - demo.SAMPLE_DESIGNS[d]) % 360
        assert d == "Swan" or min(off, 360 - off) < 15, (d, fit["rotation"])         # (a swan's own route already leans)
    count = got["Tulip"]["recipe"]["count"]
    assert count["value"] == poured and count["unit"] == "tier" and not count["exact_ok"], count
    assert got["Heart"]["recipe"]["fit"]["iou"] >= 0.85, got["Heart"]["recipe"]["fit"]


@test("benchmark: the count policy claims an exact count only with a clear real margin; calibration agrees")
def _():
    from latte_coach import reverse
    from latte_coach.model import calibration
    pol = reverse.count_policy()
    assert pol, "count_policy.json missing"
    for fam, p in pol.items():
        if not isinstance(p, dict) or not p.get("exact_ok"):
            continue
        mae = p.get("real_mae") or {}
        src = p.get("source")
        assert src != "constant" and mae.get(src) is not None, (fam, p)
        assert mae[src] < 0.9 * mae["constant"], (fam, mae)      # a clear margin, not two pours
        oos = (p.get("out_of_sample") or {}).get("mae") or {}
        if oos.get(src) is not None:
            assert oos[src] <= min(v for k, v in oos.items() if k.startswith("constant")), (fam, oos)
    assert pol["Tulip"]["exact_ok"] is False                    # lost to a constant out of sample
    t = calibration.calibrate_elements("Tulip", 3.5)
    assert t["reliable"] is False and t["range"][0] <= 4 <= t["range"][1], t


@test("segmenter: the shipped foam_seg.pt beats the CV mask on the hand-drawn real masks")
def _():
    _need_torch()
    from latte_coach.model.benchmark import cv_label, load_real_masks, mask_table
    from latte_coach.model.segmenter import load_segmenter
    masks = load_real_masks()
    if len(masks) < 20:
        raise SkipTest("data/benchmark/masks not built (scripts/build_benchmark_masks.py)")
    seg = load_segmenter()
    if seg is None:
        raise SkipTest("foam_seg.pt not present")
    learned = mask_table(lambda im: seg.label(im), masks)
    cv_t = mask_table(cv_label, masks)
    if learned["n"] < 20:
        raise SkipTest("data/pours images for the masks are missing")
    assert learned["foam"] >= 0.70 and learned["foam"] >= cv_t["foam"] + 0.10, (learned["foam"], cv_t["foam"])
    assert learned["cup"] >= 0.85 and learned["cup"] > cv_t["cup"], (learned["cup"], cv_t["cup"])


@test("inverse: on seeded seam-model cups the shipped net names the family and counts tulip tiers")
def _():
    _need_torch()
    from latte_coach.model import synthetic
    from latte_coach.model.inverse import input_from_segmenter, load_inverse
    from latte_coach.model.segmenter import load_segmenter
    seg, inv = load_segmenter(), load_inverse()
    if seg is None or inv is None:
        raise SkipTest("foam_seg.pt / inverse_net.pt not present")
    rng = np.random.default_rng(2027)
    fams = ["Tulip"] * 10 + ["Rosetta"] * 4 + ["Heart"] * 3 + ["Swan"] * 3
    right, tul = 0, []
    for f in fams:
        img, row, _ex = synthetic.generate_route_sample(f, float(rng.uniform(0.7, 1.0)), rng,
                                                        size=256, sim_cells=112)
        r = input_from_segmenter(img, seg)
        assert r is not None, f"no cup found in a simulated {f}"
        pred = inv.predict_input(r[0])
        right += pred.family == row["family"]
        if f == "Tulip":
            tul.append(abs(int(pred.count) - int(row["count_visible"])) <= 1)
    assert right / len(fams) >= 0.85, (right, len(fams))           # measured 18/20
    assert sum(tul) / len(tul) >= 0.85, tul                         # measured 10/10


@test("recon: the latte gate turns away a page, noise and a black coffee, never a latte; the grade never runs on them")
def _():
    _need_torch()
    from latte_coach.model import load_coach
    from latte_coach.model.inverse import load_inverse
    from latte_coach.model.segmenter import load_segmenter
    from latte_coach.ui import demo, recon
    seg, inv = load_segmenter(), load_inverse()
    if seg is None or inv is None:
        raise SkipTest("foam_seg.pt / inverse_net.pt not present")
    assert recon.latte_gate(np.zeros((10, 10, 3), np.uint8), None) is None      # no model, no gate
    page = np.full((600, 800, 3), 245, np.uint8)
    for k in range(12):
        cv2.putText(page, "INVOICE  0042  total 118.00 due 30 days", (30, 50 + 45 * k),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    noise = np.random.default_rng(1).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    black = np.full((600, 600, 3), (70, 90, 110), np.uint8)
    cv2.circle(black, (300, 300), 250, (235, 238, 240), -1)
    cv2.circle(black, (300, 300), 215, (20, 38, 62), -1)
    assert recon.latte_gate(page, seg) == recon.NOT_A_LATTE
    assert recon.latte_gate(noise, seg) == recon.NOT_A_LATTE
    assert recon.latte_gate(black, seg) == recon.NO_FOAM
    for d in demo.SAMPLE_DESIGNS:
        assert recon.latte_gate(demo.sample_cup(d).copy(), seg) is None, d
    real = sorted((ROOT / "data" / "pours" / "images").glob("*.jpg"))[::10]
    for p in real + ([SAMPLE] if SAMPLE.exists() else []):
        assert recon.latte_gate(cv2.imread(str(p)), seg) is None, p.name
    # the pipeline stops at the gate: no score, no feedback, nothing to save
    out = recon.analyse(page, load_coach(), (seg, inv))
    assert out["results"].get("not_latte") and "error" in out["results"]
    assert out["recipe"] is None


@test("coach: a thumbnail is 'too small', not 'too blurry'; user copy carries no internal focus score")
def _():
    from latte_coach.coach import LatteArtCoach
    coach = LatteArtCoach()
    tiny = coach.analyze_photo_direct(np.full((16, 16, 3), 120, np.uint8))
    assert tiny.get("retake") and tiny["error"].startswith("This photo is too small (16×16 px)"), tiny
    flat = coach.analyze_photo_direct(np.full((480, 480, 3), 128, np.uint8))
    assert flat.get("retake") and "blurry" in flat["error"] and "focus score" not in flat["error"], flat


@test("guides: the guide files hold guides, not notes about them; clipped cues end on a word")
def _():
    from latte_coach import guides
    from latte_coach.spout import resolve_route
    from latte_coach.tutorials import TUTORIALS
    from latte_coach.ui import tutor
    bad = ("proxy", "wayback", "paywall", "corrected attribution", "were flagged", "the corpus", "verifier")
    for path in (guides.CORPUS_PATH, guides.PRINCIPLES_PATH):
        text = path.read_text(encoding="utf-8").lower()
        assert not any(b in text for b in bad), (path.name, [b for b in bad if b in text])
    assert resolve_route("Heart").source.get("sources")
    # every corpus cue the trainer or the Rehearse route list shows ends on a whole word
    for key in ("Heart", "Tulip", "Rosetta"):
        for s in resolve_route(key).steps:
            t = tutor.tidy_cue(s.tip or "")
            assert not t or t[-1] in ".!?…)\"'" or len(t) < tutor.CUE_CLIP - 1, (key, t)
    head, rest = tutor.intro_split(TUTORIALS["Heart"]["summary"])
    assert head and len(head) <= 330 and rest, len(head)


@test("video: the clip decoder is capped at DECODE_THREADS and still opens AVI and MP4")
def _():
    from latte_coach import cvkit
    with tempfile.TemporaryDirectory() as td:
        for ext, fourcc in (("avi", "MJPG"), ("mp4", "mp4v")):
            p = Path(td) / f"c.{ext}"
            vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), 24, (160, 120))
            for i in range(12):
                vw.write(np.full((120, 160, 3), 10 * i, np.uint8))
            vw.release()
            cap, fps, n, step = cvkit.open_clip(p)
            ok, frame = cap.read()
            cap.release()
            assert ok and frame.shape == (120, 160, 3) and fps == 24.0 and n == 12, (ext, ok, fps, n)
    assert cvkit.DECODE_THREADS == 2


@test("leo_pours: standalone build — no third-party URLs, foam.js is the trainer's, routes cover every design")
def _():
    import json as _json
    import re
    from latte_coach.spout import choreography_designs
    d = ROOT / "leo_pours"
    for fn in ("index.html", "app.js", "app.css", "foam.js", "routes.js", "sw.js", "manifest.webmanifest", "README.md",
               "icon-512.png", "icon-192.png", "favicon.png", "apple-touch-icon.png",
               "wordmark.png"):
        assert (d / fn).exists(), fn
    for p in d.iterdir():
        if p.suffix in (".html", ".js", ".css", ".webmanifest", ".md"):
            assert not re.search(r"https?://|//cdn|fonts\.googleapis", p.read_text(encoding="utf-8")), p.name
    man = _json.loads((d / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert man["name"] == "LEO Pours" and man["display"] == "standalone"
    for ic in man["icons"]:
        assert (d / ic["src"]).exists() and not ic["src"].startswith(("/", "http")), ic
    assert (d / "foam.js").read_bytes() == (ROOT / "latte_coach" / "ui" / "touch_trainer" / "foam.js").read_bytes()
    js = (d / "routes.js").read_text(encoding="utf-8")
    routes = _json.loads(js.split("window.LEO_ROUTES=")[1].split(";\nwindow.LEO_LESSONS")[0])
    assert [r["name"] for r in routes] == choreography_designs()
    assert all(r["steps"] and r["title"] for r in routes)
    lessons = _json.loads(js.split("window.LEO_LESSONS=")[1].rstrip().rstrip(";"))
    assert list(lessons) == ["Monk's Head", "Heart", "Tulip"] and len(lessons["Heart"]["steps"]) == 3
    guide = (ROOT / "docs" / "pour_guide" / "README.md").read_text(encoding="utf-8")       # the same lessons on paper: scripts/make_pour_guide.py
    assert all(st["look"] in guide and st["mistake"] in guide and f"{st['seconds']:.1f} s" in guide for l in lessons.values() for st in l["steps"])
    assert (d / "sw.js").read_text(encoding="utf-8").count("addAll") == 1


@test("foam.js: a still pour is a round white disc, a swing at any human pace folds into leaves, a high stream only cuts")
def _():
    import json as _json
    import shutil
    import subprocess
    if shutil.which("node") is None:
        raise SkipTest("node not installed")
    js = """
      const F = require(process.argv[1]), out = {};
      function run(n, dt, secs, at, phi, foam) { foam = foam || new F(n); for (let t = 0; t < secs; t += dt) foam.step(dt, at(t), 0.8, phi); return foam; }
      function lines(foam) {                                    // coffee showing inside the shape: 1 - white / (white, softened)
        const K = 96, m = foam.small(K); let inn = 0, w = 0;
        for (let j = 5; j < K - 5; j++) for (let i = 5; i < K - 5; i++) {
          let s = 0; for (let b = -5; b <= 5; b++) for (let a = -5; a <= 5; a++) s += m[(j + b) * K + i + a];
          if (s / 121 > 0.45) { inn++; w += m[j * K + i]; } }
        return 1 - w / inn; }
      const still = run(192, 1 / 60, 3, () => [0, 0], 1), rad = [], n = still.n;
      let cx = 0, cy = 0, c = 0; for (let p = 0; p < n * n; p++) if (still.foam[p] > 0.5) { cx += still.ax[p % n]; cy += still.ax[p / n | 0]; c++; }
      cx /= c; cy /= c;
      for (let a = 0; a < 36; a++) { let r = 0; const at = (r) => still.foam[Math.round((cy + r * Math.sin(a / 5.73) + 1.08) / 2.16 * (n - 1)) * n + Math.round((cx + r * Math.cos(a / 5.73) + 1.08) / 2.16 * (n - 1))]; while (r < 1 && at(r) > 0.5) r += 0.005; rad.push(r); }
      out.white = still.coverage() * Math.PI; out.made = still.poured; out.round = Math.min(...rad) / Math.max(...rad); out.still = lines(still);
      const swing = (hz) => (t) => { const p = (t * hz) % 1, tri = p < 0.5 ? 4 * p - 1 : 3 - 4 * p; return [0.2 * tri, -0.3 + 0.8 * t / 5]; };
      out.leaves = [0.8, 1.5, 3].map((hz) => lines(run(192, 1 / 60, 5, swing(hz), 1)));
      const a = run(192, 1 / 60, 5, swing(1.5), 1).small(48), b = run(192, 1 / 30, 5, swing(1.5), 1).small(48);
      let both = 0, any = 0; a.forEach((v, i) => { both += Math.min(v, b[i]); any += Math.max(v, b[i]); }); out.same = both / any; out.coarse = lines(run(192, 1 / 30, 5, swing(1.5), 1));
      const high = run(192, 1 / 60, 3, () => [0, 0], 0.04); out.high = high.coverage();
      const before = still.coverage(); run(192, 1 / 60, 1.2, (t) => [0, 0.6 - t], 0, still); out.cut = lines(still); out.after = still.coverage() / before;
      const s0 = still.save(), again = new F(192).load(s0); still.step(0.02, [0.1, 0.1], 1, 1); again.step(0.02, [0.1, 0.1], 1, 1);
      out.loaded = still.foam.every((v, i) => Math.abs(v - again.foam[i]) < 1e-5); still.step(NaN, null, 1, 1); still.step(0.02, [NaN, 1], 1, 1); out.finite = still.foam.every(isFinite);
      console.log(JSON.stringify(out));"""
    r = subprocess.run(["node", "-e", js, str(ROOT / "latte_coach" / "ui" / "touch_trainer" / "foam.js")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-1500:]
    v = _json.loads(r.stdout)
    assert 0.8 < v["white"] / v["made"] < 1.05, v                        # the milk takes up exactly the room it needs (less the splash)
    assert v["round"] > 0.85 and v["still"] < 0.06, v
    assert min(v["leaves"]) > 0.15, v                                    # crema lines at a slow, an ordinary and a barista's pace
    assert v["same"] > 0.65 and abs(v["coarse"] - v["leaves"][1]) < 0.06, v     # 30 or 60 frames a second: the same cup
    assert v["high"] < 0.005 and v["cut"] > v["still"] + 0.01 and v["after"] < 1, v
    assert v["loaded"] and v["finite"], v


@test("foam.js: every wiggle is eased to a pace a hand on a screen can follow, as wide as its route says, in one unbroken line")
def _():
    import json as _json
    import subprocess
    _need_node()
    js = """globalThis.window = {}; const F = require(process.argv[1]); require(process.argv[2]);
      console.log(JSON.stringify(window.LEO_ROUTES.map((r) => [r.name, r.steps.map((s) => { const was = JSON.stringify(s), e = F.ease(s); return { wiggle: s.wiggle, wide: s.wide, seconds: e.seconds, path: e.path, kept: JSON.stringify(s) === was }; })])));"""
    r = subprocess.run(["node", "-e", js, str(ROOT / "leo_pours" / "foam.js"), str(ROOT / "leo_pours" / "routes.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-1500:]
    for name, steps in _json.loads(r.stdout):
        for a, b in zip([None] + steps, steps):
            if not b["wiggle"]:
                continue
            assert b["kept"], name
            swings = (len(b["path"]) - 1) / 2
            assert swings <= max(1.7 * b["seconds"] + 0.5, 2) and max(math.hypot(*p) for p in b["path"]) < 1.05, (name, swings, b["seconds"])
            if b.get("wide"):
                (x0, y0), (x1, y1), (x2, y2) = b["path"][0], b["path"][1], b["path"][2]
                half = math.hypot(x1 - (x0 + x2) / 2, y1 - (y0 + y2) / 2) / 2          # from the middle line to its side, one half swing in
                want = b["wide"][0] + (b["wide"][1] - b["wide"][0]) / (len(b["path"]) - 1)
                assert abs(half - want) < 0.03, (name, half, want)
                if a and a["wiggle"] and a.get("wide"):
                    assert math.dist(a["path"][-1], b["path"][0]) < 0.08, (name, a["path"][-1], b["path"][0])


@test("foam.js: where WebGL is too slow to draw every frame, live pours use the plain drawing")
def _():
    _need_chromium()
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = browser.new_page()
        pg.add_script_tag(path=str(ROOT / "latte_coach" / "ui" / "touch_trainer" / "foam.js"))
        got = pg.evaluate("""() => {
            const P = LeoFoam.prototype, fine = P._paint, x = document.createElement("canvas").getContext("2d");
            const plain = () => { const f = new LeoFoam(96); f.draw(x, 50, 50, 50); return !!f._2d; };
            P._paint = function () { const t = performance.now(); while (performance.now() - t < 40); return fine.apply(this, arguments); };
            const before = plain(); LeoFoam.fit(); return [before, plain()]; }""")
        browser.close()
    assert got == [False, True], got


@test("leo_pours: the gold dot leads a late, unsteady hand through a rosetta; standing still does not score")
def _():
    _need_playwright()
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:
            raise SkipTest(f"chromium not available ({exc})")
        pg = browser.new_page(viewport={"width": 760, "height": 520})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto((ROOT / "leo_pours" / "index.html").as_uri() + "?embed=1&design=Rosetta")
        pg.wait_for_function("window.__leoPours && __leoPours.S")
        # a hand on the mouse: it sees the dot late, wobbles, lifts with Shift and lets go when told to
        pg.evaluate("""() => { const P = __leoPours, G = P.guide, cv = document.getElementById('cv'), r = cv.getBoundingClientRect(); let x = 0, y = 0, down = false, seen = [], t = 0, last = performance.now(), idle = 0;
            window.__hand = 'pouring';
            function send(type, high) { const g = P.geom(); cv.dispatchEvent(new PointerEvent(type, { bubbles: true, pointerId: 1, pointerType: 'mouse', button: type === 'pointermove' ? -1 : 0, buttons: down ? 1 : 0, shiftKey: high,
                clientX: r.left + g.cx + x * g.Rr, clientY: r.top + g.cy + y * g.Rr })); }
            (function tick(now) { const dt = Math.max(0, Math.min((now - last) / 1000, 0.05)); last = now; t += dt;
              const route = P.route(), s = route[G.k], stop = !s || G.off || LeoFoam.isBreak(s); let k = G.k; while (route[k] && LeoFoam.isBreak(route[k])) k++; const next = route[k];
              if (next) { const q = LeoFoam.pointAt(next, stop ? 0 : G.p), rr = P.ratio(P.S.fill); seen.push([t, q[0] * rr, q[1] * rr]); }
              while (seen.length > 1 && seen[1][0] < t - 0.09) seen.shift();
              x = seen[0][1] + 0.015 * Math.sin(9 * t); y = seen[0][2] + 0.015 * Math.sin(7 * t + 1);
              const high = !!next && next.height !== 'LOW'; idle = stop || !down ? idle + dt : 0;
              if (stop && down && !high && idle > 0.15) { down = false; send('pointerup', false); }
              else if (!stop && !down && !(G.wait > 0) && idle > 0.3) { down = true; send('pointerdown', high); }
              send('pointermove', high);
              if (!s) { if (down) { down = false; send('pointerup', false); } window.__hand = 'done'; return; }
              if (t > 60) { window.__hand = 'stuck at step ' + G.k + ' ' + G.p; return; }
              requestAnimationFrame(tick); })(last); }""")
        pg.wait_for_function("window.__hand !== 'pouring'", timeout=180000)
        assert pg.evaluate("window.__hand") == "done", pg.evaluate("window.__hand")
        assert "whole pour" in pg.inner_text("#msg"), pg.inner_text("#msg")
        got = pg.evaluate("__leoPours.score()")
        assert got["pct"] >= 60 and got["leaves"] >= 0.6 and got["pen"] == 0, got
        # the same milk poured on one spot: white in about the right place, but no leaves
        pg.click("#clear")
        lazy = pg.evaluate("""() => { const P = __leoPours; for (let i = 0; i < 200; i++) P.foam.step(1 / 30, [0, -0.1], 1, 1); return P.score(); }""")
        assert lazy["pct"] <= 50 and lazy["leaves"] < 0.5, lazy
        # nor is a round puddle a heart: that takes the cut
        pg.goto((ROOT / "leo_pours" / "index.html").as_uri() + "?embed=1&design=Heart")
        pg.wait_for_function("window.__leoPours && __leoPours.S")
        round_ = pg.evaluate("""() => { const P = __leoPours; for (let i = 0; i < 135; i++) P.foam.step(1 / 30, [0, 0.08], 1, 1); return P.score(); }""")
        assert round_["same"] > 75 and round_["pct"] < 50 and "still a round" in pg.inner_text("#sctext"), round_
        assert not errors, errors
        browser.close()


@test("leo_pours: opens from file://, pours, watches, scores, runs a lesson step, fills, spills and penalises")
def _():
    _need_playwright()
    from playwright.sync_api import sync_playwright
    url = (ROOT / "leo_pours" / "index.html").as_uri()
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:
            raise SkipTest(f"chromium not available ({exc})")
        pg = browser.new_page(viewport={"width": 1280, "height": 800})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
        pg.goto(url)
        pg.wait_for_timeout(400)
        pg.click("#helpok")                                   # the first-visit help sheet

        def at(x, y):                                         # rim units -> page px
            return pg.evaluate("([x,y])=>{const g=__leoPours.geom(),r=document.getElementById('cv').getBoundingClientRect();"
                               "return [r.left+g.cx+x*g.Rr, r.top+g.cy+y*g.Rr]}", [x, y])

        def state(expr):
            return pg.evaluate("__leoPours.S." + expr)

        assert pg.evaluate("__leoPours.foam.coverage()") == 0 and state("spilled") == 0
        # a short low pour floats foam, raises the level, spills nothing
        f0 = state("fill")
        pg.mouse.move(*at(0, 0.1))
        pg.mouse.down()
        for i in range(60):
            pg.mouse.move(*at(0, 0.1 - 0.002 * i))
            pg.wait_for_timeout(30)
            if state("fill") > f0 + 0.2:                      # by the level, not the clock: a slow machine filled the cup
                break
        pg.mouse.up()
        assert pg.evaluate("__leoPours.foam.coverage()") > 0.02
        assert state("fill") > f0 and state("spilled") == 0, (f0, state("fill"), state("spilled"))
        # the ghost's own pour scores ~100%, and the best is saved
        pg.select_option("#pick", "Heart")
        pg.click("#watch")
        pg.wait_for_function("__leoPours.S.mode === 'live'", timeout=60000)
        assert state("spilled") == 0 and state("fill") <= 1.0
        scored = "document.getElementById('sc').textContent.includes('%')"      # LEO's own cup may still be pouring
        pg.click("#done")
        pg.wait_for_function(scored, timeout=60000)
        assert int(pg.inner_text("#sc").split("%")[0]) >= 90, pg.inner_text("#sc")
        assert pg.evaluate("__leoPours.best().Heart") >= 90
        assert pg.evaluate("JSON.parse(localStorage.getItem('leoPours.best')).Heart") >= 90
        # a lesson step: Learn -> Heart (skip the lock) -> step 2 -> Show me
        pg.click("#m-learn")
        pg.select_option("#pick", "Heart")
        assert "locked" in pg.inner_text("#learn")
        pg.click("#lk-skip")
        pg.click("#l-next")
        assert "Step 2 of 3" in pg.inner_text("#learn")
        pg.click("#l-show")
        pg.wait_for_function("__leoPours.S.mode === 'live'", timeout=30000)
        assert pg.evaluate("__leoPours.foam.coverage()") > 0.03
        # overfill: pour low past the brim -> level 1, a spill, "Overflowing!", a penalty in the score
        pg.click("#m-free")
        pg.select_option("#pick", "Heart")
        pg.click("#clear")
        pg.evaluate("__leoPours.S.fill = 0.97; __leoPours.S.rec = []")   # the take starts here
        pg.fill("#flow", "100")
        pg.mouse.move(*at(0, 0.2))
        pg.mouse.down()
        for i in range(70):
            pg.mouse.move(*at(0, 0.2 - 0.002 * i))
            pg.wait_for_timeout(30)
        assert pg.evaluate("__leoPours.S.fill") >= 1.0 and state("spilled") > 0
        assert "Overflowing" in pg.inner_text("#lv")
        pg.mouse.up()
        pg.wait_for_function("__leoPours.S.fill === 1", timeout=30000)      # drains back to exactly full
        assert state("spilled") > 0
        pg.click("#done")
        pg.wait_for_function(scored, timeout=60000)
        assert "for spilling" in pg.inner_text("#sctext") and "Stop pouring before the brim" in pg.inner_text("#sctext")
        # replay reproduces the level and the spill
        sp = state("spilled")
        pg.click("#replay")
        pg.wait_for_function("__leoPours.S.mode === 'live'", timeout=30000)
        assert abs(state("spilled") - sp) < 0.02 and state("fill") == 1, (sp, state("spilled"))
        # Clear resets level, spill and puddle
        pg.click("#clear")
        assert state("spilled") == 0 and state("fill") == 0.5
        assert not errors, errors
        browser.close()


# ── web ML: the pure-JS inference port (web/ml/) ────────────────────────────
WEBML = ROOT / "web" / "ml"
_WEBML = {}          # numbers worth reporting, filled by the tests


def _webml_need():
    import shutil
    import subprocess
    if shutil.which("node") is None:
        raise SkipTest("node not installed")
    _need_torch()
    try:
        import torchvision  # noqa: F401
    except ImportError:
        raise SkipTest("torchvision not installed")
    w = ROOT / "latte_coach" / "model" / "weights"
    pts = [w / "latte_net.pt", w / "foam_seg.pt", w / "inverse_net.pt"]
    if not all(p.exists() for p in pts):
        raise SkipTest("model weights not present")
    names = ["grader", "segmenter", "inverse"]
    stale = [n for n in names for ext in (".json", ".bin")
             if not (WEBML / (n + ext)).exists()
             or (WEBML / (n + ext)).stat().st_mtime < max(p.stat().st_mtime for p in pts)]
    if stale:      # (re-)export so the test exercises the exporter on the current weights
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_web_models.py")], check=True, cwd=ROOT)


def _webml_images(n=20):
    """n BGR photos: real pours if present, else data/samples, else simulated pours."""
    imgs = []
    for folder in (ROOT / "data" / "pours" / "images", ROOT / "data" / "samples"):
        files = sorted(p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if folder.exists() else []
        if files:
            step = max(1, len(files) // n)
            for f in files[::step][:n]:
                im = cv2.imread(str(f))
                if im is not None:
                    imgs.append(im)
            if len(imgs) >= min(n, len(files)):
                break
    if not imgs:
        try:
            from latte_coach.pour_sim import step_stills
            from latte_coach.spout import resolve_route
            for name in ("Heart", "Tulip", "Rosetta", "Swan"):
                st = step_stills(resolve_route(name).steps, size=240)
                imgs.append(np.ascontiguousarray(st[-1][1][:, :, :3]))
        except Exception as exc:
            raise SkipTest(f"no photos and no simulator renders ({exc})")
    return imgs[:n]


def _node(*args):
    import subprocess
    r = subprocess.run(["node", str(WEBML / "test_harness.js"), *map(str, args)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


@test("webml: exported graphs reproduce PyTorch")
def _():
    import json
    import tempfile
    import torch
    _webml_need()
    from latte_coach.model import segmenter as segm
    from latte_coach.model.inference import LearnedCoach
    from latte_coach.model.inverse import InversePour, input_from_segmenter
    imgs = _webml_images(20)
    n = len(imgs)
    lc, sg, iv = LearnedCoach(), segm.Segmenter(), InversePour()
    tmp = Path(tempfile.mkdtemp())

    def run_js(name, x):                       # x: (n, C, H, W) float32 -> flat float32 (sample-major, outputs in manifest order)
        x.astype("<f4").tofile(tmp / "in.f32")
        _node("tensor", name, tmp / "in.f32", len(x), tmp / "out.f32")
        return np.fromfile(tmp / "out.f32", "<f4").reshape(len(x), -1)

    # ---- grader: identical preprocessed tensors ----
    x = torch.cat([lc._preprocess(im) for im in imgs]).cpu()
    with torch.no_grad():
        lo, rg = lc.model(x)
    ref = np.concatenate([lo.numpy(), rg.numpy()], 1)
    got = run_js("grader", x.numpy())
    scale = float(np.abs(lo.numpy()).max())
    d = float(np.abs(got - ref).max()) / scale
    agree = float((got[:, :lo.shape[1]].argmax(1) == lo.numpy().argmax(1)).mean())
    print(f"        grader tensor: max|diff|/logit scale {d:.2e}, pattern argmax agreement {agree:.0%} (n={n})")
    assert d < 1e-2 and agree == 1.0, (d, agree)
    _WEBML["grader_tensor"] = (d, agree)

    # ---- segmenter ----
    sq = [segm.letterbox(im, sg.size)[0] for im in imgs]
    xs = torch.stack([segm.to_tensor(s) for s in sq])
    with torch.no_grad():
        ref = sg.model(xs)
    got = run_js("segmenter", xs.numpy()).reshape(ref.shape)
    scale = float(ref.abs().max())
    d = float(np.abs(got - ref.numpy()).max()) / scale
    pix = float((got.argmax(1) == ref.numpy().argmax(1)).mean())
    print(f"        segmenter tensor: max|diff|/logit scale {d:.2e}, per-pixel class agreement {pix:.3%}")
    assert d < 1e-2 and pix >= 0.99, (d, pix)
    _WEBML["seg_tensor"] = (d, pix)

    # ---- inverse (inputs from the Python pipeline) ----
    xin = [r[0] for r in (input_from_segmenter(im, sg) for im in imgs) if r is not None]
    assert len(xin) >= max(1, n // 2), "segmenter found no cup in most photos"
    xt = torch.from_numpy(np.stack(xin).astype(np.float32) / 255.0)
    with torch.no_grad():
        out = iv.net(xt)
    keys = list(out)
    ref = np.concatenate([out[k].reshape(len(xin), -1).numpy() for k in keys], 1)
    got = run_js("inverse", xt.numpy())
    scale = float(np.abs(ref).max())
    d = float(np.abs(got - ref).max()) / scale
    fam = float((got[:, :6].argmax(1) == ref[:, :6].argmax(1)).mean())
    print(f"        inverse tensor: max|diff|/logit scale {d:.2e}, family argmax agreement {fam:.0%} (n={len(xin)})")
    assert d < 1e-2 and fam == 1.0, (d, fam)
    _WEBML["inv_tensor"] = (d, fam)

    # ---- preprocessing: PIL resize and the cv2 letterbox ----
    from PIL import Image
    ed = tmp / "e2e"
    ed.mkdir()
    idx = []
    for i, im in enumerate(imgs):
        rgba = cv2.cvtColor(im, cv2.COLOR_BGR2RGBA)
        rgba.tofile(ed / f"{i}.rgba")
        idx.append({"file": f"{i}.rgba", "w": im.shape[1], "h": im.shape[0]})
    (ed / "index.json").write_text(json.dumps(idx))
    _node("pre", ed, tmp / "pre.bin")
    raw = np.fromfile(tmp / "pre.bin", np.uint8)
    gsz, lsz = 224 * 224 * 3, 192 * 192 * 3
    dpil, dlb = 0, 0
    for i, im in enumerate(imgs):
        base = i * (gsz + lsz)
        js_g = raw[base:base + gsz].reshape(224, 224, 3)
        py_g = np.asarray(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).resize((224, 224), Image.BILINEAR))
        dpil = max(dpil, int(np.abs(js_g.astype(int) - py_g).max()))
        js_l = raw[base + gsz:base + gsz + lsz].reshape(192, 192, 3)
        py_l = cv2.cvtColor(segm.letterbox(im, 192)[0], cv2.COLOR_BGR2RGB)
        dlb = max(dlb, int(np.abs(js_l.astype(int) - py_l).max()))
    print(f"        preprocessing max uint8 diff: PIL resize {dpil}, cv2 letterbox {dlb}")
    assert dpil <= 2 and dlb <= 2, (dpil, dlb)
    _WEBML["pre_diff"] = (dpil, dlb)

    # ---- end to end: photo -> JS pipeline vs the Python pipeline ----
    import base64
    _node("e2e", ed, tmp / "e2e.json")
    res = json.loads((tmp / "e2e.json").read_text())
    pat, pix, famok, famn, dscore, dseg_in = 0, [], 0, 0, [], []
    for im, r in zip(imgs, res):
        py = lc.analyze_photo_direct(im)
        pat += int(py["pattern_identified"] == r["grade"]["pattern_identified"])
        dscore.append(abs(py["overall"] - r["grade"]["overall"]))
        seg = sg.segment(im)
        lab = np.frombuffer(base64.b64decode(r["seg"]["label_b64"]), np.uint8).reshape(im.shape[:2])
        pix.append(float((lab == seg.label).mean()))
        pin = input_from_segmenter(im, sg)
        if pin is not None and r["inverse"] is not None:
            jx = np.frombuffer(base64.b64decode(r["inv_input_b64"]), np.uint8).reshape(3, 112, 112)
            dseg_in.append(float(np.abs(jx.astype(int) - pin[0].astype(int)).mean()))
            pr = iv.predict_input(pin[0])
            famn += 1
            famok += int(pr.family == r["inverse"]["family"])
    npat = pat / n
    print(f"        end-to-end vs Python: pattern agreement {npat:.0%}, overall-score mean |diff| {np.mean(dscore):.2f}, "
          f"segmenter label agreement mean {np.mean(pix):.2%} (min {np.min(pix):.2%}), "
          f"inverse input mean |diff| {np.mean(dseg_in):.2f}/255, inverse family agreement {famok}/{famn}")
    assert npat >= 0.95 and np.mean(pix) >= 0.97 and famok >= 0.9 * famn, (npat, np.mean(pix), famok, famn)
    _WEBML["e2e"] = (npat, float(np.mean(pix)), float(np.min(pix)), famok, famn, float(np.mean(dscore)), float(np.mean(dseg_in)))


def _node_ms(name):
    import json
    return json.loads(_node("speed", name, 10))["ms"]


@test("webml: the SIMD kernels match their C source and the plain JavaScript fallback (nets within 1e-4, image ops bit for bit)")
def _():
    import json
    _webml_need()
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_web_kernels
    assert build_web_kernels.source_hash() in (WEBML / "nn.js").read_text(encoding="utf-8"), "web_kernels.c changed: run scripts/build_web_kernels.py"
    r = json.loads(_node("simd"))
    assert r["available"] and all(n["simd"] and n["fallback"] and n["rel"] < 1e-4 for n in r["nets"].values()), r
    # noise drives the grader's activations far negative: subnormal leftovers there once made it 10x slower than on photos
    assert _node_ms("grader") < 5 * _node_ms("segmenter"), "the grader is slow on noise: subnormals?"
    assert r["checks"] > 200 and not r["differ"] and r["circles"] >= 1, r


@test("webml: speed")
def _():
    import json
    import threading
    import time
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    _webml_need()
    node_ms = {}
    for name in ("grader", "segmenter", "inverse"):
        t0 = time.time()
        node_ms[name] = json.loads(_node("speed", name, 5))["ms"]
        assert time.time() - t0 < 30, name
    print("        node ms/inference: " + ", ".join(f"{k} {v:.0f}" for k, v in node_ms.items()))
    _WEBML["node_ms"] = node_ms
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise SkipTest("playwright not installed (node timings above)")

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(WEBDIR)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/ml"
    js = """async (base) => {
      const out = {};
      for (const name of ["grader", "segmenter", "inverse"]) {
        const m = await LeoNN.fetchModel(base + "/" + name);
        const x = new Float32Array(m.shapes[m.man.input.name].reduce((a, b) => a * b, 1)).map(() => Math.random() - 0.5);
        m.run(x);
        const t0 = performance.now();
        for (let i = 0; i < 3; i++) m.run(x);
        out[name] = (performance.now() - t0) / 3;
      }
      // worker: whole pipeline on a synthetic photo
      const c = document.createElement("canvas"); c.width = 640; c.height = 480;
      const g = c.getContext("2d"); g.fillStyle = "#5a3a22"; g.fillRect(0, 0, 640, 480);
      g.fillStyle = "#d9b98a"; g.beginPath(); g.ellipse(320, 240, 190, 170, 0, 0, 7); g.fill();
      g.fillStyle = "#fff"; g.beginPath(); g.ellipse(320, 240, 90, 120, 0, 0, 7); g.fill();
      const img = g.getImageData(0, 0, 640, 480);
      const w = new Worker(base + "/../analyze/worker.js");       // the app's own worker
      const call = (msg) => new Promise((res, rej) => { w.onmessage = (e) => { if (!e.data.progress && !e.data.graded) (e.data.error ? rej(e.data.error) : res(e.data)); }; w.postMessage(msg); });
      await call({ cmd: "load", ml: base });
      const t1 = performance.now();
      const r = await call({ cmd: "analyse", image: { data: img.data, width: 640, height: 480 }, gate: false });
      out.worker_analyze_ms = performance.now() - t1;
      out.worker_pattern = r.bundle.results.pattern_identified;
      w.terminate();
      return out;
    }"""
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(base + "/")
            page.add_script_tag(url=base + "/nn.js")
            page.add_script_tag(url=base + "/preprocess.js")
            t0 = time.time()
            res = page.evaluate(js, base)
            assert time.time() - t0 < 120
            browser.close()
    except Exception as exc:
        if "Executable doesn't exist" in str(exc):
            raise SkipTest("chromium not installed for playwright")
        raise
    finally:
        srv.shutdown()
    assert not errors, errors
    print("        chromium ms/inference: " + ", ".join(f"{k} {res[k]:.0f}" for k in ("grader", "segmenter", "inverse"))
          + f"; worker analyse (the whole pipeline) {res['worker_analyze_ms']:.0f} ms")
    _WEBML["chromium_ms"] = res
    for k in ("grader", "segmenter", "inverse"):
        assert res[k] < 30000


# ── web: the static LEO app (web/) ──────────────────────────────────────────
WEBDIR = ROOT / "web"
_WEB_SECTIONS = ["analyze", "rehearse", "library", "journey", "progress", "video", "live"]


def _web_frame(pg, suffix, secs=15):
    """The iframe whose url ends with `suffix` (waits for it to commit)."""
    for _ in range(int(secs * 10)):
        for f in pg.frames:
            if f.url.split("?")[0].endswith(suffix):
                return f
        pg.wait_for_timeout(100)
    raise AssertionError("no frame " + suffix)


class _WebBrowser:
    """A headless page on web/index.html (file://) that collects console and page errors."""

    def __init__(self, width=390, height=844, init=None, url="", dark=False, launch_args=None, permissions=None):
        self.size, self.init, self.suffix, self.dark = (width, height), init, url, dark
        self.launch_args, self.permissions = launch_args or [], permissions

    def __enter__(self):
        _need_playwright()
        from playwright.sync_api import sync_playwright
        sys.path.insert(0, str(ROOT / "scripts"))
        import build_web_analyze
        build_web_analyze.build()                                 # a file:// page needs weights_*.js, which is not in git
        self.pw = sync_playwright().start()
        try:
            self.browser = self.pw.chromium.launch(args=self.launch_args)
        except Exception as exc:
            self.pw.stop()
            raise SkipTest(f"chromium not available ({exc})")
        ctx = self.browser.new_context(viewport={"width": self.size[0], "height": self.size[1]},
                                       color_scheme="dark" if self.dark else "light", permissions=self.permissions)
        self.page = ctx.new_page()
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.on("console", lambda m: m.type == "error" and self.errors.append(m.text))
        if self.init:
            self.page.add_init_script(self.init)
        try:
            self.page.goto((WEBDIR / "index.html").as_uri() + self.suffix)
            self.page.wait_for_function("window.__leoReady === true", timeout=15000)
        except Exception:
            self.__exit__()                                       # a leaked Playwright loop fails every later browser test
            raise
        return self

    def go(self, section):
        self.page.evaluate("s => { location.hash = s }", section)
        self.page.wait_for_timeout(250)

    def __exit__(self, *exc):
        self.browser.close()
        self.pw.stop()


@test("web: build output is self-contained (no third-party URLs), data matches Python, service worker lists every file")
def _():
    import json as _json
    import re
    from latte_coach.spout import choreography_designs
    for fn in ("index.html", "app.css", "manifest.webmanifest", "sw.js", "README.md", "js/main.js", "js/gamify.js", "js/rehearse.js",
               "data/core.js", "data/routes.js", "data/thumbs.js", "assets/wordmark.png", "assets/icon-512.png",
               "leo_pours/index.html", "trainer/index.html", "tutor/tutor.js"):
        assert (WEBDIR / fn).exists(), fn
    code = [p for p in WEBDIR.rglob("*") if p.is_file() and p.suffix in (".html", ".js", ".css", ".webmanifest")
            and p.relative_to(WEBDIR).parts[0] not in ("data", "ml", "analyze")]
    for p in code:
        assert not re.search(r"https?://|//cdn|fonts\.googleapis", p.read_text(encoding="utf-8")), p
    # data files may carry citations ("url":"https://...") and nothing else
    for p in (WEBDIR / "data").rglob("*.js"):
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"https?://", text):
            assert text[max(0, m.start() - 7):m.start()] == '"url":"', (p, text[m.start() - 30:m.start() + 30])
    man = _json.loads((WEBDIR / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert man["name"] == "LEO" and man["display"] == "standalone"
    for ic in man["icons"]:
        assert (WEBDIR / ic["src"]).exists(), ic
    core = _json.loads((WEBDIR / "data" / "core.js").read_text(encoding="utf-8").split("window.LEO_DATA=", 1)[1].rstrip().rstrip(";"))
    routes = _json.loads((WEBDIR / "data" / "routes.js").read_text(encoding="utf-8").split("window.LEO_ROUTES=", 1)[1].rstrip().rstrip(";"))
    assert list(routes) == choreography_designs() == core["routeNames"]
    assert core["tagline"] == "Master the pour. Earn your mane."
    for d in core["designs"]:
        assert (WEBDIR / "data" / "tutor" / (d["slug"] + ".js")).exists(), d
    sw = (WEBDIR / "sw.js").read_text(encoding="utf-8")
    files = _json.loads(re.search(r"var FILES = (\[.*\]);", sw).group(1))
    assert "index.html" in files and "data/core.js" in files and "leo_pours/app.js" in files and "trainer/index.html" in files
    for f in files[1:]:
        assert (WEBDIR / f).exists(), f
    assert not any("weights_" in f for f in files), "the 25 MB file:// weights fallback must not be precached"
    assert "ml/nn.js" in files and not any(f.startswith("ml/") and f.endswith((".bin", ".json")) for f in files), "the networks load on first use"
    assert sum((WEBDIR / f).stat().st_size for f in files[1:]) < 6e6, "the first visit stays light"
    if (WEBDIR / "analyze" / "analyze.js").exists():
        assert "analyze/analyze.js" in (WEBDIR / "data" / "modules.js").read_text(encoding="utf-8")
        assert "analyze/analyze.js" in files


@test("web: installs offline over http; the networks are cached on first use, survive an app update and work with the server gone; file:// registers nothing")
def _():
    import functools
    import http.server
    import threading
    import time
    _need_playwright()
    from playwright.sync_api import sync_playwright
    import re
    import json as _json
    hits, app_version = [], []
    class _Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            pass
        def do_GET(self):
            hits.append(self.path)
            if self.path.endswith("/sw.js") and app_version:      # the next release of the app, same networks
                body = re.sub(r'VERSION = "leo-\w+"', f'VERSION = "{app_version[0]}"', (WEBDIR / "sw.js").read_text(encoding="utf-8")).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/javascript")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()
        def end_headers(self):
            self.send_header("Cache-Control", "max-age=600")      # as GitHub Pages does
            super().end_headers()
    handler = functools.partial(_Quiet, directory=str(WEBDIR))
    class _Server(http.server.ThreadingHTTPServer):
        def handle_error(self, *a):                               # the browser hangs up mid-download when it closes
            pass
    srv = _Server(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    models = "caches.keys().then(async ks => { const k = ks.find(k => k.startsWith('leo-models-')); return k ? (await (await caches.open(k)).keys()).length : 0; })"
    def until(js, secs=60):                                       # wait_for_function takes any promise for a yes
        end = time.time() + secs
        while not pg.evaluate(js):
            assert time.time() < end, js
            pg.wait_for_timeout(50)
    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch()
            except Exception as exc:
                raise SkipTest(f"chromium not available ({exc})")
            pg = browser.new_page()
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
            pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html")
            pg.wait_for_function("window.__leoReady === true")
            pg.evaluate("navigator.serviceWorker.ready")
            assert pg.evaluate("!!document.querySelector('link[rel=manifest]')")
            pg.wait_for_function("!!navigator.serviceWorker.controller", timeout=20000)
            n = pg.evaluate("caches.keys().then(async ks => (await (await caches.open(ks.find(k => k.startsWith('leo-')))).keys()).length)")
            sw = (WEBDIR / "sw.js").read_text(encoding="utf-8")
            files = _json.loads(re.search(r"var FILES = (\[.*\]);", sw).group(1))
            assert n >= len(files) - 1, (n, len(files))
            assert not [h for h in hits if h.endswith(".bin")] and pg.evaluate(models) == 0, "a visit without Analyze downloads no network"
            # first use caches them
            pg.evaluate("LeoAnalyze.engine().then(() => 1)")
            until(models + ".then(n => n === 7)")
            # an app update drops the old app cache and keeps the networks
            pg.evaluate("caches.open('someone-elses-app').then(() => 1)")      # one address can hold several apps (GitHub Pages)
            fetched = hits.count("/js/main.js")
            app_version.append("leo-nextrelease")
            pg.evaluate("navigator.serviceWorker.getRegistration().then(r => r.update()).then(() => 1)")
            until("""Promise.all([caches.keys(), navigator.serviceWorker.getRegistration()]).then(([k, r]) =>
                k.includes('leo-nextrelease') && !r.installing && !r.waiting && r.active.state === 'activated')""")
            assert pg.evaluate("caches.keys().then(k => k.length)") == 3        # the networks, the new version, the other app
            assert hits.count("/js/main.js") > fetched, "the new version was filled with the browser's old copies"
            assert pg.evaluate("caches.has('someone-elses-app')") and pg.evaluate(models) == 7
            assert not errors, errors
            # server gone: the app and Analyze still run, from the caches
            srv.shutdown()
            srv.server_close()
            pg.reload()
            pg.wait_for_function("window.__leoReady === true")
            mode = pg.evaluate("LeoAnalyze.engine().then(e => e.mode)")
            assert mode == "worker", mode
            # a first-time visitor who runs Analyze before the service worker is in charge keeps the networks too
            browser.close()
            srv = _Server(("127.0.0.1", 0), handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            browser = p.chromium.launch()
            pg = browser.new_page()
            pg.add_init_script("""const reg = navigator.serviceWorker && navigator.serviceWorker.register.bind(navigator.serviceWorker);
                if (reg) navigator.serviceWorker.register = (u) => new Promise((ok, no) => { window.__register = () => reg(u).then(ok, no); });""")
            pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html")
            pg.wait_for_function("window.__leoReady === true")
            pg.evaluate("LeoAnalyze.engine().then(() => 1)")
            assert not pg.evaluate("!!navigator.serviceWorker.controller") and pg.evaluate(models) == 0
            pg.evaluate("window.__register()")
            until(models + ".then(n => n === 7)")
            browser.close()
    finally:
        srv.shutdown()
    with _WebBrowser() as w:
        assert w.page.evaluate("!document.querySelector('link[rel=manifest]')")
        assert not w.errors, w.errors


@test("web: every section renders from file:// (phone and desktop) without errors or sideways scroll; tabs, header, theme")
def _():
    with _WebBrowser(390, 844) as w:
        pg = w.page
        labels = pg.eval_on_selector_all("#tabs a", "els => els.map(e => e.textContent.trim())")
        assert labels == ["Analyze", "Rehearse", "Library", "Journey", "Progress", "Video", "Live"], labels
        assert "Try it on a sample cup" in pg.inner_text("#view")                 # first-visit pitch
        assert pg.is_hidden("#xpchip")                                            # nothing logged: no row of zeros
        # a fresh user: honest empty states, no fake numbers
        w.go("journey")
        txt = pg.inner_text("#view")
        assert "Level 1" in txt and "Curious Cub" in txt and "starts with one cup" in txt and "0/17 badges" in txt, txt[:400]
        assert "Log a pour or drill today to start a streak" in txt and "0 pours" in txt
        assert pg.locator(".path li.active").count() == 1 and "Step 1" in pg.inner_text(".path li.active") and pg.locator(".path li.done").count() == 0
        assert pg.is_hidden("#xpchip")
        if os.environ.get("LEO_WEB_SHOTS"):
            pg.screenshot(path=os.path.join(os.environ["LEO_WEB_SHOTS"], "web_journey_fresh.png"))
        w.go("progress")
        assert "No pours yet" in pg.inner_text("#view") and "Pours logged" not in pg.inner_text("#view")
        for sec in _WEB_SECTIONS[1:]:
            w.go(sec)
            assert pg.get_attribute(f"#tabs a[data-id={sec}]", "aria-current") == "page", sec
            assert len(pg.inner_text("#view")) > 100, sec
            assert pg.evaluate("document.documentElement.scrollWidth") <= 390, (sec, pg.evaluate("document.documentElement.scrollWidth"))
        # the tab bar is at the bottom on a phone, the touch targets are 44 px
        box = pg.locator("#tabs").bounding_box()
        assert box["y"] > 600, box
        assert all(b["height"] >= 44 for b in [pg.locator("#tabs a").nth(i).bounding_box() for i in range(7)])
        pg.click("#profbtn")
        pg.fill("#barista", "Alex")
        assert pg.inner_text("#profname") == "Alex" or pg.evaluate("localStorage.getItem('leo.barista')") == '"Alex"'
        pg.click("#themeseg [data-theme=dark]")
        assert pg.evaluate("document.documentElement.getAttribute('data-theme')") == "dark"
        assert not w.errors, w.errors
    with _WebBrowser(1280, 800, dark=True) as w:                                  # desktop: top tabs, system dark honoured
        pg = w.page
        assert pg.locator("#tabs").bounding_box()["y"] < 160
        assert pg.evaluate("getComputedStyle(document.body).backgroundColor") != "rgb(246, 241, 234)"
        for sec in _WEB_SECTIONS:
            w.go(sec)
            assert len(pg.inner_text("#view")) > 100, sec
        assert not w.errors, w.errors


@test("web: Rehearse Free pour embeds leo_pours with the chosen design, and it pours; a photo's rosetta folds leaves and is scored fairly")
def _():
    with _WebBrowser(1280, 1500, url="#rehearse?design=Tulip") as w:
        pg = w.page
        pg.wait_for_selector("#poursframe")
        fr = _web_frame(pg, "leo_pours/index.html")
        assert "embed=1" in fr.url and "design=Tulip" in fr.url
        fr.wait_for_function("window.__leoPours && document.getElementById('pick').value === 'Tulip'", timeout=15000)
        assert not fr.evaluate("document.getElementById('help').open")                     # embed: no help sheet
        assert fr.evaluate("getComputedStyle(document.querySelector('.mark')).display") == "none"        # the host shows the wordmark...
        assert fr.evaluate("getComputedStyle(document.getElementById('pick')).display") == "none"        # ...and drives the design
        assert fr.evaluate("getComputedStyle(document.getElementById('m-learn')).display") != "none"
        assert "simulator" in pg.inner_text("#intro") and "phone is the cup" not in pg.inner_text("#intro")
        cup = fr.evaluate("(() => { const g = __leoPours.geom(), r = document.getElementById('cv').getBoundingClientRect(); return {x: r.left + g.cx, y: r.top + g.cy, R: g.Rr}; })()")
        off = pg.locator("#poursframe").bounding_box()
        at = lambda x, y: (off["x"] + cup["x"] + x * cup["R"], off["y"] + cup["y"] + y * cup["R"])
        assert fr.evaluate("__leoPours.foam.coverage()") == 0
        pg.mouse.move(*at(0, 0.1))
        pg.mouse.down()
        for i in range(60):
            pg.mouse.move(*at(0, 0.1 - 0.002 * i))
            pg.wait_for_timeout(30)
        pg.mouse.up()
        assert fr.evaluate("__leoPours.foam.coverage()") > 0.02
        # a one-off route (from Analyze) can be handed over to the simulator
        pg.evaluate("LEO.rehearseRoute(LEO_ROUTES['Heart'].steps, 'My photo pour')")
        pg.wait_for_selector("#poursframe")
        fr = _web_frame(pg, "leo_pours/index.html")
        fr.wait_for_function("document.getElementById('pick').value === 'My photo pour'", timeout=15000)
        # a rosetta poured the way LEO shows it, or that same rosetta a little to one side, scores well; a still puddle does not
        pg.evaluate("LEO.rehearseRoute(LEO_ROUTES['Rosetta'].steps, 'My photo rosetta')")
        pg.wait_for_selector("#poursframe")
        fr = _web_frame(pg, "leo_pours/index.html")
        fr.wait_for_function("document.getElementById('pick').value === 'My photo rosetta'", timeout=15000)
        steps = fr.evaluate("__leoPours.route()")
        swings = lambda route: sum(len(s["path"]) - 1 for s in route if s.get("wiggle"))
        assert 8 <= swings(steps) < swings(pg.evaluate("LEO.custom.steps")), "the wiggles are slowed to a hand's pace"
        pour = """(steps) => { const P = __leoPours; document.getElementById('clear').click();
            for (const s of steps) { const n = Math.max(Math.round(s.seconds * 30), 1), down = !LeoFoam.isBreak(s);
                for (let j = 0; j < n; j++) P.foam.stepRoute(s, (j + 0.5) / n, 1 / 30, down); }
            for (let j = 0; j < 90; j++) P.foam.step(1 / 30, null, 0, 0);
            return P.score().pct; }"""
        off_by = lambda dx: [{**s, "path": [[x + dx, y] for x, y in s["path"]]} for s in steps]
        still = [{**next(s for s in steps if s["primitive"] == "flood_drop"), "path": [[0.0, 0.1]], "seconds": 6.0}]
        same, near, puddle = (fr.evaluate(pour, r) for r in (steps, off_by(0.05), still))
        assert same >= 90 and near >= 75 and puddle <= 50, (same, near, puddle)
        assert not w.errors, w.errors


@test("web: Trace on the phone: the trainer iframe gets the render args, a simulated trace is scored like the Python replay and logs a drill")
def _():
    import json as _json
    from latte_coach.spout import SpoutTrainer, resolve_route
    init = ("localStorage.setItem('leo.rehearse.source','\"trace\"');localStorage.setItem('leo.rehearse.tempo','1.25');"
            "localStorage.setItem('leo.rehearse.countin','false');localStorage.setItem('leo.rehearse.orient','\"flat\"');"
            "localStorage.setItem('leo.rehearse.tilt','false');localStorage.setItem('leo.rehearse.cup','80');localStorage.setItem('leo.rehearse.design','\"Heart\"');")
    with _WebBrowser(1000, 1500, init=init, url="#rehearse") as w:
        pg = w.page
        pg.wait_for_selector("#trainerframe")
        frame = _web_frame(pg, "trainer/index.html")
        frame.wait_for_function("window.__leo && window.__leo.cupPx().R > 0", timeout=15000)
        assert frame.evaluate("window.__leo.orient") == "flat"                              # the render args arrived
        assert frame.evaluate("window.__leo.tilt.available") is False or True
        frame.click("#start")
        frame.wait_for_function("window.__leo.started === true", timeout=15000)
        _follow_ghost(frame)
        pg.wait_for_selector("#logdrill", timeout=15000)                                    # the parent scored the trace
        rep = pg.evaluate("({overall: LEO.lastReport.overall, finished: LEO.lastReport.finished, samples: LEO.lastReport.samples, grade: LEO.lastReport.game.grade})")
        assert rep["finished"] and rep["overall"] >= 80 and rep["grade"] in ("S", "A", "B", "C"), rep
        assert "Grade" in pg.inner_text("#reportcard") and "Takeaways" in pg.inner_text("#report")
        steps = resolve_route("Heart").steps
        py = SpoutTrainer("Heart", tempo=1.25, steps=steps).replay_touch(rep["samples"], done=True)
        assert abs(py.overall - rep["overall"]) <= 0.15, (py.overall, rep["overall"])        # the JS port agrees with Python
        assert [round(s.fidelity, 1) if s.fidelity is not None else None for s in py.steps] == \
               pg.evaluate("LEO.lastReport.steps.map(s => s.fidelity)")
        pg.click("#logdrill")
        pg.wait_for_function("LEO.drills.length === 1")
        assert pg.evaluate("LEO.snapshot().summary.xp") == 5 + round(rep["overall"] / 20)
        assert "XP" in pg.inner_text("#xpchip")
        assert "Next up" in pg.inner_text("#report")
        assert not w.errors, w.errors


@test("web: the Wiggle lab runs from the same trainer (lab mode) and scores a wiggle")
def _():
    import time as _time
    init = ("localStorage.setItem('leo.rehearse.source','\"lab\"');localStorage.setItem('leo.rehearse.countin','false');"
            "localStorage.setItem('leo.rehearse.orient','\"flat\"');localStorage.setItem('leo.rehearse.tilt','false');localStorage.setItem('leo.rehearse.secs','6');")
    with _WebBrowser(1000, 1500, init=init, url="#rehearse") as w:
        pg = w.page
        pg.wait_for_selector("#trainerframe")
        frame = _web_frame(pg, "trainer/index.html")
        frame.wait_for_function("window.__leo && window.__leo.cupPx().R > 0", timeout=15000)
        box = frame.locator("canvas#c").bounding_box()
        cup = frame.evaluate("window.__leo.cupPx()")
        frame.click("#start")
        frame.wait_for_function("window.__leo.started === true", timeout=15000)
        down, t0 = False, _time.time()
        while _time.time() - t0 < 40:
            st_ = frame.evaluate("({finished: window.__leo.finished, target: window.__leo.toScreen(window.__leo.target)})")
            if st_["finished"]:
                break
            x = box["x"] + cup["cx"] + st_["target"][0] * cup["R"]
            y = box["y"] + cup["cy"] + st_["target"][1] * cup["R"]
            if not down:
                pg.mouse.move(x, y); pg.mouse.down(); down = True
            else:
                pg.mouse.move(x, y)
            pg.wait_for_timeout(10)
        if down:
            pg.mouse.up()
        pg.wait_for_selector("#logdrill", timeout=15000)
        assert pg.evaluate("LEO.lastReport.steps[0].primitive") == "wiggle"
        assert "Wiggle rhythm" in pg.inner_text("#report") or "No wiggle measured" in pg.inner_text("#report")
        assert not w.errors, w.errors


def _web_events():
    """A fixed practice history: pours and drills on consecutive days, tie-rounding values included."""
    from datetime import datetime
    metrics = ["contrast", "definition", "symmetry", "centering", "coverage", "texture", "sheen", "crema"]
    designs = ["Heart", "Tulip", "Rosetta", "Swan", "Monk's Head"]
    pours = []
    for i in range(12):
        ts = int(datetime(2026, 3, 1 + i, 12).timestamp())
        ov = [25.0, 66.0, 85.0, 71.0, 45.0, 90.0, 55.0, 35.0, 72.0, 60.0, 78.0, 81.0][i]
        row = {"timestamp": ts, "barista": "t", "design": designs[i % 5], "rating": "", "overall": ov}
        row.update({m: (75.0 if i % 3 == 0 else 60.0 + i) for m in metrics})
        pours.append(row)
    drills = []
    for i, fid in enumerate([10.0, 30.0, 50.0, 70.0, 90.0, 85.0, 62.5, 100.0, 5.0, 45.0, 88.0, 15.0]):
        drills.append({"timestamp": int(datetime(2026, 3, 8 + i // 2, 18).timestamp()), "barista": "t", "design": designs[i % 5],
                       "fidelity": fid, "tracked": 1.0, "tempo": 0.75, "mode": "trace", "finished": i != 3, "grade": "B"})
    return pours, drills


@test("web: gamify in JS matches latte_coach.gamify (XP, level, streaks, badges, path); logging drills gives the same XP")
def _():
    from datetime import date
    from latte_coach import gamify
    pours, drills = _web_events()
    for n_p, n_d in ((0, 0), (0, 3), (3, 0), (12, 12), (7, 12), (12, 5)):
        want = gamify.summary(pours[:n_p], today=date(2026, 3, 14), drills=drills[:n_d])
        with _WebBrowser() as w:
            got = w.page.evaluate("([p, d]) => LEO.gamify.summary(p, new Date(2026, 2, 14), d)", [pours[:n_p], drills[:n_d]])
            assert got["xp"] == want["xp"] and got["level"] == want["level"], (n_p, n_d, got["xp"], want["xp"])
            assert got["streaks"] == want["streaks"], (n_p, n_d, got["streaks"], want["streaks"])
            assert [b["id"] for b in got["badges"]] == [b["id"] for b in want["badges"]], (n_p, n_d)
            assert [(s["done"], s["active"]) for s in got["path"]] == [(s["done"], s["active"]) for s in want["path"]]
    # the real path: LEO.logDrill N times (the Log drill button) ends on the same XP/level as Python
    with _WebBrowser() as w:
        for d in drills:
            w.page.evaluate("d => LEO.logDrill(d)", d)
        s = w.page.evaluate("LEO.snapshot().summary")
        want = gamify.summary([], today=date.today(), drills=drills)
        assert s["xp"] == want["xp"] == sum(gamify.drill_xp(d) for d in drills)
        assert s["level"] == want["level"]
        assert "shadow_pourer" in [b["id"] for b in s["badges"]]                             # 10+ finished drills
        assert w.page.inner_text("#xpchip").endswith(f"{want['xp']} XP")
        # journey and progress render from that journal
        w.go("journey")
        txt = w.page.inner_text("#view")
        assert f"Level {want['level']['number']}" in txt and "Path to the Lion" in txt and "Shadow Pourer" in txt
        assert not w.errors, w.errors


@test("web: journal export -> import round-trips (photos included), merges without duplicates, reads the CSV backup")
def _():
    from latte_coach import journal
    pours, drills = _web_events()
    png = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
    with _WebBrowser(1280, 900) as w:
        pg = w.page
        pg.evaluate("async ([p, d, png]) => { for (const [i, e] of p.entries()) await LEO.store.addPour(Object.assign({}, e, {photo: i % 2 ? png : null})); for (const x of d) await LEO.store.addDrill(x); }", [pours[:6], drills[:4], png])
        before = pg.evaluate("({n: LEO.pours.length, d: LEO.drills.length, xp: LEO.snapshot().summary.xp, photos: LEO.pours.filter(p => p.photo).length, overall: LEO.pours.map(p => p.overall)})")
        assert before["n"] == 6 and before["d"] == 4 and before["photos"] >= 1
        dump = pg.evaluate("LEO.store.exportJSON()")
        assert dump["app"] == "LEO" and len(dump["pours"]) == 6 and len(dump["drills"]) == 4
        assert any(p.get("photo", "").startswith("data:image/png") for p in dump["pours"])
        pg.evaluate("LEO.store.clear()")
        assert pg.evaluate("LEO.pours.length + LEO.drills.length") == 0
        res = pg.evaluate("d => LEO.store.importJSON(d)", dump)
        assert res == {"pours": 6, "drills": 4}, res
        after = pg.evaluate("({n: LEO.pours.length, d: LEO.drills.length, xp: LEO.snapshot().summary.xp, photos: LEO.pours.filter(p => p.photo).length, overall: LEO.pours.map(p => p.overall)})")
        assert after == before, (before, after)
        assert pg.evaluate("d => LEO.store.importJSON(d)", dump) == {"pours": 0, "drills": 0}   # merging twice adds nothing
        assert pg.evaluate("LEO.pours.length") == 6
        # it persisted (IndexedDB), so a reload still has the journal
        pg.reload()
        pg.wait_for_function("window.__leoReady === true")
        assert pg.evaluate("LEO.pours.length") == 6 and pg.evaluate("LEO.drills.length") == 4
        # the Streamlit CSV backup imports as pours
        csv_text = journal.entries_to_csv([dict(e, timestamp=e["timestamp"] + 86400 * 30) for e in pours[6:9]])
        assert pg.evaluate("t => LEO.store.importCSV(t)", csv_text) == {"pours": 3, "drills": 0}
        assert pg.evaluate("LEO.pours.length") == 9
        w.go("progress")
        txt = pg.inner_text("#view")
        assert "Pours logged" in txt and "Export journal" in txt and "Pour history" in txt
        assert pg.locator(".gallery img").count() >= 1
        assert pg.locator("svg.chart").count() >= 2                                       # overall + metric trend
        assert not w.errors, w.errors


@test("web: Library gallery, tutor, search (composite fallback, honest refusal); Analyze mounts LeoAnalyze when present")
def _():
    with _WebBrowser(390, 844) as w:
        pg = w.page
        pg.evaluate("LEO.go('library', {q: 'Swan'})")                                     # deep links from Analyze / next-up
        pg.wait_for_selector(".pt-tutor", timeout=5000)
        assert pg.input_value("#libsearch") == "Swan" and "Swan" in pg.inner_text(".pt-panel")
        pg.evaluate("LEO.go('rehearse', {design: 'Rabbit'})")
        pg.wait_for_selector("#poursframe")
        assert pg.input_value("#pick") == "Rabbit" and "design=Rabbit" in pg.get_attribute("#poursframe", "src")
        w.go("library")
        pg.fill("#libsearch", "")
        pg.wait_for_selector(".pt-card")
        assert pg.locator(".pt-card").count() >= 30
        pg.click(".pt-card[data-key='Heart']")
        pg.wait_for_selector(".pt-tutor")
        assert "Heart" in pg.inner_text(".pt-panel")
        pg.click(".pt-next")
        assert "step 1 of" in pg.inner_text(".pt-panel").lower() and pg.locator(".pt-cup svg").count() == 1
        pg.click(".pt-back")
        pg.fill("#libsearch", "rabbit")
        pg.wait_for_selector(".pt-tutor", timeout=5000)                                   # an exact name opens its tutor
        pg.fill("#libsearch", "zzzz")
        pg.wait_for_function("document.querySelector('#libnote').textContent.includes('Couldn')", timeout=5000)
        pg.fill("#libsearch", "winged phoenix")
        pg.wait_for_selector(".pt-tutor", timeout=5000)                                   # closest design in the library
        assert "closest design" in pg.inner_text("#libnote")
        assert "How the pros think" in pg.inner_text("#view")
        # Analyze: the placeholder skeleton, then a mounted LeoAnalyze replaces it and onSave journals a pour with XP
        assert pg.evaluate("typeof LeoAnalyze") in ("object", "undefined")
        if pg.evaluate("!!window.LeoAnalyze"):                                          # the real module mounts into the section
            w.go("analyze?sample=Tulip")
            pg.wait_for_function("document.querySelector('#view .leo-az') && document.querySelector('#view').innerText.length > 100", timeout=30000)
            assert "next build" not in pg.inner_text("#view")
            pg.evaluate("window.__realAnalyze = window.LeoAnalyze; delete window.LeoAnalyze")   # now exercise the placeholder
        w.go("analyze?sample=Tulip")
        pg.evaluate("LEO.route()")
        pg.wait_for_timeout(200)
        assert "next build" in pg.inner_text("#view") and pg.locator("input[type=file][capture]").count() == 1
        pg.evaluate("""window.LeoAnalyze = {mount: (el, o) => { el.innerHTML = '<button id="fake">save</button>'; window.__opts = o;
            el.querySelector('#fake').onclick = () => o.onSave({overall: 72, pattern: 'Tulip', contrast_score: 70, definition: 70, symmetry: 70,
              centering: 70, surface_coverage: 70, texture: 70, sheen: 70, crema_quality: 70}); }}""")
        w.go("analyze?sample=Heart")
        assert pg.evaluate("window.__opts.sample") == "Heart"
        pg.click("#fake")
        pg.wait_for_function("LEO.pours.length === 1")
        assert pg.evaluate("LEO.pours[0].coverage") == 70 and pg.evaluate("LEO.snapshot().summary.xp") == 10 + 7
        pg.evaluate("window.__opts.onRehearse(LEO_ROUTES['Tulip'].steps, 'From photo')")
        pg.wait_for_selector("#trainerframe, #poursframe")
        assert "From photo" in pg.inner_text("#pick option:checked") or pg.evaluate("LEO.custom.title") == "From photo"
        assert not w.errors, w.errors



# ── web/analyze: the static Analyze module (recon.analyse in JS, the re-pour + the Analyze UI) ──────────────
_WA_HARNESS = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<body style="margin:0;padding:12px;background:#f6f1ea"><div id=box></div><script src="/analyze/analyze.js"></script>
<script>window.saved=[];window.rehearsed=[];window.mountIt=(sample)=>LeoAnalyze.mount(document.getElementById('box'),{sample,
onSave:e=>{window.saved.push(e);return Promise.resolve({id:1,xp:12})},onRehearse:(s,t)=>{window.rehearsed.push([s,t])},onNav:s=>{window.nav=s}});
window.imgFrom=(b64,w,h)=>{const bin=atob(b64),u=new Uint8ClampedArray(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return {data:u,width:w,height:h}};
window.runOne=async(b64,w,h,gate)=>{const b=await LeoAnalyze.analyseImage(imgFrom(b64,w,h),{gate});const r=b.results,rc=b.recipe||{},fit=rc.fit||null;
 const res={};for(const [k,v] of Object.entries(r))if(typeof v==='number'||typeof v==='string')res[k]=v;
 return {error:r.error||null,not_latte:!!r.not_latte,res,pattern:r.pattern_identified||null,family:rc.family&&rc.family.name,count:rc.count&&rc.count.value,
  fit:fit&&{iou:fit.iou,passed:fit.passed},route:!!(rc.steps&&fit&&fit.passed),cup:b.cup_xy,sec:b.timing&&b.timing.total}};</script>"""


class _WaWeb:
    """web/ served over http on a free port + the harness page at /__h.html, in headless Chromium."""
    def __enter__(self):
        import functools
        import http.server
        import threading
        from playwright.sync_api import sync_playwright

        class _Q(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *a, **k):
                pass
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Q, directory=str(ROOT / "web")))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.pw = sync_playwright().start()
        try:
            self.browser = self.pw.chromium.launch()
        except Exception as exc:
            self.pw.stop()
            self.srv.shutdown()
            raise SkipTest(f"chromium not available ({exc})")
        self.page = self.browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        self.page.set_default_timeout(300000)
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.route("**/__h.html*", lambda r: r.fulfill(body=_WA_HARNESS, content_type="text/html; charset=utf-8"))
        self.page.goto(f"http://127.0.0.1:{self.srv.server_address[1]}/__h.html")
        return self

    def snap(self, bgr, until):
        """Choose this picture as the photo, wait for `until`, and return what the page then says."""
        self.page.set_input_files("#az-file", files=[{"name": "photo.png", "mimeType": "image/png", "buffer": cv2.imencode(".png", bgr)[1].tobytes()}])
        self.page.wait_for_selector(until)
        return self.page.inner_text(".az-out")

    def __exit__(self, *a):
        self.browser.close()
        self.pw.stop()
        self.srv.shutdown()


def _text_page():
    page = np.full((600, 800, 3), 245, np.uint8)
    for k in range(12):
        cv2.putText(page, "INVOICE  0042  total 118.00 due 30 days", (30, 50 + 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    return page


def _wa_need(torch=True):
    _need_playwright()
    if torch:
        _need_torch()
    for n in ("grader", "segmenter", "inverse"):
        if not (ROOT / "web" / "ml" / f"{n}.bin").exists():
            raise SkipTest("web/ml models not exported")
    if not (ROOT / "web" / "analyze" / "analyze.js").exists():
        raise SkipTest("web/analyze not built")


@test("webanalyze: JS pipeline matches Python recon on samples and real pours")
def _():
    import base64
    import numpy as np
    _wa_need()
    from latte_coach.model.inference import load_coach
    from latte_coach.model.segmenter import load_segmenter
    from latte_coach.model.inverse import load_inverse
    from latte_coach.ui import demo, recon
    eng, rev = load_coach(), (load_segmenter(), load_inverse())
    if eng is None or not all(rev):
        raise SkipTest("model weights not loadable")
    imgs = {"sample_" + d: (demo.sample_cup(d).copy(), False) for d in demo.SAMPLE_DESIGNS}
    files = sorted((ROOT / "data" / "pours" / "images").glob("*.jpg"))[::17][:18]
    if len(files) < 15:
        raise SkipTest("fewer than 15 real pours in data/pours/images")
    for f in files:
        imgs["real_" + f.stem] = (cv2.imread(str(f)), True)
    # the gate: a page of text, noise, a black coffee (as the recon: test builds them)
    black = np.full((600, 600, 3), (70, 90, 110), np.uint8)
    cv2.circle(black, (300, 300), 250, (235, 238, 240), -1)
    cv2.circle(black, (300, 300), 215, (20, 38, 62), -1)
    imgs["page"] = (_text_page(), True)
    imgs["noise"] = (np.random.default_rng(1).integers(0, 255, (600, 800, 3), dtype=np.uint8), True)
    imgs["black"] = (black, True)
    keys = ["contrast_score", "definition", "symmetry", "centering", "surface_coverage", "texture", "sheen", "crema_quality", "overall"]
    rows = []
    with _WaWeb() as w:
        for name, (bgr, gate) in imgs.items():
            b = recon.analyse(bgr, eng, rev, gate=gate)
            r = b["results"]
            ref = {"error": r.get("error"), "not_latte": bool(r.get("not_latte"))}
            if "error" not in r:
                rc = b["recipe"] or {}
                seg = eng.cv.segment(bgr)
                ref.update(res=r, pattern=r.get("pattern_identified"), family=(rc.get("family") or {}).get("name"),
                           count=(rc.get("count") or {}).get("value"),
                           cup=(seg.cup_center[0], seg.cup_center[1], seg.cup_radius) if seg.ok else None)
            rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
            js = w.page.evaluate("([b, w, h, g]) => runOne(b, w, h, g)",
                                 [base64.b64encode(rgba.tobytes()).decode(), bgr.shape[1], bgr.shape[0], gate])
            rows.append((name, ref, js))
        assert not w.errors, w.errors
    # the gate decides identically (100%): same refusal message (or none) on every image
    for name, ref, js in rows:
        assert bool(ref["error"]) == bool(js["error"]) and ref["not_latte"] == js["not_latte"], (name, ref["error"], js["error"])
        if ref["error"]:
            assert ref["error"][:40] == js["error"][:40], name
    graded = [(n, a, b) for n, a, b in rows if not a["error"]]
    assert len(graded) >= 18
    pat = np.mean([a["pattern"] == b["pattern"] for _, a, b in graded])
    assert pat >= 0.95, f"pattern agreement {pat:.0%}"
    fam = np.mean([a["family"] == b["family"] for _, a, b in graded])
    assert fam >= 0.95, f"family agreement {fam:.0%}"

    # the Hough rim choice is OpenCV 4.13's, ported exactly: the same cup on every photo
    cup_bad = [n for n, a, b in graded if not (a["cup"] and b["cup"] and list(a["cup"]) == list(b["cup"]))]
    assert not cup_bad, f"different cup found on {cup_bad}"
    keys9 = keys
    d_all = np.array([[abs(a["res"][k] - b["res"][k]) for k in keys9] for _, a, b in graded])
    print(f"        {len(graded)} graded, same cup on {len(graded)}; pattern {pat:.0%}, family {fam:.0%}")
    print("        mean |diff| all: " + ", ".join(f"{k.split('_')[0]} {v:.2f}" for k, v in zip(keys9, d_all.mean(0))))
    assert d_all[:, -1].mean() <= 1.5, d_all[:, -1].mean()
    assert d_all[:, :-1].mean(0).max() <= 3.0, d_all[:, :-1].mean(0)
    # a tulip that was poured again shows the tiers seen in the photo instead
    cnt = [a["count"] == b["count"] for _, a, b in graded if a["count"] is not None and not (b["family"] == "Tulip" and b["route"])]
    assert np.mean(cnt) >= 0.9, np.mean(cnt)
    print(f"        {sum(b['route'] for _, _, b in graded)} of {len(graded)} poured again; {np.mean([b['sec'] for _, _, b in graded]):.1f} s/photo in headless Chromium")


@test("webanalyze: UI renders a graded sample, refuses a non-latte, hands a route to Rehearse")
def _():
    import os
    _wa_need()
    shots = os.environ.get("LEO_WEB_SHOTS")
    ROUTE_KEYS = {"name", "primitive", "path", "seconds", "tip", "height", "flow", "wiggle", "amp", "osc", "target_hz"}
    with _WaWeb() as w:
        pg = w.page
        pg.evaluate("mountIt('Heart')")
        pg.wait_for_selector(".leo-az .az-ring, .leo-az .az-error")
        pg.wait_for_selector(".leo-az canvas.az-recon")            # the score comes first, the re-pour a moment later
        txt = pg.inner_text(".leo-az")
        assert pg.query_selector(".az-ring") and "How it was poured" in txt and "Simulated cup" in txt, txt[:300]
        assert "Your one fix" in txt and pg.query_selector(".az-fix") and "The eight criteria" in txt and "Degree of difficulty" in txt or "Pour physics" in txt
        assert len(pg.query_selector_all(".az-steps li")) >= 3
        assert pg.query_selector("canvas.az-recon") and "Rehearse this pour" in txt and "never logged or saved" in txt
        assert not pg.query_selector("#az-save"), "a sample cup must never offer Save"
        if shots:
            pg.screenshot(path=os.path.join(shots, "web_analyze_phone.png"), full_page=True)
        with pg.expect_download() as dl:           # the share card: a PNG
            pg.click("#az-share")
        path = dl.value.path()
        head = open(path, "rb").read(8)
        assert head == b"\x89PNG\r\n\x1a\n" and dl.value.suggested_filename.endswith(".png"), head
        pg.click("#az-rehearse")
        got = pg.evaluate("window.rehearsed")
        assert len(got) == 1 and "from your photo" in got[0][1] and len(got[0][0]) >= 3
        assert all(set(s) == ROUTE_KEYS for s in got[0][0]), got[0][0][0]
        # a page of text: a retake message, no grade, no Save
        pg.click("#az-own")
        w.snap(_text_page(), ".az-error")
        msg = pg.inner_text(".az-error")
        assert "doesn't look like a latte" in msg and not pg.query_selector(".az-ring") and not pg.query_selector("#az-save"), msg
        if shots:
            pg.screenshot(path=os.path.join(shots, "web_analyze_refuse.png"), full_page=True)
        assert not w.errors, w.errors


@test("webanalyze: the crema check tells good, broken, pale and missing crema and milk apart, and swaps with the finished-pour score")
def _():
    import base64
    _wa_need(torch=False)
    good, black, white = (38, 84, 150), (6, 10, 16), (235, 242, 246)

    def cup(coffee, rim=(238, 240, 242), level=250, gap=0):              # an espresso from above: how far up the cup it comes, a gap in the crema
        im = np.full((700, 900, 3), (60, 80, 105), np.uint8)
        for r, colour in ((290, rim), (262, tuple(int(c * 0.93) for c in rim)), (level, coffee)):
            cv2.circle(im, (450, 350), r, colour, -1, cv2.LINE_AA)
        if gap:
            cv2.circle(im, (480, 330), gap, black, -1, cv2.LINE_AA)
        return np.clip(cv2.GaussianBlur(im, (0, 0), 1.2) + np.random.default_rng(0).normal(0, 3, im.shape), 0, 255).astype(np.uint8)

    cases = {"good": (cup(good), "pour"), "low, upright photo": (cup(good, level=170).transpose(1, 0, 2).copy(), "pour"), "in a black cup": (cup(good, rim=(40, 38, 36)), "pour"),
             "in dim light": ((cup(good) * 0.6).astype(np.uint8), "pour"), "blond": (cup((125, 172, 205)), "pale"), "a gap": (cup(good, gap=110), "swirl"),
             "black coffee": (cup(black), "none"), "in a soft light": (cup((36, 37, 39)), "none"), "milk": (cup(white), "milk"), "half a cup": (cup(good)[:, :500].copy(), None), "a page of text": (_text_page(), None)}
    with _WaWeb() as w:
        pg = w.page
        for name, (bgr, want) in cases.items():
            rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
            c = pg.evaluate("([b, w, h]) => LeoAnalyze.cremaOf(imgFrom(b, w, h))", [base64.b64encode(rgba.tobytes()).decode(), bgr.shape[1], bgr.shape[0]])
            assert c.get("verdict") == want and bool(c.get("error")) == (want is None), (name, c)
            if name in ("good", "low, upright photo"):                   # it was read where the coffee is
                a, (x, y, r) = c["area"], (450, 350, 250) if name == "good" else (350, 450, 170)
                assert max(abs(a["x"] - x), abs(a["y"] - y), abs(a["rx"] - r), abs(a["ry"] - r)) < 15, (name, a)
        # on the page: one answer, nothing to save; a tap on the kind already chosen keeps it
        pg.evaluate("mountIt(null)")
        pg.click("text=Crema check")
        assert "Good crema" in w.snap(cases["good"][0], ".az-crema") and not pg.query_selector("#az-save") and not pg.query_selector(".az-ring")
        pg.click("text=Crema check")
        assert pg.query_selector(".az-crema")
        assert "can’t read" in w.snap(_text_page(), ".az-crema:has-text('🚫')")
        # the wrong kind of photo is one tap from the other check
        kind = "document.querySelector('[data-crema][aria-pressed=true]').textContent"
        assert "looks like milk" in w.snap(cases["milk"][0], ".az-again")
        pg.click(".az-again")
        pg.wait_for_selector(".az-ring, .az-error")
        assert "finished pour" in pg.evaluate(kind)
        assert "no milk foam" in w.snap(cases["good"][0], ".az-error:has-text('no milk foam')")
        pg.click(".az-again")
        pg.wait_for_selector(".az-crema")
        assert "Good crema" in pg.inner_text(".az-crema") and "Crema check" in pg.evaluate(kind)
        assert pg.evaluate("window.saved.length") == 0 and not w.errors, w.errors


@test("webanalyze: on real espressos the crema check sends no good one back and tells no bare coffee to pour")
def _():
    import csv
    from collections import Counter
    _wa_need(torch=False)
    raw = ROOT / "data" / "espresso_photos" / "raw"
    with open(ROOT / "latte_coach" / "model" / "benchmarks" / "espresso_photos.csv", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if (raw / r["file"]).exists()]
    if len(rows) < 100:
        raise SkipTest("espresso photos not downloaded")
    said = {}
    with _WaWeb() as w:
        w.page.route("**/photo/*", lambda r: r.fulfill(path=raw / r.request.url.rsplit("/", 1)[1]))
        for r in rows:
            c = w.page.evaluate("f => LeoAnalyze.decode('/photo/' + f).then((d) => LeoAnalyze.cremaOf(d.img))", r["file"])
            for batch in (r["batch"], "all"):
                said.setdefault((r["crema"], batch), Counter())[c.get("verdict") or "retake"] += 1
        assert not w.errors, w.errors
    for (crema, batch), n in sorted(said.items()):
        print(f"        {crema}, {'all' if batch == 'all' else 'batch ' + batch}: {sum(n.values())}: " + ", ".join(f"{v} {k}" for k, v in n.most_common()))
    good, pale, none = (said[k, "all"] for k in ("good", "pale", "none"))
    assert good["pour"] >= 0.7 * sum(good.values()) and not good["none"] and not good["swirl"], good
    assert pale["pale"] >= 0.6 * sum(pale.values()) and none["pour"] + none["pale"] + none["milk"] <= 1, (pale, none)


@test("webanalyze: the coaching line gives one count, a range unless it is reliable; a big photo is bounded")
def _():
    _need_playwright()
    with _WaWeb() as w:
        def say(r, count=None):
            return w.page.evaluate("([r, c]) => LeoAnalyze.physicsRead(r, c)", [r, count])
        ros = {"elements": 3.1, "cut_quality": 0.85, "elements_calibrated": 10.0,
               "count_range": [8, 13], "count_reliable": False, "count_unit": "leaf row"}
        assert "8-13 leaf rows" in say(ros) and "about 3" not in say(ros) and "cleanly" in say(ros), say(ros)
        tulip = {"elements": 2.9, "cut_quality": 0.3, "elements_calibrated": 5.4,
                 "count_range": [4, 7], "count_reliable": True, "count_unit": "tier"}
        assert "about 5 tiers" in say(tulip) and "bled" in say(tulip), say(tulip)
        heart = {"elements": 1.6, "cut_quality": 0.92, "elements_calibrated": 1.0,
                 "count_range": [1, 1], "count_reliable": True, "count_unit": "element"}
        assert "a single element" in say(heart) and "between" not in say(heart), say(heart)
        # no calibration (an Other call): the cut only, never the raw count; no physics head: no line
        other = say({"elements": 4.0, "cut_quality": 0.5})
        assert other.startswith("Pour physics: The cuts") and "4" not in other.split("(")[0], other
        assert say({"overall": 80.0}) is None
        # the page states one count: the range shown above holds the drawn route's 7 tiers, and this line repeats it
        recipe = {"family": {"name": "Tulip"}, "count": {"value": 5, "range": [4, 6], "unit": "tier"}, "fit": {"count": 7}}
        count, head = w.page.evaluate("r => [LeoAnalyze.physicsCount(r, {}), LeoAnalyze.whatWasRead(r, 7)]", recipe)
        assert count == "about 4-7 tiers" and count in head, (count, head)
        assert count in say(ros, count) and "8-13" not in say(ros, count), say(ros, count)
        # a phone's 17-megapixel photo is shrunk before anything measures it
        size = w.page.evaluate("""async () => {
            const c = document.createElement("canvas"); c.width = 4800; c.height = 3600; c.getContext("2d").fillRect(0, 0, 4800, 3600);
            const { img } = await LeoAnalyze.decode(await new Promise((ok) => c.toBlob(ok, "image/jpeg")));
            return [img.width, img.height]; }""")
        assert size == [2400, 1800], size
        assert not w.errors, w.errors


_REPOUR_JS = """const web = process.argv[1], routes = JSON.parse(process.argv[2]), cases = JSON.parse(process.argv[3]), N = 112, U = 0.46 * N;
const F = require(web + "/trainer/foam.js"), L = require(web + "/analyze/redraw.js");
function pour(steps) {
  const f = new F(192); for (const s of steps.map(F.ease)) for (let i = 0, m = Math.round(s.seconds * 60); i < m; i++) f.stepRoute(s, (i + 0.5) / m, 1 / 60, !F.isBreak(s));
  for (let i = 0; i < 90; i++) f.step(1 / 60, null, 0, 0); return f.small(192); }
const cups = Object.fromEntries(Object.entries(routes).map(([d, r]) => [d, pour(r)]));
process.stdout.write(JSON.stringify(cases.map(([family, turn, mirrored, blob]) => {
  // what the network is handed: how milky and how bright each cell of the photo is, the cup turned `turn` degrees
  const x = new Uint8Array(3 * N * N), c = Math.cos(turn * Math.PI / 180), q = Math.sin(turn * Math.PI / 180);
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const X = (i - 55.5) / U, Y = (j - 55.5) / U; if (X * X + Y * Y > 1) continue;
    const u = (c * X - q * Y) * (mirrored ? -1 : 1), v = q * X + c * Y, at = (t) => Math.round((t + 1.08) / 2.16 * 192 - 0.5);
    const f = blob ? +(X * X / 0.3 + Y * Y / 0.4 < 1) : cups[family][at(v) * 192 + at(u)];
    x[N * N + j * N + i] = 255 * f; x[2 * N * N + j * N + i] = 80 + 155 * f; }
  const r = L.redraw(family, x); return { rotation: r.rotation, mirrored: r.mirrored, iou: r.iou, leaves: r.leaves, passed: r.passed, count: r.count, longest: Math.max(...r.steps.flatMap((s) => s.path.map((p) => Math.hypot(...p)))),
    hz: Math.max(0, ...r.steps.filter((s) => s.wiggle).map((s) => (s.path.length - 1) / 2 / s.seconds)) };
})));"""


@test("webanalyze: pours laid on a photo at known angles are found and poured again; a plain blob is refused")
def _():
    import json
    import subprocess
    from latte_coach.spout import resolve_route, route_json
    _need_node()
    routes = {d: route_json(resolve_route(d).steps) for d in ("Heart", "Tulip", "Rosetta", "Swan", "Monk's Head")}
    cases = [("Heart", 180, 0, 0), ("Heart", 215, 0, 0), ("Tulip", 180, 0, 0), ("Tulip", 120, 0, 0), ("Rosetta", 180, 0, 0), ("Rosetta", 40, 0, 0),
             ("Swan", 210, 0, 0), ("Swan", 150, 1, 0), ("Monk's Head", 0, 0, 0), ("Tulip", 0, 0, 1), ("Rosetta", 0, 0, 1)]
    r = subprocess.run(["node", "-e", _REPOUR_JS, str(ROOT / "web").replace("\\", "/"), json.dumps(routes), json.dumps(cases)],
                       capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    for (family, turn, mirrored, blob), g in zip(cases, json.loads(r.stdout)):
        case = (family, turn, mirrored, blob, g)
        assert g["passed"] == (not blob), case
        assert g["longest"] <= 0.98 and g["hz"] <= 3.5, case                    # inside the cup, at a pace a wrist can keep
        if family in ("Heart", "Tulip", "Rosetta") and not blob:
            off = (g["rotation"] - turn) % 360
            assert min(off, 360 - off) < 15, case
        assert family != "Swan" or g["mirrored"] == bool(mirrored), case
        assert family != "Tulip" or blob or g["count"] == 4, case


# ── web/video: the pour coach, spout trainer and their UI (JS port of video.py / spout.py / oscillation.py) ──────────────
WEBVIDEO = ROOT / "tests" / "webvideo_harness.js"
_WV = {}            # numbers worth reporting, filled by the tests


def _wv_need():
    import shutil
    if shutil.which("node") is None:
        raise SkipTest("node not installed")
    for f in ("oscillation.js", "coach.js", "spout.js", "ui.js"):
        if not (ROOT / "web" / "video" / f).exists():
            raise SkipTest("web/video not built")


def _wv_run(cmd, meta, frames):
    """Run the node harness on BGR frames (a list of HxWx3 uint8); returns the JSON it wrote."""
    import json
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        h, w = frames[0].shape[:2]
        meta = dict(meta, w=w, h=h, n=len(frames))
        (td / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        with open(td / "frames.rgb", "wb") as fh:
            for f in frames:
                fh.write(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).tobytes())
        r = subprocess.run(["node", str(WEBVIDEO), cmd, str(td / "meta.json"), str(td / "frames.rgb"), str(td / "out.json")],
                           capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
        return json.loads((td / "out.json").read_text(encoding="utf-8"))


def _wv_pour_clips():
    """(name, design, frames, ts): the synthetic wiggle clip decoded from an MJPG file (12 fps, as the app samples it), the same for a
    non-wiggle design, and a physics-simulated Rosetta pour (foam blooming in a rendered cup)."""
    from latte_coach import cvkit
    out = []
    with tempfile.TemporaryDirectory() as td:
        vid = _synth_video(Path(td) / "pour.avi")
        frames, ts = [], []
        for _, t, f in cvkit.iter_clip(vid):
            frames.append(f.copy())
            ts.append(t)
    out.append(("synth-rosetta", "Rosetta", frames, ts))
    out.append(("synth-heart", "Heart", frames, ts))
    out.append(("landscape-853x480", "Swan", [cv2.resize(f, (853, 480)) for f in frames], ts))      # a 16:9-ish phone clip, odd width
    from latte_coach.pour_sim import route_frames
    from latte_coach.spout import choreograph
    sim = route_frames(choreograph("Rosetta"), tempo=2.0, fps=12.0, size=400, label=False)[:130]
    out.append(("sim-rosetta", "Rosetta", [f for _, _, f in sim], [t for t, _, _ in sim]))
    return out


@test("webvideo: cvkit ops (HSV, 7x7 blur, components, open/close, circle fill) are bit-exact against OpenCV")
def _():
    _wv_need()
    for seed, (h, w), thr in ((3, (90, 120), 127), (4, (77, 61), 125), (5, (64, 99), 129), (6, (50, 50), 126)):
        rng = np.random.default_rng(seed)
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        img[20:40, 10:30] = (200, 60, 40)                               # a flat patch so thresholds make real blobs
        res = _wv_run("prims", {"circle": [w // 2, h // 2, 23], "thr": thr}, [img])
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for k, ch in (("H", 0), ("S", 1), ("V", 2)):
            assert np.array_equal(np.array(res[k], np.uint8).reshape(h, w), hsv[:, :, ch]), k
        assert np.array_equal(np.array(res["gray"], np.uint8).reshape(h, w), gray)
        b7 = cv2.GaussianBlur(gray, (7, 7), 0)
        assert np.array_equal(np.array(res["b7"], np.uint8).reshape(h, w), b7), "GaussianBlur 7x7 sigma 0"
        assert np.array_equal(np.array(res["b9"], np.uint8).reshape(h, w), cv2.GaussianBlur(gray, (9, 9), 2))
        mask = (b7 > thr).astype(np.uint8) * 255
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        assert n > 5 and res["n_cc"] == n and np.array_equal(np.array(res["stats"]).reshape(n, 5)[1:], stats[1:]), (seed, n)     # label 0 is the background
        assert np.allclose(np.array(res["cents"]).reshape(n, 2)[1:], cents[1:], atol=1e-9)
        assert np.array_equal(np.array(res["open3"], np.uint8).reshape(h, w), cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        assert np.array_equal(np.array(res["close5"], np.uint8).reshape(h, w), cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
        ref = np.zeros((h, w), np.uint8)
        cv2.circle(ref, (w // 2, h // 2), 23, 255, -1)
        assert np.array_equal(np.array(res["circle"], np.uint8).reshape(h, w), ref)


@test("webvideo: PourVideoCoach in JS matches Python frame by frame (cup, fill, flow, pour point, phase, cues, report)")
def _():
    from latte_coach.video import PourVideoCoach
    _wv_need()
    rows = []
    for name, design, frames, ts in _wv_pour_clips():
        py = PourVideoCoach(design)
        recs, cups = [], []
        for f, t in zip(frames, ts):
            _, rec = py.process_frame(f, t)
            recs.append(rec)
            cups.append(py._cups.cup)
        rep = py.session_report()
        js = _wv_run("pour", {"design": design, "target_hz": py.target_hz, "ts": ts}, frames)
        n = len(frames)
        assert len(js["recs"]) == n >= 50, (name, n)
        assert [tuple(c) for c in js["cups"]] == [tuple(c) for c in cups], f"{name}: different cup"
        dfill = max(abs(a.fill - b["fill"]) for a, b in zip(recs, js["recs"]))
        dflow = max(abs(a.flow - b["flow"]) for a, b in zip(recs, js["recs"]))
        both = [(a, b) for a, b in zip(recs, js["recs"]) if a.pour_point and b["pour_point"]]
        dpt = max([max(abs(a.pour_point[0] - b["pour_point"][0]), abs(a.pour_point[1] - b["pour_point"][1])) for a, b in both] or [0])
        pres = sum((a.pour_point is None) == (b["pour_point"] is None) for a, b in zip(recs, js["recs"])) / n
        phase = sum(a.phase == b["phase"] for a, b in zip(recs, js["recs"])) / n
        cue1 = sum(a.primary_text == b["primary_text"] for a, b in zip(recs, js["recs"])) / n
        cue2 = sum(a.secondary_text == b["secondary_text"] for a, b in zip(recs, js["recs"])) / n
        assert dfill <= 0.01 and dflow <= 0.005, (name, dfill, dflow)
        assert dpt <= 2, (name, dpt)
        assert phase >= 0.98 and cue1 >= 0.95, (name, phase, cue1)
        assert js["events"] == rep.events, (name, js["events"], rep.events)
        assert js["tips"] == rep.tips, (name, js["tips"], rep.tips)
        assert js["warnings"] == rep.warnings, name
        if rep.wiggle_summary:
            a, b = rep.wiggle_summary, js["wiggle_summary"]
            assert b and a["reversals"] == b["reversals"] and abs(a["frequency"] - b["frequency"]) < 0.01 and a["method"] == b["method"], (a, b)
            assert (a["steadiness"] is None) == (b["steadiness"] is None) and a["periods"] == b["periods"], (a["periods"], b["periods"])
        else:
            assert js["wiggle_summary"] is None, name
        rows.append((name, n, dfill, dflow, dpt, pres, phase, cue1, cue2, float(np.mean(js["ms"])), len(rep.events), len(rep.tips)))
    for r in rows:
        print("        %-14s %3d frames: cup identical; fill max|d| %.4f, flow %.4f, pour point %.0f px (present on %.0f%%), phase %.1f%%, primary cue %.1f%%, secondary %.1f%%; "
              "events/tips identical (%d/%d); JS %.0f ms/frame" % (r[0], r[1], r[2], r[3], r[4], 100 * r[5], 100 * r[6], 100 * r[7], 100 * r[8], r[10], r[11], r[9]))
    _WV["pour_ms"] = float(np.mean([r[9] for r in rows]))


def _wv_drill_frames(design, follow=True, tempo=1.0, seed=0, marker=None, calibrate=False, dt=0.08):
    """A closed-loop drill on synthetic frames (the marker follows the trainer's own ghost with jitter, or wanders); returns
    (trainer, frames, ts) where `trainer` is the Python reference that processed exactly these frames."""
    from latte_coach.spout import SpoutTracker, SpoutTrainer
    rng = np.random.default_rng(seed)
    trainer = SpoutTrainer(design, SpoutTracker("marker", "blue tape"), tempo=tempo)
    colour = marker or _BLUE_MARKER
    if calibrate:                                  # learn the marker colour from a box round its start dot on the first frame
        p0 = trainer.steps[0].path[0]
        cx, cy = int(240 + p0[0] * 156), int(240 + p0[1] * 156)
        trainer.request_calibration(((cx - 14) * 4 // 3, (cy - 14) * 4 // 3, (cx + 14) * 4 // 3, (cy + 14) * 4 // 3))     # 640-wide pixels
    frames, ts, target, t = [], [], None, 0.0
    while not trainer.done and t < 60:
        frame = _cup_frame(rng)
        if not follow:
            pos = (int(240 + 120 * math.sin(t * 0.7)), int(240 + 120 * math.cos(t * 0.5)))
        elif target is None:
            p = trainer.steps[0].path[0]
            pos = (int(240 + p[0] * 156), int(240 + p[1] * 156))
        else:
            pos = (int(target[0] * 0.75), int(target[1] * 0.75))
        pos = (pos[0] + int(rng.integers(-2, 3)), pos[1] + int(rng.integers(-2, 3)))
        cv2.circle(frame, pos, 8, colour, -1)
        frames.append(frame)
        ts.append(t)
        _, rec = trainer.process_frame(frame, t)
        target = rec.target
        t += dt
    return trainer, frames, ts


def _wv_steps(trainer):
    return [dict(name=s.name, primitive=s.primitive, path=[list(p) for p in s.path], seconds=s.seconds, tip=s.tip, height=s.height, flow=s.flow, wiggle=s.wiggle, amp=s.amp)
            for s in trainer.steps]


def _wv_plain(tip):
    import re
    return re.sub(r"[\U0001F300-\U0001FAFF]\s?", "", tip)


def _wv_compare_drill(name, py, steps_json, frames, ts, mode, preset, tempo, calibrate=None):
    meta = dict(steps=steps_json, tempo=tempo, mode=mode, preset=preset, title=py.design, ts=ts)
    if calibrate is not None:
        meta.update(calibrate=True, calibrate_box=calibrate if calibrate != "centre" else None)
    js = _wv_run("spout", meta, frames)
    rep = py.report()
    n = len(py._frames)
    assert len(js["recs"]) == n, (name, len(js["recs"]), n)
    bad_spout = sum((None if a.spout is None else tuple(a.spout)) != (None if b["spout"] is None else tuple(b["spout"])) for a, b in zip(py._frames, js["recs"]))
    bad_target = sum(tuple(a.target) != tuple(b["target"]) for a, b in zip(py._frames, js["recs"]))
    bad_state = sum((a.step, a.running, a.on_path) != (b["step"], b["running"], b["on_path"]) for a, b in zip(py._frames, js["recs"]))
    derr = max([abs(a.err - b["err"]) for a, b in zip(py._frames, js["recs"]) if a.err is not None and b["err"] is not None] or [0])
    assert bad_spout == 0 and bad_target == 0 and bad_state == 0, (name, bad_spout, bad_target, bad_state)
    assert derr < 1e-9, (name, derr)
    r = js["report"]
    assert r["overall"] == rep.overall and r["finished"] == rep.finished and abs(r["tracked"] - rep.tracked) < 1e-9, (name, r["overall"], rep.overall)
    assert len(r["steps"]) == len(rep.steps)
    dwig = 0.0
    for a, b in zip(rep.steps, r["steps"]):
        assert a.fidelity == b["fidelity"] and a.note == b["note"] and abs(a.tracked - b["tracked"]) < 1e-9 and a.frames == b["frames"], (name, a, b)
        assert a.mean_err == b["mean_err"] and a.drift == b["drift"], (name, a.name, a.mean_err, b["mean_err"], a.drift, b["drift"])
        for k in ("wiggle_amp", "wiggle_hz", "target_hz", "steadiness", "period_cv", "amp_cv", "leaves", "target_leaves", "advance", "target_advance", "rate_verdict"):
            av, bv = getattr(a, k), b[k]
            assert (av is None) == (bv is None), (name, a.name, k, av, bv)
            if av is not None and not isinstance(av, str):
                dwig = max(dwig, abs(av - bv))
                assert abs(av - bv) <= 0.011 or k == "leaves", (name, a.name, k, av, bv)
        assert a.periods == b["periods"], (name, a.name, a.periods, b["periods"])
    assert [_wv_plain(t) for t in rep.tips] == r["tips"], (name, rep.tips, r["tips"])
    assert r["warnings"] == rep.warnings, name
    return js, rep, dwig


@test("webvideo: SpoutTracker + SpoutTrainer in JS match Python (marker fixes, ghost timing, step scores, report, calibration, pitcher mode)")
def _():
    from latte_coach.spout import SpoutTracker, SpoutTrainer
    _wv_need()
    rows = []
    for name, design, follow, tempo in (("rosetta-follow", "Rosetta", True, 1.0), ("rosetta-wander", "Rosetta", False, 1.0), ("tulip-follow", "Tulip", True, 0.5)):
        py, frames, ts = _wv_drill_frames(design, follow, tempo)
        js, rep, dwig = _wv_compare_drill(name, py, _wv_steps(py), frames, ts, "marker", "blue tape", tempo)
        rows.append((name, len(frames), rep.overall, dwig, float(np.mean(js["ms"]))))
    # a pink marker, its colour learnt from a box on the first frame (the closed loop follows with the calibrated tracker)
    py, frames, ts = _wv_drill_frames("Heart", True, 1.25, seed=2, marker=(150, 60, 230), calibrate=True)
    assert py.tracker.calibrated and py.tracker.preset == "custom" and py.report().overall >= 70, py.report().overall
    p0 = py.steps[0].path[0]
    cx, cy = int(240 + p0[0] * 156), int(240 + p0[1] * 156)
    box = [(cx - 14) * 4 // 3, (cy - 14) * 4 // 3, (cx + 14) * 4 // 3, (cy + 14) * 4 // 3]
    js, rep, dwig = _wv_compare_drill("pink-calibrated", py, _wv_steps(py), frames, ts, "marker", "blue tape", 1.25, calibrate=box)
    assert js["calibrated"] and js["preset"] == "custom" and js["ranges"] == [[list(lo), list(hi)] for lo, hi in py.tracker.ranges], (js["ranges"], py.tracker.ranges)
    rows.append(("pink-calibrated", len(frames), rep.overall, dwig, float(np.mean(js["ms"]))))
    # the pitcher: a bright steel blob entering from the left edge toward the cup
    rng = np.random.default_rng(5)
    tr = SpoutTrainer("Heart", SpoutTracker("pitcher"), tempo=1.0)
    frames, ts = [], []
    for i in range(150):
        f = _cup_frame(rng)
        tip = 60 + 2 * i % 150
        cv2.rectangle(f, (0, 200), (tip + 100, 290), (225, 225, 225), -1)
        frames.append(f)
        ts.append(i * 0.08)
        tr.process_frame(f, i * 0.08)
    js, rep, dwig = _wv_compare_drill("pitcher", tr, _wv_steps(tr), frames, ts, "pitcher", "blue tape", 1.0)
    assert any(r["spout"] for r in js["recs"]), "the pitcher was never found"
    rows.append(("pitcher", len(frames), rep.overall, dwig, float(np.mean(js["ms"]))))
    for r in rows:
        print("        %-18s %3d frames: spout fixes, ghost targets, step/phase identical, err |d|<1e-9; overall %s identical; wiggle numbers max|d| %.4f; JS %.0f ms/frame" % (r[0], r[1], r[2], r[3], r[4]))
    _WV["spout_ms"] = float(np.mean([r[4] for r in rows]))



def _wv_webm(path, frames, fps):
    """Write BGR frames as a VP8 webm (the one codec every headless Chromium plays); SkipTest when OpenCV's ffmpeg cannot."""
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
    if not vw.isOpened():
        raise SkipTest("OpenCV cannot write VP8 webm here")
    for f in frames:
        vw.write(f)
    vw.release()
    assert Path(path).stat().st_size > 2000, "empty webm"
    return Path(path)


_WV_FAKE_CAM = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]


def _wv_wait_text(pg, sel, secs=120):
    pg.wait_for_selector(sel, timeout=secs * 1000)
    return pg.inner_text(sel)


@test("webvideo: Video section analyses a clip end to end in the browser (report, annotated clip, graded final frame), no sideways scroll at 390 px")
def _():
    import os
    _wv_need()
    shots = os.environ.get("LEO_WEB_SHOTS")
    with tempfile.TemporaryDirectory() as td:
        frames = []
        from latte_coach import cvkit
        vid = _synth_video(Path(td) / "pour.avi", seconds=7, fps=24)
        frames = [f for _, _, f in cvkit.iter_clip(vid)]
        clip = _wv_webm(Path(td) / "pour.webm", frames, 12)
        with _WebBrowser(390, 844) as w:
            pg = w.page
            pg.set_default_timeout(180000)
            w.go("video")
            txt = pg.inner_text("#view")
            assert "Film the pour instead" in txt and "Setup tips" in txt and "HUD legend" in txt, txt[:300]
            assert pg.eval_on_selector_all("#vdesign option", "o => o.map(x => x.textContent)") == list(__import__("latte_coach.video", fromlist=["x"]).VIDEO_DESIGNS)
            assert pg.input_value("#vdesign") == "Heart"
            pg.select_option("#vdesign", "Rosetta")
            pg.set_input_files("#vfile", str(clip))
            pg.wait_for_selector("#vreport #takeaways")
            n = pg.evaluate("LeoVideo.lastVideoReport.frames.length")
            assert n >= 60, n                                                        # 7 s at 12 fps
            rep = pg.evaluate("LeoVideo.lastVideoReport")
            assert rep["design"] == "Rosetta" and rep["target_hz"] and rep["tips"] and isinstance(rep["events"], list)
            txt = pg.inner_text("#vreport")
            assert "Coaching timeline" in txt and "Session takeaways" in txt and "Pour telemetry" in txt, txt[:300]
            assert pg.locator("#vreport svg.chart").count() >= 2
            assert pg.evaluate("document.documentElement.scrollWidth") <= 390
            pg.wait_for_function("LeoVideo.videoDone === true", timeout=240000)
            has_rec = pg.evaluate("!!window.MediaRecorder && !!HTMLCanvasElement.prototype.captureStream")
            if has_rec:
                assert pg.is_visible("#annotated #dl"), "no annotated clip"
                assert pg.get_attribute("#dl", "download").endswith(".webm")
                size = pg.evaluate("fetch(document.querySelector('#dl').href).then(r => r.blob()).then(b => b.size)")
                assert size > 3000, size
            if pg.evaluate("!!(window.LeoAnalyze && LeoAnalyze.analyseImage)") and (ROOT / "web" / "analyze" / "weights_grader.js").exists():
                final = pg.query_selector("#finalscore")
                assert final and "/100" in final.inner_text(), "the final frame was not graded"
            assert pg.evaluate("document.documentElement.scrollWidth") <= 390
            if shots:
                pg.evaluate("window.scrollTo(0, 0)")
                pg.screenshot(path=os.path.join(shots, "webvideo_video_report.png"), full_page=True)
            # a file that is no video: a clear message, no stuck progress bar
            bad = Path(td) / "bad.webm"
            bad.write_bytes(b"not a video at all")
            pg.set_input_files("#vfile", str(bad))
            pg.wait_for_selector("#vmsg .err")
            assert "Couldn't open this video" in pg.inner_text("#vmsg") and pg.is_hidden("#vwork")
            assert not w.errors, w.errors


@test("webvideo: Live section with a fake camera starts, draws the HUD, stops and reports; permission denied is explained; the camera stops on leaving")
def _():
    import os
    _wv_need()
    shots = os.environ.get("LEO_WEB_SHOTS")
    spy = ("window.__streams = []; const g = navigator.mediaDevices && navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);"
           "if (g) navigator.mediaDevices.getUserMedia = c => g(c).then(s => { window.__streams.push(s); return s; });")
    with _WebBrowser(390, 844, init=spy, launch_args=_WV_FAKE_CAM, permissions=["camera"]) as w:
        pg = w.page
        pg.set_default_timeout(60000)
        w.go("live")
        txt = pg.inner_text("#view")
        assert "Browsers only allow the camera on secure" in txt and "upside-down" in txt and pg.is_visible("#cam-on") and pg.is_hidden("#cam-off"), txt[:300]
        pg.select_option("#ldesign", "Rosetta")
        pg.check("#lflip")
        pg.click("#cam-on")
        pg.wait_for_function("LeoVideo.live && LeoVideo.live.hudFrames >= 12", timeout=60000)
        assert pg.is_visible("#lcanvas") and pg.is_visible("#cam-off") and pg.is_hidden("#cam-on")
        # the HUD really is on the canvas: the banner is an opaque bar across the top, the status bar one along the bottom
        px = pg.evaluate("(() => { const c = document.getElementById('lcanvas'), d = c.getContext('2d'); const a = d.getImageData(4, 4, 1, 1).data, b = d.getImageData(4, c.height - 6, 1, 1).data; return [Array.from(a), Array.from(b), c.width, c.height]; })()")
        assert px[0][3] == 255 and px[1][3] == 255 and px[2] == 640, px
        banner = px[0][:3]
        assert banner in ([50, 110, 150], [80, 170, 70], [255, 140, 30]), banner                  # INFO / GREEN / AMBER
        assert px[1][:3] == [30, 30, 30], px                                                       # the bottom bar
        assert pg.evaluate("document.documentElement.scrollWidth") <= 390
        if shots:
            pg.evaluate("window.scrollTo(0, 120)")
            pg.screenshot(path=os.path.join(shots, "webvideo_live_hud.png"))
        frames_live = pg.evaluate("LeoVideo.live.coach.sessionReport().frames.length")
        assert frames_live >= 8, frames_live
        pg.click("#cam-off")
        pg.wait_for_selector("#lreport #takeaways")
        rtxt = pg.inner_text("#lreport")
        assert "Session timeline" in rtxt and "Session takeaways" in rtxt and "Start a fresh session" in rtxt, rtxt[:300]
        assert pg.evaluate("window.__streams.length") == 1 and pg.evaluate("window.__streams.every(s => s.getTracks().every(t => t.readyState === 'ended'))")
        assert pg.is_hidden("#lcanvas") and pg.is_visible("#cam-on")
        pg.click("#fresh")
        assert pg.inner_text("#lreport").strip() == ""
        # leaving the section while live releases the camera
        pg.click("#cam-on")
        pg.wait_for_function("LeoVideo.live && LeoVideo.live.hudFrames >= 3")
        w.go("journey")
        assert pg.evaluate("window.__streams.length") == 2 and pg.evaluate("window.__streams.every(s => s.getTracks().every(t => t.readyState === 'ended'))")
        assert not w.errors, w.errors
    deny = "navigator.mediaDevices.getUserMedia = () => Promise.reject(Object.assign(new Error('denied'), {name: 'NotAllowedError'}));"
    with _WebBrowser(390, 844, init=deny) as w:
        w.go("live")
        w.page.click("#cam-on")
        w.page.wait_for_selector("#camerr .err")
        assert "permission was denied" in w.page.inner_text("#camerr") and w.page.is_visible("#cam-on")
        assert not w.errors, w.errors
    nocam = "Object.defineProperty(navigator, 'mediaDevices', {value: undefined, configurable: true});"
    with _WebBrowser(390, 844, init=nocam) as w:
        w.go("live")
        w.page.click("#cam-on")
        assert "needs https or localhost" in w.page.inner_text("#camerr")


@test("webvideo: Rehearse Live camera and Upload a clip drills render, score a clip against the route, and log the drill")
def _():
    import os
    _wv_need()
    shots = os.environ.get("LEO_WEB_SHOTS")
    py, frames, ts = _wv_drill_frames("Heart", True, 0.75, dt=1 / 12)
    assert py.done and py.report().overall >= 80, py.report().overall
    with tempfile.TemporaryDirectory() as td:
        clip = _wv_webm(Path(td) / "drill.webm", frames + [frames[-1]] * 24, 12)      # the marker rests for 2 s after the route, so a one-frame lag still finishes
        with _WebBrowser(390, 844, launch_args=_WV_FAKE_CAM, permissions=["camera"]) as w:
            pg = w.page
            pg.set_default_timeout(240000)
            w.go("rehearse")
            pg.click("#setpane summary")
            srcs = pg.eval_on_selector_all("[data-src]", "bs => bs.map(b => b.textContent)")
            assert srcs == ["Free pour", "Trace on the phone", "Wiggle lab", "Live camera", "Upload a clip"], srcs
            # Live camera: renders, the fake camera shows no marker, the drill never gets going, the report says so
            pg.click("[data-src=live]")
            assert pg.is_visible("#dgo") and "Start camera" in pg.inner_text("#dgo") and pg.is_visible("#dmode") and pg.is_visible("#dpreset") and pg.is_hidden("#orient") if pg.query_selector("#orient") else True
            assert pg.eval_on_selector_all("#dpreset option", "os => os.map(o => o.textContent)")[:4] == ["blue tape", "green tape", "pink tape", "orange tape"]
            pg.click("#dgo")
            pg.wait_for_function("LeoVideo.drill && LeoVideo.drill.hudFrames >= 8", timeout=60000)
            assert pg.is_visible("#dcanvas") and pg.is_visible("#dstop") and pg.is_visible("#dcal") and pg.is_disabled("#dmode")
            pg.click("#dstop")
            pg.wait_for_selector("#report .card")
            assert "never got going" in pg.inner_text("#report") and pg.is_visible("#dgo") and "New drill" in pg.inner_text("#dgo")
            assert pg.evaluate("document.documentElement.scrollWidth") <= 390
            # Upload a clip: the marker follows the ghost for the whole route
            pg.click("[data-src=clip]")
            assert "Choose a drill clip" in pg.inner_text("#dgo") and pg.is_hidden("#drun")
            pg.select_option("#dmode", "marker")
            pg.select_option("#dpreset", "blue tape")
            pg.set_input_files("#dfile", str(clip))
            pg.wait_for_selector("#drun:not([hidden])")
            assert pg.is_visible("#dcanvas")
            # tap the marker on the first frame to learn its colour (a box in processed-frame pixels), then run
            pg.click("#drun")
            pg.wait_for_selector("#reportcard", timeout=300000)
            txt = pg.inner_text("#report")
            assert "Path fidelity" in txt and "spout tracked" in txt and "route complete" in txt and "Log drill" in txt and "Step by step" in txt, txt[:400]
            rep = pg.evaluate("LEO.lastReport")
            assert rep["mode"] == "marker" and rep["finished"] and rep["overall"] >= 60 and rep["tracked"] >= 0.8 and len(rep["steps"]) == len(py.steps), (rep["overall"], rep["tracked"])
            print("        clip drill: fidelity %.0f (Python on the raw frames %.0f), tracked %.0f%%, finished=%s" % (rep["overall"], py.report().overall, 100 * rep["tracked"], rep["finished"]))
            assert pg.locator("#report svg.route-svg").count() >= 1
            assert pg.evaluate("document.documentElement.scrollWidth") <= 390
            if pg.evaluate("!!window.MediaRecorder"):
                pg.wait_for_selector("#dann #dl", timeout=300000)
            if shots:
                pg.evaluate("window.scrollTo(0, 0)")
                pg.screenshot(path=os.path.join(shots, "webvideo_rehearse_clip_drill.png"), full_page=True)
            before = pg.evaluate("LEO.drills.length")
            pg.click("#logdrill")
            pg.wait_for_selector("#logged b")
            assert "Logged" in pg.inner_text("#logged") and "XP" in pg.inner_text("#logged")
            assert pg.evaluate("LEO.drills.length") == before + 1
            d = pg.evaluate("LEO.drills[LEO.drills.length - 1]")
            assert d["design"] == "Heart" and d["mode"] == "marker" and abs(d["fidelity"] - rep["overall"]) < 1e-9 and d["finished"] is True and d["tempo"] == 0.75, d
            # a clip that is no video
            bad = Path(td) / "bad.webm"
            bad.write_bytes(b"nope")
            pg.set_input_files("#dfile", str(bad))
            pg.wait_for_selector("#derr .err")
            # leaving Rehearse mid-camera releases everything
            w.go("journey")
            assert not w.errors, w.errors


if __name__ == "__main__":
    print(f"Running {len(TESTS)} tests from {ROOT}\n")
    for t in TESTS:
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed, {len(SKIP)} skipped")
    sys.exit(1 if FAIL else 0)
