"""
inverse.py — the mask-space inverse-pour network ("how was this poured?").

A barista reverse-engineers latte art from the SHAPE of the foam — where
the tiers sit, how many there are, which way the design points — not from
the photo's colours. So does this network: its input is the learned
segmenter's crema / foam probabilities (plus a contrast-normalised grey
thumbnail), cut out around the cup and rectified so an oblique cup becomes
a circle. That input looks the same whether the cup was simulated or
photographed, which is what lets a network trained only on the seam
model's simulated pours read real ones.

Input: 3 x 112 x 112 (crema prob, foam prob, grey), the cup rectified to a
disc of radius 0.46 of the frame. Output heads:

* ``family`` — Heart, Tulip, Rosetta, Swan, Monk's Head, Other;
* ``count_visible`` / ``count_intended`` — classes 1..16 (tulip tiers,
  rosetta leaf rows, swan wing leaf rows; 1 for a heart);
* ``wings`` — 0, 1, 2;
* ``axis`` — the design axis (base -> cap) in the rectified frame;
* ``slots`` — K=16 element slots in the design's own frame (cup radii;
  y along the axis, x across it), sorted by y: presence, wiggle-or-drop,
  x, y start, y end, width. These are the positions a route is built at.

Training data: ``data/synthetic_routes`` (``synthetic.py --routes``), with
the inputs made by running the segmenter on the simulated PHOTOS (so the
network sees the segmenter's real errors) mixed with exact masks, plus
mask noise (rim rings, stray blobs, erosion / dilation) and grey dropout.

    OMP_NUM_THREADS=8 python -m latte_coach.model.inverse --prepare     # segmenter -> inputs
    OMP_NUM_THREADS=8 python -m latte_coach.model.inverse --train --epochs 14
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from latte_coach.model.dataset import MAX_COUNT, ROUTE_FAMILIES

IN = 112
DISC = 0.46                 # rectified cup radius, fraction of the frame
K = 16                      # element slots
SLOT_F = 6                  # presence, wiggle, x, y0, y1, width
INV_PATH = Path(__file__).resolve().parent / "weights" / "inverse_net.pt"
ROUTES_ROOT = Path("data/synthetic_routes")


# ══════════════════════════════ rectification ══════════════════════════════
def rectifier(ellipse, size: int = IN) -> np.ndarray:
    """2x3 affine taking the cup ellipse (cv2.fitEllipse) onto a centred
    disc of radius DISC*size, without rotating the design."""
    (cx, cy), (w, h), ang = ellipse
    t = math.radians(ang)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    S = np.diag([2.0 / max(w, 1e-3), 2.0 / max(h, 1e-3)])
    L = (DISC * size) * (R @ S @ R.T)
    off = np.array([size / 2.0, size / 2.0]) - L @ np.array([cx, cy])
    return np.hstack([L, off[:, None]]).astype(np.float64)


def cup_ellipse(label: np.ndarray):
    """cv2.fitEllipse of the largest liquid component (None if too small)."""
    cup = (label >= 1).astype(np.uint8)
    cnts, _ = cv2.findContours(cup, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 5 or cv2.contourArea(c) < 30:
        return None
    return cv2.fitEllipse(c)


def make_input(p_crema: np.ndarray, p_foam: np.ndarray, grey: np.ndarray,
               label: np.ndarray, size: int = IN) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(3 x size x size uint8 input, 2x3 rectifier) from same-sized maps
    (probabilities 0-1, grey 0-255, the cleaned 3-class label)."""
    ell = cup_ellipse(label)
    if ell is None:
        return None
    A = rectifier(ell, size)
    pc = cv2.warpAffine(p_crema.astype(np.float32), A, (size, size), flags=cv2.INTER_LINEAR)
    pf = cv2.warpAffine(p_foam.astype(np.float32), A, (size, size), flags=cv2.INTER_LINEAR)
    g = cv2.warpAffine(grey.astype(np.float32), A, (size, size), flags=cv2.INTER_AREA)
    disc = np.zeros((size, size), np.uint8)
    cv2.circle(disc, (size // 2, size // 2), int(DISC * size), 1, -1)
    inside = disc > 0
    if inside.any():
        m, s = g[inside].mean(), g[inside].std() + 1e-3
        g = np.clip(128 + 48 * (g - m) / s, 0, 255)
    g[~inside] = 0
    x = np.stack([np.clip(pc * 255, 0, 255), np.clip(pf * 255, 0, 255), g]).astype(np.uint8)
    return x, A


def input_from_label(image_bgr: np.ndarray, label: np.ndarray, size: int = IN):
    """Input from a hard 3-class label (exact masks, or a label without
    probabilities) and the photo's grey."""
    grey = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if grey.shape != label.shape:
        grey = cv2.resize(grey, (label.shape[1], label.shape[0]), interpolation=cv2.INTER_AREA)
    return make_input((label == 1).astype(np.float32), (label == 2).astype(np.float32), grey, label, size)


def input_from_segmenter(image_bgr: np.ndarray, segmenter, size: int = IN):
    """Run the learned segmenter and build the rectified input; returns
    (input, rectifier in the segmenter's letterbox frame, SegResult-like
    dict) or None when no cup is found."""
    from latte_coach.model.segmenter import clean_label, letterbox
    p, tf = segmenter.probs(image_bgr, tta=True)
    lab = p.argmax(0).astype(np.uint8)
    lab, _ = clean_label(lab)
    if (lab >= 1).sum() < 0.01 * lab.size:
        return None
    sq, _ = letterbox(image_bgr, lab.shape[0])
    grey = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY)
    cup = lab >= 1
    pc = np.where(cup, p[1], 0.0)
    pf = np.where(cup, p[2], 0.0)
    res = make_input(pc, pf, grey, lab, size)
    if res is None:
        return None
    return res[0], res[1], {"label": lab, "probs": p, "letterbox": tf}


# ════════════════════════════════ labels ═══════════════════════════════════
def slot_targets(route: List[dict], meta: dict, layout: List[dict]) -> np.ndarray:
    """K x SLOT_F targets from a route sample's JSON: one slot per VISIBLE
    pouring step, in the design frame (y along base -> cap), sorted by y."""
    vis = {int(k) for k in (meta.get("visible_groups") or {})}
    width = {}
    for e in layout:
        g = int(e["group"])
        width[g] = max(width.get(g, 0.0), float(e["width"]))
    slots = []
    for k, s in enumerate(route):
        if k not in vis or s["primitive"] in ("stop", "lift", "integrate", "pull_through", "draw_line"):
            continue
        path = np.asarray(s["path"], np.float64)
        wig = bool(s.get("wiggle"))
        if wig:
            y0, y1 = float(path[0, 1]), float(path[-1, 1])
        else:
            y0 = y1 = float(path[:, 1].mean())
        slots.append([1.0, float(wig), float(path[:, 0].mean()), y0, y1, width.get(k, 0.0)])
    slots.sort(key=lambda r: (round(0.5 * (r[3] + r[4]), 1), r[2]))
    out = np.zeros((K, SLOT_F), np.float32)
    for i, r in enumerate(slots[:K]):
        out[i] = r
    return out


@dataclass
class RouteLabels:
    family: int
    count_visible: int
    count_intended: int
    wings: int
    axis: np.ndarray            # photo frame, unit
    slots: np.ndarray
    primitives: List[str]


def load_route_labels(root: Path = ROUTES_ROOT) -> Dict[str, RouteLabels]:
    out = {}
    with open(root / "labels.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            j = json.loads((root / "routes" / f"{r['id']}.json").read_text(encoding="utf-8"))
            meta = j["meta"]
            out[r["id"]] = RouteLabels(
                ROUTE_FAMILIES.index(r["family"]), min(int(r["count_visible"]), MAX_COUNT),
                min(int(r["count_intended"]), MAX_COUNT), int(r["wings"]),
                np.array([float(r["axis_x"]), float(r["axis_y"])], np.float32),
                slot_targets(j["route"], meta, j["layout"]), meta.get("primitives", []))
    return out


# ═════════════════════════════════ model ═══════════════════════════════════
def build_net():
    import torch.nn as nn

    def block(i, o, s):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class InverseNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(block(3, 32, 2), block(32, 64, 2), block(64, 128, 2),
                                      block(128, 192, 2), nn.AdaptiveAvgPool2d(3), nn.Flatten())
            self.fc = nn.Sequential(nn.Linear(192 * 9, 384), nn.ReLU(inplace=True), nn.Dropout(0.2))
            self.family = nn.Linear(384, len(ROUTE_FAMILIES))
            self.count_v = nn.Linear(384, MAX_COUNT)
            self.count_i = nn.Linear(384, MAX_COUNT)
            self.wings = nn.Linear(384, 3)
            self.axis = nn.Linear(384, 2)
            self.slots = nn.Linear(384, K * SLOT_F)

        def forward(self, x):
            h = self.fc(self.body(x))
            return {"family": self.family(h), "count_v": self.count_v(h), "count_i": self.count_i(h),
                    "wings": self.wings(h), "axis": self.axis(h),
                    "slots": self.slots(h).view(-1, K, SLOT_F)}

    return InverseNet()


def _to_float(x_uint8):
    import torch
    return torch.from_numpy(x_uint8.astype(np.float32) / 255.0)


@dataclass
class InverseResult:
    family: str
    family_probs: Dict[str, float]
    count: int                         # visible count (argmax)
    count_probs: np.ndarray            # over 1..16
    count_range: Tuple[int, int]       # 80% credible range
    count_intended: int
    wings: int
    axis: Tuple[float, float]          # rectified frame, unit, base -> cap
    slots: List[dict]                  # design frame, sorted by y
    confidence: float


class InversePour:
    """The trained inverse network (``weights/inverse_net.pt``)."""

    def __init__(self, path: Path = INV_PATH):
        import torch
        self._torch = torch
        state = torch.load(Path(path), map_location="cpu")
        state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
        self.net = build_net()
        self.net.load_state_dict(state)
        self.net.eval()

    def predict_input(self, x: np.ndarray) -> InverseResult:
        torch = self._torch
        with torch.no_grad():
            xt = _to_float(x)[None]
            # flip TTA: a mirrored cup is the same pour mirrored
            out = self.net(torch.cat([xt, torch.flip(xt, dims=[3])]))
        fam_p = (torch.softmax(out["family"], 1).mean(0)).numpy()
        cnt_p = (torch.softmax(out["count_v"], 1).mean(0)).numpy()
        cnt_i = (torch.softmax(out["count_i"], 1).mean(0)).numpy()
        wing_p = (torch.softmax(out["wings"], 1).mean(0)).numpy()
        ax = out["axis"].numpy()
        ax = ax[0] + np.array([-ax[1][0], ax[1][1]])        # un-mirror the flipped view's axis
        ax = ax / max(float(np.hypot(*ax)), 1e-6)
        sl = out["slots"][0].numpy()
        slots = []
        for r in sl:
            pres = 1.0 / (1.0 + math.exp(-float(r[0])))
            if pres < 0.5:
                continue
            slots.append({"p": round(pres, 3), "wiggle": bool(r[1] > 0.0), "x": float(r[2]),
                          "y0": float(r[3]), "y1": float(r[4]), "width": float(r[5])})
        slots.sort(key=lambda d: 0.5 * (d["y0"] + d["y1"]))
        fam = int(fam_p.argmax())
        c = int(cnt_p.argmax()) + 1
        cdf = np.cumsum(cnt_p)
        lo = int(np.searchsorted(cdf, 0.1)) + 1
        hi = int(np.searchsorted(cdf, 0.9)) + 1
        return InverseResult(ROUTE_FAMILIES[fam], {f: round(float(p), 3) for f, p in zip(ROUTE_FAMILIES, fam_p)},
                             c, cnt_p, (lo, max(hi, lo)), int(cnt_i.argmax()) + 1, int(wing_p.argmax()),
                             (float(ax[0]), float(ax[1])), slots, float(fam_p.max()))


_SHARED: Dict[str, Optional[InversePour]] = {}


def load_inverse(path: Path = INV_PATH) -> Optional[InversePour]:
    key = str(path)
    if key not in _SHARED:
        net = None
        try:
            if Path(path).exists():
                net = InversePour(path)
        except (ImportError, RuntimeError, OSError):
            net = None
        _SHARED[key] = net
    return _SHARED[key]


# ═══════════════════════════ training data prep ════════════════════════════
def prepare(root: Path = ROUTES_ROOT, seg_path: Optional[Path] = None, limit: Optional[int] = None) -> Path:
    """Run the segmenter on every route photo and store the rectified
    inputs (segmenter and exact-mask versions) with their rectifiers."""
    from latte_coach.model.segmenter import SEG_PATH, SEG_SIZE, Segmenter
    seg = Segmenter(seg_path or SEG_PATH)
    ids = sorted(p.stem for p in (root / "images").glob("*.jpg"))
    if limit:
        ids = ids[:limit]
    X_seg, A_seg, X_ex, A_ex, keep = [], [], [], [], []
    t0 = time.time()
    for n, i in enumerate(ids, 1):
        img = cv2.imread(str(root / "images" / f"{i}.jpg"))
        ex = cv2.imread(str(root / "masks" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        r1 = input_from_segmenter(img, seg)
        small = cv2.resize(img, (SEG_SIZE, SEG_SIZE), interpolation=cv2.INTER_AREA)
        r2 = input_from_label(small, cv2.resize(ex, (SEG_SIZE, SEG_SIZE), interpolation=cv2.INTER_NEAREST))
        if r1 is None or r2 is None:
            continue
        X_seg.append(r1[0]); A_seg.append(r1[1]); X_ex.append(r2[0]); A_ex.append(r2[1]); keep.append(i)
        if n % 500 == 0:
            print(f"  {n}/{len(ids)} photos segmented  {time.time() - t0:.0f}s", flush=True)
    out = root / "inverse_inputs.npz"
    np.savez_compressed(out, ids=np.array(keep), x_seg=np.stack(X_seg), a_seg=np.stack(A_seg),
                        x_ex=np.stack(X_ex), a_ex=np.stack(A_ex))
    print(f"{len(keep)} inputs -> {out}")
    return out


def load_inputs(root: Path = ROUTES_ROOT) -> Dict[str, np.ndarray]:
    """The prepared inputs as plain arrays (an NpzFile would decompress an
    array again on every access)."""
    with np.load(Path(root) / "inverse_inputs.npz") as z:
        return {k: z[k] for k in z.files}


def rect_axis(A: np.ndarray, axis: np.ndarray, photo_to_seg: float = 1.0) -> np.ndarray:
    v = A[:, :2] @ (np.asarray(axis, np.float64) * photo_to_seg)
    return (v / max(float(np.hypot(*v)), 1e-9)).astype(np.float32)


def _noise_input(x: np.ndarray, rng) -> np.ndarray:
    """Mask noise: erode/dilate the foam, a rim ring, stray blobs, grey
    dropout — the segmenter's typical errors on real photos."""
    x = x.copy()
    pf = x[1].astype(np.float32)
    if rng.uniform() < 0.3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        pf = cv2.dilate(pf, k) if rng.uniform() < 0.5 else cv2.erode(pf, k)
    if rng.uniform() < 0.25:                                  # rim read as foam
        ring = np.zeros_like(pf)
        r = int(DISC * IN)
        a0 = rng.uniform(0, 360)
        cv2.ellipse(ring, (IN // 2, IN // 2), (r - 2, r - 2), 0, a0, a0 + rng.uniform(40, 200), 255,
                    int(rng.integers(2, 5)))
        pf = np.maximum(pf, ring)
    if rng.uniform() < 0.2:                                   # stray blobs
        for _ in range(int(rng.integers(1, 4))):
            c = (int(rng.integers(IN)), int(rng.integers(IN)))
            cv2.circle(pf, c, int(rng.integers(2, 7)), 255, -1)
    x[1] = np.clip(pf, 0, 255).astype(np.uint8)
    if rng.uniform() < 0.3:
        x[2] = 0
    return x


def _rotate_sample(x, axis, ang):
    M = cv2.getRotationMatrix2D((IN / 2.0 - 0.5, IN / 2.0 - 0.5), ang, 1.0)
    x = np.stack([cv2.warpAffine(c, M, (IN, IN), flags=cv2.INTER_LINEAR) for c in x])
    v = M[:, :2] @ axis
    return x, (v / max(float(np.hypot(*v)), 1e-9)).astype(np.float32)


def split_ids(ids: Sequence[str], val_frac: float = 0.15) -> Tuple[set, set]:
    """Deterministic held-out split of route sample ids (by hash)."""
    import hashlib
    va = {i for i in ids if int(hashlib.md5(i.encode()).hexdigest(), 16) % 100 < int(val_frac * 100)}
    return set(ids) - va, va


def train(root: Path = ROUTES_ROOT, epochs: int = 14, batch: int = 64, out: Path = INV_PATH.with_name(
          "inverse_net_candidate.pt"), seed: int = 0, exact_frac: float = 0.3) -> dict:
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    z = load_inputs(root)
    ids = [str(i) for i in z["ids"]]
    labels = load_route_labels(root)
    tr_ids, va_ids = split_ids(ids)
    tr = [k for k, i in enumerate(ids) if i in tr_ids]
    va = [k for k, i in enumerate(ids) if i in va_ids]
    photo_to_seg = 1.0            # route photos are square: letterbox is a pure scale
    net = build_net()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * math.ceil(len(tr) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)
    classes = torch.arange(1, MAX_COUNT + 1, dtype=torch.float32)

    def soft(c):
        t = torch.exp(-0.5 * ((classes[None, :] - c[:, None].float()) / 0.75) ** 2)
        return t / t.sum(1, keepdim=True)

    def batch_of(idxs, train_mode):
        xs, fam, cv, ci, wg, ax, sl = [], [], [], [], [], [], []
        for k in idxs:
            i = ids[k]
            lab = labels[i]
            use_ex = train_mode and rng.uniform() < exact_frac
            x = z["x_ex"][k] if use_ex else z["x_seg"][k]
            A = z["a_ex"][k] if use_ex else z["a_seg"][k]
            a = rect_axis(A, lab.axis, photo_to_seg)
            s = lab.slots.copy()
            if train_mode:
                x = _noise_input(x, rng)
                if rng.uniform() < 0.5:                      # mirror: across flips sign
                    x = x[:, :, ::-1].copy()
                    a = np.array([-a[0], a[1]], np.float32)
                    s[:, 2] = -s[:, 2]
                    s = s[np.lexsort((s[:, 2], np.round(0.5 * (s[:, 3] + s[:, 4]), 1), -s[:, 0]))]
                x, a = _rotate_sample(x, a, rng.uniform(-180, 180))
            xs.append(x)
            fam.append(lab.family); cv.append(lab.count_visible); ci.append(lab.count_intended)
            wg.append(lab.wings); ax.append(a); sl.append(s)
        return (_to_float(np.stack(xs)), torch.tensor(fam), torch.tensor(cv), torch.tensor(ci),
                torch.tensor(wg), torch.from_numpy(np.stack(ax)), torch.from_numpy(np.stack(sl)))

    def loss_fn(o, fam, cv, ci, wg, ax, sl):
        l_f = F.cross_entropy(o["family"], fam, label_smoothing=0.05)
        l_cv = -(soft(cv) * F.log_softmax(o["count_v"], 1)).sum(1).mean()
        l_ci = -(soft(ci) * F.log_softmax(o["count_i"], 1)).sum(1).mean()
        l_w = F.cross_entropy(o["wings"], wg)
        has_axis = (fam != ROUTE_FAMILIES.index("Monk's Head")).float()
        pa = F.normalize(o["axis"], dim=1)
        l_a = ((1 - (pa * ax).sum(1)) * has_axis).sum() / has_axis.sum().clamp(min=1)
        pres = sl[:, :, 0]
        l_p = F.binary_cross_entropy_with_logits(o["slots"][:, :, 0], pres)
        l_k = F.binary_cross_entropy_with_logits(o["slots"][:, :, 1], sl[:, :, 1], weight=pres + 1e-3)
        reg = (o["slots"][:, :, 2:] - sl[:, :, 2:]).abs().sum(2)
        l_s = (reg * pres).sum() / pres.sum().clamp(min=1)
        return l_f + l_cv + 0.5 * l_ci + 0.5 * l_w + l_a + l_p + 0.3 * l_k + 2.0 * l_s

    best, hist = float("inf"), []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        order = rng.permutation(tr)
        tot, nb = 0.0, 0
        for j in range(0, len(order), batch):
            b = batch_of(order[j:j + batch], True)
            loss = loss_fn(net(b[0]), *b[1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        net.eval()
        vl, vn, correct, cexact = 0.0, 0, 0, 0
        with torch.no_grad():
            for j in range(0, len(va), 256):
                b = batch_of(va[j:j + 256], False)
                o = net(b[0])
                vl += loss_fn(o, *b[1:]).item() * len(b[1])
                vn += len(b[1])
                correct += int((o["family"].argmax(1) == b[1]).sum())
                cexact += int((o["count_v"].argmax(1) + 1 == b[2]).sum())
        rec = {"epoch": ep + 1, "train_loss": tot / nb, "val_loss": vl / vn, "val_family_acc": correct / vn,
               "val_count_exact": cexact / vn, "sec": time.time() - t0}
        hist.append(rec)
        mark = ""
        if rec["val_loss"] < best:
            best = rec["val_loss"]
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, out)
            mark = "  * saved"
        print(f"epoch {ep + 1}/{epochs}: train {rec['train_loss']:.3f}  val {rec['val_loss']:.3f}  "
              f"family {rec['val_family_acc']:.1%}  count exact {rec['val_count_exact']:.1%}  "
              f"{rec['sec']:.0f}s{mark}", flush=True)
    return {"best_val_loss": best, "history": hist, "out": str(out)}


def main():
    ap = argparse.ArgumentParser(description="Train the mask-space inverse-pour network.")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--root", default=str(ROUTES_ROOT))
    ap.add_argument("--seg", default=None)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(INV_PATH.with_name("inverse_net_candidate.pt")))
    args = ap.parse_args()
    if args.prepare:
        prepare(Path(args.root), Path(args.seg) if args.seg else None, args.limit)
    if args.train:
        train(Path(args.root), args.epochs, out=Path(args.out))


if __name__ == "__main__":
    main()
