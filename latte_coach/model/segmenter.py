"""
segmenter.py — the learned cup / crema / foam segmenter (``FoamSeg``).

Everything the grader and the reverse-engineer measure sits on one mask,
and the CV mask (Hough circle + Otsu) is structurally wrong on about half of
real photos: the white rim and the saucer read as foam, the circle locks
onto the saucer. This network replaces that mask where it is available.

Model: EfficientNet-B0 ``features[:8]`` (the encoder, initialised from the
shipped LatteNet's backbone) + a light FPN decoder (lateral 1x1 convs from
strides 4/8/16/32 to 48 channels, summed top-down, one 3x3 conv + BN + ReLU)
-> 3 logits per pixel: 0 = not the liquid surface (table, saucer, rim,
hands), 1 = crema, 2 = foam. A SEPARATE model and weights file
(``weights/foam_seg.pt``, fp16 on disk): training it inside LatteNet would
move the classifier's features, which the judges ruled out.

Input: the photo letterboxed to a square (black bars) at ``SEG_SIZE``;
optional horizontal-flip test-time augmentation. Output (``SegResult``):
the 3-class label at the photo's own size, the cup (largest liquid
component, holes filled) and its fitted ellipse, the foam inside it, a
confidence (mean max-probability over the cup) and a
``to_segmentation()`` that hands the grader a ``coach.Segmentation`` built
from the learned masks.

Train (``--data`` from ``python -m latte_coach.model.segdata``):

    OMP_NUM_THREADS=8 python -m latte_coach.model.segmenter --train \\
        --data data/seg_synth --epochs 6 --out latte_coach/model/weights/foam_seg_candidate.pt

Evaluate against the 30 hand-drawn real masks (the metric of record) and
the CV grader:  ``python -m latte_coach.model.segmenter --eval <weights>``.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

SEG_SIZE = 192
SEG_PATH = Path(__file__).resolve().parent / "weights" / "foam_seg.pt"
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_TAPS = {2: 24, 3: 40, 5: 112, 7: 320}


def build_model(init_from: Optional[Path] = None):
    """B0 features[:8] + FPN decoder, 3 classes. ``init_from`` copies the
    encoder from a LatteNet checkpoint (the shipped latte_net.pt)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models

    feats = models.efficientnet_b0(weights=None).features[:8]

    class FoamSeg(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = feats
            self.lat = nn.ModuleDict({str(k): nn.Conv2d(c, 48, 1) for k, c in _TAPS.items()})
            self.smooth = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1), nn.BatchNorm2d(48),
                                        nn.ReLU(inplace=True), nn.Conv2d(48, 3, 1))

        def forward(self, x):
            outs = {}
            h = x
            for i, layer in enumerate(self.f):
                h = layer(h)
                if i in _TAPS:
                    outs[i] = h
            y = self.lat["7"](outs[7])
            for k in (5, 3, 2):
                lat = self.lat[str(k)](outs[k])
                y = F.interpolate(y, size=lat.shape[-2:], mode="bilinear", align_corners=False) + lat
            y = self.smooth(y)
            return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)

    model = FoamSeg()
    if init_from is not None and Path(init_from).exists():
        state = torch.load(Path(init_from), map_location="cpu")
        enc = {k[len("backbone.features."):]: v for k, v in state.items()
               if k.startswith("backbone.features.")}
        own = model.f.state_dict()
        own.update({k: v for k, v in enc.items() if k in own and own[k].shape == v.shape})
        model.f.load_state_dict(own)
    return model


def letterbox(image_bgr: np.ndarray, size: int = SEG_SIZE) -> Tuple[np.ndarray, Tuple[float, int, int]]:
    """Pad to a square with black and resize: (square image, (scale, x0, y0))
    where original = (square - offset) / scale."""
    h, w = image_bgr.shape[:2]
    s = max(h, w)
    x0, y0 = (s - w) // 2, (s - h) // 2
    sq = np.zeros((s, s, 3), np.uint8)
    sq[y0:y0 + h, x0:x0 + w] = image_bgr
    out = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA if s > size else cv2.INTER_LINEAR)
    return out, (size / s, x0, y0)


def to_tensor(img_bgr: np.ndarray):
    import torch
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - _MEAN) / _STD).transpose(2, 0, 1).copy())


@dataclass
class SegResult:
    """The learned segmentation of one photo (photo-sized arrays)."""
    label: np.ndarray                    # 0 outside / 1 crema / 2 foam
    ok: bool
    cup_center: Optional[Tuple[int, int]] = None
    cup_radius: int = 0                  # equal-area radius of the liquid
    ellipse: Optional[tuple] = None      # cv2.fitEllipse of the liquid
    confidence: float = 0.0              # mean max-probability over the cup
    coverage: float = 0.0                # foam / liquid
    error: Optional[str] = None

    @property
    def cup_mask(self) -> np.ndarray:
        return ((self.label >= 1) * 255).astype(np.uint8)

    @property
    def foam_mask(self) -> np.ndarray:
        return ((self.label == 2) * 255).astype(np.uint8)

    def to_segmentation(self, image_bgr: np.ndarray, target_width: int = 800):
        """A ``coach.Segmentation`` on the learned masks, at the grader's
        working width, so every CV metric can run on them."""
        from latte_coach.coach import Segmentation
        from latte_coach.cvkit import sharpness
        h, w = image_bgr.shape[:2]
        scale = target_width / w
        size = (target_width, int(h * scale))
        resized = cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        seg = Segmentation(image=resized, gray=gray, focus=sharpness(gray))
        if not self.ok:
            seg.error = self.error or "No cup found by the learned segmenter."
            return seg
        lab = cv2.resize(self.label, size, interpolation=cv2.INTER_NEAREST)
        seg.cup_mask = ((lab >= 1) * 255).astype(np.uint8)
        seg.foam_mask = ((lab == 2) * 255).astype(np.uint8)
        seg.cup_center = (int(round(self.cup_center[0] * scale)), int(round(self.cup_center[1] * scale)))
        seg.cup_radius = max(1, int(round(self.cup_radius * scale)))
        seg.lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        seg.l_channel = seg.lab[:, :, 0]
        return seg


def clean_label(lab: np.ndarray, conf: Optional[np.ndarray] = None) -> Tuple[np.ndarray, dict]:
    """Keep the largest liquid component, fill its holes (as crema unless
    the network called them foam), and drop foam outside it."""
    cup = (lab >= 1).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cup, connectivity=4)
    if n < 2:
        return np.zeros_like(lab), {}
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    comp = (cc == k).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    out = np.zeros_like(lab)
    out[filled > 0] = 1
    out[(filled > 0) & (lab == 2)] = 2
    info = {"contour": max(cnts, key=cv2.contourArea)}
    return out, info


class Segmenter:
    """Loads ``foam_seg.pt`` once; ``segment`` / ``label`` a photo."""

    def __init__(self, path: Path = SEG_PATH, threads: Optional[int] = None):
        import torch
        self._torch = torch
        if threads:
            torch.set_num_threads(int(threads))
        state = torch.load(Path(path), map_location="cpu")
        state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
        self.model = build_model()
        self.model.load_state_dict(state)
        self.model.eval()
        self.size = SEG_SIZE
        # the last few forward passes, keyed by the letterboxed input: the
        # Analyze tab's latte gate and the reverse-engineer read the same
        # photo, and must not pay for the network twice
        self._memo: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._memo_lock = threading.Lock()

    _MEMO_SIZE = 4

    def probs(self, image_bgr: np.ndarray, tta: bool = True):
        """(3, S, S) class probabilities of the letterboxed photo, and the
        letterbox transform (a fresh copy; repeated calls on the same photo
        are served from a small memo)."""
        torch = self._torch
        sq, tf = letterbox(image_bgr, self.size)
        key = (bool(tta), tuple(image_bgr.shape),
               hashlib.blake2b(sq.tobytes(), digest_size=16).digest())
        with self._memo_lock:
            hit = self._memo.get(key)
            if hit is not None:
                self._memo.move_to_end(key)
                return hit[0].copy(), hit[1]
        x = to_tensor(sq)[None]
        with torch.no_grad():
            if tta:
                x = torch.cat([x, torch.flip(x, dims=[3])])
                logit = self.model(x)
                p = torch.softmax(logit, 1)
                p = 0.5 * (p[0] + torch.flip(p[1], dims=[2]))
            else:
                p = torch.softmax(self.model(x), 1)[0]
        out = p.numpy()
        with self._memo_lock:
            self._memo[key] = (out, tf)
            while len(self._memo) > self._MEMO_SIZE:
                self._memo.popitem(last=False)
        return out.copy(), tf

    def label(self, image_bgr: np.ndarray, tta: bool = True, clean: bool = True) -> np.ndarray:
        return self.segment(image_bgr, tta, clean).label

    def segment(self, image_bgr: np.ndarray, tta: bool = True, clean: bool = True) -> SegResult:
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return SegResult(np.zeros((1, 1), np.uint8), False, error="Invalid image")
        h, w = image_bgr.shape[:2]
        if min(h, w) < 32:
            return SegResult(np.zeros((max(h, 1), max(w, 1)), np.uint8), False, error="Invalid image")
        p, (scale, x0, y0) = self.probs(image_bgr, tta)
        lab_s = p.argmax(0).astype(np.uint8)
        conf_s = p.max(0)
        if clean:
            lab_s, _ = clean_label(lab_s)
        # back to the photo frame: undo the letterbox
        s = int(round(self.size / scale))
        big = cv2.resize(lab_s, (s, s), interpolation=cv2.INTER_NEAREST)
        lab = big[y0:y0 + h, x0:x0 + w]
        if lab.shape != (h, w):
            lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
        cup = (lab >= 1).astype(np.uint8)
        area = int(cup.sum())
        if area < 0.01 * h * w:
            return SegResult(lab, False, error="No cup found by the learned segmenter.")
        m = cv2.moments(cup)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        cnts, _ = cv2.findContours(cup, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        ell = cv2.fitEllipse(c) if len(c) >= 5 else None
        conf = float(conf_s[lab_s >= 1].mean()) if (lab_s >= 1).any() else 0.0
        return SegResult(lab, True, (int(round(cx)), int(round(cy))),
                         int(round(math.sqrt(area / math.pi))), ell, conf,
                         float((lab == 2).sum() / max(area, 1)))


_SHARED: Dict[str, Optional[Segmenter]] = {}


def load_segmenter(path: Path = SEG_PATH) -> Optional[Segmenter]:
    """The process-wide segmenter, or None without torch / weights. The
    Streamlit app should wrap this in ``st.cache_resource``."""
    key = str(path)
    if key not in _SHARED:
        seg = None
        try:
            if Path(path).exists():
                seg = Segmenter(path)
        except (ImportError, RuntimeError, OSError):
            seg = None
        _SHARED[key] = seg
    return _SHARED[key]


# ═══════════════════════════════ training ═════════════════════════════════
def _augment(img, lab, rng, size):
    if rng.uniform() < 0.5:
        img, lab = img[:, ::-1], lab[:, ::-1]
    k = int(rng.integers(4))
    img, lab = np.rot90(img, k), np.rot90(lab, k)
    s = img.shape[0]
    c = int(s * rng.uniform(0.85, 1.0))
    x0, y0 = int(rng.integers(0, s - c + 1)), int(rng.integers(0, s - c + 1))
    img = np.ascontiguousarray(img[y0:y0 + c, x0:x0 + c])
    lab = np.ascontiguousarray(lab[y0:y0 + c, x0:x0 + c])
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.resize(lab, (size, size), interpolation=cv2.INTER_NEAREST)
    f = img.astype(np.float32)
    f = f * rng.uniform(0.9, 1.1, 3)[None, None, :] + rng.uniform(-12, 12)
    return np.clip(f, 0, 255).astype(np.uint8), lab


def train(data: Path, epochs: int = 6, batch: int = 16, out: Path = SEG_PATH.with_name("foam_seg_candidate.pt"),
          init_from: Path = Path("latte_coach/model/weights/latte_net.pt"), size: int = SEG_SIZE,
          seed: int = 0, limit: Optional[int] = None, log_every: int = 50) -> dict:
    """Train on composite scenes (``images/*.jpg`` + ``masks/*.png``); keep
    the best checkpoint by held-out foam IoU on 10% of the scenes."""
    import torch
    import torch.nn.functional as F
    data = Path(data)
    ids = sorted(p.stem for p in (data / "masks").glob("*.png"))
    if limit:
        ids = ids[:limit]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_val = max(8, len(ids) // 10)
    va = [ids[i] for i in perm[:n_val]]
    tr = [ids[i] for i in perm[n_val:]]
    load = lambda i: (cv2.imread(str(data / "images" / f"{i}.jpg")),                       # noqa: E731
                      cv2.imread(str(data / "masks" / f"{i}.png"), cv2.IMREAD_GRAYSCALE))
    cache = {i: load(i) for i in ids}
    model = build_model(init_from)
    enc = list(model.f.parameters())
    dec = [p for n, p in model.named_parameters() if not n.startswith("f.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": 3e-4}, {"params": dec, "lr": 2e-3}], weight_decay=1e-4)
    steps = epochs * math.ceil(len(tr) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[6e-4, 3e-3], total_steps=steps,
                                                pct_start=0.1)
    w = torch.tensor([1.0, 1.0, 1.6])
    best, hist = -1.0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(tr))
        tot, nb = 0.0, 0
        for j in range(0, len(order), batch):
            xb, yb = [], []
            for k in order[j:j + batch]:
                im, lb = cache[tr[k]]
                im, lb = _augment(im, lb, rng, size)
                xb.append(to_tensor(im))
                yb.append(torch.from_numpy(lb.astype(np.int64)))
            x, y = torch.stack(xb), torch.stack(yb)
            logits = model(x)
            loss = F.cross_entropy(logits, y, weight=w)
            # soft dice on the foam class sharpens thin seams and stems
            pf = torch.softmax(logits, 1)[:, 2]
            tf_ = (y == 2).float()
            dice = 1 - (2 * (pf * tf_).sum() + 1) / (pf.sum() + tf_.sum() + 1)
            loss = loss + 0.5 * dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
            if nb % log_every == 0:
                print(f"  ep {ep + 1} batch {nb}: loss {tot / nb:.3f}  {time.time() - t0:.0f}s", flush=True)
        model.eval()
        ious = []
        with torch.no_grad():
            for i in va:
                im, lb = cache[i]
                x = to_tensor(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA))[None]
                p = model(x).argmax(1)[0].numpy()
                g = cv2.resize(lb, (size, size), interpolation=cv2.INTER_NEAREST)
                a, b = p == 2, g == 2
                ious.append(np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1))
        miou = float(np.mean(ious))
        rec = {"epoch": ep + 1, "loss": tot / max(nb, 1), "val_foam_iou": miou, "sec": time.time() - t0}
        hist.append(rec)
        mark = ""
        if miou > best:
            best = miou
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, out)
            mark = "  * saved"
        print(f"epoch {ep + 1}/{epochs}: loss {rec['loss']:.3f}  held-out synthetic foam IoU {miou:.3f}  "
              f"{rec['sec']:.0f}s{mark}", flush=True)
    return {"best_val_foam_iou": best, "history": hist, "out": str(out)}


def evaluate_real(path: Path, tta: bool = True) -> dict:
    """Learned vs CV mask on the hand-drawn real masks (metric of record),
    plus the per-photo latency."""
    from latte_coach.model.benchmark import cv_label, load_real_masks, mask_table
    seg = Segmenter(path)
    masks = load_real_masks()
    t0 = time.perf_counter()
    learned = mask_table(lambda im: seg.label(im, tta=tta), masks)
    per = (time.perf_counter() - t0) / max(len(masks), 1)
    cv = mask_table(cv_label, masks)
    return {"learned": learned, "cv": cv, "sec_per_photo": per}


def main():
    ap = argparse.ArgumentParser(description="Train / evaluate the learned foam segmenter.")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", default=None, help="weights to evaluate on the real hand masks")
    ap.add_argument("--data", default="data/seg_synth")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=SEG_SIZE)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(SEG_PATH.with_name("foam_seg_candidate.pt")))
    ap.add_argument("--init", default="latte_coach/model/weights/latte_net.pt")
    args = ap.parse_args()
    if args.train:
        res = train(Path(args.data), args.epochs, args.batch, Path(args.out), Path(args.init),
                    args.size, limit=args.limit)
        print(res["best_val_foam_iou"])
        args.eval = args.eval or args.out
    if args.eval:
        r = evaluate_real(Path(args.eval))
        for name in ("cv", "learned"):
            t = r[name]
            print(f"{name:8s} on {t['n']} hand masks: cup IoU {t['cup']:.3f}  foam IoU {t['foam']:.3f}  "
                  f"mean {t['mean']:.3f}")
        print(f"learned segmenter: {r['sec_per_photo'] * 1000:.0f} ms/photo (TTA, this machine)")


if __name__ == "__main__":
    main()
