"""
inference.py — the trained-model predictors.

``LearnedCoach`` (pure NN) and ``HybridCoach`` (CV metrics + NN pattern/
rating) share ``LatteArtCoach``'s result contract, so the app can swap
engines freely. ``MODEL_AVAILABLE`` is True only when torch and a trained
checkpoint are both present.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from latte_coach.model.dataset import (
    ELEMENTS_SCALE, EXTRA_COLUMNS, LABELS, SCORE_COLUMNS,
)
from latte_coach.model.train import (
    CHECKPOINT_PATH, IMAGE_SIZE, load_checkpoint_model,
)

# Result keys the physics-aware head adds (absent with the 9-output checkpoint).
PHYSICS_KEYS = tuple(EXTRA_COLUMNS)
# ... and their real-photo reading (latte_coach.model.calibration): the
# element count recalibrated on hand-labelled real pours, the range real
# counts spread over, whether the recalibration beat a constant guess, and
# the unit (tier / leaf row / wing leaf row).
CALIBRATED_KEYS = ("elements_calibrated", "count_range", "count_reliable", "count_unit")


def _deps_present() -> bool:
    """torch and torchvision are installed — checked without importing
    them (a torch import is seconds on a cold cloud box, and this runs at
    import time); a broken install still fails loudly in ``LearnedCoach``."""
    from importlib.util import find_spec
    try:
        return find_spec("torch") is not None and find_spec("torchvision") is not None
    except (ImportError, ValueError):
        return False


MODEL_AVAILABLE = _deps_present() and CHECKPOINT_PATH.exists()


class LearnedCoach:
    """Loads the trained checkpoint and predicts scores from an image."""

    def __init__(self, checkpoint: Path = CHECKPOINT_PATH):
        if not _deps_present():
            raise RuntimeError("torch/torchvision not installed.")
        if not Path(checkpoint).exists():
            raise FileNotFoundError(
                f"No checkpoint at {checkpoint}. Train one with "
                "`python -m latte_coach.model.train` first."
            )
        import torch
        from torchvision import transforms
        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # the head is sized from the checkpoint itself: the shipped 9-output
        # weights and the 11-output physics-aware ones both load
        self.model = load_checkpoint_model(checkpoint, self.device)
        self.n_reg = int(self.model.n_reg)
        self.has_physics = self.n_reg >= len(SCORE_COLUMNS) + 1 + len(EXTRA_COLUMNS)
        self._tf = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _preprocess(self, image_bgr: np.ndarray):
        import cv2
        from PIL import Image
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return self._tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)

    def analyze_photo_direct(self, image_bgr: np.ndarray) -> Dict:
        torch = self._torch
        with torch.no_grad():
            logits, preds = self.model(self._preprocess(image_bgr))
        probs = torch.softmax(logits, dim=1).squeeze(0)
        top = torch.topk(probs, k=2)
        label = LABELS[int(top.indices[0])]
        raw = preds.squeeze(0).tolist()
        scores = [round(float(v) * 100.0, 1) for v in raw[:len(SCORE_COLUMNS)]]
        # Map SCORE_COLUMNS -> the public result keys used everywhere else.
        col_to_key = {
            "contrast": "contrast_score", "definition": "definition",
            "symmetry": "symmetry", "centering": "centering",
            "coverage": "surface_coverage", "texture": "texture",
            "sheen": "sheen", "crema": "crema_quality",
        }
        out = {col_to_key[c]: s for c, s in zip(SCORE_COLUMNS, scores)}
        # Next regression output = predicted human self-rating (1-10 scale).
        out["predicted_rating"] = round(float(raw[len(SCORE_COLUMNS)]) * 10.0, 1)
        if self.has_physics:
            # physics head: how many distinct elements the pour holds and how
            # cleanly the flow was cut between them (0-1)
            base = len(SCORE_COLUMNS) + 1
            extras = dict(zip(EXTRA_COLUMNS, raw[base:base + len(EXTRA_COLUMNS)]))
            out["elements"] = round(float(extras["elements"]) * ELEMENTS_SCALE, 1)
            out["cut_quality"] = round(float(extras["cut_quality"]), 3)
            from latte_coach.model.calibration import calibrate_elements
            cal = calibrate_elements(label, out["elements"])
            if cal is not None:
                out["elements_calibrated"] = cal["count"]
                out["count_range"] = cal["range"]
                out["count_reliable"] = cal["reliable"]
                out["count_unit"] = cal["unit"]
        out["pattern_confidence"] = round(float(top.values[0]), 3)
        out["pattern_top2"] = [
            (LABELS[int(i)], round(float(p), 3))
            for p, i in zip(top.values.tolist(), top.indices.tolist())
        ]
        # Weighted overall via the same WEIGHTS the CV engine uses.
        from latte_coach.coach import LatteArtCoach
        out["overall"] = round(sum(
            out["contrast_score" if k == "contrast" else k] * weight
            for k, weight in LatteArtCoach.WEIGHTS.items()
        ), 1)
        out["pattern_identified"] = label
        return out


class HybridCoach:
    """
    Best of both engines. The CV grader's metric scores are exact measurements
    when it can find the cup, so they win; the neural net contributes what the
    CV engine can't do — pattern recognition and a predicted human rating.
    When the CV engine can't detect a cup rim, the NN's estimated scores are
    used instead (blurry shots still get a retake request, not a guess).
    """

    def __init__(self, checkpoint: Path = CHECKPOINT_PATH):
        from latte_coach.coach import LatteArtCoach
        self.cv = LatteArtCoach()
        self.nn = LearnedCoach(checkpoint)

    def segment(self, image_bgr: np.ndarray):
        """The CV engine's ``Segmentation`` of a photo (see
        ``LatteArtCoach.segment``) so callers can grade and reverse-engineer
        from one pass."""
        return self.cv.segment(image_bgr)

    def analyze_photo_direct(self, image_bgr: np.ndarray, segmentation=None) -> Dict:
        cv_result = (self.cv.analyze_photo_direct(image_bgr, segmentation)
                     if segmentation is not None
                     else self.cv.analyze_photo_direct(image_bgr))
        if "error" in cv_result and cv_result.get("retake"):
            return cv_result
        nn_result = self.nn.analyze_photo_direct(image_bgr)
        if "error" in cv_result:
            nn_result["engine_note"] = (
                "The cup rim couldn't be measured directly — these scores are "
                "the neural net's estimate.")
            return nn_result
        cv_result["pattern_identified"] = nn_result["pattern_identified"]
        cv_result["predicted_rating"] = nn_result["predicted_rating"]
        cv_result["pattern_confidence"] = nn_result["pattern_confidence"]
        cv_result["pattern_top2"] = nn_result["pattern_top2"]
        for key in PHYSICS_KEYS + CALIBRATED_KEYS:   # element count, cut quality
            if key in nn_result:
                cv_result[key] = nn_result[key]
        return cv_result


_SHARED: Dict[str, Optional[HybridCoach]] = {}


def load_coach(checkpoint: Path = CHECKPOINT_PATH) -> Optional[HybridCoach]:
    """The process-wide HybridCoach for ``checkpoint`` (loaded once — the
    checkpoint is 16 MB and every tab, the video coach's final-frame read
    and the route composer all want the same engine), or None when the
    model isn't available yet."""
    key = str(checkpoint)
    if key not in _SHARED:
        coach = None
        if _deps_present() and Path(checkpoint).exists():
            try:
                coach = HybridCoach(checkpoint)
            except (ImportError, RuntimeError, FileNotFoundError, OSError):
                coach = None
        _SHARED[key] = coach
    return _SHARED[key]
