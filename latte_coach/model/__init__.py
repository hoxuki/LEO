"""
latte_coach.model — the standalone NN path.

A trained network that takes a latte-art photo and predicts pattern label,
metric scores, and a human rating directly — no API round-trip. The baseline
checkpoint was bootstrapped from public MIT-licensed latte-art datasets (see
DATA_SOURCES.md) weak-labelled by the CV engine; it improves as users log
rated pours via the app's "Save Pour" button and the model is retrained.

Modules
-------
dataset    — load/validate the collected pour dataset into tensors.
train      — transfer-learning training loop (EfficientNet-B0 backbone).
inference  — ``LearnedCoach`` (pure NN) and ``HybridCoach`` (CV metrics +
             NN pattern/rating), same scores dict contract as ``LatteArtCoach``.
bootstrap  — weak-label image folders with the CV engine to build a dataset.
segmenter  — the learned cup / crema / foam segmenter (``weights/foam_seg.pt``).
seam_sim   — the pour model with element identity (crema seams, visible tiers).
segdata    — composite scenes that train the segmenter.
inverse    — the mask-space inverse-pour network (``weights/inverse_net.pt``).
calibration — v3's physics outputs made honest on real photos.
benchmark  — the hand-labelled real benchmark and its metrics.
"""
# Lazy exports (PEP 562): ``import latte_coach.model.dataset`` — which the
# journal, the store and gamify do at app start — must not pull in the
# inference module (and with it the model code) before the first paint.
_LAZY = ("HybridCoach", "LearnedCoach", "MODEL_AVAILABLE", "load_coach")
__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        from latte_coach.model import inference
        return getattr(inference, name)
    raise AttributeError(f"module 'latte_coach.model' has no attribute {name!r}")
