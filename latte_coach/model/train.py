"""
train.py — transfer-learning loop (EfficientNet-B0).

Two heads: pattern classification over LABELS, and regression over the
metric scores, the barista's own rating and the physics labels the pour
simulator supplies (``EXTRA_COLUMNS``: elements, cut_quality). Rows from
older datasets carry NaN for the physics targets, so the regression loss is
masked per element — every row trains the outputs it has labels for and no
others. The backbone stays frozen for ``--freeze-epochs``, then fine-tunes
at lr/10; the best-validation checkpoint is kept. Exits cleanly without
torch or data.

Run:  python -m latte_coach.model.train --epochs 20 --data data/pours
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from latte_coach.model.dataset import (
    EXTRA_COLUMNS, LABELS, SCORE_COLUMNS, load_manifest, split,
)

IMAGE_SIZE = 224
# Regression targets = the metric columns + the user's own 1-10 rating (0-1)
# + the physics labels (0-1, NaN when a row lacks them).
NUM_REG_OUTPUTS = len(SCORE_COLUMNS) + 1 + len(EXTRA_COLUMNS)
CHECKPOINT_PATH = Path("latte_coach/model/weights/latte_net.pt")


def _build_model(n_reg: int = NUM_REG_OUTPUTS, pretrained: bool = True):
    """EfficientNet-B0 backbone with classification + regression heads.
    ``n_reg`` is the regression head's width: 11 for a model trained with
    the physics labels, 9 for the shipped pre-physics checkpoint.
    ``pretrained`` fetches torchvision's ImageNet weights (a 21 MB download
    on a fresh machine) — wanted for a cold-start training run, pointless
    when a checkpoint is about to overwrite every tensor anyway."""
    import torch.nn as nn
    from torchvision import models

    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    backbone = models.efficientnet_b0(weights=weights)
    in_features = backbone.classifier[1].in_features
    backbone.classifier = nn.Identity()

    class LatteNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.cls_head = nn.Linear(in_features, len(LABELS))
            self.reg_head = nn.Sequential(
                nn.Linear(in_features, n_reg), nn.Sigmoid()
            )
            self.n_reg = n_reg

        def forward(self, x):
            feats = self.backbone(x)
            return self.cls_head(feats), self.reg_head(feats)

    return LatteNet()


def checkpoint_reg_outputs(state_dict) -> int:
    """How wide the regression head of a saved state dict is."""
    weight = state_dict.get("reg_head.0.weight")
    return int(weight.shape[0]) if weight is not None else NUM_REG_OUTPUTS


def load_checkpoint_model(checkpoint: Path, device: str = "cpu"):
    """Build the model whose head matches ``checkpoint`` and load it (eval
    mode). Works for the shipped 9-output checkpoint and the 11-output
    physics-aware one alike."""
    import torch
    state = torch.load(Path(checkpoint), map_location=device)
    # no ImageNet download: the checkpoint holds every parameter and
    # BatchNorm buffer, and load_state_dict is strict
    model = _build_model(checkpoint_reg_outputs(state), pretrained=False).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def _transforms(train: bool):
    from torchvision import transforms

    normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
    if not train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(), normalize,
        ])
    # Augmentations must preserve the scores: horizontal flips and small
    # rotations keep symmetry/centering/contrast meaningful; mild colour
    # jitter simulates lighting, which the metrics are meant to survive.
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8, fill=0),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(), normalize,
    ])


def _build_dataset(samples, train: bool):
    import torch
    from torch.utils.data import Dataset
    from PIL import Image

    tf = _transforms(train)

    class PourDataset(Dataset):
        def __len__(self):
            return len(samples)

        def __getitem__(self, i):
            s = samples[i]
            img = tf(Image.open(s.image_path).convert("RGB"))
            targets = torch.tensor([*s.scores, s.rating, *s.extras],
                                   dtype=torch.float32)
            return img, s.label_idx, targets

    return PourDataset()


def masked_reg_loss(preds, targets):
    """Smooth-L1 over the target entries that exist: a NaN target (a row
    from a dataset without that label, e.g. the physics columns of a real
    pour) contributes nothing to the loss or the gradient. ``targets`` may
    carry more columns than the model predicts (an old 9-output model
    scored against 11-column rows): the surplus is ignored."""
    import torch
    import torch.nn.functional as F
    targets = targets[:, :preds.shape[1]]
    known = ~torch.isnan(targets)
    safe = torch.where(known, targets, preds.detach())      # zero loss, no NaN
    per = F.smooth_l1_loss(preds, safe, reduction="none")
    per = torch.where(known, per, torch.zeros_like(per))
    return per.sum() / known.sum().clamp(min=1)


def _masked_abs_error(preds, targets):
    """(sum of |error| over known entries, number of known entries)."""
    import torch
    targets = targets[:, :preds.shape[1]]
    known = ~torch.isnan(targets)
    safe = torch.where(known, targets, preds)
    err = torch.where(known, (preds - safe).abs(), torch.zeros_like(preds))
    return float(err.sum().item()), int(known.sum().item())


def _evaluate(model, loader, device, cls_loss, reg_loss=masked_reg_loss):
    """Mean loss per batch, pattern accuracy and the regression MAE over the
    target entries that exist (NaN targets are skipped)."""
    import torch

    model.eval()
    total, correct, n, err_sum, err_n = 0.0, 0, 0, 0.0, 0
    with torch.no_grad():
        for img, label, targets in loader:
            img, label, targets = img.to(device), label.to(device), targets.to(device)
            logits, preds = model(img)
            total += (cls_loss(logits, label) + reg_loss(preds, targets)).item()
            correct += int((logits.argmax(dim=1) == label).sum().item())
            e, k = _masked_abs_error(preds, targets)
            err_sum += e
            err_n += k
            n += len(img)
    return total / max(len(loader), 1), correct / max(n, 1), err_sum / max(err_n, 1)


def _set_backbone_trainable(model, trainable: bool):
    for p in model.backbone.parameters():
        p.requires_grad = trainable


def _split_pooled(samples, per_root, pool_split: Optional[int]):
    """train/val lists for ``pool_split`` (see ``train``): None or a count
    covering every root pools everything (the plain ``split``)."""
    if pool_split is None or pool_split <= 0 or pool_split >= len(per_root):
        return split(samples)
    first = [s for found in per_root[:pool_split] for s in found]
    train_s, val_s = split(first)
    for found in per_root[pool_split:]:
        t, v = split(found)
        train_s, val_s = train_s + t, val_s + v
    return train_s, val_s


def warm_start(model, state) -> "tuple[int, tuple | None]":
    """Copy every tensor of ``state`` that fits ``model``; a regression head
    whose width differs keeps the leading rows it has (the old outputs) and
    leaves the rest at their fresh initialisation. Returns (tensors copied,
    (old width, new width) when the head grew, else None)."""
    own = model.state_dict()
    copied, grown = 0, None
    for name, tensor in state.items():
        if name not in own:
            continue
        target = own[name]
        if tuple(tensor.shape) == tuple(target.shape):
            target.copy_(tensor)
            copied += 1
        elif name.startswith("reg_head.0.") and tensor.shape[0] < target.shape[0]                 and tuple(tensor.shape[1:]) == tuple(target.shape[1:]):
            target[:tensor.shape[0]].copy_(tensor)
            copied += 1
            grown = (int(tensor.shape[0]), int(target.shape[0]))
    model.load_state_dict(own)
    return copied, grown


def train(data_root, epochs: int, batch_size: int, lr: float,
          freeze_epochs: int = 3,
          checkpoint_path: Path = CHECKPOINT_PATH,
          limit: Optional[int] = None,
          repeat: Optional[List[int]] = None,
          pool_split: Optional[int] = None,
          init: Optional[Path] = None) -> "float | None":
    """Train and save the best-validation checkpoint to ``checkpoint_path``.
    ``data_root`` is one dataset root or a list of roots (e.g. the real
    bootstrapped pours plus the synthetic sets) — samples are pooled;
    ``limit`` caps the samples taken from each root (smoke tests);
    ``repeat`` (one integer per root) oversamples a root's TRAINING rows
    that many times — e.g. ``[3, 1, 1]`` shows the few hundred real pours
    three times per epoch so two thousand simulated ones don't drown
    them. The validation split is never repeated, so the numbers stay
    comparable across runs. ``pool_split`` keeps an earlier model's
    validation set intact when new roots are added: the first
    ``pool_split`` roots are pooled and split exactly as before, every
    later root is split on its own, and the parts are pooled — so a model
    trained on the first roots and one trained on all of them are scored
    on the same held-out images (default: pool everything, the old
    behaviour). ``init`` warm-starts from a checkpoint (the shipped
    weights, say): every tensor that fits is copied, and a regression
    head that grew (9 -> 11 outputs) keeps its trained rows and starts
    the new ones fresh. Returns the best validation loss (None if training
    couldn't run)."""
    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError:
        print("PyTorch not installed. `pip install torch torchvision` to train.")
        return None

    roots = ([Path(data_root)] if isinstance(data_root, (str, Path))
             else [Path(r) for r in data_root])
    repeats = list(repeat or [])
    if repeats and len(repeats) != len(roots):
        raise ValueError(f"--repeat needs one integer per data root "
                         f"({len(roots)} roots, {len(repeats)} given)")
    samples = []
    per_root: List[list] = []
    weight_of = {}                      # image path -> how often to show it
    for n, root in enumerate(roots):
        found = load_manifest(root)
        if limit is not None and limit > 0 and len(found) > limit:
            found = split(found, val_frac=0.0, seed=0)[0][:limit]   # a shuffled slice
        with_extras = sum(1 for s in found if not any(v != v for v in s.extras))
        times = max(int(repeats[n]), 1) if repeats else 1
        print(f"  {root}: {len(found)} samples ({with_extras} with physics labels)"
              + (f", shown {times}x per epoch" if times > 1 else ""))
        for s in found:
            weight_of[str(s.image_path)] = times
        samples.extend(found)
        per_root.append(found)
    if len(samples) < 2 * batch_size:
        print(f"Only {len(samples)} samples found — collect more pours "
              "(app 'Save Pour', scripts/fetch_datasets.py, or "
              "latte_coach.model.synthetic) before training.")
        return None

    train_s, val_s = _split_pooled(samples, per_root, pool_split)   # ignores repeats
    train_s = [s for s in train_s for _ in range(weight_of[str(s.image_path)])]
    train_dl = DataLoader(_build_dataset(train_s, train=True),
                          batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(_build_dataset(val_s, train=False),
                        batch_size=batch_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _build_model().to(device)
    if init is not None:
        copied, grown = warm_start(model, torch.load(Path(init), map_location=device))
        print(f"  warm start from {init}: {copied} tensors copied"
              + (f", regression head grown {grown[0]} -> {grown[1]} outputs" if grown else ""))
    cls_loss = torch.nn.CrossEntropyLoss()
    reg_loss = masked_reg_loss

    _set_backbone_trainable(model, False)
    opt = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=lr)

    best_val = float("inf")
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training on {len(train_s)} pours, validating on {len(val_s)} "
          f"({device}); {NUM_REG_OUTPUTS} regression outputs; backbone "
          f"frozen for {freeze_epochs} epoch(s).")

    for epoch in range(epochs):
        if epoch == freeze_epochs:
            _set_backbone_trainable(model, True)
            opt = torch.optim.Adam(model.parameters(), lr=lr / 10)
            print("  -- backbone unfrozen (lr/10) --")

        model.train()
        total = 0.0
        for img, label, targets in train_dl:
            img, label, targets = img.to(device), label.to(device), targets.to(device)
            opt.zero_grad()
            logits, preds = model(img)
            loss = cls_loss(logits, label) + reg_loss(preds, targets)
            loss.backward()
            opt.step()
            total += loss.item()

        val_loss, val_acc, val_mae = _evaluate(model, val_dl, device,
                                               cls_loss, reg_loss)
        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            marker = "  * saved"
        print(f"epoch {epoch + 1}/{epochs}  "
              f"train_loss={total / len(train_dl):.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.2%}  "
              f"val_score_mae={val_mae * 100:.1f}pts{marker}")

    print(f"Best checkpoint (val_loss={best_val:.4f}) at {checkpoint_path}")
    return best_val


def main():
    ap = argparse.ArgumentParser(description="Train the latte-art model.")
    ap.add_argument("--data", nargs="+", default=["data/pours"],
                    help="one or more dataset roots (images/ + labels.csv), "
                         "e.g. --data data/pours data/synthetic data/synthetic_physics")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--freeze-epochs", type=int, default=3,
                    help="epochs to train heads only before unfreezing the backbone")
    ap.add_argument("--checkpoint", default=str(CHECKPOINT_PATH),
                    help="where the best-validation checkpoint is written "
                         f"(default {CHECKPOINT_PATH}; use e.g. "
                         "latte_coach/model/weights/candidate.pt to keep the "
                         "shipped weights untouched)")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap the samples taken from each data root (smoke tests)")
    ap.add_argument("--repeat", type=int, nargs="+", default=None,
                    help="oversample each root's training rows this many times, "
                         "one integer per --data root (e.g. --repeat 3 1 1 shows "
                         "the real pours 3x per epoch); validation is never repeated")
    ap.add_argument("--pool-split", type=int, default=None,
                    help="pool only the first N --data roots before the 80/20 "
                         "split and split each later root on its own, so a "
                         "model trained on the first N roots (e.g. the shipped "
                         "one on pours + synthetic: --pool-split 2) is scored on "
                         "the same held-out images as one trained on all of them")
    ap.add_argument("--init", default=None,
                    help="warm-start from this checkpoint (e.g. the shipped "
                         "latte_net.pt); a 9-output regression head is grown to "
                         "11 with its trained rows kept")
    args = ap.parse_args()
    train(args.data, args.epochs, args.batch_size, args.lr, args.freeze_epochs,
          checkpoint_path=Path(args.checkpoint), limit=args.limit,
          repeat=args.repeat, pool_split=args.pool_split,
          init=Path(args.init) if args.init else None)


if __name__ == "__main__":
    main()
