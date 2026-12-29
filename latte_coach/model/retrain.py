"""
retrain.py — fold user-logged pours into training; promote only if better.

Inputs: the exported Save Pour sheet as CSV (filename, label, rating, metric
columns 0-100) plus the folder of exported images. Human-rated pours are
oversampled ``--human-weight``x against the bootstrap weak labels; the
candidate replaces ``weights/latte_net.pt`` only if its validation loss
beats the current checkpoint on the same split.

Run:
    python -m latte_coach.model.retrain \
        --history-csv exports/pours.csv --images-dir exports/images
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Dict, List

from latte_coach.model.dataset import (
    EXTRA_COLUMNS, SCORE_COLUMNS, load_manifest, split,
)
from latte_coach.patterns import canonical_pattern

CSV_FIELDS = ["id", "label", "rating", *SCORE_COLUMNS, *EXTRA_COLUMNS]


def _extras_of(row: Dict) -> Dict[str, str]:
    """The physics columns of a CSV row, passed through when they are
    present and numeric, blank otherwise (the store's CSV has none)."""
    out = {}
    for c in EXTRA_COLUMNS:
        text = str(row.get(c) if row.get(c) is not None else "").strip()
        try:
            out[c] = float(text) if text else ""
        except ValueError:
            out[c] = ""
    return out


def load_history(csv_path: Path, images_dir: Path) -> List[Dict]:
    """Parse the exported pours CSV into rows with resolvable images."""
    rows, skipped = [], 0
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            label = canonical_pattern((row.get("label") or "").strip())
            img = Path(images_dir) / (row.get("filename") or "").strip()
            try:
                rating = float(row.get("rating", ""))
                scores = {c: float(row[c]) for c in SCORE_COLUMNS}
            except (KeyError, TypeError, ValueError):
                label = None
            if label is None or not img.is_file():   # "" resolves to the dir
                skipped += 1
                continue
            rows.append({"path": img, "label": label,
                         "rating": rating, **scores, **_extras_of(row)})
    if skipped:
        print(f"history: skipped {skipped} row(s) (bad label/values or "
              "missing image file)")
    return rows


def build_merged(bootstrap_root: Path, history: List[Dict], out_root: Path,
                 human_weight: int = 3) -> Dict[str, int]:
    """Merge the weak-labelled bootstrap set with human-rated pours
    (each human pour written ``human_weight`` times) into ``out_root``."""
    out = Path(out_root)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    for stale in img_out.glob("*.jpg"):
        stale.unlink()

    merged: List[dict] = []

    def add(src_img: Path, label: str, rating: float, scores: Dict,
            extras: Dict) -> None:
        sample_id = f"{len(merged):05d}"
        shutil.copy(src_img, img_out / f"{sample_id}.jpg")
        merged.append({"id": sample_id, "label": label,
                       "rating": round(rating, 2),
                       **{c: scores[c] for c in SCORE_COLUMNS},
                       **{c: extras.get(c, "") for c in EXTRA_COLUMNS}})

    n_weak = 0
    boot_csv = Path(bootstrap_root) / "labels.csv"
    if boot_csv.exists():
        with boot_csv.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                src = Path(bootstrap_root) / "images" / f"{row['id']}.jpg"
                if not src.exists():
                    continue
                add(src, row["label"], float(row["rating"]),
                    {c: float(row[c]) for c in SCORE_COLUMNS}, _extras_of(row))
                n_weak += 1

    for row in history:
        for _ in range(max(1, human_weight)):
            add(row["path"], row["label"], row["rating"],
                {c: row[c] for c in SCORE_COLUMNS}, _extras_of(row))

    csv_path = out / "labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(merged)
    return {"weak": n_weak, "human": len(history),
            "human_rows": len(history) * max(1, human_weight),
            "total": len(merged)}


def main():
    ap = argparse.ArgumentParser(
        description="Retrain on bootstrap + user-logged pours; promote the "
                    "checkpoint only if validation improves.")
    ap.add_argument("--history-csv", required=True,
                    help="exported pours CSV (Save Pour payload columns)")
    ap.add_argument("--images-dir", required=True,
                    help="folder of exported pour images (by filename)")
    ap.add_argument("--bootstrap", default="data/pours")
    ap.add_argument("--workdir", default="data/retrain")
    ap.add_argument("--human-weight", type=int, default=3,
                    help="times each human-rated pour is repeated (default 3)")
    ap.add_argument("--min-new", type=int, default=10,
                    help="skip retraining below this many new human pours")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--freeze-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dry-run", action="store_true",
                    help="build + report the merged dataset, don't train")
    args = ap.parse_args()

    history = load_history(Path(args.history_csv), Path(args.images_dir))
    print(f"history: {len(history)} usable human-rated pours")
    if len(history) < args.min_new:
        print(f"Fewer than --min-new ({args.min_new}) — not retraining yet.")
        return

    stats = build_merged(Path(args.bootstrap), history, Path(args.workdir),
                         args.human_weight)
    print(f"merged dataset: {stats['weak']} weak + {stats['human']} human "
          f"(x{args.human_weight} = {stats['human_rows']} rows) "
          f"= {stats['total']} samples at {args.workdir}")
    if args.dry_run:
        return

    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError:
        print("PyTorch not installed. `pip install torch torchvision`.")
        return
    from latte_coach.model.train import (
        CHECKPOINT_PATH, _build_dataset, _evaluate, load_checkpoint_model,
        train,
    )

    candidate = Path(args.workdir) / "candidate.pt"
    best_new = train(args.workdir, args.epochs, args.batch_size, args.lr,
                     args.freeze_epochs, checkpoint_path=candidate)
    if best_new is None:
        return

    # Gate: current production checkpoint, evaluated on the same val split.
    old_val = float("inf")
    if CHECKPOINT_PATH.exists():
        samples = load_manifest(Path(args.workdir))
        _, val_s = split(samples)
        val_dl = DataLoader(_build_dataset(val_s, train=False),
                            batch_size=args.batch_size)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # the head is sized from the checkpoint (9 outputs before the
        # physics labels, 11 after); the masked loss ignores the physics
        # columns an older model cannot predict
        old_model = load_checkpoint_model(CHECKPOINT_PATH, device)
        old_val, old_acc, _ = _evaluate(old_model, val_dl, device,
                                        torch.nn.CrossEntropyLoss())
        print(f"current checkpoint on this split: val_loss={old_val:.4f} "
              f"acc={old_acc:.2%}")

    if best_new < old_val:
        shutil.copy(candidate, CHECKPOINT_PATH)
        print(f"PROMOTED: candidate ({best_new:.4f}) beats current "
              f"({old_val:.4f}) -> {CHECKPOINT_PATH}")
        print("Ship it:  git add -f latte_coach/model/weights/latte_net.pt "
              "&& git commit -m 'retrained model' && git push")
    else:
        print(f"KEPT current checkpoint: candidate ({best_new:.4f}) did not "
              f"beat it ({old_val:.4f}). More/better data needed.")


if __name__ == "__main__":
    main()
