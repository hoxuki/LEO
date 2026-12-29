"""
train_routes.py — train RouteNet on the pro corpus.

    python -m latte_coach.model.train_routes                 # corpus only
    python -m latte_coach.model.train_routes --include-library --epochs 400

The corpus (latte_coach/guides/corpus.json) is the primary data: routes
distilled from published professional guides. ``--include-library`` adds
the app's hand-tuned routes as extra examples for designs the corpus lacks.
The script reports how well the model reproduces each training route
(teacher-forced action accuracy) and prints a few composed routes for
names outside the corpus, then saves latte_coach/model/weights/route_net.pt.
"""
from __future__ import annotations

import argparse
from typing import List, Tuple

from latte_coach.guides import load_corpus
from latte_coach.model.routes import (WEIGHTS_PATH, RouteNet, examples_from_corpus,
                                      steps_from_tokens, tokens_of)


def library_examples(skip: List[str]) -> List[Tuple[str, list]]:
    """The hand-tuned routes as (name, tokens), skipping corpus designs."""
    from latte_coach.spout import _LIBRARY, _finalize
    out = []
    skip_norm = {s.lower() for s in skip}
    for name, make in _LIBRARY.items():
        if name.lower() in skip_norm:
            continue
        steps = _finalize(make())
        rec = {"steps": [{"order": i, "action": s.primitive, "path": s.path,
                          "amplitude": s.amp, "seconds": s.seconds}
                         for i, s in enumerate(steps)]}
        out.append((name, tokens_of(rec)))
    return out


def train(corpus, include_library: bool, epochs: int, hidden: int, seed: int,
          out_path=WEIGHTS_PATH, log=print) -> Tuple[RouteNet, dict]:
    extra = library_examples([r.get("design", "") for r in corpus]) if include_library else None
    examples, vocab = examples_from_corpus(corpus, extra)
    if not examples:
        raise SystemExit("No training examples: build latte_coach/guides/corpus.json "
                         "first, or pass --include-library.")
    log(f"{len(examples)} examples ({len(corpus)} corpus designs"
        f"{', + library routes' if include_library else ''}), {len(vocab)} words")
    model = RouteNet(vocab, hidden=hidden, seed=seed)
    loss = model.fit(examples, epochs=epochs, seed=seed, log=log)
    fit = {" ".join(w): round(model.score(w, t), 3) for w, t in examples}
    mean_fit = sum(fit.values()) / len(fit)
    log(f"final loss {loss:.3f}; mean action accuracy on training routes {mean_fit:.1%}")
    meta = {"examples": len(examples), "corpus_designs": len(corpus), "epochs": epochs,
            "loss": round(loss, 4), "mean_fit": round(mean_fit, 4),
            "include_library": include_library}
    model.save(out_path, meta=meta)
    log(f"saved {out_path}")
    return model, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Train RouteNet on the pro corpus.")
    ap.add_argument("--include-library", action="store_true",
                    help="also learn from the app's hand-tuned routes")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(WEIGHTS_PATH))
    ap.add_argument("--demo", nargs="*", default=["winged swan", "double heart tulip",
                                                   "rosetta with wings", "dragon"],
                    help="names to compose after training")
    args = ap.parse_args()
    corpus = load_corpus()
    model, _ = train(corpus, args.include_library, args.epochs, args.hidden, args.seed,
                     out_path=args.out)
    for name in args.demo:
        seq = model.compose_tokens(name.lower().split())
        steps = steps_from_tokens(seq)
        print(f"\n{name}: " + " -> ".join(f"{a}@{z}/{s}" for a, z, s in seq))
        print("   " + "; ".join(f"{s.name.lower()} {s.seconds:.1f}s" for s in steps
                                if s.primitive not in ("stop", "lift")))


if __name__ == "__main__":
    main()
