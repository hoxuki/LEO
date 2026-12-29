"""
routes.py — RouteNet: a small sequence model that learns how professionals
build latte art, step by step, from the pro corpus (``latte_coach.guides``).

Each guide is a sequence of pour steps; every step is three coarse tokens —
the ACTION (integrate, flood drop, pushed drop, wiggle, drawn line,
pull-through, dot, stop, lift), the ZONE of the cup it happens in (centre,
far, near, left, right and the four corners) and its SIZE (small, medium,
large). RouteNet reads the design's name as a bag of words ("winged",
"tulip", "swan"…) and predicts the next step from the steps so far, so it
picks up the conventions the pros share: integration first, the biggest
and wettest element early, flow cuts between elements, detail work last,
where a wing or a tail tends to sit.

``compose(design)`` decodes a route for a design the corpus doesn't hold
(e.g. "winged swan") and turns the tokens back into trainer steps through
the same layout helpers the hand-tuned routes use. It is honest about its
size: with tens of guides it learns the grammar and habits of pro pours,
not artistic novelty — that is why the grammar composer stays as the
fallback and why every route it makes is labelled as composed.

    python -m latte_coach.model.train_routes      # train from the corpus
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from latte_coach.guides import ACTIONS, load_corpus, words_of

WEIGHTS_PATH = Path(__file__).parent / "weights" / "route_net.pt"

ZONES = ("c", "f", "n", "l", "r", "fl", "fr", "nl", "nr")
SIZES = ("s", "m", "l")
END = "<end>"
UNK = "<unk>"
MAX_STEPS = 26

_ZONE_CENTRE = {"c": (0.0, 0.0), "f": (0.0, -0.4), "n": (0.0, 0.4), "l": (-0.4, 0.0),
                "r": (0.4, 0.0), "fl": (-0.35, -0.35), "fr": (0.35, -0.35),
                "nl": (-0.35, 0.35), "nr": (0.35, 0.35)}
_MIRROR = {"l": "r", "r": "l", "fl": "fr", "fr": "fl", "nl": "nr", "nr": "nl"}


# ── tokenisation ───────────────────────────────────────────────────────────
def zone_of(path: Sequence[Sequence[float]]) -> str:
    if not path:
        return "c"
    x = sum(float(p[0]) for p in path) / len(path)
    y = sum(float(p[1]) for p in path) / len(path)
    fx = "l" if x < -0.18 else "r" if x > 0.18 else ""
    fy = "f" if y < -0.18 else "n" if y > 0.18 else ""
    return (fy + fx) or "c"


def size_of(step: dict) -> str:
    path = step.get("path") or []
    extent = 0.0
    if len(path) >= 2:
        xs = [float(p[0]) for p in path]
        ys = [float(p[1]) for p in path]
        extent = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    amp = float(step.get("amplitude") or 0.0)
    secs = float(step.get("seconds") or 1.0)
    score = extent + 2.0 * amp + 0.04 * secs
    return "s" if score < 0.25 else "m" if score < 0.6 else "l"


def tokens_of(rec: dict) -> List[Tuple[str, str, str]]:
    out = []
    for s in sorted(rec.get("steps", []), key=lambda s: s.get("order", 0)):
        a = s.get("action")
        if a not in ACTIONS:
            continue
        if a in ("stop", "lift"):
            out.append((a, "c", "s"))
        else:
            out.append((a, zone_of(s.get("path") or []), size_of(s)))
    return out


def _mirror(seq):
    return [(a, _MIRROR.get(z, z), s) for a, z, s in seq]


# ── the model ──────────────────────────────────────────────────────────────
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


class RouteNet:
    """Word-conditioned GRU over step tokens with three heads."""

    def __init__(self, vocab: List[str], hidden: int = 64, seed: int = 0):
        torch, nn = _torch()
        torch.manual_seed(seed)
        self.vocab = [UNK] + [w for w in vocab if w != UNK]
        self.w2i = {w: i for i, w in enumerate(self.vocab)}
        self.actions = list(ACTIONS) + [END]
        self.hidden = hidden
        na, nz, ns = len(self.actions), len(ZONES), len(SIZES)

        class Net(nn.Module):
            def __init__(self, nw):
                super().__init__()
                self.words = nn.Embedding(nw, 24)
                self.ea = nn.Embedding(na + 1, 16)      # +1 = start token
                self.ez = nn.Embedding(nz + 1, 8)
                self.es = nn.Embedding(ns + 1, 4)
                self.gru = nn.GRU(24 + 16 + 8 + 4, hidden, batch_first=True)
                self.ha = nn.Linear(hidden, na)
                self.hz = nn.Linear(hidden, nz)
                self.hs = nn.Linear(hidden, ns)

            def forward(self, word_ids, a_in, z_in, s_in, h=None):
                ctx = self.words(word_ids).mean(dim=1, keepdim=True)     # (B,1,24)
                x = torch.cat([ctx.expand(-1, a_in.shape[1], -1),
                               self.ea(a_in), self.ez(z_in), self.es(s_in)], dim=-1)
                out, h = self.gru(x, h)
                return self.ha(out), self.hz(out), self.hs(out), h

        self.net = Net(len(self.vocab))

    # -------------------------------------------------------------- encode
    def _word_ids(self, words: Sequence[str]):
        torch, _ = _torch()
        ids = [self.w2i.get(w, 0) for w in words] or [0]
        return torch.tensor([ids], dtype=torch.long)

    def _encode(self, seq):
        torch, _ = _torch()
        na, nz, ns = len(self.actions), len(ZONES), len(SIZES)
        a = [na] + [self.actions.index(t[0]) for t in seq]      # start token first
        z = [nz] + [ZONES.index(t[1]) for t in seq]
        s = [ns] + [SIZES.index(t[2]) for t in seq]
        return (torch.tensor([a], dtype=torch.long), torch.tensor([z], dtype=torch.long),
                torch.tensor([s], dtype=torch.long))

    # --------------------------------------------------------------- train
    def fit(self, examples: List[Tuple[List[str], List[Tuple[str, str, str]]]],
            epochs: int = 300, lr: float = 3e-3, seed: int = 0,
            log=None) -> float:
        """Teacher-forced training on (words, token-sequence) pairs with
        mirror and word-dropout augmentation. Returns the final loss."""
        torch, nn = _torch()
        rng = random.Random(seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        ce = nn.CrossEntropyLoss()
        na, nz, ns = len(self.actions), len(ZONES), len(SIZES)
        last = float("nan")
        for epoch in range(epochs):
            self.net.train()
            total = 0.0
            order = list(range(len(examples)))
            rng.shuffle(order)
            for i in order:
                words, seq = examples[i]
                if rng.random() < 0.5:
                    seq = _mirror(seq)
                if len(words) > 1 and rng.random() < 0.3:
                    words = [w for w in words if rng.random() > 0.3] or words
                a_in, z_in, s_in = self._encode(seq)
                targets_a = torch.tensor([[self.actions.index(t[0]) for t in seq] + [na - 1]])
                targets_z = torch.tensor([[ZONES.index(t[1]) for t in seq] + [0]])
                targets_s = torch.tensor([[SIZES.index(t[2]) for t in seq] + [0]])
                la, lz, ls, _ = self.net(self._word_ids(words), a_in, z_in, s_in)
                loss = (ce(la[0], targets_a[0]) + 0.5 * ce(lz[0], targets_z[0])
                        + 0.25 * ce(ls[0], targets_s[0]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss)
            last = total / max(len(examples), 1)
            if log and (epoch % 50 == 0 or epoch == epochs - 1):
                log(f"epoch {epoch + 1}/{epochs}  loss={last:.3f}")
        return last

    # -------------------------------------------------------------- decode
    def compose_tokens(self, words: Sequence[str], temperature: float = 0.0,
                       seed: int = 0, max_steps: int = MAX_STEPS) -> List[Tuple[str, str, str]]:
        """Decode a step-token route for a design name. Grammar guards keep
        it pourable: integrate first, no double stops, a pouring element
        after every cut, and an end after at most ``max_steps``."""
        torch, _ = _torch()
        gen = torch.Generator().manual_seed(seed)
        self.net.eval()
        seq: List[Tuple[str, str, str]] = []
        na = len(self.actions)
        with torch.no_grad():
            for k in range(max_steps):
                a_in, z_in, s_in = self._encode(seq)
                la, lz, ls, _ = self.net(self._word_ids(words), a_in, z_in, s_in)
                logits_a = la[0, -1].clone()
                # grammar guards
                if k == 0:
                    logits_a[:] = -1e9
                    logits_a[self.actions.index("integrate")] = 0.0
                else:
                    logits_a[self.actions.index("integrate")] = -1e9
                    if seq[-1][0] in ("stop", "lift"):
                        logits_a[self.actions.index("stop")] = -1e9
                        logits_a[self.actions.index("lift")] = -1e9
                        logits_a[na - 1] = -1e9
                    if len(seq) < 2:
                        logits_a[na - 1] = -1e9
                a_idx = self._pick(logits_a, temperature, gen)
                action = self.actions[a_idx]
                if action == END:
                    break
                z_idx = self._pick(lz[0, -1], temperature, gen)
                s_idx = self._pick(ls[0, -1], temperature, gen)
                if action in ("stop", "lift"):
                    seq.append((action, "c", "s"))
                else:
                    seq.append((action, ZONES[z_idx], SIZES[s_idx]))
        if seq and seq[-1][0] in ("stop", "lift"):
            seq.pop()
        return seq

    @staticmethod
    def _pick(logits, temperature, gen) -> int:
        torch, _ = _torch()
        if temperature <= 0:
            return int(torch.argmax(logits))
        probs = torch.softmax(logits / temperature, dim=-1)
        return int(torch.multinomial(probs, 1, generator=gen))

    def score(self, words: Sequence[str], seq: List[Tuple[str, str, str]]) -> float:
        """Fraction of a known route's action tokens the model predicts
        (teacher-forced) — a quick fit check."""
        torch, _ = _torch()
        self.net.eval()
        with torch.no_grad():
            a_in, z_in, s_in = self._encode(seq)
            la, _, _, _ = self.net(self._word_ids(words), a_in, z_in, s_in)
            pred = la[0].argmax(dim=-1).tolist()
        target = [self.actions.index(t[0]) for t in seq] + [len(self.actions) - 1]
        return sum(int(p == t) for p, t in zip(pred, target)) / len(target)

    # ---------------------------------------------------------- persistence
    def save(self, path: Path = WEIGHTS_PATH, meta: Optional[dict] = None) -> None:
        torch, _ = _torch()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.net.state_dict(),
                    "config": json.dumps({"vocab": self.vocab, "hidden": self.hidden,
                                          "meta": meta or {}})}, path)

    @classmethod
    def load(cls, path: Path = WEIGHTS_PATH) -> "RouteNet":
        torch, _ = _torch()
        blob = torch.load(Path(path), map_location="cpu", weights_only=True)
        cfg = json.loads(blob["config"])
        model = cls(cfg["vocab"], hidden=cfg["hidden"])
        model.net.load_state_dict(blob["state"])
        model.meta = cfg.get("meta", {})
        return model


# ── corpus -> examples ─────────────────────────────────────────────────────
def examples_from_corpus(corpus: Optional[List[dict]] = None,
                         extra: Optional[List[Tuple[str, List[Tuple[str, str, str]]]]] = None,
                         min_confidence: float = 0.4
                         ) -> Tuple[List[Tuple[List[str], List[Tuple[str, str, str]]]], List[str]]:
    """(words, tokens) pairs for every corpus record at or above
    ``min_confidence`` (aliases become extra examples) plus optional
    (name, tokens) extras; and the word vocabulary."""
    corpus = load_corpus() if corpus is None else corpus
    examples, vocab = [], set()
    for rec in corpus:
        if float(rec.get("confidence") or 0) < min_confidence:
            continue
        toks = tokens_of(rec)
        if len(toks) < 2:
            continue
        for name in [rec.get("design", "")] + list(rec.get("aliases") or []):
            words = words_of(name)
            if not words:
                continue
            examples.append((words, toks))
            vocab.update(words)
    for name, toks in extra or []:
        words = words_of(name)
        if words and len(toks) >= 2:
            examples.append((words, toks))
            vocab.update(words)
    return examples, sorted(vocab)


# ── tokens -> trainer steps ────────────────────────────────────────────────
def steps_from_tokens(seq: Sequence[Tuple[str, str, str]]):
    """Lay a token route out on the cup with the same helpers the
    hand-tuned routes use."""
    from latte_coach.spout import (_clamp, _draw, _dot, _finalize, _flood, _integrate, _lift,
                                   _pull, _push, _stop, _wiggle)
    steps = []
    for action, zone, size in seq:
        cx, cy = _ZONE_CENTRE.get(zone, (0.0, 0.0))
        big = {"s": 0.6, "m": 1.0, "l": 1.4}[size]
        if action == "integrate":
            steps.append(_integrate())
        elif action == "flood_drop":
            steps.append(_flood(cx, cy, 1.6 + 1.0 * big))
        elif action == "push_drop":
            steps.append(_push(cx, cy, 0.8 + 0.4 * big))
        elif action == "wiggle":
            span = 0.3 * big
            steps.append(_wiggle(cx, cy - span, cx, cy + span, 0.08 + 0.04 * big,
                                 max(3, int(round(5 * big))), 1.6 + 1.6 * big))
        elif action == "draw_line":
            sx = 1.0 if cx <= 0 else -1.0
            steps.append(_draw([(cx, cy), (cx + sx * 0.2 * big, cy - 0.2 * big),
                                (cx + sx * 0.15 * big, cy - 0.45 * big)], 0.8 + 0.6 * big))
        elif action == "pull_through":
            steps.append(_pull(cx, 0.6, cx, -0.55, 1.0 + 0.4 * big))
        elif action == "dot":
            steps.append(_dot(cx, cy, 0.4 + 0.2 * big))
        elif action == "stop":
            steps.append(_stop())
        elif action == "lift":
            steps.append(_lift())
    # a zone near the rim plus a big element's reach can land past it: keep
    # every point in the cup, whatever the model decoded
    for s in steps:
        s.path = [_clamp(p) for p in s.path]
    return _finalize(steps)


# ── the public composer ────────────────────────────────────────────────────
_CACHE: Dict[str, Optional[RouteNet]] = {}


def load_route_net(path: Path = WEIGHTS_PATH) -> Optional[RouteNet]:
    key = str(path)
    if key not in _CACHE:
        try:
            _CACHE[key] = RouteNet.load(path) if Path(path).exists() else None
        except Exception:
            _CACHE[key] = None
    return _CACHE[key]


def compose(design: str, model: Optional[RouteNet] = None,
            temperature: float = 0.0, seed: int = 0):
    """Trainer steps for a design name composed by RouteNet, or None when
    no model is available. Callers fall back to the grammar composer."""
    model = model or load_route_net()
    if model is None:
        return None
    words = words_of(design)
    if not words:
        return None
    seq = model.compose_tokens(words, temperature=temperature, seed=seed)
    if len(seq) < 2:
        return None
    return steps_from_tokens(seq)
