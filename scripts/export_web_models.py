"""
export_web_models.py — LEO's three PyTorch nets -> web/ml/<name>.json + .bin.

Walks each architecture explicitly (torchvision EfficientNet-B0 for the grader
and the segmenter encoder, the FPN decoder, the inverse CNN), folds every
BatchNorm into the conv before it and writes

    <name>.json   the op graph (tensor names, op types, shapes, offsets)
    <name>.bin    every weight/bias as little-endian float16, contiguous

Ops: conv (grouped/depthwise, stride, pad, fused act), act, add, mul (SE,
broadcast [C,1,1]), gap, adaptive_avg, flatten, linear, upsample, softmax,
concat. Offsets in the manifest are in float16 ELEMENTS, not bytes.
Also writes calibration.json (elements calibration + count policy).

    python scripts/export_web_models.py [--out web/ml]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Graph:
    def __init__(self, name, in_shape):
        self.name, self.ops, self.chunks, self.n_w, self.n_t = name, [], [], 0, 0
        self.input = {"name": "x", "shape": list(in_shape)}

    def tensor(self):
        self.n_t += 1
        return f"t{self.n_t}"

    def blob(self, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32).astype("<f2").ravel()
        off = self.n_w
        self.chunks.append(a)
        self.n_w += a.size
        return off

    def emit(self, op, ins, **kw):
        out = self.tensor()
        self.ops.append({"op": op, "in": ins if isinstance(ins, list) else [ins], "out": out, **kw})
        return out

    # ---- op helpers -------------------------------------------------------
    def conv(self, x, conv, bn=None, act=None):
        import torch
        w = conv.weight.detach().double()
        b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float64)
        if bn is not None:   # fold BatchNorm (eval statistics) into the conv
            s = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
            w = w * s.view(-1, 1, 1, 1)
            b = (b - bn.running_mean.detach().double()) * s + bn.bias.detach().double()
        return self.emit("conv", x, w=self.blob(w.numpy()), b=self.blob(b.numpy()),
                         cout=w.shape[0], cin=conv.in_channels, groups=conv.groups,
                         k=list(conv.kernel_size), stride=list(conv.stride),
                         pad=list(conv.padding), dilation=list(conv.dilation), act=act)

    def linear(self, x, lin, act=None):
        return self.emit("linear", x, w=self.blob(lin.weight.detach().numpy()),
                         b=self.blob(lin.bias.detach().numpy()),
                         cout=lin.out_features, cin=lin.in_features, act=act)

    def save(self, outdir: Path, outputs: dict, meta: dict = None):
        outdir.mkdir(parents=True, exist_ok=True)
        data = np.concatenate(self.chunks).astype("<f2")
        (outdir / f"{self.name}.bin").write_bytes(data.tobytes())
        man = {"name": self.name, "format": 1, "dtype": "float16", "weights": int(data.size),
               "input": self.input, "outputs": outputs, "meta": meta or {}, "ops": self.ops}
        (outdir / f"{self.name}.json").write_text(json.dumps(man, separators=(",", ":")), encoding="utf-8")
        return data.nbytes


_ACT = {"SiLU": "silu", "ReLU": "relu", "Sigmoid": "sigmoid"}


def walk(g: Graph, m, x):
    """Emit ops for module ``m`` applied to tensor ``x``; returns the output tensor."""
    import torch.nn as nn
    from torchvision.models.efficientnet import MBConv
    from torchvision.ops.misc import SqueezeExcitation

    if isinstance(m, MBConv):
        y = walk(g, m.block, x)
        return g.emit("add", [x, y]) if m.use_res_connect else y   # stochastic depth = identity
    if isinstance(m, SqueezeExcitation):
        s = g.emit("gap", x)
        s = g.conv(s, m.fc1, act="silu")
        s = g.conv(s, m.fc2, act="sigmoid")
        return g.emit("mul", [x, s])
    if isinstance(m, nn.Sequential):
        kids, i = list(m.children()), 0
        while i < len(kids):
            k = kids[i]
            if isinstance(k, nn.Conv2d):
                bn = kids[i + 1] if i + 1 < len(kids) and isinstance(kids[i + 1], nn.BatchNorm2d) else None
                i += 1 + (bn is not None)
                act = None
                if i < len(kids) and type(kids[i]).__name__ in _ACT:   # fuse the activation
                    act = _ACT[type(kids[i]).__name__]
                    i += 1
                x = g.conv(x, k, bn, act)
                continue
            x = walk(g, k, x)
            i += 1
        return x
    n = type(m).__name__
    if n in _ACT:
        return g.emit("act", x, fn=_ACT[n])
    if n in ("Dropout", "Identity", "StochasticDepth"):
        return x
    if n == "Linear":
        return g.linear(x, m)
    if n == "Flatten":
        return g.emit("flatten", x)
    if n == "AdaptiveAvgPool2d":
        o = m.output_size
        if o in (1, (1, 1)):
            return g.emit("gap", x)
        o = (o, o) if isinstance(o, int) else tuple(o)
        return g.emit("adaptive_avg", x, size=list(o))
    raise NotImplementedError(n)


def export_grader(path, out):
    import torch
    from latte_coach.model.dataset import LABELS
    from latte_coach.model.train import IMAGE_SIZE, load_checkpoint_model
    model = load_checkpoint_model(path, "cpu")
    g = Graph("grader", (3, IMAGE_SIZE, IMAGE_SIZE))
    x = walk(g, model.backbone.features, "x")
    x = g.emit("flatten", g.emit("gap", x))                     # avgpool + flatten
    logits = g.linear(x, model.cls_head)
    reg = g.linear(x, model.reg_head[0], act="sigmoid")
    from latte_coach.coach import LatteArtCoach
    from latte_coach.model.dataset import ELEMENTS_SCALE, SCORE_COLUMNS
    meta = {"labels": list(LABELS), "score_columns": SCORE_COLUMNS, "elements_scale": ELEMENTS_SCALE,
            "overall_weights": LatteArtCoach.WEIGHTS, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    n = g.save(out, {"logits": logits, "reg": reg}, meta)
    return n, model, torch


def export_segmenter(path, out):
    import torch
    from latte_coach.model.segmenter import SEG_SIZE, _TAPS, build_model
    model = build_model()
    state = torch.load(path, map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    model.eval()
    g = Graph("segmenter", (3, SEG_SIZE, SEG_SIZE))
    h, taps = "x", {}
    for i, layer in enumerate(model.f):
        h = walk(g, layer, h)
        if i in _TAPS:
            taps[i] = h
    y = g.conv(taps[7], model.lat["7"])
    for k in (5, 3, 2):
        lat = g.conv(taps[k], model.lat[str(k)])
        up = g.emit("upsample", [y, lat], mode="bilinear", align_corners=False)   # size of the 2nd input
        y = g.emit("add", [up, lat])
    y = walk(g, model.smooth, y)
    y = g.emit("upsample", y, size=[SEG_SIZE, SEG_SIZE], mode="bilinear", align_corners=False)
    meta = {"size": SEG_SIZE, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    return g.save(out, {"logits": y}, meta), model, torch


def export_inverse(path, out):
    import torch
    from latte_coach.model.inverse import IN, build_net
    net = build_net()
    state = torch.load(path, map_location="cpu")
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    net.eval()
    g = Graph("inverse", (3, IN, IN))
    h = walk(g, net.fc, walk(g, net.body, "x"))
    outs = {k: g.linear(h, getattr(net, name)) for k, name in
            (("family", "family"), ("count_v", "count_v"), ("count_i", "count_i"),
             ("wings", "wings"), ("axis", "axis"), ("slots", "slots"))}
    from latte_coach.model.dataset import ROUTE_FAMILIES
    from latte_coach.model.inverse import DISC, K
    meta = {"families": list(ROUTE_FAMILIES), "size": IN, "disc": DISC, "slots": K}
    return g.save(out, outs, meta), net, torch


def main(out: Path = ROOT / "web" / "ml"):
    from latte_coach.model import train, segmenter, inverse
    W = ROOT / "latte_coach" / "model" / "weights"
    total = 0
    for name, fn, p in (("grader", export_grader, W / "latte_net.pt"),
                        ("segmenter", export_segmenter, segmenter.SEG_PATH),
                        ("inverse", export_inverse, inverse.INV_PATH)):
        n = fn(p, out)[0]
        total += n
        print(f"{name}: {n / 1e6:.2f} MB")
    B = ROOT / "latte_coach" / "model" / "benchmarks"
    cal = {"elements": json.loads((B / "elements_calibration.json").read_text(encoding="utf-8")),
           "policy": json.loads((B / "count_policy.json").read_text(encoding="utf-8"))}
    (out / "calibration.json").write_text(json.dumps(cal, separators=(",", ":")), encoding="utf-8")
    print(f"total .bin {total / 1e6:.2f} MB -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "web" / "ml"))
    main(Path(ap.parse_args().out))
