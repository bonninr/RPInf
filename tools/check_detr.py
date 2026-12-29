"""Compare every layer of a converted RF-DETR with the network in fp32.

Usage: check_detr.py model.onnx pictures.rgb number dump.bin [--queries 100]      (needs: pip install torch onnx numpy pillow)
pictures.rgb: frames as run_images reads them; dump.bin: what test_model -x wrote for the frame with that number.
Two errors per layer: "own" feeds the layer the dumped inputs, "total" runs the whole network in fp32. Where the best positions
come in another order, the rows behind them differ and only "own" says something.
"""
import argparse
import os
import sys

import numpy as np
import onnx
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detr

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("onnx")
ap.add_argument("pictures")
ap.add_argument("number", type=int)
ap.add_argument("dump")
ap.add_argument("--queries", type=int, default=100)
a = ap.parse_args()
torch.set_grad_enabled(False)
layers, classes, boxes = detr.build(onnx.load(a.onnx), a.queries)
size = layers[0].x.w
picture = np.fromfile(a.pictures, np.uint8, 3 * size * size, offset=a.number * 3 * size * size).reshape(size, size, 3)
dump = np.fromfile(a.dump, np.float16)
NAMES = {getattr(detr, n): n.lower() for n in "CONV PATCH WINDOWS UNWINDOW NORM LINEAR FEED ATTEND TOPK MOVE POSITION SAMPLE CONSTANT".split()}
maps, at = {}, 0
for l in layers:
    n = l.out.h * l.out.w * l.out.c
    v = dump[at:at + n].reshape(l.out.c, -1).T
    at += n
    if l.kind in (detr.TOPK, detr.MOVE):        # the last 8 channels are 4 floats
        v = np.concatenate([v[:, :-8].astype(np.float32), np.ascontiguousarray(v[:, -8:]).view(np.float32), np.zeros((len(v), 4), np.float32)], 1)
    maps[id(l)] = torch.from_numpy(v.astype(np.float32))
assert at == len(dump), "the dump is of another network"
relative = lambda p, q: float((p - q).norm() / q.norm().clamp(min=1e-6))
own = {}


def compare(l, y):
    own[id(l)] = relative(maps[id(l)], y), float((maps[id(l)] - y).abs().max())
    return maps[id(l)]


def total(l, y):
    got = maps[id(l)]
    print(f"{layers.index(l):3} {NAMES[l.kind]:9} {l.out.c:4} x {l.out.h * l.out.w:4}  own {own[id(l)][0]:.5f}, worst {own[id(l)][1]:8.4f}  "
          f"total {relative(got, y):.5f}, worst {float((got - y).abs().max()):8.4f}  largest {float(y.abs().max()):8.2f}")
    return y


detr.run(layers, picture, change=compare)
detr.run(layers, picture, change=total)
print("worst own errors", [(round(own[id(l)][0], 5), i, NAMES[l.kind]) for i, l in sorted(enumerate(layers), key=lambda l: -own[id(l[1])][0])[:6]])
