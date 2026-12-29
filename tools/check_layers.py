"""Replay a model in fp32 and compare every layer with a dump from test_model -x.

Usage: check_layers.py model.rpy ref.bin dump.bin      (needs: pip install torch numpy)
Two errors per layer: "own" feeds the layer the dumped fp16 inputs, "total" replays the whole network in fp32.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import NAMES, Model

torch.set_grad_enabled(False)
m = Model(sys.argv[1])
ref = torch.from_numpy(np.fromfile(sys.argv[2], np.float32))
dump = torch.from_numpy(np.fromfile(sys.argv[3], np.float16).astype(np.float32))
rel = lambda p, q: float(((p - q) ** 2).sum().sqrt() / (q ** 2).sum().sqrt().clamp(min=1e-6))
image = ref[:3 * m.width * m.height].reshape(1, 3, m.height, m.width)
full, half = m.new_maps(image), m.new_maps(image)
at, own = 0, []
for i, o in enumerate(m.ops):
    y = m.shape(o[3])
    n = int(np.prod(y))
    got = dump[at:at + n].reshape(1, *y)
    at += n
    alone, r = m.run(i, half)[1], m.run(i, full)[1]
    m.store(full, o[3], r)
    m.store(half, o[3], got)
    own.append((rel(got, alone), i))
    print(f"{i:3} {NAMES[o[0]]:9} k{o[4]} s{o[5]} {m.tensors[o[1]][2]:4}->{y[0]:3} @{y[2]:3}  own {own[-1][0]:.5f}  total {rel(got, r):.5f}  "
          f"rms {float((r ** 2).mean().sqrt()):8.3f} max {float(r.abs().max()):8.2f}")
print("worst own errors", [(round(e, 5), i) for e, i in sorted(own)[:-6:-1]])
at = 3 * m.width * m.height
for t, *_ in m.outputs:
    n = int(np.prod(m.shape(t)))
    print(f"output {m.shape(t)}: fp32 replay against the original network, relative rms {rel(m.view(full, t).ravel(), ref[at:at + n]):.6f}")
    at += n
