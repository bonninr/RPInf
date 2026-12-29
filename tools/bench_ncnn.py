"""Speed and fp16 error of ncnn on the same model, for comparison. Usage: bench_ncnn.py model.param model.bin ref.bin size [threads]"""
import sys
import time

import ncnn
import numpy as np

param, binf, ref, size = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
lines = [l.split() for l in open(param).read().splitlines()[2:]]
blobs = [l[4] for l in lines if l[0] == "Reshape"][:3]
net = ncnn.Net()
net.opt.num_threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
net.opt.use_vulkan_compute = False
net.load_param(param)
net.load_model(binf)
d = np.fromfile(ref, np.float32)
n = 3 * size * size
x = d[:n].reshape(3, size, size).copy()
pos, refs = n, []
for s in (8, 16, 32):
    m = 144 * (size // s) ** 2
    refs.append(d[pos:pos + m].reshape(144, size // s, size // s))
    pos += m
ms = []
for _ in range(40):
    t = time.perf_counter()
    ex = net.create_extractor()
    ex.input(net.input_names()[0], ncnn.Mat(x))
    outs = [ex.extract(b)[1] for b in blobs]
    ms.append((time.perf_counter() - t) * 1e3)
ms.sort()
for o, r in zip(outs, refs):
    o = np.array(o)
    p = np.abs(1 / (1 + np.exp(-o[64:])) - 1 / (1 + np.exp(-r[64:]))).max()
    print(f"  ncnn {o.shape} relative rms {np.sqrt(((o - r) ** 2).sum() / (r ** 2).sum()):.5f}  "
          f"worst logit {np.abs(o - r).max():.3f}  worst class probability {p:.4f}")
print(f"ncnn {size} px, {net.opt.num_threads} threads: min {ms[0]:.2f}  median {ms[20]:.2f}  max {ms[-1]:.2f} ms")
