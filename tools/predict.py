"""Teach a model to predict where objects cannot be, so that detect() leaves out most of the class logits.

Usage: predict.py model.rpy out.rpy images [--count 2000] [--skip 0] [--keep 0.998]      (needs: pip install torch numpy pillow)
images: a folder or a zip file with pictures like those the model will see; annotations are not needed. Three quarters of them
train the predictor, the rest decides about its safety margin: --keep is the share of detections that must remain there.

The predictor sees the map from which the class logits are computed: mean and maximum of every channel over tiles of 4 x 4
positions, then three small convolutions, the second one with the neighbouring tiles. Its result for a tile is compared with
the logit of the threshold of detect(); see src/gate.cpp. Works on 8-bit and on fp16 models. It needs thresholds from 0.02 on:
below, everything is computed.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import BOX, CLASSES, CONV, DISTRIBUTIONS, NMS, NONE, TILES, TILEPOOL4
from quantize import letterbox, pictures
from replay import Model, tilepool4

THRESHOLDS = 0.05, 0.1, 0.25, 0.5       # the predictor is trained and its margin is chosen for these
LOGITS = [float(np.log(t / (1 - t))) for t in THRESHOLDS]


def branch(m, out):
    """The operations that lead from a map with several readers to the class logits out and to nothing else, and that map."""
    writes = {o[3]: i for i, o in enumerate(m.ops)}
    ops, i = [], writes[out]
    while True:
        ops.insert(0, i)
        x = m.ops[i][1]
        if sum(m.tensors[t][0] == m.tensors[x][0] for o in m.ops for t in o[1:3] if t != NONE) > 1:
            return ops, x
        i = writes[x]


def distances(m, maps, out):
    """Left, top, right, bottom in strides [n][4][h][w]."""
    b = m.view(maps, out)
    n, c, h, w = b.shape
    return (torch.softmax(b.reshape(n, 4, c // 4, h, w), 2) * torch.arange(c // 4)[:, None, None]).sum(2) if c > 4 else b


def suppress(q, iou=0.7):
    """Which rows of q, best first, remain: [picture, class, x0, y0, x1, y1]. The usual suppression of overlapping boxes."""
    keep = []
    for key in np.unique(q[:, :2], axis=0):
        rest = np.flatnonzero((q[:, :2] == key).all(1))
        while len(rest):
            keep.append(rest[0])
            a, b = q[rest[0], 2:], q[rest[1:], 2:]
            side = np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])
            both = side.clip(0).prod(1)
            rest = rest[1:][both <= iou * ((a[2:] - a[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(1) - both)]
    return np.array(keep, int)


def collect(m, levels, images, count, skip):
    """Per level: pooled features and largest logits of all tiles; positions above the lowest threshold as
    [level, picture, class, box, logit, tile row, tile column]."""
    pool, top, found, batch, n = [[] for _ in levels], [[] for _ in levels], [], [], 0

    def flush():
        nonlocal n
        maps = m.new_maps(torch.stack(batch).float() / 255)
        for i, o in enumerate(m.ops):
            m.store(maps, o[3], m.run(i, maps)[1])
        for l, (stride, x, out, box) in enumerate(levels):
            y, d = m.view(maps, out), distances(m, maps, box)
            pool[l].append(tilepool4(m.view(maps, x)).half())
            top[l].append(F.max_pool2d(y.amax(1, keepdim=True), 4, ceil_mode=True))
            p, c, r, q = torch.nonzero(y > LOGITS[0], as_tuple=True)
            d = d[p, :, r, q]
            corners = [(q + .5 - d[:, 0]) * stride, (r + .5 - d[:, 1]) * stride, (q + .5 + d[:, 2]) * stride, (r + .5 + d[:, 3]) * stride]
            found.append(torch.stack([torch.full_like(p, l), p + n, c, *corners, y[p, c, r, q], r // 4, q // 4], 1).double())
        n += len(batch)
        batch.clear()
        print(f"\r{n} pictures", end="", file=sys.stderr, flush=True)
    for k, im in enumerate(pictures(images, count, skip)):
        batch.append(torch.from_numpy(letterbox(im, m.width, m.height)).permute(2, 0, 1))
        if len(batch) == 8:
            flush()
    if batch:
        flush()
    print(file=sys.stderr)
    return [torch.cat(v) for v in pool], [torch.cat(v) for v in top], torch.cat(found).numpy()


def train(x, y, epochs=30, size=50):
    """x: features [pictures][channels][rows][columns], y: largest logits. Tells for every threshold whether y is above it;
    the answers for different thresholds differ only by a constant, so that one number per tile is enough."""
    sample = x[::max(1, len(x) // 300)].float()
    mean, scale = sample.mean((0, 2, 3)), sample.std((0, 2, 3)).clamp(min=1e-3)
    net = nn.Sequential(nn.Conv2d(x.shape[1], 32, 1), nn.SiLU(), nn.Conv2d(32, 16, 3, 1, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))
    limits = torch.tensor(LOGITS)[:, None, None]
    shift = nn.Parameter(-limits.clone())
    steps = epochs * max(1, len(x) // size)
    opt = torch.optim.AdamW([*net.parameters(), shift], 4e-3, weight_decay=1e-3)
    rate = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    with torch.enable_grad():
        for _ in range(steps):
            i = torch.randint(len(x), (size,))
            a, b = x[i].float(), y[i]
            if torch.rand(()) < 0.5:
                a, b = a.flip(3), b.flip(3)
            score = net((a - mean[:, None, None]) / scale[:, None, None])
            loss = F.binary_cross_entropy_with_logits(score + shift, (b > limits).float(), pos_weight=torch.tensor(20.))
            opt.zero_grad()
            loss.backward()
            opt.step()
            rate.step()
    first = net[0]      # takes the features as they are
    first.bias -= (first.weight[:, :, 0, 0] * mean / scale).sum(1)
    first.weight /= scale[:, None, None]
    return net


def margin(cuts):
    """a, b so that a cut + b is not below the logit of its threshold and as little as possible above it."""
    best = None
    for i in range(len(cuts)):
        for j in range(i):
            a = (LOGITS[i] - LOGITS[j]) / max(cuts[i] - cuts[j], 1e-6)
            b = max(t - a * c for t, c in zip(LOGITS, cuts))
            excess = sum(a * c + b - t for t, c in zip(LOGITS, cuts)) / a      # in units of the scores
            if best is None or excess < best[0]:
                best = excess, a, b
    return best[1:]


def insert(m, level, net):
    """Adds the predictor in front of the class branch."""
    stride, x, out, _ = level
    at = branch(m, out)[0][0]

    def add(kind, c, k=0, act=0, values=0):
        nonlocal at, x
        _, h, w = m.shape(x)
        m.buffers.append([c, (h + 3) // 4, (w + 3) // 4] if kind == TILEPOOL4 else [c, h, w])
        m.tensors.append([len(m.buffers) - 1, 0, c])
        m.ops.insert(at, [kind, x, NONE, len(m.tensors) - 1, k, k > 0, k // 2, act, values, 0, NONE, 0])
        at, x = at + 1, len(m.tensors) - 1
    add(TILEPOOL4, 2 * m.shape(x)[0])
    layers = [l for l in net if isinstance(l, nn.Conv2d)]
    for l in layers:
        v = torch.cat([l.weight.flatten(), l.bias]).detach().float().numpy()
        add(CONV, l.out_channels, l.kernel_size[0], int(l is not layers[-1]), len(m.values))
        m.values = np.concatenate([m.values, v.view(np.uint32)])
    m.outputs.append([x, TILES, stride])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("images")
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first so many pictures, for tests")
    ap.add_argument("--keep", type=float, default=0.998)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    m = Model(a.model)
    if any(r == TILES for _, r, _ in m.outputs):
        sys.exit("the model has a predictor already")
    levels = []
    for out, role, stride in m.outputs:
        if role == CLASSES:
            box, = [t for t, r, s in m.outputs if r in (BOX, DISTRIBUTIONS) and s == stride]
            levels.append((stride, branch(m, out)[1], out, box))
    pool, top, found = collect(m, levels, a.images, a.count, a.skip)
    test = np.arange(len(pool[0])) % 4 == 3
    found = found[test[found[:, 1].astype(int)]]
    found = found[np.argsort(-found[:, 7], kind="stable")]
    if m.header[6] & NMS:               # what remains does not depend on the threshold: better boxes come first
        found = found[np.sort(suppress(found[:, 1:7]))]
    for l, level in enumerate(levels):
        net = train(pool[l][~test], top[l][~test])
        score = torch.cat([net(x.float()) for x in pool[l].split(50)])[:, 0].numpy()
        q = found[found[:, 0] == l]
        at = score[q[:, 1].astype(int), q[:, 8].astype(int), q[:, 9].astype(int)]
        cuts = [np.quantile(at[q[:, 7] > t], 1 - a.keep, method="lower") if (q[:, 7] > t).any() else score.min() for t in LOGITS]
        scale, shift = margin(cuts)
        net[-1].weight *= scale
        net[-1].bias *= scale
        net[-1].bias += shift
        insert(m, level, net)
        rest = " ".join(f"{100 * (score[test] * scale + shift >= t).mean():.1f}" for t in LOGITS)
        print(f"stride {level[0]}: {len(q)} detections, share of tiles to compute at the thresholds {THRESHOLDS}: {rest} %", flush=True)
    m.save(a.out)


if __name__ == "__main__":
    main()
