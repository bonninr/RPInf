"""Let a model compute its 1x1 and strided 3x3 convolutions in 8-bit integers, which is up to twice as fast, and the products of the
transformer layers of D-FINE. (RF-DETR: detr.py --images.)

Usage: quantize.py model.rpy out.rpy [images] [--count 64] [--classes] [--keep 12 14]      (needs: pip install torch numpy pillow)
images: a folder or a zip file with pictures like those the model will see; they set the range of every channel and the
rounding of the weights. Without them 128 photos of COCO do, see photos.py. The outputs stay in fp16, and so do layers without an
activation that 8 bits would make too noisy: all of them in a network that classifies whole pictures, which also sees the middle of the pictures here instead of all with a border.
--classes: also the layers that give the class logits. Measure the accuracy then: one network lost nothing, another one a lot.
--keep: numbers of more layers that stay in fp16
--wider: ranges of the inputs of transformer layers are so much larger than in the pictures; 1.5 if it is left out
"""
import argparse
import io
import os
import sys
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

if __package__:
    from .coco_run import stretch
    from .convert import CLASSES, CONV, SCORES, STRETCHED, quantized
    from .photos import photos
    from .replay import TOKENS, Model, transformers
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from coco_run import stretch
    from convert import CLASSES, CONV, SCORES, STRETCHED, quantized
    from photos import photos
    from replay import TOKENS, Model, transformers


PHOTOS = "photos of COCO"       # in the place of a folder: those of photos.py


def pictures(path, count, skip=0):
    """Evenly spread over the sorted names without the first ones."""
    path = photos() if path == PHOTOS else path
    z = zipfile.ZipFile(path) if os.path.isfile(path) else None
    names = sorted(n for n in (z.namelist() if z else os.listdir(path)) if n.lower().endswith((".jpg", ".jpeg", ".png")))[skip:]
    for n in names[::max(1, len(names) // count)][:count]:
        yield Image.open(io.BytesIO(z.read(n)) if z else os.path.join(path, n)).convert("RGB")


def letterbox(im, width, height):
    s = min(width / im.width, height / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    a = np.full((height, width, 3), 114, np.uint8)
    y, x = (height - im.height) // 2, (width - im.width) // 2
    a[y:y + im.height, x:x + im.width] = np.asarray(im)
    return a


def middle(im, width, height):
    s = max(width / im.width, height / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    x, y = (im.width - width) // 2, (im.height - height) // 2
    return np.array(im.crop((x, y, x + width, y + height)))


def least_squares(w, h):
    """Integers near w [out][in] that change the outputs least, h = mean of x x^T over inputs x: one input after the other is
    rounded, and the inputs still to come make up for its error (the method of Optimal Brain Surgeon, as in GPTQ)."""
    k = len(h)
    order = torch.argsort(h.diagonal(), descending=True)
    h, w = h[order][:, order], w[:, order].clone()
    h = h + torch.eye(k, dtype=h.dtype) * (0.01 * h.diagonal().mean() + 1e-9)
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    q = torch.zeros_like(w)
    for a in range(0, k, 32):
        e = min(k, a + 32)
        errors = torch.zeros(len(w), e - a, dtype=w.dtype)
        for j in range(a, e):
            q[:, j] = w[:, j].round().clamp(-127, 127)
            errors[:, j - a] = (w[:, j] - q[:, j]) / u[j, j]
            w[:, j + 1:e] -= errors[:, j - a, None] * u[j, j + 1:e]
        w[:, e:] -= errors @ u[a:e, e:]
    return q[:, torch.argsort(order)]


def samples(x, k, stride, pad, count, rng):
    """Inputs [count][channels * k * k] of random output pixels."""
    x = F.pad(x[0], [pad] * 4)
    h, w = ((n - k) // stride + 1 for n in x.shape[1:])
    p = torch.from_numpy(rng.choice(h * w, min(count, h * w), replace=False))
    r, c = p // w * stride, p % w * stride
    return torch.stack([x[:, r + i, c + j] for i in range(k) for j in range(k)], 2).permute(1, 0, 2).flatten(1)


def products(m):
    """The transformer layers that have products with weights or attention, by their number."""
    detr = transformers()
    assert all(o[0] not in (detr.PATCH, detr.WINDOWS) for o in m.ops), "RF-DETR: use detr.py --images for 8 bits"
    assert all(o[10] != 1 for o in m.ops if o[0] >= TOKENS), "this file has its weights in fp32: it is only a reference"
    return {i: m.layer(i) for i, o in enumerate(m.ops) if o[0] in (detr.LINEAR, detr.FEED, detr.GATE, detr.ATTEND)}


def sensitive(m):
    """Layers of D-FINE that stay in fp16. Measured one by one: how far 8 bits in one layer move the class logits near a threshold, against
    the time they save. The layers here make two thirds of all the changes and have a tenth of the work: the first convolutions, most of
    those over the smallest map, the linear layers that place the first boxes, and those that read the numbers of boxes."""
    detr = transformers()
    shapes = [m.shape(o[3]) for o in m.ops]
    smallest = min(h for _, h, w in shapes if w > 1)
    start = next(i for i, o in enumerate(m.ops) if o[0] == detr.TOPK)
    numbers = next(i for i, o in enumerate(m.ops) if o[0] == detr.POSITION)
    boxes = {o[3] for o in m.ops if o[0] == detr.POSITION and o[4]}
    keep = set()
    for i, (o, (n, h, w)) in enumerate(zip(m.ops, shapes)):
        size = m.shape(o[1])[0] * n
        if o[0] == CONV and (4 * h >= m.height or h == smallest and (size <= 640 * 256 or not o[7])) or o[0] == detr.FEED and w > 1 \
                or o[0] == detr.LINEAR and (w > 1 and h == smallest or start < i < numbers or o[1] in boxes):
            keep.add(i)
    return keep


@torch.no_grad()
def quantize(model, out, images, count=64, classes=False, keep=(), wider=1.5):
    m = Model(model)
    tokens = products(m) if any(o[0] >= TOKENS for o in m.ops) else {}
    keep = {*keep, *(sensitive(m) if tokens else ())}
    outputs = {m.tensors[t][0]: role for t, role, _ in m.outputs}
    role = [outputs.get(m.tensors[o[3]][0]) for o in m.ops]
    whole = SCORES in role
    # Without the one that reads the picture: convert.py rounds it. Without those behind a global average: one position gives too few samples and takes no time.
    todo = [i for i, o in enumerate(m.ops) if o[0] == CONV and i not in keep and o[1] and (o[7] or not whole) and role[i] in ([None, CLASSES] if classes else [None]) and (o[4] == 1 or o[5] == 2) and m.shape(o[3])[1] > 1]
    tokens = {i: l for i, l in tokens.items() if i not in keep}
    seen, inputs, rng = {}, {i: [] for i in [*todo, *((i, j) for i, l in tokens.items() for j in range(len(l.products)))]}, np.random.default_rng(0)

    def look(key, now, some):
        inputs[key].append(some.half())
        now = [v.double().numpy() for v in now]
        seen[key] = [f(p, q) for f, p, q in zip((np.minimum, np.maximum) * 2, seen.get(key, now), now)]

    def product(i):
        def see(l, j, x, y):            # of a transformer layer: rows of inputs and outputs
            look((i, j), [v for u in (x, y) for v in u.aminmax(dim=0)], x[torch.from_numpy(rng.choice(len(x), min(128, len(x)), replace=False))])
        return see
    size = m.width, m.height
    prepare = middle if whole else (lambda *a: stretch(*a)[0]) if m.header[6] & STRETCHED else letterbox
    for im in pictures(images, count):
        maps = m.new_maps(torch.from_numpy(prepare(im, *size)).permute(2, 0, 1)[None].float() / 255)
        for i, o in enumerate(m.ops):
            if i in tokens:
                m.store(maps, o[3], m.token(i, maps, product(i)))
                continue
            raw, r = m.run(i, maps)
            if i in todo:
                look(i, [v for x in (m.inputs(i, maps), raw) for v in x[0].flatten(1).aminmax(dim=1)], samples(m.inputs(i, maps), *o[4:7], 128, rng))
            m.store(maps, o[3], r)
    more, at, noises = [], len(m.values), {}

    def rounding(x, w, inv, zero, key):
        """What quantized() rounds the weights with, given samples x of the inputs."""
        q = ((x * inv).round() + zero).clamp(-128, 127) - zero

        def rounded(a, unit):
            w8 = least_squares(torch.from_numpy(a).flatten(1), q.T @ q / len(q))
            error = x @ torch.from_numpy(w).flatten(1).T - q @ (w8 * torch.from_numpy(unit)[:, None]).T
            noises[key] = float((error.var(0).sum() / (x @ torch.from_numpy(w).flatten(1).T).var(0).sum()) ** 0.5)     # relative to the output
            return w8.reshape(a.shape).numpy(), error.mean(0).numpy()
        return rounded
    for i in todo:
        lo, hi, out_lo, out_hi = seen[i]
        lo, hi = np.minimum(lo, 0), np.maximum(hi, 0)
        if role[i] == CLASSES:                      # the pictures may not show objects of every class
            lo, hi, out_lo, out_hi = (np.full_like(v, f(v)) for f, v in ((np.min, lo), (np.max, hi), (np.min, out_lo), (np.max, out_hi)))
        inv = (255 / np.maximum(hi - lo, 0.01)).astype(np.float16)
        w, b = (v.double().numpy() for v in m.weights(i))
        zero = np.round(-128 - lo * inv).clip(-128, 127)
        x = torch.cat(inputs.pop(i)).double()
        taps = m.ops[i][4] ** 2
        per_input = lambda v: torch.from_numpy(np.repeat(v.astype(np.float64), taps))
        v = quantized(w, b, inv, zero, out_lo, out_hi, m.ops[i][7], rounding(x, w, per_input(inv), per_input(zero), i))
        if noises[i] > 0.015 and not m.ops[i][7] and role[i] is None and not tokens:
            continue
        m.ops[i][10] = at
        more.append(v.view(np.uint32))
        at += len(v)
    convolutions = len(more)
    for i, l in tokens.items():
        l.quant = []
        for j, (w, b) in enumerate(l.products):
            lo, hi, *limits = seen[i, j]
            lo, hi = np.minimum(lo, 0) * (1 if len(l.products) > 1 and j else wider), np.maximum(hi, 0) * wider       # behind an activation the lower end is known
            inv = (255 / np.maximum(hi - lo, 0.01)).astype(np.float16)
            zero = np.round(-128 - lo * inv.astype(np.float64)).clip(-128, 127)
            x, w = torch.cat(inputs.pop((i, j))).double(), w[:, :, None, None].astype(np.float64)
            # GELU and the like end near 0; the logarithms of shares need all of their range
            l.quant.append(quantized(w, b.astype(np.float64), inv, zero, *limits, 0, rounding(x, w, *(torch.from_numpy(v.astype(np.float64)) for v in (inv, zero)), (i, j))))
        v = np.concatenate([np.asarray(v, np.float32).ravel() for v in transformers().parts(l)]) if l.quant else np.zeros(0, np.float32)
        m.ops[i][10] = 0
        if l.quant:
            m.ops[i][8] = at
            more.append(v.view(np.uint32))
            at += len(v)
    if tokens:
        m.compact(*more)
        more = []
    m.save(out, *more)
    print(f"{convolutions} convolutions in 8 bits" + f", {sum(len(l.products) for l in tokens.values())} products of transformer layers" * bool(tokens))
    return noises


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("images", nargs="?", default=PHOTOS)
    ap.add_argument("--count", type=int)
    ap.add_argument("--classes", action="store_true")
    ap.add_argument("--keep", type=int, nargs="*", default=[])
    ap.add_argument("--wider", type=float, default=1.5)
    a = ap.parse_args()
    quantize(a.model, a.out, a.images, a.count or (128 if a.images == PHOTOS else 64), a.classes, a.keep, a.wider)


if __name__ == "__main__":
    main()
