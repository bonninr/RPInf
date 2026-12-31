"""Convert an ONNX export of RF-DETR (detection) into an RPInf model. convert.py calls this for such graphs; on its own:

Usage: detr.py model.onnx out.rpy [--queries 300] [--images folder or zip [--count 32] | --wide]      (needs: pip install onnx numpy; torch, pillow for --images)
--queries: of the 300 of the network, the best ones by their class score go through the decoder
--images: compute the products with weights in 8-bit integers. The pictures set the range of every channel
--wide: leave all weights in fp32. Such a file is only the reference of tests/precision.cpp

A picture has to fill the whole input of the network, without keeping its proportions (flag 8). Classes that COCO does not use are left out.

The file has the format of convert.py. Its operations from 20 on work on tokens: maps with one token per row and a width of 1. Where the network
attends within windows, the tokens of a window follow each other, a class token first. Boxes are 4 floats in the place of 8 channels: centre and
size as fractions of the picture. Fields of the operations are kernel k, stride s, activation a (1 SiLU, 2 ReLU, 3 GELU), extra, quantized (0: products
in 8 bits, 0xffffffff: in fp16, 1: weights and tables in fp32) and, in the last word, a third input or 0xffffffff:
    20 patch      x = the picture; k x k pixels, (their bytes - 128) / 256 in the order y, x, colour, through a product -> map of patches
    21 windows    x = map of patches; s windows per side; out = tokens of x + table [tokens][c]; class tokens: only the table
    22 unwindow   the way back: norm(tokens) as a map
    23 norm       out = a((x - mean) / deviation * g + h) over the channels of each pixel
    24 linear     out = a(W n(x + y) + b); z: out = z + scale * that. k: 1 = n is a norm, 2 = there is a y
    25 feed       out = x + scale * (V a(W n(x) + b) + c), s channels in the middle. k: 1 = n is a norm
    26 attend     queries x, keys y, values z; k heads, windows of s tokens, extra = scale of the scores (f32 bits); quantized as for products
    27 topk       x = class logits, y = features: the pixels with the largest logit, best first: their features and boxes from table [pixels][4]
    28 move       x = d, y = boxes: centre + d size, size e^d; k = 1: a second time by table [boxes][4]
    29 position   x = boxes: sines and cosines, taking turns, of y, x, width, height times table [c / 4]
    30 sample     x = per head and point offsets x, y, then per head and point weights; y = map of values; z = boxes; k heads, s points
    31 constant   out = table [tokens][c]; x is not read
Their values follow each other from the weight offset on: norm g, h, epsilon; scale; table, in fp16 for windows and constant; then per product, in
fp16 b in f32, W [out][in] in fp16, else inv, zero, unit, start, b and W [out][in] in 8 bits as quantized() in convert.py. All outputs of a network
with queries have one row per query: class logits, and role 12, boxes.
"""
import argparse
import os
import re
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper

if __package__:
    from . import convert as base
    from .coco_run import CATEGORY, stretch
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import convert as base
    from coco_run import CATEGORY, stretch

CONV, PATCH, WINDOWS, UNWINDOW, NORM, LINEAR, FEED, ATTEND, TOPK, MOVE, POSITION, SAMPLE, CONSTANT, GATE, SIDES, QUALITY = 0, *range(20, 35)
CLASSES, QUERY_BOXES = 1, 12
STRETCHED = 8
SILU, RELU, GELU = 1, 2, 3
NONE = 0xFFFFFFFF
T = base.T
MEAN, DEVIATION = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class Layer:
    def __init__(self, kind, x, out, y=None, z=None, k=0, s=0, act=0, scale=None, norm=None, table=None, products=(), extra=0.0):
        self.kind, self.x, self.y, self.z, self.out, self.k, self.s, self.act, self.extra = kind, x, y, z, out, k, s, act, extra
        self.norm, self.scale, self.table = norm, scale, table
        self.products = [(np.asarray(w, np.float64), np.asarray(b, np.float64)) for w, b in products]     # W [out][in], b
        assert all(w.shape[0] == len(b) for w, b in self.products), "a product and what is added to it have different sizes"
        self.quant = None               # per product what quantized() returns


class Parameters:
    """What a graph multiplies with and adds, found by the names of the parameters: an export keeps those of the biases, not of all weights."""

    def __init__(self, g):
        self.const = {i.name: i for i in g.initializer}
        self.made = {o: n for n in g.node for o in n.output}
        self.users = {}
        for n in g.node:
            for i in n.input:
                self.users.setdefault(i, []).append(n)

    def value(self, name):
        return numpy_helper.to_array(self.const[name]).astype(np.float64)

    def product(self, add):             # W, b of an addition behind a product
        w = self.made[next(i for i in add.input if i not in self.const)]
        assert w.op_type == "MatMul" and w.input[1] in self.const, w
        return self.value(w.input[1]).T, self.value(next(i for i in add.input if i in self.const))

    def linear(self, name):
        n = self.users[f"model.{name}.bias"][0]
        if n.op_type == "Gemm":
            at = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            w = self.value(n.input[1])
            return (w if at.get("transB", 0) else w.T), self.value(n.input[2])
        return self.product(n)

    def norm(self, name):
        n = self.users[f"model.{name}.weight"][0]
        return self.value(n.input[1]), self.value(n.input[2]), next(a.f for a in n.attribute if a.name == "epsilon")

    def count(self, pattern):
        return 1 + max(int(m[1]) for m in (re.match(pattern, i) for i in self.const) if m)


def is_detr(g):
    return any("cross_attn.sampling_offsets" in i.name for i in g.initializer) and any("position_embeddings" in i.name for i in g.initializer)


def build(model, queries, all_classes=False):
    """all_classes: also those that COCO does not use. The layers of the network, its class logits and its boxes. Everything is found by the names of the parameters."""
    g, p = model.graph, Parameters(model.graph)
    const, made, value, product, linear, norm, count = p.const, p.made, p.value, p.product, p.linear, p.norm, p.count
    width = g.input[0].type.tensor_type.shape.dim[3].dim_value
    assert width and width == g.input[0].type.tensor_type.shape.dim[2].dim_value, "the export has to have a fixed, square size"
    users = p.users
    layers = []

    def add(kind, x, out, *a, **k):
        layers.append(Layer(kind, x, out, *a, **k))
        return out

    # the picture as tokens
    e = "backbone.0.encoder.encoder."
    w, b = value(f"model.{e}embeddings.patch_embeddings.projection.weight"), value(f"model.{e}embeddings.patch_embeddings.projection.bias")
    C, _, P, _ = w.shape
    grid = width // P
    side = 2                            # windows along one side: the network is trained so
    span = grid // side
    n = span * span + 1                 # tokens of a window
    N = side * side * n
    b = b + (w / DEVIATION[:, None, None] * (128 / 255 - MEAN[:, None, None])).sum((1, 2, 3))
    w = (w / DEVIATION[:, None, None] * 256 / 255).transpose(0, 2, 3, 1).reshape(C, -1)
    image = T(3, width, width)
    patches = add(PATCH, image, T(C, grid, grid), k=P, products=[(w, b)])
    place = value(f"model.{e}embeddings.position_embeddings")[0]
    assert len(place) == grid * grid + 1 and width % P == 0 and grid % side == 0, "the export has position embeddings of another size"
    first, place = place[0] + value(f"model.{e}embeddings.cls_token")[0, 0], place[1:].reshape(grid, grid, C)
    table = np.stack([np.concatenate([first[None], place[y:y + span, x:x + span].reshape(-1, C)]) for y in range(0, grid, span) for x in range(0, grid, span)])
    x = add(WINDOWS, patches, T(C, N, 1), s=side, table=table.reshape(-1, C))

    # the backbone
    outputs = {}                        # block -> place among the inputs of the projector
    for m in (n for n in g.node if n.op_type == "LayerNormalization" and "encoder/layernorm" in n.name):
        outputs[int(re.search(r"layer\.(\d+)/", made[m.input[0]].name)[1])] = len(outputs)
    features = T(C * len(outputs), grid, grid)
    heads = C // 64
    for i in range(max(outputs) + 1):
        p = f"{e}encoder.layer.{i}."
        first = users[f"model.{p}norm1.weight"][0]
        every = made[first.input[0]].op_type == "Reshape"       # this block attends over all windows
        qkv = [m for m in users[first.output[0]] if m.op_type == "MatMul"]
        a = [f"{p}attention.attention.{q}" for q in ("query", "key", "value")]
        if len(qkv) == 1:                   # one product for all three
            a = value(qkv[0].input[1]).T, np.concatenate([value(f"model.{q}.bias") for q in a])
        else:
            a = tuple(np.concatenate(v) for v in zip(*(linear(q) for q in a)))
        maps = T(3 * C, N, 1)
        add(LINEAR, x, maps, k=1, norm=norm(p + "norm1"), products=[a])
        y = add(ATTEND, *[T(C, N, 1, maps, 0), T(C, N, 1), T(C, N, 1, maps, C), T(C, N, 1, maps, 2 * C)], k=heads, s=N if every else n, extra=64 ** -0.5)
        x = add(LINEAR, y, T(C, N, 1), z=x, scale=value(f"model.{p}layer_scale1.lambda1"), products=[linear(p + "attention.output.dense")])
        x = add(FEED, x, T(C, N, 1), k=1, s=4 * C, act=GELU, norm=norm(p + "norm2"), scale=value(f"model.{p}layer_scale2.lambda1"), products=[linear(p + "mlp.fc1"), linear(p + "mlp.fc2")])
        if i in outputs:
            add(UNWINDOW, x, T(C, grid, grid, features, C * outputs[i]), s=side, norm=norm(e + "layernorm"))

    # the projector: convolutions with a normalization over the channels in front of the activation
    p = "backbone.0.projector.stages.0."

    def conv(name, x, out=None):
        w = value(f"model.{p}0.{name}.conv.weight")
        b = value(f"model.{p}0.{name}.conv.bias") if f"model.{p}0.{name}.conv.bias" in const else np.zeros(len(w))
        y = add(CONV, x, T(len(w), grid, grid), k=w.shape[2])
        layers[-1].weights = w, b
        return add(NORM, y, out or T(len(w), grid, grid), act=SILU, norm=norm(f"{p}0.{name}.bn"))
    steps = count(re.escape(f"model.{p}0.m.") + r"(\d+)\.")
    D = len(value(f"model.{p}0.cv1.bn.weight"))
    parts = T(D // 2 * (2 + steps), grid, grid)
    conv("cv1", features, T(D, grid, grid, parts, 0))
    y = T(D // 2, grid, grid, parts, D // 2)
    for i in range(steps):
        y = conv(f"m.{i}.cv2", conv(f"m.{i}.cv1", y), T(D // 2, grid, grid, parts, D // 2 * (2 + i)))
    memory = add(NORM, conv("cv2", parts), T(D, grid, grid), norm=norm(p + "1"))

    # the best positions become queries
    def mlp(name, x, steps, last=None):
        for i in range(steps):
            w, b = linear(f"{name}.layers.{i}")
            x = add(LINEAR, x, last if last and i == steps - 1 else T(len(w), x.h, x.w), act=RELU if i < steps - 1 else 0, products=[(w, b)])
        return x
    t = "transformer."
    seen = add(NORM, add(LINEAR, memory, T(D, grid, grid), products=[linear(t + "enc_output.0")]), T(D, grid, grid), norm=norm(t + "enc_output_norm.0"))
    w, b = linear(t + "enc_out_class_embed.0")
    logits = add(LINEAR, seen, T(len(w), grid, grid), products=[(w, b)])
    yy, xx = np.mgrid[:grid, :grid].reshape(2, -1)
    boxes = np.stack([(xx + 0.5) / grid, (yy + 0.5) / grid, np.full(grid * grid, 0.05), np.full(grid * grid, 0.05)], 1)
    best = add(TOPK, logits, T(D + 8, queries, 1), seen, table=boxes)
    learned = {i.shape[1:]: i for i in (value(n.input[0]) for n in g.node if n.op_type == "Expand" and n.input[0] in const) if i.ndim == 3 and i.shape[1] >= queries}
    shift, start = (next(v[0, :queries] for s, v in learned.items() if s[1] == c) for c in (4, D))
    ref = add(MOVE, mlp(t + "enc_out_bbox_embed.0", T(D, queries, 1, best, 0), 3), T(8, queries, 1), T(8, queries, 1, best, D), k=1, table=shift)

    # the decoder
    d = t + "decoder."
    factors = 2 * np.pi / 10000 ** (2 * (np.arange(128) // 2) / 128)
    place = mlp(d + "ref_point_head", add(POSITION, ref, T(4 * 128, queries, 1), table=factors), 2)
    x = add(CONSTANT, ref, T(D, queries, 1), table=start)
    for i in range(count(re.escape(f"model.{d}layers.") + r"(\d+)\.")):
        p = f"{d}layers.{i}."
        at = "/model/" + p.replace("decoder.layers.", "decoder/layers.").replace("transformer.", "transformer/")[:-1] + "/self_attn/"
        q, k, v = (product(next(m for m in g.node if m.name == at + s)) for s in ("Add", "Add_1", "Add_2"))
        maps, ones = T(2 * D, queries, 1), np.ones(D)
        add(LINEAR, x, maps, place, k=2, products=[(np.concatenate([q[0], k[0]]), np.concatenate([q[1], k[1]]))])
        values = add(LINEAR, x, T(D, queries, 1), products=[v])
        y = add(ATTEND, T(D, queries, 1, maps, 0), T(D, queries, 1), T(D, queries, 1, maps, D), values, k=8, s=queries, extra=(D // 8) ** -0.5)
        x = add(LINEAR, y, T(D, queries, 1), z=x, scale=ones, products=[linear(p + "self_attn.out_proj")])
        x = add(NORM, x, T(D, queries, 1), norm=norm(p + "norm1"))
        o, a = linear(p + "cross_attn.sampling_offsets"), linear(p + "cross_attn.attention_weights")
        assert len(o[0]) == 64 and len(a[0]) == 32
        how = add(LINEAR, x, T(96, queries, 1), place, k=2, products=[(np.concatenate([o[0], a[0]]), np.concatenate([o[1], a[1]]))])
        values = add(LINEAR, memory, T(D, grid, grid), products=[linear(p + "cross_attn.value_proj")])
        y = add(SAMPLE, how, T(D, queries, 1), values, ref, k=16, s=2)
        x = add(LINEAR, y, T(D, queries, 1), z=x, scale=ones, products=[linear(p + "cross_attn.output_proj")])
        x = add(NORM, x, T(D, queries, 1), norm=norm(p + "norm2"))
        a, b = linear(p + "linear1"), linear(p + "linear2")
        x = add(FEED, x, T(D, queries, 1), s=len(a[0]), act=RELU, scale=ones, products=[a, b])
        x = add(NORM, x, T(D, queries, 1), norm=norm(p + "norm3"))
    x = add(NORM, x, T(D, queries, 1), norm=norm(d + "norm"))
    w, b = linear("class_embed")
    if len(w) == 91 and not all_classes:
        w, b = w[CATEGORY], b[CATEGORY]
    classes = add(LINEAR, x, T(len(w), queries, 1), products=[(w, b)])
    return layers, classes, add(MOVE, mlp("bbox_embed", x, 3), T(8, queries, 1), ref)


def compute(l, get, picture=None, see=lambda layer, i, x, y: None):
    """The outputs [pixels][channels] of a layer in torch. get(map) gives its inputs in the same form."""
    import torch
    import torch.nn.functional as F
    f = lambda v: torch.from_numpy(np.asarray(v)).float()
    act = {0: lambda v: v, SILU: F.silu, RELU: F.relu, GELU: F.gelu}
    c, h, w = l.out.c, l.out.h, l.out.w

    def norm(v):
        return F.layer_norm(v, v.shape[-1:], f(l.norm[0]), f(l.norm[1]), l.norm[2]) if l.norm else v

    def product(i, v):
        w, b = l.products[i]
        y = v @ f(w).T + f(b)
        see(l, i, v, y)
        return y
    move = lambda b, d: torch.cat([d[:, :2] * b[:, 2:] + b[:, :2], d[:, 2:].exp() * b[:, 2:]], 1)
    boxes = lambda b: torch.cat([b, torch.zeros(len(b), 4)], 1)         # in the place of 8 channels
    if l.kind == CONV:
        p = l.k // 2
        u = F.unfold(get(l.x).T.reshape(1, l.x.c, h, w), l.k, padding=p)[0].T                # [pixels][channels k k]
        y = u @ f(l.weights[0]).flatten(1).T + f(l.weights[1])
        see(l, 0, u, y)
        return y
    if l.kind == PATCH:
        v = (f(picture) - 128) / 256
        return product(0, v.reshape(h, l.k, w, l.k, 3).transpose(1, 2).reshape(h * w, -1))
    if l.kind == WINDOWS:
        s = l.x.w // l.s
        v = get(l.x).reshape(l.s, s, l.s, s, c).transpose(1, 2).reshape(l.s ** 2, s * s, c)
        return torch.cat([torch.zeros(l.s ** 2, 1, c), v], 1).reshape(-1, c) + f(l.table)
    if l.kind == UNWINDOW:
        s = w // l.s
        return norm(get(l.x)).reshape(l.s ** 2, -1, c)[:, 1:].reshape(l.s, l.s, s, s, c).transpose(1, 2).reshape(-1, c)
    if l.kind == NORM:
        return act[l.act](norm(get(l.x)))
    if l.kind == LINEAR:
        y = act[l.act](product(0, norm(get(l.x) + (get(l.y) if l.y else 0))))
        return get(l.z) + f(l.scale) * y if l.z else y
    if l.kind == FEED:
        return get(l.x) + f(l.scale) * product(1, act[l.act](product(0, norm(get(l.x)))))
    if l.kind == ATTEND:
        q, k, v = (get(t).reshape(h * w // l.s, l.s, l.k, -1).transpose(1, 2) for t in (l.x, l.y, l.z))
        return (torch.softmax(q @ k.transpose(2, 3) * l.extra, -1) @ v).transpose(1, 2).reshape(h * w, c)
    if l.kind == TOPK:
        x, y = (torch.cat([get(t) for t in maps]) if isinstance(maps, list) else get(maps) for maps in (l.x, l.y))
        best = torch.where(f(l.table)[:, 2] > 0, x.amax(1), -torch.inf).topk(h).indices
        return torch.cat([y[best], boxes(f(l.table)[best])], 1)
    if l.kind == MOVE:
        b, d = get(l.y)[:, :4], get(l.x)
        return boxes((d + b.clamp(1e-5, 1 - 1e-5).logit()).sigmoid() if l.k == 2 else move(move(b, d), f(l.table)) if l.k else move(b, d))
    if l.kind == POSITION:
        if l.k:
            return boxes(get(l.x)[:, :4])
        v = get(l.x)[:, [1, 0, 2, 3], None] * f(l.table)
        return torch.stack([v[..., 0::2].sin(), v[..., 1::2].cos()], -1).flatten(1)
    if l.kind == SAMPLE:
        how, b, n = get(l.x), get(l.z), l.k * l.s
        a = torch.softmax(how[:, 2 * n:].reshape(h, l.k, l.s), -1).transpose(0, 1)
        at = (b[:, None, None, :2] + how[:, :2 * n].reshape(h, l.k, l.s, 2) / l.s * 0.5 * b[:, None, None, 2:4]).transpose(0, 1) * 2 - 1
        y, first = 0, 0
        for m, n in zip(l.y, l.points) if isinstance(l.y, list) else [(l.y, l.s)]:
            v = F.grid_sample(get(m).T.reshape(l.k, c // l.k, m.h, m.w), at[:, :, first:first + n], mode="bilinear", padding_mode="zeros", align_corners=False)  # [head][channel][query][point]
            y = y + (v * a[:, None, :, first:first + n]).sum(-1).permute(2, 0, 1).reshape(h, c)
            first += n
        return y
    if l.kind == GATE:
        a, b = get(l.x).chunk(2, 1)
        g, h = product(0, get(l.x)).sigmoid().chunk(2, 1)
        return norm(g * a + h * b)
    if l.kind == SIDES:
        d, b = (torch.softmax(get(l.x).reshape(h, 4, -1), -1) * f(l.table)).sum(-1), get(l.y)
        return boxes(torch.cat([b[:, :2] + b[:, 2:4] * (d[:, 2:] - d[:, :2]) / 2, b[:, 2:4] * (1 + d[:, 2:] + d[:, :2])], 1))
    if l.kind == QUALITY:
        best = torch.softmax(get(l.x).reshape(h, 4, -1), -1).topk(l.k).values
        return F.pad(torch.cat([best, best.mean(-1, keepdim=True)], -1).flatten(1), (0, c - 4 * (l.k + 1)))
    assert l.kind == CONSTANT
    return f(l.table)


def run(layers, picture, see=lambda layer, i, x, y: None, change=lambda layer, y: y):
    """The network in torch, picture: bytes [height][width][3]. see(layer, number of the product, inputs, outputs) looks at every product,
    change(layer, outputs) may put others in their place.
    Returns a function that gives the values [pixels][channels] of a map."""
    import torch
    maps = {}

    def get(t):
        r, at = t.root()
        return maps[id(r)][:, at:at + t.c]
    for l in layers:
        r, at = l.out.root()
        maps.setdefault(id(r), torch.zeros(r.h * r.w, r.c))[:, at:at + l.out.c] = change(l, compute(l, get, picture, see))
    return get


def quantize(layers, pictures):
    """8 bits for all products with weights but those of 3 x 3 convolutions, whose inputs the engine quantizes by itself. Ranges are half as large
    again as in the pictures: single values far outside of the usual range matter here. Weights are rounded so that the outputs change least."""
    import torch
    if __package__:
        from .quantize import least_squares
    else:
        from quantize import least_squares
    seen, scales, sums = {}, {}, {}

    def ranges(l, i, x, y):
        if l.kind == CONV and l.k > 1:
            return
        now = [v.double().numpy() for u in (x, y) for v in u.aminmax(dim=0)]
        seen[id(l), i] = [f(a, b) for f, a, b in zip((np.minimum, np.maximum) * 2, seen.get((id(l), i), now), now)]

    def moments(l, i, x, y):            # of the inputs q as the engine will see them, and the mean of the exact ones
        if (id(l), i) in scales:
            inv, zero = (torch.from_numpy(v).float() for v in scales[id(l), i])
            q = (x * inv + zero).round().clamp(-128, 127) - zero
            for s, v in zip(sums.setdefault((id(l), i), [torch.zeros(len(inv), len(inv)), torch.zeros(len(inv)), torch.zeros(len(inv)), torch.zeros(1)]), (q.T @ q, q.sum(0), x.sum(0), len(x))):
                s += v
    for p in pictures:
        run(layers, p, ranges)
    for l in layers:
        for i in (0, 1):
            if (id(l), i) in seen:
                lo, hi = seen[id(l), i][:2]
                lo, hi = np.minimum(lo, 0) * (1 if l.kind == FEED and i else 1.5), np.maximum(hi, 0) * 1.5         # behind an activation the lower end is known
                inv = (255 / np.maximum(hi - lo, 0.01)).astype(np.float16)
                scales[id(l), i] = inv, np.round(-128 - lo * inv.astype(np.float64)).clip(-128, 127)
                if l.kind == PATCH:
                    scales[id(l), i] = np.full(len(lo), 256), np.zeros(len(lo))
    for p in pictures:
        run(layers, p, moments)
    for l in layers:
        if l.kind == CONV and l.k > 1 or l.kind != CONV and not l.products:
            continue
        l.quant = []
        for i, (w, b) in enumerate([(l.weights[0][:, :, 0, 0], l.weights[1])] if l.kind == CONV else l.products):
            squares, q, x, n = (v.double() / sums[id(l), i][3] for v in sums[id(l), i])

            def rounded(a, unit):       # the mean error goes into b
                w8 = least_squares(torch.from_numpy(a[:, :, 0, 0].astype(np.float64)), squares).numpy()
                return w8.reshape(a.shape), w @ x.numpy() - w8 @ q.numpy() * unit
            act = l.kind == FEED and i == 0 and l.act == GELU
            l.quant.append(base.quantized(w[:, :, None, None], b, *scales[id(l), i], *seen[id(l), i][2:], act, rounded))


def halves(v):
    """Values in fp16, two in the place of one."""
    v = np.asarray(v, np.float16).ravel()
    return np.concatenate([v, np.zeros(len(v) % 2, np.float16)]).view(np.float32)


def parts(l, wide=False):
    """The values of a layer as the file has them."""
    half = np.asarray if wide else halves
    v = [*l.norm[:2], [l.norm[2]]] if l.norm else []
    v += [l.scale] if l.scale is not None else []
    v += [half(l.table) if l.kind in (WINDOWS, CONSTANT) else l.table] if l.table is not None else []
    for i, (w, b) in enumerate(l.products):
        v += [l.quant[i]] if l.quant else [b, half(w)]
    return v


def save(layers, classes, boxes, wide=False):
    buffers, tensors, ids, values, rows = [], [], {}, [], []
    image = layers[0].x

    def tid(t):
        if t is None:
            return NONE
        if id(t) not in ids:
            r, s = t.root()
            if r not in buffers:
                buffers.append(r)
            ids[id(t)] = len(tensors)
            tensors.append((buffers.index(r), s, t.c))
        return ids[id(t)]

    def store(*parts):
        at = sum(map(len, values))
        values.extend(np.asarray(v, np.float32).ravel() for v in parts)
        return at
    tid(image)
    for l in layers:
        if l.kind == CONV:
            at = store(*l.weights)
            rows.append([CONV, tid(l.x), NONE, tid(l.out), l.k, 1, l.k // 2, 0, at, 0, store(l.quant[0]) if l.quant else NONE, 0])
            continue
        rows.append([l.kind, tid(l.x), tid(l.y), tid(l.out), l.k, l.s, 0, l.act, store(*parts(l, wide)), struct.unpack("<I", struct.pack("<f", l.extra))[0], 1 if wide else 0 if l.quant or l.kind == ATTEND and layers[0].quant else NONE, tid(l.z)])
    outs = [(tid(classes), CLASSES, 1), (tid(boxes), QUERY_BOXES, 1)]
    w = np.concatenate(values)
    blob = b"RPY6" + struct.pack("<8I", image.w, len(buffers), len(tensors), len(rows), len(outs), len(w), STRETCHED, image.h)
    blob += b"".join(struct.pack("<3I", t.c, t.h, t.w) for t in buffers) + b"".join(struct.pack("<3I", *t) for t in tensors)
    blob += b"".join(struct.pack("<12I", *r) for r in rows) + b"".join(struct.pack("<3I", *o) for o in outs) + w.tobytes()
    print(f"RF-DETR, {image.w} x {image.h} px, {len(layers)} layers, {classes.h} queries, {classes.c} classes, {'fp32' if wide else '8 bits' if layers[0].quant else 'fp16'}, {len(blob) / 2**20:.1f} MiB")
    return blob


def calibration(model, path, count=32):
    """Pictures of a folder or a zip file as the network sees them."""
    if __package__:
        from . import quantize as images
    else:
        import quantize as images
    size = model.graph.input[0].type.tensor_type.shape.dim[3].dim_value
    return [stretch(p, size, size)[0] for p in images.pictures(path, count)]


def convert(model, queries=300, pictures=(), all_classes=False, wide=False):
    layers, classes, boxes = build(model, queries, all_classes)
    if pictures:
        quantize(layers, pictures)
    return save(layers, classes, boxes, wide)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("out")
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--images")
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--wide", action="store_true")
    a = ap.parse_args()
    model = onnx.load(a.onnx)
    blob = convert(model, a.queries, calibration(model, a.images, a.count) if a.images else [], wide=a.wide and not a.images)
    with open(a.out, "wb") as f:
        f.write(blob)
