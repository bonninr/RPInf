"""Models of tools/convert.py in torch, layer by layer as the runtime computes them, but in fp32. Layers of transformers have
their weights in the file in fp16 or in 8 bits only, unless it was made with --wide."""
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

CONV, ADD, AVGPOOL2, MAXPOOL5, UP2, COPY, DWCONV, ATTENTION, SHUFFLE2, MAXPOOL3, MEAN, TILEPOOL4, MAXPOOL2 = range(13)
NAMES = "conv add avgpool maxpool up copy depthwise attention shuffle halving mean tilepool maxpool2".split()
NAMES += [""] * (20 - len(NAMES)) + "patch windows unwindow norm linear feed attend topk move position sample constant gate sides quality".split()
FLOOR, TOKENS = 4, 20    # the activation with a limit; the first layer of a transformer
NONE = 0xFFFFFFFF


def transformers():
    """detr.py, which needs more packages than the rest of this file."""
    if __package__:
        from . import detr
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import detr
    return detr


def tilepool4(x):
    """Mean, then maximum, of every channel over tiles of 4 x 4 pixels, smaller at the right and the lower edge."""
    return torch.cat([F.avg_pool2d(x, 4, ceil_mode=True), F.max_pool2d(x, 4, ceil_mode=True)], 1)


class Model:
    def __init__(self, path):
        b = open(path, "rb").read()
        assert b[:4] == b"RPY6", "convert the model again"
        self.header = struct.unpack_from("<8I", b, 4)
        self.width, nb, nt, no, nout, nw = self.header[:6]
        self.height = self.header[7] or self.width
        words = np.frombuffer(b, np.uint32, (len(b) - 36) // 4, 36)
        self.buffers, self.tensors, self.ops, self.outputs = [], [], [], []
        for to, n, k in ((self.buffers, nb, 3), (self.tensors, nt, 3), (self.ops, no, 12), (self.outputs, nout, 3)):
            to += words[:n * k].reshape(-1, k).tolist()
            words = words[n * k:]
        self.values = words[:nw].copy()             # f32, kept as bits

    def compact(self, *more):
        """Appends more and leaves out the values that no operation uses any longer."""
        old, new, size, places = np.concatenate([self.values, *more]), [], 0, {}

        def move(at, end):
            nonlocal size
            if (at, end) not in places:
                places[at, end] = size
                new.append(old[at:end])
                size += end - at
            return places[at, end]
        self.values = old
        for i, o in enumerate(self.ops):
            if o[0] >= TOKENS:
                o[8] = move(o[8], self.layer(i).end)
            elif o[0] in (CONV, DWCONV):
                w, b = self.weights(i)
                quant = o[10]
                if quant != NONE:
                    k = w.shape[1]
                    o[10] = move(quant, quant + 2 * k + 3 * len(b) + (w.numel() + 3) // 4)
                o[8] = move(o[8], o[8] + w.numel() + len(b) + (o[7] == FLOOR))
        self.values = np.concatenate(new)

    def save(self, path, *more):
        """more: values to append"""
        v = np.concatenate([self.values, *more])
        with open(path, "wb") as f:
            f.write(b"RPY6" + struct.pack("<8I", self.width, *map(len, (self.buffers, self.tensors, self.ops, self.outputs)), len(v), *self.header[6:]))
            for t in (self.buffers, self.tensors, self.ops, self.outputs):
                f.write(np.array(t, np.uint32).tobytes())
            f.write(v.tobytes())

    def shape(self, t):
        b, _, c = self.tensors[t]
        return c, *self.buffers[b][1:]

    def view(self, maps, t):
        b, c0, c = self.tensors[t]
        return maps[b][:, c0:c0 + c]

    def weights(self, i):
        """[out][in][k][k] and biases; in = 1 for depthwise convolutions"""
        kind, i0, i1, out, k, *_, at, extra = self.ops[i][:10]
        c = 1 if kind == DWCONV else self.tensors[i0][2] + (self.tensors[i1][2] if extra == 1 else 0)
        n = self.tensors[out][2]
        v = torch.from_numpy(self.values[at:at + n * (c * k * k + 1)].view(np.float32).copy())
        return v[:-n].reshape(n, c, k, k), v[-n:]

    def limit(self, i):
        """The smallest output of a convolution with this activation."""
        k, w, b = self.ops[i][4], *self.weights(i)
        return float(self.values[self.ops[i][8] + w.numel() + len(b)].view(np.float32))

    def layer(self, i):
        """A layer of a transformer as detr.py describes it. Its maps have the number of their tensor as number."""
        detr = transformers()
        kind, x, y, out, k, s, _, act, at, extra, quant, z = self.ops[i]

        def map(t):
            m = None
            if t != NONE:
                m = detr.T(*self.shape(t))
                m.number = t
            return m
        l = detr.Layer(kind, map(x), map(out), map(y), map(z), k, s, act, extra=struct.unpack("<f", struct.pack("<I", extra))[0])
        if kind == detr.TOPK and k:
            l.x, l.y = ([map(t + j) for j in range(k)] for t in (x, y))
        if kind == detr.SAMPLE and extra:
            l.points = [n for n in extra.to_bytes(4, "little") if n]
            l.y = [map(y + j) for j in range(len(l.points))]
        c, n, pixels = l.x[0].c if isinstance(l.x, list) else l.x.c, l.out.c, l.out.h * l.out.w
        norm = {detr.NORM: c, detr.UNWINDOW: c, detr.LINEAR: c * (k & 1), detr.FEED: c * (k & 1), detr.GATE: n}.get(kind, 0)
        table = {detr.WINDOWS: pixels * n, detr.CONSTANT: pixels * n, detr.MOVE: pixels * 4 * (k == 1), detr.POSITION: n // 4 * (not k), detr.SIDES: s,
                 detr.TOPK: 4 * sum(t.h * t.w for t in (l.x if isinstance(l.x, list) else [l.x])) if kind == detr.TOPK else 0}.get(kind, 0)
        products = {detr.PATCH: [(3 * k * k, n)], detr.LINEAR: [(c, n)], detr.FEED: [(c, s), (s, n)], detr.GATE: [(c, c)]}.get(kind, [])

        def take(count, half=False):
            nonlocal at
            v = self.values[at:at + (count + 1) // 2 if half else at + count]
            at += len(v)
            return v.view(np.float16)[:count].astype(np.float32) if half else v.view(np.float32)
        fp16 = quant != 1
        if norm:
            l.norm = take(norm), take(norm), float(take(1)[0])
        if kind == detr.FEED or kind == detr.LINEAR and z != NONE:
            l.scale = take(n)
        if table:
            l.table = take(table, fp16 and kind in (detr.WINDOWS, detr.CONSTANT)).reshape(-1, {detr.POSITION: 1, detr.SIDES: 1, detr.WINDOWS: n, detr.CONSTANT: n}.get(kind, 4))
            l.table = l.table[:, 0] if l.table.shape[1] == 1 else l.table
        for a, b in products:
            if quant == 0:                                  # as quantized() in convert.py makes it
                inv, _, unit, _, bias, w = take(a), take(a), take(b), take(b), take(b), take((a * b + 3) // 4)
                l.products.append((w.view(np.int8)[:a * b].reshape(b, a) * unit[:, None] * inv, bias))
            else:
                bias = take(b)
                l.products.append((take(a * b, fp16).reshape(b, a), bias))
        l.end = at
        return l

    def token(self, i, maps, see=lambda layer, number, x, y: None):
        """The same as run() for a layer of a transformer. see(layer, number of the product, inputs, outputs) looks at every product."""
        l = self.layer(i)
        r = [transformers().compute(l, lambda t: self.view(maps, t.number)[j].flatten(1).T, see=see).T.reshape(-1, l.out.h, l.out.w) for j in range(len(maps[0]))]
        return torch.stack(r)

    def inputs(self, i, maps):
        """What a convolution multiplies: one map with all its input channels."""
        _, i0, i1, *_, extra = self.ops[i][:10]
        x = self.view(maps, i0)
        return torch.cat([x, F.interpolate(self.view(maps, i1), scale_factor=2)], 1) if self.ops[i][0] == CONV and extra == 1 else x

    def run(self, i, maps):
        """Result of operation i, before and after the activation and the residual connection."""
        kind, i0, i1, out, k, s, pad, act, _, extra = self.ops[i][:10]
        if kind >= TOKENS:
            r = self.token(i, maps)
            return r, r
        x, y = self.inputs(i, maps), self.shape(out)
        if kind in (CONV, DWCONV):
            border = self.ops[i][11]
            if border:      # around the picture
                beyond = torch.tensor([border >> 8 * c & 255 for c in range(3)])[None, :, None, None] / 255
                x, pad = F.pad(x - beyond, [pad] * 4) + beyond, 0
            r = F.conv2d(x, *self.weights(i), s, pad, groups=x.shape[1] if kind == DWCONV else 1)
        elif kind == ATTENTION:
            z = x.reshape(len(x), k, x.shape[1] // k, -1)
            q, key, v = z[:, :, :s], z[:, :, s:2 * s], z[:, :, 2 * s:]
            r = (v @ torch.softmax(q.transpose(2, 3) @ key * struct.unpack("<f", struct.pack("<I", extra))[0], -1).transpose(2, 3)).reshape(-1, *y)
        else:
            r = {ADD: lambda: x + self.view(maps, i1), AVGPOOL2: lambda: F.avg_pool2d(x, 2, 1), MAXPOOL5: lambda: F.max_pool2d(x, 5, 1, 2), MAXPOOL3: lambda: F.max_pool2d(x, 3, 2, 1),
                 MAXPOOL2: lambda: F.max_pool2d(F.pad(x, [0, 1, 0, 1]), 2, 1),
                 MEAN: lambda: x.mean((2, 3), keepdim=True), UP2: lambda: F.interpolate(x, scale_factor=2), COPY: lambda: x, TILEPOOL4: lambda: tilepool4(x),
                 SHUFFLE2: lambda: x.reshape(len(x), 2, 2, -1, *x.shape[2:]).permute(0, 3, 4, 1, 5, 2).reshape(len(x), -1, *y[1:])[:, :y[0]]}[kind]()
        a = r.clamp(min=self.limit(i)) if act == FLOOR else (r, F.silu(r), F.relu(r))[act]
        return r, a + self.view(maps, i1) if kind == CONV and extra == 2 else a

    def new_maps(self, image):
        """image: [n][3][height][width], 0..1"""
        return [image.clone()] + [torch.zeros(len(image), *b) for b in self.buffers[1:]]

    def store(self, maps, t, value):
        b, c0, c = self.tensors[t]
        maps[b][:, c0:c0 + c] = value
