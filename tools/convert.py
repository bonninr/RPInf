"""Convert an ONNX export (fixed input size, constants folded) into an RPInf model: YOLO9, YOLO26 or YOLOX, detection,
segmentation, body points, turned boxes or classification, and transformers: RF-DETR, which detr.py does (its options and layers are described
there), and D-FINE, whose transformer layers dfine.py adds.

Usage: convert.py model.onnx out.rpy [--size 640 | --size 1088x608] [--nms | --no-nms]      (needs: pip install onnx numpy)
                  [--colours rgb | bgr | rgb255 | bgr255] [--mean r g b] [--std r g b] [--queries 100]
The runtime gives every network RGB bytes. What the network was made for goes into the weights of its first convolution:
order and range of the colours (YOLOX: bgr255, chosen by itself), and mean and deviation in that order and range.

Graph rewrites: SiLU fused into convolutions, parallel 3x3+1x1 (RepConv) merged into one 3x3,
grouped convolutions split into channel views, concat/slice/split resolved to shared buffers,
2x2 transposed convolutions turned into 1x1 convolution and pixel shuffle, the four pictures of every second pixel in front of a
3x3 convolution (YOLOX) into one 6x6 convolution with stride 2, pooling over 9 and 13 pixels into two and three times 5,
2x2 convolutions into 3x3, a factor and a term behind a ReLU into the weights and a lower limit of the outputs.
Whatever a decoder adds to raw places or multiplies them with goes into the last convolution: places in the file always are
(cell + 0.5 + value) strides, sizes exp(value) strides.
Outputs: the maps in front of the decoder in graph order (mask coefficients before their tanh), then mask prototypes.
What each map means is read from what the graph does with it, else from the names of the graph outputs, else from its channels.
Weights stay as the network defines them; the runtime chooses algorithms and packs for them.

File: b"RPY6", u32 header[8] = width, buffers, tensors, ops, outputs, value count, flags, height (0: same as width);
      flags:   1 = several positions find the same object: overlapping boxes have to be suppressed,
               2 = mask coefficients still need their tanh,
               4 = the way from a cell to the centre of its box turns with the box,
               8 = the picture fills the whole input instead of keeping its proportions (detr.py)
      buffers: u32[3] = C, H, W; elements are stored pixel by pixel, channels rounded up to 8
      tensors: u32[3] = buffer, first channel, channels
      ops:     u32[12] = type, in0, in1, out, kernel, stride, pad, act, weight offset, extra, quantized offset, border;
               kernel: 1 or 3, 6 for the picture (stride 2, pad 2), 5 for depthwise;
               act: 0 none, 1 SiLU, 2 ReLU, 4 the larger one of the output and a limit, which follows the biases
               convolution: extra 1 = in1 is upsampled by 2 and appended to the channels of in0,
                            extra 2 = in1 is added after the activation;
               max pooling: type 3 is 5x5, type 9 is 3x3 with stride 2, type 12 is 2x2 with zeros beyond the right and the lower edge;
               mean: type 10, of every channel over the whole map; depthwise, type 6: stride 1 or 2
               border: colour around the picture, red | green << 8 | blue << 16: 0 but for networks that subtract a mean
               shuffle: input channels are the 4 output pixels of a 2x2 block one after the other;
               attention: kernel = heads, stride = key channels, extra = score scale (f32 bits)
               tilepool, type 11: mean, then maximum, of the channels over tiles of 4 x 4 pixels
               quantized: what to compute in 8-bit integers with, or 0xffffffff = compute in fp16; see quantized()
      outputs: u32[3] = tensor, role, stride; roles: 0 raw map, 1 class logits, 2 box distances as 4 distributions,
               3 box distances, 4 mask coefficients, 5 mask prototypes; distances: left, top, right, bottom in strides;
               6 objectness logits: the score is sigmoid(class) sigmoid(objectness),
               7 box centres and sizes: x, y, log w, log h, 8 points: x, y and logit of being visible for each,
               9 angle of the box around its centre in radians, x towards y, 10 logits of the whole picture (1x1, softmax),
               11 for every tile of 4 x 4 positions a number that is above its largest class logit almost always, see predict.py,
               12 boxes of the queries of a transformer, see detr.py
      f32 values: convolution [out][in][k][k] and biases, depthwise [c][k][k] and biases, quantized forms.
"""
import argparse
import itertools
import struct
import sys
import traceback

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

CONV, ADD, AVGPOOL2, MAXPOOL5, UP2, COPY, DWCONV, ATTENTION, SHUFFLE2, MAXPOOL3, MEAN, TILEPOOL4, MAXPOOL2 = range(13)
NONE = 0xFFFFFFFF
RAW, CLASSES, DISTRIBUTIONS, BOX, COEFFICIENTS, PROTOTYPES, OBJECTNESS, CENTRES, KEYPOINTS, ANGLES, SCORES, TILES, QUERY_BOXES, SEEN = range(14)    # the last one is not in the file
ROLES = ("(unknown)", "class logits", "box distributions", "box distances", "mask coefficients", "mask prototypes", "objectness logits",
         "box centres and log sizes", "keypoints", "angles", "scores of the picture", "tile scores", "boxes", "visibilities")
BOXES = BOX, DISTRIBUTIONS, CENTRES
NMS, TANH, TURNED, STRETCHED = 1, 2, 4, 8
LINEAR, SILU, RELU, FLOOR = 0, 1, 2, 4


class Unsupported(ValueError):
    """What cannot be converted, and why."""


def up8(c):
    return -(-c // 8) * 8


class T:
    """A tensor, or a channel range of another one. Parts of a map start at a multiple of 8 channels: used holds the channels
    that belong to the network when parts of other sizes left gaps between them. The gaps have weights of zero."""

    def __init__(self, c, h, w, parent=None, start=0, used=None):
        self.c, self.h, self.w, self.parent, self.start = c, h, w, parent, start
        self.used = np.arange(c) if used is None else np.asarray(used)

    def part(self, lo, hi):
        """Channels lo to hi of the network."""
        p = self.used[lo:hi]
        return T(int(p[-1] + 1 - p[0]), self.h, self.w, self, int(p[0]), p - p[0])

    def root(self):
        t, s = self, 0
        while t.parent is not None:
            s += t.start
            t = t.parent
        return t, s


def quantized(w, b, inv, zero, lo, hi, act, rounded=None):
    """8-bit form of a convolution [out][in][k][k] whose input channels become q = round(x inv) + zero, inv exact in fp16:
    output = unit * sum of w8 (q - zero) + b. start + the sum has to stay within 0..2^18 (see kernels/neon.py) for outputs from
    lo to hi; below -15 it need not, SiLU gives 0. rounded(a, unit) may choose w8 and what to add to b.
    Returns f32 values: inv, zero, unit, start, b, then w8 four to a value."""
    a = w.astype(np.float64) / np.asarray(inv, np.float64)[None, :, None, None]
    lo = np.minimum(np.maximum(lo, -15), hi) if act else lo
    # a third more than the calibration saw, most of it above; 256 unit is a normal fp16 number: subnormal ones count as 0
    unit = np.maximum(np.abs(a).max((1, 2, 3)) / 127, 1.35 * (hi - lo) / 2 ** 18).clip(2.0 ** -22)
    high = (256 * unit).astype(np.float16)
    unit = np.where(high < 256 * unit, np.nextafter(high, np.float16(np.inf)), high).astype(np.float64) / 256
    w8 = np.round(a / unit[:, None, None, None]).clip(-127, 127)
    if rounded:
        w8, more = rounded(a / unit[:, None, None, None], unit)
        b = b + more
    start = np.round((2 ** 18 - (hi - lo) / unit) / 4 - (lo - b) / unit)
    w8 = w8.astype(np.int8).tobytes()
    return np.concatenate([np.asarray(v, np.float32) for v in (inv, zero, unit, start, b)] + [np.frombuffer(w8 + bytes(-len(w8) % 4), np.float32)])


def round_for_pictures(a, unit):
    """Integers near a [out][3][k][k] for the layer that sees the picture. Its pixels are alike, and rounding each weight on its own
    leaves an error that adds up over them: 6 % of the output in one network. Here the weights still to come make up for the error
    of those rounded before (as in GPTQ), given the mean, spread and correlation of the pixels of ordinary photographs."""
    k = a.shape[2]
    c, y, x = (v.ravel() for v in np.indices((3, k, k)))
    like = 0.965 ** np.hypot(y[:, None] - y, x[:, None] - x) * np.where(c[:, None] == c, 1, 0.86)
    h = np.linalg.inv(107.0 ** 2 + 60.0 ** 2 * (like + 0.01 * np.eye(len(c))))
    u = np.linalg.cholesky(h).T         # u[j, i] / u[j, j]: how much input i > j makes up for an error in input j
    w, q = a.reshape(len(a), -1).copy(), np.zeros((len(a), len(c)))
    for j in range(len(c)):
        q[:, j] = w[:, j].round().clip(-127, 127)
        w[:, j:] -= (w[:, j] - q[:, j])[:, None] * u[j, j:] / u[j, j]
    return q.reshape(a.shape), 0


def trace(g, users, const, attr, name, c):
    """What the graph does with the c channels of a flattened map (batch, channels, positions): one role per channel, RAW if
    it does not tell, and the types of the operations that told."""
    tells = {"Sigmoid": CLASSES, "Softmax": DISTRIBUTIONS, "Tanh": COEFFICIENTS, "MatMul": COEFFICIENTS, "Mul": BOX, "Div": BOX, "Add": BOX, "Sub": BOX, "Exp": BOX,
             "Sin": ANGLES, "Cos": ANGLES}
    words = {CLASSES: ("cls", "class", "score", "logit"), BOX: ("box", "dist"), COEFFICIENTS: ("coef", "mask"), OBJECTNESS: ("obj",), KEYPOINTS: ("kpt", "keypoint", "pose"),
             ANGLES: ("angle", "theta")}
    role, seen, results, moves = [RAW] * c, set(), {o.name for o in g.output}, {}
    todo = [(name, 1, 0, 0, c)]                 # value, axis of its channels, place there of channel lo, lo, hi
    while todo:
        name, axis, at, lo, hi = todo.pop()
        end = at + hi - lo
        named = [r for r, w in words.items() if name in results and any(q in name.lower() for q in w)]
        found = named if len(named) == 1 else []
        for j in users.get(name, []):
            n, a, op = g.node[j], attr[j], g.node[j].op_type
            shape = const.get(n.input[1], ()) if op == "Reshape" else ()
            if op in tells:
                found.append(tells[op])
                seen.add(op)
                if tells[op] == BOX:
                    moves[lo, hi] = affine(g, users, const, n.output[0] if op == "Exp" else name, op == "Exp")
            elif axis and len(shape) == 4 and end - at == hi - lo and (shape[axis], shape[axis + 1]) in ((c // 3, 3), (c // 2, 2)):
                found.append(KEYPOINTS)             # channels become points and what is known of each
                part = [g.node[i].output[0] for i in users[n.output[0]] if g.node[i].op_type == "Slice" and const[g.node[i].input[1]].ravel()[0] == 0]
                moves[lo, hi] = *affine(g, users, const, part[0] if part else n.output[0]), int(shape[axis + 1])
            elif op in ("Split", "Slice") and axis is not None and all(v in const for v in n.input[1:]):
                if op == "Split":
                    along, k = a.get("axis", 0) % 3, len(n.output)
                    ends = np.cumsum(const[n.input[1]] if len(n.input) > 1 else a.get("split", [end // k] * k)).tolist()
                    parts = zip(n.output, [0] + ends, ends)
                else:
                    b, e, along = (int(const[v].ravel()[0]) for v in n.input[1:4])
                    along, parts = along % 3, [(n.output[0], b + end * (b < 0), e + end * (e < 0))]
                for out, b, e in parts:
                    if along != axis:
                        todo.append((out, axis, at, lo, hi))
                    elif max(at, b) < min(end, e):
                        todo.append((out, axis, max(at, b) - b, lo + max(at, b) - at, lo + min(end, e) - at))
            elif op == "Transpose" and axis is not None:
                todo.append((n.output[0], list(a["perm"]).index(axis), at, lo, hi))
            elif op in ("Identity", "Cast", "Split", "Slice") or op == "Concat" and axis is not None and a["axis"] % 3 != axis:
                todo += [(o, axis, at, lo, hi) for o in n.output]
            elif op in ("Reshape", "Transpose", "Unsqueeze", "Squeeze"):
                todo.append((n.output[0], None, 0, lo, hi))         # still the same channels, in some order
        for r in found:
            other = {q for q in role[lo:hi]} - {RAW, r}
            if other:
                raise Unsupported(f"the graph uses {name} both as {ROLES[r]} and as {ROLES[min(other)]}")
            role[lo:hi] = [r] * (hi - lo)
    return role, seen, moves


def halves(g, users, name):
    """Whether the graph both subtracts a value from another one and adds it: half a size on either side of a centre."""
    todo, signs = [name], set()
    while todo:
        name = todo.pop()
        for n in (g.node[j] for j in users.get(name, [])):
            if n.op_type in ("Slice", "Split", "Squeeze", "Unsqueeze", "Reshape", "Transpose", "Gather", "Identity"):
                todo += n.output
            elif n.op_type == "Add" or n.op_type == "Sub" and n.input[1] == name:
                signs.add(n.op_type)
    return len(signs) == 2


def affine(g, users, const, name, size=False):
    """The constants (factor, term) by which a decoder turns a value into pixels: one per position, or one for a whole map."""
    a, b = np.ones(1), np.zeros(1)
    while True:
        after = [(g.node[j], [v for v in g.node[j].input if v != name]) for j in users.get(name, []) if g.node[j].op_type in ("Add", "Sub", "Mul", "Div")]
        if len(after) != 1 or not after[0][1] or after[0][1][0] not in const:
            return a * (2 if size and halves(g, users, name) else 1), b
        (n, (v,)), first = after[0], after[0][0].input[0] == name
        v, name = const[v].astype(np.float64), n.output[0]
        if n.op_type in ("Mul", "Div"):
            v = v if n.op_type == "Mul" else 1 / v
            a, b = a * v, b * v
        elif n.op_type == "Add" or first:
            b = b + v * (1 if n.op_type == "Add" else -1)
        else:
            a, b = -a, v - b


def convention(move, stride, strides):
    """(factor, origin) with place = (cell + origin + factor * raw) * stride. All strides may share one array."""
    a, b = np.broadcast_arrays(*move[:2])
    values = sorted(set(a.ravel().tolist()))
    if len(values) not in (1, len(strides)):
        raise Unsupported("cannot tell how the decoder places points")
    mine = values[0 if len(values) == 1 else sorted(strides).index(stride)]
    return mine / stride, float(b[a == mine].min()) / stride


def assign(views, prototypes, width, pairs):
    """Complete the roles, given as [tensor, role] pairs, by elimination: every stride has classes, a box and, with prototypes, coefficients.
    pairs: channels of the keypoints that come without a visibility."""
    for v in views:
        if v[1] == BOX and v[0].c != 4:
            v[1] = DISTRIBUTIONS
        if v[1] == CLASSES and 2 * v[0].c in pairs:
            v[1] = SEEN
    fits = {CLASSES: lambda c: True, BOX: lambda c: c in (4, 64), COEFFICIENTS: lambda c: c == prototypes, ANGLES: lambda c: c == 1}
    for w in {t.w for t, _ in views}:
        level = [v for v in views if v[0].w == w]
        logits = [v for v in level if v[1] == CLASSES]
        if len(logits) == 2 and logits[0][0].c == 1:    # that of any object comes first
            logits[0][1] = OBJECTNESS
        known = [BOX if r in BOXES else r for _, r in level if r]
        missing = [r for r in (CLASSES, BOX, COEFFICIENTS)[:3 if prototypes else 2] if r not in known]
        unknown = [v for v in level if not v[1]]
        if len(unknown) == len(missing) + 1 and ANGLES not in known:
            missing.append(ANGLES)
        choices = [p for p in itertools.permutations(missing) if len(p) == len(unknown) and all(fits[r](v[0].c) for r, v in zip(p, unknown))]
        if len(choices) != 1 or len(known) != len(set(known)):
            raise Unsupported(f"cannot tell what the maps at stride {width // w} mean: " + ", ".join(f"{t.c} channels {ROLES[r]}" for t, r in level) +
                     ". Name the graph outputs after their contents (classes, objectness, boxes, coefficients, keypoints, angles) or export the network with its decoder.")
        for v, r in zip(unknown, choices[0]):
            v[1] = DISTRIBUTIONS if r == BOX and v[0].c != 4 else r
        if OBJECTNESS in known:                         # the YOLOX way: nothing else has objectness and one box per position
            for v in level:
                v[1] = CENTRES if v[1] == BOX else v[1]


def constants(model, attr, width, height):
    """Values that do not depend on the picture, and the shapes of the others. Exports compute channel ranges and map sizes from shapes, which are known here."""
    g = model.graph
    const = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    image = helper.make_tensor_value_info(g.input[0].name, onnx.TensorProto.FLOAT, [1, 3, height, width])
    weights = [helper.make_tensor_value_info(i.name, i.data_type, i.dims) for i in g.initializer if const[i.name].size > 999]
    small = [i for i in g.initializer if const[i.name].size <= 999]
    known = -1
    while known < len(const):       # a shape found makes a slice known, and with it the shapes behind it
        known = len(const)
        nodes = [n for n in g.node if n.op_type == "Constant" or n.output[0] not in const]
        light = helper.make_model(helper.make_graph(nodes, "shapes", [image] + weights, g.output, small), opset_imports=model.opset_import)
        shape = {}
        for v in onnx.shape_inference.infer_shapes(light, data_prop=True).graph.value_info:
            dims = v.type.tensor_type.shape.dim
            if v.type.tensor_type.HasField("shape") and all(d.HasField("dim_value") for d in dims):
                shape[v.name] = [d.dim_value for d in dims]
        for n, a in zip(g.node, attr):
            if n.output[0] in const:
                continue
            if n.op_type == "Shape" and n.input[0] in shape:
                found = [np.array(shape[n.input[0]][a.get("start", 0):a.get("end")], np.int64)]
            elif n.op_type == "Constant" or n.input and all(x in const for x in n.input if x):
                try:
                    found = ReferenceEvaluator(n).run(None, {x: const[x] for x in n.input if x})
                except Exception:   # part of a decoder made for another input size
                    continue
            else:
                continue
            for name, v in zip(n.output, found):
                v = const[name] = np.asarray(v)
                if n.op_type != "Constant" and v.size <= 999:
                    small.append(numpy_helper.from_array(v, name))
                elif n.op_type != "Constant":
                    weights.append(helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(v.dtype), v.shape))
    return const, shape


def macs(o):
    kind, x, more, y, k = o[:5] if len(o) > 4 else [*o, 0]
    if kind == ATTENTION:
        n = x.h * x.w
        return n * n * (o[5] * k + y.c)
    small = more.c * y.c * more.h * more.w if kind == CONV and more is not None and o[-1] == 1 and len(o) == 10 else 0
    return (x.c * (kind == CONV) + (kind == DWCONV)) * y.c * k * k * y.h * y.w + small if kind in (CONV, DWCONV) else 0


def words(n, a):
    """A layer in a few words."""
    side = lambda v: "x".join(map(str, v))
    parts = [f(a[k]) for k, f in (("kernel_shape", side), ("strides", lambda v: f"stride {side(v)}"), ("pads", lambda v: f"padding {side(v)}"), ("dilations", lambda v: f"dilation {side(v)}"),
                                  ("group", lambda v: f"{v} groups"), ("mode", lambda v: v.decode())) if k in a and not (k == "dilations" and set(a[k]) == {1} or a[k] == 1)]
    return f"{n.op_type} {n.name or n.output[0]}" + (f" ({', '.join(parts)})" if parts else "")


def limits(o, image):
    """Says what the engine cannot compute."""
    if o[0] == CONV and tuple(o[4:7]) not in ((1, 1, 0), (3, 1, 1), (3, 2, 1)) and not (tuple(o[4:7]) == (6, 2, 2) and o[1] is image):
        raise Unsupported(f"a convolution of {o[4]}x{o[4]} with stride {o[5]} and padding {o[6]}: only 1x1, and 3x3 with stride 1 or 2 and padding 1")
    if o[1] is image and (o[0] != CONV or o[4] < 3):
        raise Unsupported("the first layer has to be a convolution of 3x3")


def convert(path, width=None, height=None, nms=None, colours=None, mean=None, std=None, notes=None, raw=False, queries=None, wide=False):
    """notes: a dict that gets the "problems" of all layers instead of an exception at the first one, the "colours" of the network, "const" and
    "shape" from constants() and, as "cut", the names of the values in the graph that the outputs are with raw, and of how many outputs their channels come.
    raw: the outputs are the maps as the graph has them, for a program that computes the decoder by itself.
    queries, wide: for transformers, see dfine.py"""
    convert.node = "the graph"
    model = onnx.load(path)
    g = model.graph
    if not g.node or not g.input:
        raise Unsupported("no network in this file")
    if __package__:
        from . import detr, dfine
    else:
        import detr
        import dfine
    if detr.is_detr(g):
        assert not any((width, nms, colours, mean, std)), "RF-DETR takes no options here: size and colours are part of the export"
        return detr.convert(model, queries or 100)
    if not width:       # the size of the export; 640 where that is left open
        height, width = (d.dim_value or 640 for d in g.input[0].type.tensor_type.shape.dim[2:])
    assert width % 32 == height % 32 == 0, "width and height have to be multiples of 32"
    attr = [{a.name: helper.get_attribute_value(a) for a in n.attribute} for n in g.node]
    for n, a in zip(g.node, attr):
        if n.op_type in ("Conv", "ConvTranspose", "MaxPool", "AveragePool"):    # what an export may leave out
            a.setdefault("strides", [1, 1]), a.setdefault("pads", [0] * 4)
    const, shape = constants(model, attr, width, height)
    problems, cut = [], []
    users = {}
    for i, n in enumerate(g.node):
        for x in n.input:
            users.setdefault(x, []).append(i)
    val = {g.input[0].name: T(3, height, width)}
    image = val[g.input[0].name]
    ops, maps, done, weights = [], [], set(), []
    if colours is None:                   # only a YOLOX decoder takes the exponential of raw values
        colours = "bgr255" if any(n.op_type == "Exp" for n in g.node) and any(n.op_type == "MaxPool" for n in g.node) else "rgb"
    colours, scale = colours[:3], 255 if colours.endswith("255") else 1
    seen, told, moves = set(), {}, {}     # told: maps of which an operation in front of the decoder shows the role
    pooled = {}     # map -> itself and its maxima over 5, 9, 13 pixels
    phase = {g.input[0].name: ((0, 1), (0, 1))}     # every second row and column of the picture: first and step
    focus = {}      # concatenation of such pictures -> their first rows and columns
    squashed = set()    # behind a sigmoid or tanh, which is left to the runtime: only a decoder may follow
    padded = set()  # pictures with one more row and column of zeros at the lower and the right edge
    split = {}      # concatenation with an upsampled map -> (other map, small map, small one comes first)

    def store(*values):
        at = sum(map(len, weights))
        weights.append(np.concatenate([v.ravel() for v in values]).astype(np.float32))
        return at

    def picture(w, b):
        """The first convolution for a picture in RGB, 0..1, whatever the network was made for: (value * scale - mean) / std."""
        factor = scale / np.asarray(std or [1] * 3, np.float64)
        shift = np.asarray(mean or [0] * 3, np.float64) / np.asarray(std or [1] * 3, np.float64)
        b = b - (w.sum((2, 3)) * shift).sum(1)
        w = w * factor[None, :, None, None]
        return w[:, ::-1] if colours == "bgr" else w, b

    def silu_after(name):
        """Follow x * sigmoid(x) or a ReLU; returns (final name, activation id)."""
        u = users.get(name, [])
        if len(u) == 1 and g.node[u[0]].op_type == "Relu":
            done.add(u[0])
            return g.node[u[0]].output[0], RELU
        if len(u) == 2 and {g.node[i].op_type for i in u} == {"Sigmoid", "Mul"}:
            s, m = sorted(u, key=lambda i: g.node[i].op_type != "Sigmoid")
            if set(g.node[m].input) == {name, g.node[s].output[0]}:
                done.update((s, m))
                return g.node[m].output[0], SILU
        return name, LINEAR

    def shifted_after(name, act):
        """Follow a factor and a term behind a ReLU: factor * max(x, 0) + term = max(factor * x + term, term). Returns (final name, factor, term, activation id)."""
        now, found = name, {"Mul": 1.0, "Add": 0.0}
        for op in found:
            u = users.get(now, []) if act == RELU else []
            v = [v for j in u for v in g.node[j].input if v != now]
            if len(u) != 1 or g.node[u[0]].op_type != op or len(v) != 1 or v[0] not in const or const[v[0]].size != 1:
                return name, 1, 0, act
            now, found[op] = g.node[u[0]].output[0], float(const[v[0]].ravel()[0])
        if found["Mul"] <= 0 or found["Add"] < -15:
            return name, 1, 0, act
        done.update((users[name][0], next(j for j, n in enumerate(g.node) if now in n.output)))
        return now, found["Mul"], found["Add"], FLOOR

    def spread(w, x, axis):
        """Weights for all channels of x, zero in its gaps."""
        assert w.shape[axis] == len(x.used)
        if x.c == len(x.used):
            return w
        r = np.zeros([x.c if i == axis else n for i, n in enumerate(w.shape)])
        r[(slice(None),) * axis + (x.used,)] = w
        return r

    def channels(name, c):
        """Places of c channels when parts cut out of them have to start at a multiple of 8."""
        cuts = {0, c}
        for j in users.get(name, []):
            n = g.node[j]
            if n.op_type == "Slice" and all(v in const for v in n.input[1:]) and int(const[n.input[3]].ravel()[0]) == 1:
                cuts.update(min(int(const[v].ravel()[0]) % (1 << 31), c) for v in n.input[1:3])
            elif n.op_type == "Split" and attr[j].get("axis", 0) == 1 and len(n.input) > 1:
                cuts.update(np.cumsum(const[n.input[1]]).tolist())
        cuts, places = sorted(cuts), []
        for lo, hi in zip(cuts, cuts[1:]):
            at = up8(places[-1] + 1) if places else 0
            places += range(at, at + hi - lo)
        return places

    def params(i):
        n, a = g.node[i], attr[i]
        w = const[n.input[1]].astype(np.float64)
        b = const[n.input[2]].astype(np.float64) if len(n.input) > 2 else np.zeros(w.shape[0])
        pads = [0, 0, 1, 1] if n.input[0] in padded and not any(a["pads"]) else a["pads"]
        if w.shape[2:] == (2, 2) and pads == [0, 0, 1, 1]:      # a part of 3x3
            w, pads = np.pad(w, ((0, 0), (0, 0), (1, 0), (1, 0))), [1] * 4
        assert a.get("dilations", [1, 1]) == [1, 1] and len(set(pads)) == 1 and w.shape[2] == w.shape[3], "dilated or not square"
        return w, b, a["strides"][0], pads[0], a.get("group", 1)

    def attention(n, x):
        """[q, k, v] per head -> v @ softmax(q^T k * scale)^T, plus v itself as a feature map."""
        _, heads, d, _ = const[n.input[1]]
        heads, d, part = int(heads), int(d) if d > 0 else x.c // int(heads), {}
        assert heads * d == x.c
        for j in users[n.output[0]]:
            m = g.node[j]
            done.add(j)
            if m.op_type == "Split":
                assert attr[j]["axis"] == 2
                ends = np.cumsum(const[m.input[1]])
                part.update({int(e - s): (o, int(e)) for o, s, e in zip(m.output, const[m.input[1]], ends)})
                continue
            assert m.op_type == "Slice" and int(const[m.input[3]][0]) == 2
            part[int(const[m.input[1]][0])] = (m.output[0], min(int(const[m.input[2]][0]), int(d)))
        (q0, (q, kd)), (k0, (k, k1)), (v0, (v, v1)) = sorted(part.items())
        assert q0 == 0 and k0 == kd and v0 == k1 == 2 * kd and v1 == d

        def only(name, op):
            j, = [j for j in users[name] if g.node[j].op_type == op]
            done.add(j)
            return g.node[j]
        early = only(q, "Mul") if g.node[users[q][0]].op_type == "Mul" else None    # the scale may come before the product
        score = only(only(early.output[0] if early else q, "Transpose").output[0], "MatMul")
        assert score.input[1] == k
        mul = early or only(score.output[0], "Mul")
        soft = only((score if early else mul).output[0], "Softmax")
        prod = only(only(soft.output[0], "Transpose").output[0], "MatMul")
        assert prod.input[0] == v
        dv, scale = int(d) - 2 * kd, float(const[mul.input[1]])
        y = val[only(prod.output[0], "Reshape").output[0]] = T(heads * dv, x.h, x.w)
        ops.append([ATTENTION, x, None, y, heads, kd, 0, 0, 0, struct.unpack("<I", struct.pack("<f", scale))[0]])
        if len(users[v]) == 1:          # the product alone wants the values
            return
        vmap = val[only(v, "Reshape").output[0]] = T(heads * dv, x.h, x.w)
        for h in range(heads):
            ops.append([COPY, T(dv, x.h, x.w, x, h * int(d) + 2 * kd), None, T(dv, x.h, x.w, vmap, h * dv)])

    def layer(i, n):
        nonlocal seen
        if i in done or n.output[0] in const:
            return
        convert.node = f"{n.op_type} {n.name or n.output[0]}"
        if n.input and n.input[0] in const and any(v in val for v in n.input[1:]):
            raise Unsupported(f"unsupported op {n.op_type} of a constant and a map at node {i}")
        if not n.input or n.input[0] not in val or n.op_type == "Shape":
            return
        x, a, out = val[n.input[0]], attr[i], n.output[0]
        if raw and (n.op_type in ("Tanh", "Sigmoid") or n.op_type == "Reshape" and len(const.get(n.input[1], ())) != 4):
            return                      # the way from here to the outputs is not ours
        if raw and n.op_type == "Concat" and any(v not in val and v not in const for v in n.input):
            return
        assert a.get("auto_pad", b"NOTSET") == b"NOTSET", "padding has to be given in numbers (auto_pad)"
        if n.op_type in ("Conv", "ConvTranspose", "Add", "AveragePool", "MaxPool", "GlobalAveragePool", "ReduceMean", "Gemm", "Resize"):
            assert squashed.isdisjoint(n.input), "Sigmoid and Tanh are supported in front of the outputs only"
        if n.op_type == "Tanh":
            val[out] = x                # mask coefficients: applied after the selection of detections
            told[id(x)] = COEFFICIENTS
            seen.add("Tanh"), squashed.add(out)
        elif n.op_type == "Sigmoid":
            val[out] = x                # scores: compared as logits
            told[id(x)] = CLASSES
            squashed.add(out)
        elif n.op_type == "Reshape":
            if len(const.get(n.input[1], ())) == 4:
                attention(n, x)
            else:                       # a detection map, or several one after the other: decoding happens in the runtime
                parts = x if isinstance(x, list) else [x]
                role, types, ways = trace(g, users, const, attr, out, sum(len(t.used) for t in parts))
                seen |= types
                first = 0
                for t in parts:
                    assert t.c == len(t.used)
                    for (lo, hi), way in ways.items():
                        if lo < first + t.c and first < hi:
                            moves.setdefault(id(t), []).append((max(lo - first, 0), min(hi - first, t.c), way))
                    first += t.c
                    if id(t) in told:
                        role[:t.c] = [told[id(t)]] * t.c
                    at = 0
                    for r, same in itertools.groupby(role[:t.c]):
                        c = len(list(same))
                        maps.append([t if c == t.c else T(c, t.h, t.w, t, at), r])
                        at += c
                    role = role[t.c:]
        elif n.op_type == "Conv":
            w, b, s, p, grp = params(i)
            if n.input[0] in focus:     # of the picture cut into 4: the same as one of twice the size with twice the stride
                k, parts = w.shape[2], w.reshape(len(w), 4, 3, *w.shape[2:])
                w = np.zeros((len(w), 3, 2 * k, 2 * k))
                for q, (y0, x0) in enumerate(focus[n.input[0]]):
                    w[:, :, y0::2, x0::2] = parts[:, q]
                s, p = 2 * s, 2 * p
            if x is image:
                w, b = picture(w, b)
            u = users.get(out, [])
            if len(u) == 1 and g.node[u[0]].op_type == "Add":      # RepConv: conv3x3(x) + conv1x1(x)
                add = g.node[u[0]]
                other = next((j for j, m in enumerate(g.node) if m.op_type == "Conv" and j != i and
                              m.output[0] in add.input and m.input[0] == n.input[0]), None)
                if other is not None:
                    w2, b2, s2, _, grp2 = params(other)
                    assert (s, grp) == (s2, grp2)
                    if w.shape[2] < w2.shape[2]:
                        w, b, w2, b2, p = w2, b2, w, b, params(other)[3]
                    d = (w.shape[2] - w2.shape[2]) // 2
                    w = w + np.pad(w2, ((0, 0), (0, 0), (d, d), (d, d)))
                    b = b + b2
                    done.update((other, u[0]))
                    out = add.output[0]
            name, factor, term, act = shifted_after(*silu_after(out))
            w, b, limit = (w * factor, b * factor + term, np.array([term])) if act == FLOOR else (w, b, np.zeros(0))
            k = w.shape[2]
            h_, w_ = (x.h + 2 * p - k) // s + 1, (x.w + 2 * p - k) // s + 1
            if grp == len(x.used) == w.shape[0] and grp > 1:
                assert k in (3, 5) and s in (1, 2) and p == k // 2, f"depthwise {k}x{k}, stride {s}, padding {p}"
                y = val[name] = T(x.c, h_, w_, used=x.used)
                ops.append([DWCONV, x, None, y, k, s, p, act, store(spread(w, x, 0), spread(b, x, 0), limit)])
                return
            used = channels(name, w.shape[0])
            y = val[name] = T(used[-1] + 1, h_, w_, used=used)
            w, b = spread(w, y, 0), spread(b, y, 0)
            if n.input[0] in split:
                small, first = split[n.input[0]][1:]
                assert grp == 1 and k == s == 1
                n = len(small.used) if first else len(x.used)
                w = (w[:, n:], w[:, :n]) if first else (w[:, :n], w[:, n:])
                w = np.concatenate([spread(w[0], x, 1), spread(w[1], small, 1)], 1)
                ops.append([CONV, x, small, y, k, s, p, act, store(w, b, limit), 1])
                return
            assert grp == 1 or x.c == len(x.used) and y.c == len(y.used)
            w = spread(w, x, 1) if grp == 1 else w
            ci, co = x.c // grp, y.c // grp
            for q in range(grp):
                xi = x if grp == 1 else T(ci, x.h, x.w, x, q * ci)
                yo = y if grp == 1 else T(co, y.h, y.w, y, q * co)
                assert grp == 1 or co % 8 == 0, f"groups of {co} channels: only multiples of 8"
                ops.append([CONV, xi, None, yo, k, s, p, act, store(w[q * co:(q + 1) * co], b[q * co:(q + 1) * co], limit)])
        elif n.op_type == "Add":
            assert n.input[1] in val, "one input is a constant"
            y, z = T(x.c, x.h, x.w, used=x.used), val[n.input[1]]
            assert np.array_equal(x.used, z.used), "the channels of the two inputs lie in different places"
            val[out] = y
            # Also when one other operation lies between, so far only in D-FINE: it would gain an addition in YOLO26 as well, where the time is not measured.
            for last, a_, b_, name in [(o, *v) for o in (ops[:-3:-1] if tokens else ops[-1:]) for v in ((x, z, n.input[0]), (z, x, n.input[1]))]:
                if last[0] == CONV and last[3] is a_ and last[4] == 3 and last[5] == last[6] == 1 and not last[2] and users[name] == [i]:
                    ops[:] = [o for o in ops if o is not last] + [last]     # behind the other branch
                    last[2:4] = b_, y   # residual connection: the convolution adds it to its output
                    last.append(2)
                    break
            else:
                ops.append([ADD, x, z, y])
        elif n.op_type == "ConvTranspose":
            w = const[n.input[1]].astype(np.float64)
            b = const[n.input[2]].astype(np.float64) if len(n.input) > 2 else np.zeros(w.shape[1])
            assert w.shape[2:] == (2, 2) and a["strides"] == [2, 2] and not any(a.get("pads", [0])) and a.get("group", 1) == 1
            name, act = silu_after(out)
            w = spread(w, x, 0)
            y, full = T(w.shape[1], 2 * x.h, 2 * x.w), up8(w.shape[1])
            t = T(4 * full, x.h, x.w)
            w = np.pad(w, ((0, 0), (0, full - y.c), (0, 0), (0, 0))).transpose(2, 3, 1, 0).reshape(4 * full, x.c, 1, 1)
            ops.append([CONV, x, None, t, 1, 1, 0, act, store(w, np.tile(np.pad(b, (0, full - y.c)), 4))])
            ops.append([SHUFFLE2, t, None, y])
            val[name] = y
        elif n.op_type == "Split":
            assert a["axis"] == 1
            at = 0
            for o, c in zip(n.output, const[n.input[1]] if len(n.input) > 1 else [len(x.used) // len(n.output)] * len(n.output)):
                val[o] = x.part(at, at + int(c))
                at += int(c)
        elif n.op_type == "Slice":
            los, his, axes, steps = ([*map(int, const[v].ravel())] for v in (*n.input[1:4], n.input[4] if len(n.input) > 4 else n.input[3]))
            if n.input[0] in phase and min(axes) > 1:
                now = list(phase[n.input[0]])
                for lo, hi, ax, step in zip(los, his, axes, steps):
                    assert hi > max(width, height) and now[ax - 2] == (0, 1)
                    now[ax - 2] = lo, step
                phase[out], val[out] = tuple(now), x
                return
            assert axes == [1]
            val[out] = x.part(los[0], his[0])
        elif n.op_type == "Pad":
            pads = const[n.input[1]].tolist() if len(n.input) > 1 else a["pads"]
            assert pads == [0] * 6 + [1] * 2 and a.get("mode", b"constant") == b"constant" and not any(const[v].any() for v in n.input[2:] if v), "only one row and column of zeros at the end"
            assert all(g.node[j].op_type in ("Conv", "MaxPool") and attr[j]["kernel_shape"] == [2, 2] for j in users.get(out, [])), "only in front of 2x2"
            val[out] = x
            padded.add(out)
        elif n.op_type == "AveragePool":
            assert a["kernel_shape"] == [2, 2] and a["strides"] == [1, 1] and not any(a["pads"]), "only 2x2, stride 1, without padding"
            y = val[out] = T(x.c, x.h - 1, x.w - 1, used=x.used)
            ops.append([AVGPOOL2, x, None, y])
        elif n.op_type == "MaxPool":
            how = a["kernel_shape"], a["strides"], a["pads"]
            half = how == ([3, 3], [2, 2], [1] * 4)
            if n.input[0] in padded and how == ([2, 2], [1, 1], [0] * 4):
                y = val[out] = T(x.c, x.h, x.w, used=x.used)
                ops.append([MAXPOOL2, x, None, y])
                return
            k = a["kernel_shape"][0]
            assert (half and not a.get("ceil_mode", 0)) or k % 4 == 1 and how == ([k, k], [1, 1], [k // 2] * 4), f"max pooling {how}"
            if half:
                y = val[out] = T(x.c, (x.h + 1) // 2, (x.w + 1) // 2, used=x.used)
                ops.append([MAXPOOL3, x, None, y])
                return
            wider = pooled.setdefault(id(x), [x])
            while len(wider) <= k // 4:     # the largest of 5 maxima over 5 pixels is the maximum over 9
                wider.append(T(x.c, x.h, x.w, used=x.used))
                ops.append([MAXPOOL5, wider[-2], None, wider[-1]])
            val[out] = wider[k // 4]
        elif n.op_type in ("GlobalAveragePool", "ReduceMean"):
            assert n.op_type == "GlobalAveragePool" or sorted(v % 4 for v in (a["axes"] if "axes" in a else const[n.input[1]].tolist())) == [2, 3]
            y = val[out] = T(x.c, 1, 1, used=x.used)
            ops.append([MEAN, x, None, y])
        elif n.op_type in ("Flatten", "Squeeze", "Identity") and (x.h, x.w) == (1, 1):
            val[out] = x
        elif n.op_type in ("Gemm", "MatMul") and (x.h, x.w) == (1, 1):
            w = const[n.input[1]].astype(np.float64)
            w = w if n.op_type == "Gemm" and a.get("transB", 0) else w.T
            y = val[out] = T(w.shape[0], 1, 1)
            ops.append([CONV, x, None, y, 1, 1, 0, LINEAR, store(spread(w[:, :, None, None], x, 1), const[n.input[2]] if len(n.input) > 2 else np.zeros(len(w)))])
        elif n.op_type == "Resize":
            v = const[n.input[-1]]      # sizes or scales
            f = round(float(v[2]) / (x.h if len(n.input) == 4 else 1))
            assert f in (2, 4) and a.get("mode", b"nearest") == b"nearest", "only 2 or 4 times, to the nearest pixel"
            while f > 1:
                y = T(x.c, 2 * x.h, 2 * x.w, used=x.used)
                ops.append([UP2, x, None, y])
                x, f = y, f // 2
            val[out] = x
        elif n.op_type == "Concat":
            if all(v in phase for v in n.input):
                rows, columns = zip(*(phase[v] for v in n.input))
                assert {q[1] for q in rows + columns} == {2} and len(n.input) == 4 and a["axis"] == 1
                focus[out], val[out] = [(r[0], c[0]) for r, c in zip(rows, columns)], x
                return
            xs = [val[v] for v in n.input]
            assert all((t.h, t.w) == (x.h, x.w) for t in xs)
            u = users.get(out, [])
            if u and all(g.node[j].op_type in ("Reshape", "Shape") and len(const.get((*g.node[j].input, "")[1], ())) != 4 for j in u):
                val[out] = xs           # detection maps: only the decoder wants them side by side
                return
            ups = [o for o in ops for t, v in zip(xs, n.input) if o[0] == UP2 and o[3] is t and users[v] == [i]]
            if len(xs) == 2 and len(ups) == 1 and u and all(g.node[j].op_type == "Conv" and const[g.node[j].input[1]].shape[2] == 1 for j in u):
                ops.remove(ups[0])      # its 1x1 convolution multiplies the small map once instead of 4 times
                first = ups[0][3] is xs[0]
                split[out] = (xs[first], ups[0][1], first)
                val[out] = xs[first]
                return
            places = []
            for t in xs:                # kernels write 8 channels at a time: every part starts at a multiple of 8
                places.append(up8(places[-1][-1] + 1 if places else 0) + t.used)
            y = val[out] = T(int(places[-1][-1]) + 1, x.h, x.w, used=np.concatenate(places))
            at = j = 0
            while j < len(xs):          # place whole tensors (or complete runs of slices) directly in y
                r, s = xs[j].root()
                e, end = j, s
                while e < len(xs) and xs[e].root()[0] is r and xs[e].root()[1] == (end if e == j else up8(end)):
                    end = xs[e].root()[1] + xs[e].c
                    e += 1
                if s == 0 and end == r.c and r is not image and r is not y:
                    r.parent, r.start = y, at
                else:
                    for t in xs[j:e]:
                        d = T(t.c, t.h, t.w, y, at + t.root()[1] - s)
                        ops.append([COPY, t, None, d])
                at = up8(at + end - s)
                j = e
        else:
            raise Unsupported(f"unsupported op {n.op_type} at node {i}")
    tokens = None
    if dfine.is_dfine(g):
        assert [width, height] == [d.dim_value for d in g.input[0].type.tensor_type.shape.dim[:1:-1]], "the size is part of the export"
        tokens = dfine.Network(g, const, T, lambda *parts: [store(np.asarray(v)) for v in (*parts, np.zeros(0))][0], queries or 300, wide)
        ops = tokens.ops
    for i, n in enumerate(g.node):
        before = len(ops)
        try:
            if tokens and i in tokens.nodes:
                if n.output[0] == tokens.result:
                    val[tokens.result] = tokens.attention(val[tokens.source])
                continue
            layer(i, n)
            for o in ops[before:]:
                limits(o, image)
        except Exception as e:
            if notes is None:
                raise
            why = str(e) if isinstance(e, (Unsupported, AssertionError)) and str(e) else "not in this form"
            problems.append(f"{words(n, attr[i])}: {why}")
            for o in n.output:          # go on behind it as if there was a result
                if len(shape.get(o, ())) in (2, 4):
                    val[o] = T(*(shape[o] + [1, 1])[1:4])
    convert.node = "the graph"
    if notes is not None:
        notes.update(problems=problems, colours=colours + "255" * (scale == 255), cut=cut, const=const, shape=shape)
        if problems:
            return None
    if tokens:
        convert.node = "the decoder"
        maps = [[t, r] for t, r in zip(tokens.decoder([val[v] for v in tokens.levels]), (CLASSES, QUERY_BOXES))]
    elif raw:
        made, todo, seen_ = {o: n for n in g.node for o in n.output}, [o.name for o in g.output], set()
        while todo:                     # back from the outputs to the last maps of the network
            name = todo.pop(0)
            if name in val and name not in seen_:
                parts = val[name] if isinstance(val[name], list) else [val[name]]
                assert val[name] is not image and all(t.c == len(t.used) for t in parts), f"the outputs need {name}, which the network does not keep"
                cut.append((name, len(parts)))
                maps += [[t, RAW] for t in parts]
            elif name in made and name not in const and name not in seen_:
                todo += made[name].input
            seen_.add(name)
        nms = False
    elif len(maps) == 1 and maps[0][0].h == 1:
        maps[0][1] = SCORES
    prototypes = [val[o.name] for o in g.output if o.name in val and not raw]
    if not maps and len(prototypes) == 1 and prototypes[0].h == 1:
        maps, prototypes = [[prototypes[0], SCORES]], []
    assert maps, "no detection maps found"
    if maps[0][1] != SCORES and not raw and not tokens:
        assign(maps, prototypes[0].c if prototypes else 0, width, {t.c for t, r in maps if r == KEYPOINTS and (moves[id(t)][0][2][2] == 2 if id(t) in moves else t.c % 3)})
        source = {id(o[3]): o[1] for o in ops}
        for box in [m for m in maps if m[1] == CENTRES]:
            # With one class both logits have one channel. Objectness is computed next to the box; a class alone is likely almost
            # everywhere, and the engine would find too many positions worth a closer look.
            pair = [m for m in maps if m[0].w == box[0].w and m[1] in (OBJECTNESS, CLASSES)]
            near = [source.get(id(m[0])) is source.get(id(box[0])) for m in pair]
            if pair[0][0].c == pair[1][0].c == 1 and near[0] != near[1]:
                for m, r in zip(pair, near):
                    m[1] = OBJECTNESS if r else CLASSES
    maps += [[t, PROTOTYPES] for t in prototypes]

    def last(t, channels, f, d):
        """Channels of t become f * value + d: done by the convolution that computes them."""
        root, at = t.root()
        for o in ops:
            r, first = o[3].root()
            if r is root and first <= at and at + t.c <= first + o[3].c:
                assert o[0] == CONV and o[7] == LINEAR and len(o) < 11, "the last operation has to be a convolution"
                v, n, c = values[o[8]:], o[3].c, (o[1].c + (o[2].c if o[2] else 0)) * o[4] ** 2
                for q in channels:
                    q += at - first
                    v[q * c:(q + 1) * c] *= f
                    v[n * c + q] = v[n * c + q] * f + d

    def complete(t, seen):
        """One map with x, y and visibility of every point, from one with x and y, and the visibilities if there are any."""
        nonlocal values
        a, b = (next((o for o in ops if o[3] is m), None) for m in (t, seen))
        n, c = t.c // 2, a[1].c
        parts = [values[o[8]:o[8] + o[3].c * (c + 1)] if o else np.r_[np.zeros(n * c), np.full(n, 16)] for o in (a, b)]     # nothing known: visible
        assert all(o[:1] + o[4:8] == [CONV, 1, 1, 0, LINEAR] and o[1] is a[1] for o in (a, b) if o), "keypoints and their visibilities have to come from two 1x1 convolutions of one map"
        w, bias = (np.concatenate([p[lo:hi].reshape(n, -1, e) for p, k in zip(parts, (2, 1)) for lo, hi, e in [(0, k * n * c, c) if q == 0 else (k * n * c, None, 1)]], 1) for q in (0, 1))
        y = T(3 * n, t.h, t.w)
        a[3], a[8] = y, len(values)
        values = np.concatenate([values, w.ravel(), bias.ravel()]).astype(np.float32)
        ops[:] = [o for o in ops if o is not b]
        moves[id(y)] = moves.get(id(t), [])
        return y

    values = np.concatenate(weights)
    for m in [m for m in maps if m[1] == KEYPOINTS]:
        seen_ = next((v for v in maps if v[1] == SEEN and v[0].w == m[0].w), None)
        if seen_ or m[0].c % 3 or id(m[0]) in moves and moves[id(m[0])][0][2][2] == 2:
            m[0] = complete(m[0], seen_ and seen_[0])
    maps = [m for m in maps if m[1] != SEEN]
    strides = sorted({width // t.w for t, _ in maps})
    for i, (t, r) in enumerate(maps):   # the file knows one convention: place = (cell + 0.5 + value) * stride
        ways, stride = moves.get(id(t), []), width // t.w
        if r == CENTRES:
            f, origin = next((convention(way, stride, strides) for lo, hi, way in ways if lo == 0), (1, 0))
            size = next((convention(way, stride, strides)[0] for lo, hi, way in ways if lo == 2), 1)
            last(t, (0, 1), f, origin - 0.5)
            last(t, (2, 3), 1, np.log(size))
        elif r == KEYPOINTS:
            f, origin = convention(ways[0][2], stride, strides) if ways else (1, 0.5)
            assert t.c % 3 == 0, "keypoints need x, y and a visibility"
            last(t, [q for q in range(t.c) if q % 3 < 2], f, origin - 0.5)
        if ways and r in (CENTRES, KEYPOINTS) and (f, origin) != (1, 0.5):
            print(f"stride {stride}: {ROLES[r]} at (cell + {origin:g} + {f:g} value) * stride, folded into the last convolution")
    weights = [values]
    if nms is None:     # a graph that decodes boxes and does not pick the best leaves that to its user
        kinds = {n.op_type for n in g.node}
        nms = "NonMaxSuppression" in kinds or "TopK" not in kinds and (bool(seen & {"Mul", "Div", "Add", "Sub"}) or any(r in (DISTRIBUTIONS, OBJECTNESS) for _, r in maps))
    flags = STRETCHED * bool(tokens) + NMS * nms + TANH * ("Tanh" in seen) + TURNED * bool(seen & {"Sin", "Cos"})

    buffers, tensors, ids, views = [], [], {}, []

    def tid(t):
        if t is None:
            return NONE
        if isinstance(t, list):     # maps whose tensors follow each other
            views.append([T(v.c, v.h, v.w, v) for v in t])
            return [tid(v) for v in views[-1]][0]
        if id(t) not in ids:
            r, s = t.root()
            if r not in buffers:
                buffers.append(r)
            ids[id(t)] = len(tensors)
            tensors.append((buffers.index(r), s, t.c))
        return ids[id(t)]

    tid(image)
    rows = [([o[0], tid(o[1]), tid(o[2]), tid(o[3]), *o[4:]] + [0] * 6)[:10] + ([o[10], tid(o[11])] if o[0] >= detr.PATCH else [NONE, 0]) for o in ops]
    for o, r in zip(ops, rows):     # the image: 8 bits, 0..255 stands for 0..1, no calibration needed
        if o[1] is image:
            v, n = np.concatenate(weights)[o[8]:], o[3].c * 3 * o[4] ** 2
            w, b = v[:n].reshape(o[3].c, 3, o[4], o[4]).astype(np.float64), v[n:n + o[3].c].astype(np.float64)
            q = quantized(w, b, [255.0] * 3, [-128.0] * 3, b + np.minimum(w, 0).sum((1, 2, 3)), b + np.maximum(w, 0).sum((1, 2, 3)), o[7], round_for_pictures)
            r[10] = sum(map(len, weights))
            for c, m in enumerate(mean or [0] * 3):     # outside of the picture the network saw zeros
                r[11] |= round(min(max(m / scale, 0), 1) * 255) << 8 * (2 - c if colours == "bgr" else c)
            weights.append(q)
    outs = [(tid(t), r, 1 if tokens else width // t.w) for t, r in maps]
    w = np.concatenate(weights)
    blob = b"RPY6" + struct.pack("<8I", width, len(buffers), len(tensors), len(rows), len(outs), len(w), flags, height)
    for t in buffers:
        blob += struct.pack("<3I", t.c, t.h, t.w)
    for t in tensors:
        blob += struct.pack("<3I", *t)
    for r in rows:
        blob += struct.pack("<12I", *r)
    for o in outs:
        blob += struct.pack("<3I", *o)
    blob += w.tobytes()
    kinds = {k: sum(o[0] == v for o in ops) for k, v in
             dict(conv=CONV, add=ADD, avgpool=AVGPOOL2, maxpool=MAXPOOL5, halving=MAXPOOL3, up=UP2, copy=COPY, depthwise=DWCONV, attention=ATTENTION, shuffle=SHUFFLE2, mean=MEAN).items()}
    if tokens:
        kinds["layers of the transformer"] = sum(o[0] >= detr.PATCH for o in ops)
    print(f"{kinds}, weights {len(w) * 4 / 2**20:.1f} MiB, {'overlapping boxes to suppress' if nms else 'one box per object'}")
    print(f"{sum(macs(o) for o in ops) / 1e9:.3f} GMAC, picture in {colours}, 0..{scale}" + (", with mean and deviation" if mean or std else ""))
    print("outputs: " + ", ".join(f"{ROLES[r]} {t.c}x{t.h}x{t.w}" for t, r in maps))
    return blob


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("out")
    ap.add_argument("--size", help="640 or WIDTHxHEIGHT, multiples of 32 (default: read from the graph, else 640)")
    ap.add_argument("--nms", action=argparse.BooleanOptionalAction, help="suppress overlapping boxes (default: read from the graph)")
    ap.add_argument("--colours", choices=("rgb", "bgr", "rgb255", "bgr255"), help="what the network was trained with: order, values 0..1 or 0..255 (default: rgb, for YOLOX bgr255)")
    ap.add_argument("--mean", type=float, nargs=3, help="of the colours, in the order and range of --colours")
    ap.add_argument("--std", type=float, nargs=3)
    ap.add_argument("--queries", type=int, help="of a transformer: so many of the best go through the decoder (default: 100 for RF-DETR, 300 for D-FINE)")
    ap.add_argument("--wide", action="store_true", help="D-FINE: a reference in fp32, see dfine.py")
    a = ap.parse_args()
    w, h = (int(v) for v in (a.size.split("x") * 2)[:2]) if a.size else (None, None)
    try:
        blob = convert(a.onnx, w, h, a.nms, a.colours, a.mean, a.std, queries=a.queries, wide=a.wide)
    except OSError as e:
        sys.exit(str(e))
    except DecodeError:
        sys.exit(f"{a.onnx} is no ONNX file")
    except (Unsupported, AssertionError, KeyError) as e:    # a layer of a kind or in a place that the engine has no code for
        line = traceback.extract_tb(e.__traceback__)[-1]
        sys.exit(f"cannot convert {a.onnx}: {convert.node}: " + (str(e) if isinstance(e, (Unsupported, AssertionError)) and str(e) else f"not supported (convert.py:{line.lineno}: {line.line})"))
    with open(a.out, "wb") as f:
        f.write(blob)
