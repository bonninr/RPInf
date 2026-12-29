"""The interface of ONNX Runtime for programs written for it: the same names, shapes and meaning of inputs and outputs. The network runs in
the engine up to the raw maps, what the ONNX file does with them is computed here in numpy. load() is the faster way."""
import ctypes
import math
import os
import threading
import types
import warnings

import numpy as np

from .files import Unsupported, _beside, convert
from .library import BGR, RGB, Info, Picture, failed, library


class Value:
    """An input or output: name, shape (a number or a name per axis) and type."""

    def __init__(self, name, shape, type):
        self.name, self.shape, self.type = name, shape, type

    def __repr__(self):
        return f"NodeArg(name={self.name!r}, type={self.type!r}, shape={self.shape!r})"


class SessionOptions:
    """Takes every option of ONNX Runtime; intra_op_num_threads counts here."""
    intra_op_num_threads = 0


class GraphOptimizationLevel:
    ORT_DISABLE_ALL, ORT_ENABLE_BASIC, ORT_ENABLE_EXTENDED, ORT_ENABLE_ALL = 0, 1, 2, 99


def get_available_providers():
    return ["CPUExecutionProvider"]


# --- the operations that decoders consist of: f(attributes, opset, *inputs) -> value or list of values

def _axes(a, more, x):
    v = a.get("axes") if not more or more[0] is None else more[0].tolist()
    return None if v is None else tuple(int(i) % x.ndim for i in v)


def _reduce(f):
    def run(a, opset, x, *more):
        axes = _axes(a, more, x)
        return x if axes == () and a.get("noop_with_empty_axes") else f(x, axis=axes or None, keepdims=bool(a.get("keepdims", 1)))
    return run


def _softmax(a, opset, x):
    axis = a.get("axis", -1 if opset >= 13 else 1) % x.ndim
    if opset < 13 and axis < x.ndim - 1:
        return _softmax({}, 13, x.reshape(math.prod(x.shape[:axis]), -1)).reshape(x.shape)
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def _slice(a, opset, x, *more):
    lo, hi = (more[0], more[1]) if more else (a["starts"], a["ends"])
    axes = more[2] if len(more) > 2 and more[2] is not None else a.get("axes", range(len(lo)))
    steps = more[3] if len(more) > 3 and more[3] is not None else [1] * len(lo)
    at = [slice(None)] * x.ndim
    for l, h, axis, s in zip(lo, hi, axes, steps):
        l, h, s = int(l), int(h), int(s)
        at[int(axis)] = slice(l, None if s < 0 and h < -x.shape[int(axis)] else h, s)
    return x[tuple(at)]


def _split(a, opset, x, sizes=None):
    axis, sizes = a.get("axis", 0), a.get("split") if sizes is None else sizes
    if sizes is None:
        n = a["num_outputs"] if "num_outputs" in a else a["_outputs"]
        part = -(-x.shape[axis] // n)
        return np.split(x, range(part, part * n, part), axis)
    return np.split(x, np.cumsum(sizes)[:-1], axis)


def _reshape(a, opset, x, shape):
    return x.reshape([x.shape[i] if v == 0 and not a.get("allowzero") else int(v) for i, v in enumerate(shape)])


def _unsqueeze(a, opset, x, *more):
    v = more[0].tolist() if more else a["axes"]
    return np.expand_dims(x, tuple(int(i) for i in v))


def _topk(a, opset, x, k):
    axis, k, sign = a.get("axis", -1), int(np.ravel(k)[0]), 1 if a.get("largest", 1) else -1
    v = np.moveaxis(x, axis, -1)
    flat, at = v.reshape(-1, v.shape[-1]) * sign, np.empty((v[..., 0].size, k), np.int64)
    for row, to in zip(flat, at):       # of equal values the first one comes first
        some = np.flatnonzero(row >= np.partition(row, len(row) - k)[len(row) - k]) if 0 < k < len(row) else np.arange(len(row))
        to[:] = some[np.argsort(-row[some], kind="stable")[:k]]
    at = np.moveaxis(at.reshape(*v.shape[:-1], k), -1, axis)
    return [np.take_along_axis(x, at, axis), at]


def _conv(a, opset, x, w, b=None):
    assert w.shape[2:] == (1, 1) and a.get("group", 1) == 1 and set(a.get("strides", [1])) == {1} and not any(a.get("pads", [0])), "a convolution of more than one position"
    y = np.einsum("nchw,oc->nohw", x, w[:, :, 0, 0], optimize=True)
    return y if b is None else y + b[:, None, None]


def _gathernd(a, opset, x, at):
    assert not a.get("batch_dims", 0), "GatherND with batch_dims"
    return x[tuple(np.moveaxis(at, -1, 0))]


def _cast(a, opset, x):
    return x.astype({1: np.float32, 6: np.int32, 7: np.int64, 9: bool, 10: np.float16, 11: np.float64, 2: np.uint8, 3: np.int8}[a["to"]])


def _divide(a, opset, x, y):
    return x / y if x.dtype.kind == "f" else (np.trunc(x / y)).astype(x.dtype)


def _sigmoid(a, opset, x):
    return 1 / (1 + np.exp(-x))


def _plain(f):
    return lambda a, opset, *v: f(*v)


OPERATIONS = {
    "Sigmoid": _sigmoid, "Softmax": _softmax, "Slice": _slice, "Split": _split, "Reshape": _reshape, "Unsqueeze": _unsqueeze, "TopK": _topk, "Conv": _conv, "GatherND": _gathernd,
    "Cast": _cast, "Div": _divide, "ReduceMax": _reduce(np.max), "ReduceMin": _reduce(np.min), "ReduceSum": _reduce(np.sum), "ReduceMean": _reduce(np.mean),
    "Transpose": lambda a, opset, x: x.transpose(a.get("perm")), "Concat": lambda a, opset, *v: np.concatenate(v, a["axis"]),
    "Squeeze": lambda a, opset, x, *more: np.squeeze(x, _axes(a, more, x)), "Flatten": lambda a, opset, x: x.reshape(math.prod(x.shape[:a.get("axis", 1)]), -1),
    "Gather": lambda a, opset, x, i: np.take(x, i, a.get("axis", 0)), "GatherElements": lambda a, opset, x, i: np.take_along_axis(x, i, a.get("axis", 0)),
    "Expand": _plain(lambda x, shape: np.broadcast_to(x, np.broadcast_shapes(x.shape, tuple(int(v) for v in shape)))), "Tile": _plain(np.tile),
    "Shape": lambda a, opset, x: np.array(x.shape[a.get("start", 0):a.get("end")], np.int64), "ArgMax": lambda a, opset, x: np.expand_dims(np.argmax(x, a.get("axis", 0)), a.get("axis", 0)) if a.get("keepdims", 1) else np.argmax(x, a.get("axis", 0)),
    "Mod": lambda a, opset, x, y: np.fmod(x, y) if a.get("fmod") else np.mod(x, y), "Clip": lambda a, opset, x, lo=None, hi=None: np.clip(x, a.get("min") if lo is None else lo, a.get("max") if hi is None else hi),
    "Identity": _plain(lambda x: x),
    "Max": _plain(lambda *v: np.maximum.reduce(v)), "Min": _plain(lambda *v: np.minimum.reduce(v)),
    **{name: _plain(f) for name, f in dict(Add=np.add, Sub=np.subtract, Mul=np.multiply, Pow=lambda x, y: np.power(x, y).astype(x.dtype), Exp=np.exp, Log=np.log, Sqrt=np.sqrt, Neg=np.negative, Abs=np.abs, Floor=np.floor,
                                           Ceil=np.ceil, Sin=np.sin, Cos=np.cos, Tanh=np.tanh, MatMul=np.matmul, Where=np.where, Equal=np.equal, Less=np.less, Greater=np.greater, LessOrEqual=np.less_equal,
                                           GreaterOrEqual=np.greater_equal, And=np.logical_and, Or=np.logical_or, Not=np.logical_not, Relu=lambda x: np.maximum(x, 0), Range=np.arange).items()},
}


def _compute(node, values, opset):
    op, inputs, outputs, a = node
    r = OPERATIONS[op](a, opset, *(values[v] if v else None for v in inputs))
    values.update(zip(outputs, r if isinstance(r, list) else [r]))


def tail(name, model, const, shape, cut, detr):
    """What an InferenceSession has to know beside the network: inputs, outputs and the nodes between the values in cut and the outputs of
    the graph, the first ones first; and the constants that these use."""
    from onnx import TensorProto, helper
    made = {o: n for n in model.graph.node for o in n.output}
    nodes, held, done, lost = [], {}, {c[0] for c in cut}, []

    def attributes(n):
        a = {k.name: helper.get_attribute_value(k) for k in n.attribute}
        return {k: v.decode() if isinstance(v, bytes) else v for k, v in a.items()}
    todo = [(o.name, False) for o in reversed(model.graph.output)]
    while todo:
        value, ready = todo.pop()
        n = made.get(value)
        if ready:
            nodes.append((n.op_type, list(n.input), list(n.output), {**attributes(n), "_outputs": len(n.output)}))
        elif value and value not in done:
            done.add(value)
            if value in const:
                held[value] = np.asarray(const[value])
            elif n is None:
                lost.append(f"the outputs depend on {value}, which the network does not give")
            elif n.op_type not in OPERATIONS:
                lost.append(f"{n.op_type} {n.name}: not among the operations that are computed behind the network")
            else:
                done.update(n.output)
                todo += [(value, True)] + [(v, False) for v in n.input]
    if lost:
        raise Unsupported(name, lost)
    known = {i.name for i in model.graph.initializer}
    types = {TensorProto.FLOAT: "float", TensorProto.INT64: "int64", TensorProto.INT32: "int32", TensorProto.FLOAT16: "float16", TensorProto.DOUBLE: "double", TensorProto.BOOL: "bool"}

    def about(v):
        t = v.type.tensor_type
        return v.name, [d.dim_value if d.HasField("dim_value") else d.dim_param or None for d in t.shape.dim], f"tensor({types.get(t.elem_type, 'float')})"
    shape = {**shape, **{o.name: o.type.tensor_type.shape.dim for o in model.graph.output}}
    rank = lambda c: len(shape.get(c, (1,) * 4))
    return dict(inputs=[about(i) for i in model.graph.input if i.name not in known], outputs=[about(o) for o in model.graph.output], nodes=nodes, cut=[(c, n, rank(c)) for c, n in cut],
                opset=next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), metadata={p.key: p.value for p in model.metadata_props},
                producer=model.producer_name, graph=model.graph.name, version=model.model_version), held


class InferenceSession:
    """s = InferenceSession("model.onnx"); s.run(None, {"images": x}), as with ONNX Runtime.

    The input is what the network was trained with: float32 values, 1 x 3 x height x width. The engine reads bytes, so the values are turned
    back into them: exactly if they were made from a picture of this size with 8 bits. Values between two bytes are rounded, which gets
    a warning the first time.
    providers and most options have no effect; intra_op_num_threads counts. The other arguments are those of convert():
    16 bits without bits=8 or pictures."""

    def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, threads=None, **options):
        self._handle = None
        if not isinstance(path_or_bytes, (str, os.PathLike)):
            raise TypeError("InferenceSession needs the name of an ONNX file: the converted network lies beside it")
        self._library, self._lock, self._process = library(), threading.Lock(), os.getpid()
        path = convert(path_or_bytes, raw=True, **options)
        about = _beside(path)
        self._about, network = about["session"], about["network"]
        with np.load(path[:-4] + ".npz") as f:
            self._held = dict(f)
        mean, std = (np.float32(network[k] or [d] * 3) for k, d in (("mean", 0), ("std", 1)))
        scale = 1 if network["colours"].endswith("255") else 255
        self._factor, self._term, self._kind = np.float32(std * scale), np.float32(mean * scale), BGR if network["colours"].startswith("bgr") else RGB
        threads = threads or getattr(sess_options, "intra_op_num_threads", 0) or 4
        self._handle = self._library.rpy_open(os.fsencode(path), threads, 1)
        if not self._handle:
            raise failed(ValueError)
        info = Info()
        self._library.rpy_about(self._handle, ctypes.byref(info))
        self._size, self._shapes, self._detr, self._told = (info.height, info.width), [], network["detr"], False
        for i in range(info.outputs):
            shape = np.zeros(3, np.int32)
            self._library.rpy_shape(self._handle, i, shape.ctypes.data)
            self._shapes.append(tuple(shape.tolist()))

    def __del__(self):
        handle, self._handle = getattr(self, "_handle", None), None
        if handle and os.getpid() == self._process:
            self._library.rpy_close(handle)

    def get_inputs(self):
        return [Value(*v) for v in self._about["inputs"]]

    def get_outputs(self):
        return [Value(*v) for v in self._about["outputs"]]

    def get_providers(self):
        return get_available_providers()

    def get_modelmeta(self):
        a = self._about
        return types.SimpleNamespace(custom_metadata_map=dict(a["metadata"]), producer_name=a["producer"], graph_name=a["graph"], version=a["version"], domain="", description="")

    def run(self, output_names, input_feed, run_options=None):
        name, names = self._about["inputs"][0][0], [o[0] for o in self._about["outputs"]]
        if set(input_feed) != {name}:
            raise ValueError(f"the network has the input {name!r}, not {', '.join(map(repr, input_feed)) or 'none'}")
        wanted = list(output_names) if output_names else names
        for o in wanted:
            if o not in names:
                raise ValueError(f"no output {o!r}: there are {', '.join(names)}")
        x = np.asarray(input_feed[name])
        if x.dtype != np.float32:
            raise ValueError(f"unexpected type of {name}: {x.dtype}, expected float32")
        if x.ndim != 4 or x.shape[1:] != (3, *self._size) or not len(x):
            raise ValueError(f"unexpected shape of {name}: {x.shape}, expected (1, 3, {self._size[0]}, {self._size[1]})")
        found = [self._one(np.ascontiguousarray(p)) for p in x]
        if len(found) == 1:
            return [found[0][o] for o in wanted]
        return [np.concatenate([f[o] for f in found]) for o in wanted]

    def _one(self, x):
        l, (h, w) = self._library, self._size
        pixels = np.empty((h, w, 3), np.uint8)
        off = l.rpy_bytes(x.ctypes.data, h * w, self._factor.ctypes.data, self._term.ctypes.data, pixels.ctypes.data)
        if not off < 0.05 and not self._told:
            self._told = True
            warnings.warn(f"the input does not come from a picture with 8 bits: its values are up to {off:.2g} away from bytes and get rounded", stacklevel=3)
        maps = [np.empty(s, np.float32) for s in self._shapes]
        with self._lock:
            if os.getpid() != self._process:
                raise RuntimeError("the threads of a session do not survive fork(): make it in the new process")
            if l.rpy_run(self._handle, ctypes.byref(Picture(y=pixels.ctypes.data, line=3 * w, w=w, h=h, kind=self._kind, full=1))) < 0:
                raise failed()
            for i, m in enumerate(maps):
                if l.rpy_output(self._handle, i, m.ctypes.data) < 0:
                    raise failed()
        values, at = dict(self._held), 0
        for name, parts, rank in self._about["cut"]:
            m = maps[at] if parts == 1 else np.concatenate(maps[at:at + parts])
            values[name] = m[..., 0].T[None] if self._detr else m.reshape(1, -1) if rank == 2 else m[None]
            at += parts
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for node in self._about["nodes"]:
                _compute(node, values, self._about["opset"])
        return {o[0]: np.ascontiguousarray(values[o[0]]) for o in self._about["outputs"]}
