"""Files: what an ONNX export or a converted model contains, and the way from one to the other."""
import ast
import contextlib
import glob
import hashlib
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import time

import numpy as np

FORMAT = "RPY6/2"       # of the converted files: their first bytes, and a number that grows when tools/convert.py makes better ones
COCO = ("person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,"
        "backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,"
        "spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,"
        "microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush").split(",")
CATEGORY = [i for i in range(1, 91) if i not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)]      # numbers of these classes in the annotations of COCO


class Unsupported(ValueError):
    """The network cannot be converted. problems: one text for every reason."""

    def __init__(self, name, problems):
        self.problems = list(problems)
        super().__init__(f"{name} is not supported:" + "".join(f"\n  {p}" for p in self.problems))


class Report:
    """What check() found: supported or problems; task (detect, segment, pose, obb, classify), width, height, names of the classes, precision."""

    def __init__(self, path, problems=(), **found):
        self.path, self.problems, self.supported = path, list(problems), not problems
        self.task = self.width = self.height = self.names = self.precision = None
        self.__dict__.update(found)

    def __bool__(self):
        return self.supported

    def __str__(self):
        name = os.path.basename(self.path)
        if not self.supported:
            return str(Unsupported(name, self.problems))
        some = ", ".join(list(self.names.values())[:3])
        return f"{name}: supported, {self.task}, {self.width}x{self.height}, {len(self.names)} classes ({some}{', ...' if len(self.names) > 3 else ''})" + (f", {self.precision}" if self.precision else "")
    __repr__ = __str__


def contents(data):
    """Task, size, number of classes and precision of a converted model, from its first bytes on."""
    if len(data) < 36 or data[:4] != b"RPY6":
        raise ValueError("not an RPInf model, or an old one: convert it again")
    width, buffers, tensors, ops, outputs, values, flags, height = struct.unpack_from("<8I", data, 4)
    at = 36 + 12 * buffers
    if len(data) < at + 12 * (tensors + outputs) + 48 * ops:
        raise ValueError("truncated model")
    channels = [struct.unpack_from("<3I", data, at + 12 * i)[2] for i in range(tensors)]
    at += 12 * tensors
    layers = [struct.unpack_from("<12I", data, at + 48 * i) for i in range(ops)]
    roles = {r: t for t, r, _ in (struct.unpack_from("<3I", data, at + 48 * ops + 12 * i) for i in range(outputs))}
    task = next((name for role, name in ((10, "classify"), (9, "obb"), (8, "pose"), (4, "segment"), (1, "detect")) if role in roles), "raw")
    kernels = [o for o in layers if o[0] == 0 or 20 <= o[0] < 30]
    eight = any(o[10] != 0xFFFFFFFF for o in kernels if o[1])       # the layer that reads the picture always computes in 8 bits
    classes = channels[roles[10 if task == "classify" else 1]] if task != "raw" else 0
    return dict(task=task, width=width, height=height or width, classes=classes, points=channels[roles[8]] // 3 if 8 in roles else 0, precision="int8" if eight else "fp16")


def named(found, count, points=0):
    """{number: name} from what a file says, else from COCO, for count classes."""
    if isinstance(found, dict):
        found = [found.get(i, found.get(str(i))) for i in range(count)]
    if found and len(found) == count and None not in found:
        return {i: str(n) for i, n in enumerate(found)}
    return dict(enumerate(COCO if count == 80 else ["person"] if count == 1 and points == 17 else [f"class {i}" for i in range(count)]))


def _metadata(model):
    """Names of the classes that programs store in the ONNX file."""
    found = {p.key: p.value for p in model.metadata_props}
    for key in ("names", "labels", "class_names", "classes"):
        try:
            v = ast.literal_eval(found[key])
        except (KeyError, ValueError, SyntaxError, MemoryError, RecursionError):
            continue
        if isinstance(v, (dict, list, tuple)):
            return v
    return None


def _tools():
    try:
        import onnx
        from .tools import convert, detr, dfine
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(f"converting ONNX files needs the package {'pillow' if e.name == 'PIL' else e.name}: pip install onnx pillow", name=e.name) from None
    return onnx, convert, detr, dfine


def _translate(path, size=None, nms=None, network_colours=None, mean=None, std=None, pictures=None, count=None, raw=False):
    """-> the converted model in 16 bits (in 8 bits for RF-DETR with pictures), names of the classes, notes of the converter.
    Raises Unsupported with every reason."""
    onnx, base, detr, dfine = _tools()
    name, notes, said = os.path.basename(path), {}, io.StringIO()
    try:
        model = onnx.load(path)
    except FileNotFoundError:
        raise
    except Exception as e:
        raise Unsupported(name, [f"not an ONNX file that can be read: {str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__}"]) from None
    graph = model.graph
    held = {i.name for i in graph.initializer}
    inputs = [i for i in graph.input if i.name not in held]
    shape = [d.dim_value for d in inputs[0].type.tensor_type.shape.dim] if inputs else []
    if len(inputs) != 1 or len(shape) != 4 or shape[1] not in (0, 3) or inputs[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise Unsupported(name, ["the network has to have one input: a picture as float32 values, 1 x 3 x height x width"])
    if shape[0] > 1:
        raise Unsupported(name, [f"the export takes {shape[0]} pictures at a time: export it for one"])
    width, height = (size, size) if isinstance(size, int) else size or (None, None)
    with contextlib.redirect_stdout(said):
        if detr.is_detr(graph):
            if any(v is not None for v in (size, nms, network_colours, mean, std)):
                raise ValueError("RF-DETR takes no options: size and colours are part of the export")
            if len(graph.output) != 2:
                raise Unsupported(name, [f"RF-DETR for detection has 2 outputs, this export has {len(graph.output)}: masks and points are not supported"])
            try:
                seen = _pictures(detr.calibration, model, pictures, count or (64 if pictures == PHOTOS else 32)) if pictures else ()
                blob = detr.convert(model, 300, seen, raw)
            except (ModuleNotFoundError, _NoPictures):
                raise
            except Exception as e:
                raise Unsupported(name, [f"an RF-DETR export of another form than those known: {type(e).__name__} {e}"]) from e
            notes = dict(colours="rgb", mean=detr.MEAN.tolist(), std=detr.DEVIATION.tolist(), detr=True, const={}, shape={})
            notes["cut"] = sorted(((o.name, 1) for o in graph.output), key=lambda o: "label" not in o[0])     # class logits, then boxes
        else:
            if (width or 0) % 32 or (height or 0) % 32:
                raise ValueError(f"size {width}x{height}: width and height have to be multiples of 32")
            try:
                blob = base.convert(path, width, height, nms, network_colours, mean, std, notes=notes, raw=raw)
            except Exception as e:
                known = isinstance(e, (base.Unsupported, AssertionError)) and str(e)
                raise Unsupported(name, [str(e) if known else f"a graph of another form than those known: {type(e).__name__} {e}"]) from e
            if blob is None:
                raise Unsupported(name, notes["problems"])
            notes.update(mean=mean, std=std, detr=dfine.is_dfine(graph))
            if notes["detr"]:
                notes["cut"] = sorted(((o.name, 1) for o in graph.output), key=lambda o: "logit" not in o[0])     # as above
    notes["model"] = model
    return blob, _metadata(model), notes


def check(path, **options):
    """Whether a network is supported, without an exception: a Report that is true or false and prints what the network is, or everything
    that stands in the way. options: those of convert()."""
    path = os.fspath(path)
    options.pop("bits", None)
    try:
        if path.lower().endswith(".rpy"):
            with open(path, "rb") as f:
                found, names = contents(f.read()), (_beside(path) or {}).get("names")
        else:
            blob, names, _ = _translate(path, **options)
            found = contents(blob)
            del found["precision"]
    except Unsupported as e:
        return Report(path, e.problems)
    except Exception as e:
        return Report(path, [str(e) or type(e).__name__])
    return Report(path, names=named(names, found.pop("classes"), found.pop("points")), **found)


def _beside(path):
    """What the .json file beside a converted model says: names of the classes, where it comes from. A model needs none."""
    try:
        with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def _hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 20):
            h.update(part)
    return h.hexdigest()


PHOTOS = "photos of COCO"       # for 8 bits without pictures of the user: tools/photos.py fetches them
_hinted = set()         # files for which something was said already


def _say(text, once=None):
    if once not in _hinted:
        if once:
            _hinted.add(once)
        print(f"rpinf: {text}", file=sys.stderr)


def convert(path, pictures=None, bits=None, size=None, nms=None, network_colours=None, mean=None, std=None, count=None, raw=False):
    """Converts an ONNX file into model-640-fp16.rpy and, if torch is installed, model-640-int8.rpy beside it, and returns the name of the
    last one. What exists already is used again, unless the source has changed.

    pictures: a folder or a zip file with 50 or more pictures like those the network will see; count: how many of them. They tell 8 bits
    which values occur. Without them 128 photos of people, streets, animals and rooms do, fetched from the server of COCO (19 MB) once
    bits: 16 or 8 for this file only. Networks for turned boxes get 8 bits only with pictures or bits=8: they look at the ground from above
    size: 640 or (width, height), where the export leaves it open
    nms: whether overlapping boxes have to be suppressed; network_colours: "rgb", "bgr", "rgb255" or "bgr255", what the network was trained
    with; mean, std: of the colours, in that order and range. Without them the converter finds out what it can.
    raw: for InferenceSession."""
    path = os.path.abspath(os.fspath(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    if bits not in (None, 8, 16):
        raise ValueError(f"bits: 8 or 16, not {bits!r}")
    if pictures is not None:
        if bits == 16:
            raise ValueError("pictures are for 8 bits, not for bits=16")
        pictures = os.path.abspath(os.fspath(pictures))
        if not os.path.exists(pictures):
            raise FileNotFoundError(f"no such folder or zip file: {pictures}")
    options = dict(size=size, nms=nms, network_colours=network_colours, mean=mean, std=std, count=count, raw=raw)
    if bits == 8 or pictures is not None and raw:
        return _convert(path, pictures or PHOTOS, **options)
    if pictures is not None:
        _convert(path, None, **options)
        return _convert(path, pictures, **options)
    made = _convert(path, None, **options)
    if bits == 16 or raw:
        return made
    if (_beside(made) or {}).get("task") == "obb":
        _say("16 bits. 8 bits are faster, but need pictures from above like yours: load(..., pictures=\"folder or zip file\")", path)
        return made
    if importlib.util.find_spec("torch") is None and not _existing(path, PHOTOS, options)[0]:
        _say("16 bits. 8 bits, which most networks compute faster, need torch: pip install torch", path)
        return made
    try:
        return _convert(path, PHOTOS, **options)
    except Exception as e:      # nobody asked for 8 bits, and 16 work
        _say(f"16 bits. 8 bits failed: {type(e).__name__} {e}")
        return made


def _existing(path, pictures, options):
    """(File that was converted with these options or None, sha256 of the source if it was needed). In 8 bits with pictures of the user is
    at least as good as with the photos of COCO."""
    options, known = json.loads(json.dumps(dict(options, pictures=pictures))), None
    for name in glob.glob(glob.escape(os.path.splitext(path)[0]) + f"-*{_tail(pictures, options['raw'])}.json"):
        out = name[:-5] + ".rpy"
        about = _beside(out)
        made = dict(about.get("options") or {}) if about else {}
        if pictures == PHOTOS and made.get("pictures"):
            made.update(pictures=PHOTOS, count=options["count"])
        if about and about.get("format") == FORMAT and made == options and os.path.exists(out):
            if os.path.getmtime(out) < os.path.getmtime(path):      # changed, or only copied later
                known = known or _hash(path)
                if about.get("source") != known:
                    continue
            return out, known
    return None, known


def _tail(pictures, raw):
    return f"-{'int8' if pictures else 'fp16'}{'-raw' if raw else ''}"


def _convert(path, pictures, **options):
    """One file: in 16 bits, or in 8 with pictures."""
    out, known = _existing(path, pictures, options)
    if out:
        return out
    options = json.loads(json.dumps(dict(options, pictures=pictures)))
    size, nms, mean, std, count, raw = (options[k] for k in ("size", "nms", "mean", "std", "count", "raw"))
    if pictures:
        _say(f"8 bits for {os.path.basename(path)}: this takes one to a few minutes, once; bits=16 does without")
    start = time.monotonic()
    blob, names, notes = _translate(path, **options)
    found = contents(blob)
    w, h = found["width"], found["height"]
    out = f"{os.path.splitext(path)[0]}-{w if w == h else f'{w}x{h}'}{_tail(pictures, raw)}.rpy"
    with tempfile.TemporaryDirectory(prefix=".rpinf-", dir=os.path.dirname(path)) as work:     # complete files only, whatever happens
        made = os.path.join(work, "model.rpy")
        with open(made, "wb") as f:
            f.write(blob)
        if pictures and found["precision"] != "int8":       # RF-DETR is in 8 bits already
            made = os.path.join(work, "model-8.rpy")
            with contextlib.redirect_stdout(io.StringIO()):
                _pictures(lambda *a: _tool("quantize").quantize(*a), os.path.join(work, "model.rpy"), made, pictures, count or (128 if pictures == PHOTOS else 64))
        about = dict(format=FORMAT, source=known or _hash(path), options=options, task=found["task"], names=named(names, found["classes"], found["points"]) if not raw else None,
                     network={k: notes[k] for k in ("colours", "mean", "std", "detr")})
        if raw:
            from .session import tail
            about["session"], held = tail(os.path.basename(path), **{k: notes[k] for k in ("model", "const", "shape", "cut", "detr")})
            with open(os.path.join(work, "held.npz"), "wb") as f:
                np.savez(f, **held)
            os.replace(os.path.join(work, "held.npz"), out[:-4] + ".npz")
        with open(os.path.join(work, "about.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(about, f, ensure_ascii=False, indent=1)
        os.replace(made, out)
        os.replace(os.path.join(work, "about.json"), out[:-4] + ".json")
    _say(f"{os.path.basename(path)} -> {os.path.basename(out)} in {time.monotonic() - start:.1f} s")
    if pictures == PHOTOS:
        _say("8 bits were set with photos of COCO. With 50 or more pictures like yours a network for something else becomes more "
             "accurate: load(..., pictures=\"folder or zip file\")", path + " photos")
    if found["task"] == "classify" and not mean and not std:
        _say("the network gets values from 0 to 1. If it was trained with a mean and a deviation of the colours, give them as mean=, std=", path + " colours")
    return out


class _NoPictures(ValueError):
    pass


def _tool(name):
    from importlib import import_module
    return import_module(f".tools.{name}", __package__)


def _pictures(work, *arguments):
    """work(..., pictures, count), which needs torch and at least one picture."""
    try:
        found = any(True for _ in _tool("quantize").pictures(arguments[-2], 1))
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(f"8 bits need the package {'pillow' if e.name == 'PIL' else e.name}: pip install torch pillow. It may be done on another computer: "
                                  "rpinf.convert(...) there, then copy the .rpy and the .json file", name=e.name) from None
    except OSError as e:
        if arguments[-2] == PHOTOS:
            raise _NoPictures(f"the photos of COCO cannot be fetched: {e}. Give 50 or more pictures of your own instead: pictures=\"folder or zip file\"") from None
        raise _NoPictures(f"cannot read the pictures in {arguments[-2]}: {e}") from None
    except Exception as e:
        raise _NoPictures(f"cannot read the pictures in {arguments[-2]}: {e}") from None
    if not found:
        raise _NoPictures(f"no .jpg or .png pictures in {arguments[-2]}")
    return work(*arguments)
