"""Tests of the Python package. Usage: test_python.py [--onnx FOLDER_OR_FILE ...] [--unsupported FILE ...] [--run build/run_images MODEL.rpy:FRAMES.rgb ...] [--video FILE MODEL.rpy]

Without arguments: how arrays are taken, files that are none, wrong arguments. --onnx, on any computer: check(), conversion like tools/convert.py, and with onnxruntime
installed what an InferenceSession computes behind the network.
--session, on the Pi: InferenceSession against ONNX Runtime, which has to be installed for this.
--run, on the Pi: the same results as the C++ program for raw RGB frames of the size of the network, then pictures of all kinds.
"""
import argparse
import contextlib
import gc
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import rpinf
except ModuleNotFoundError:
    sys.path.insert(0, os.path.join(HERE, "../python"))
    import rpinf
from rpinf import files, library, model, session
from rpinf.tools import photos


def fails(kind, text, f, *a, **k):
    try:
        f(*a, **k)
    except kind as e:
        assert text in str(e), f"{text!r} is not in: {e}"
        return
    raise AssertionError(f"no {kind.__name__} with {text!r}")


def test_view():
    """Which arrays go in without a copy, and what the others become."""
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (108, 192, 3), np.uint8)           # as cv2.imread() makes it: rows without gaps, B G R

    def seen(p, held):                                                  # the pixels the engine will read, as RGB
        rows = [np.ctypeslib.as_array((library.c_uint8 * (3 * p.w)).from_address(p.y + r * p.line)).reshape(-1, 3) for r in range(p.h)]
        a = np.stack(rows)
        return a if p.kind == library.RGB else a[..., ::-1]
    cut, fixed = frame[10:70, 20:101], frame.copy()
    fixed.flags.writeable = False
    for a in (frame, cut, fixed, frame[..., ::-1], cut[..., ::-1], frame[::2]):
        for colours in ("bgr", "rgb"):
            p, held = model.view(a, colours)
            assert np.shares_memory(held, a), "copied"
            assert np.array_equal(seen(p, held), a if colours == "rgb" else a[..., ::-1])
    for a in (frame[::-1], frame[:, ::2], frame[:, ::-1], np.asfortranarray(frame), frame.transpose(1, 0, 2)):
        p, held = model.view(a, "bgr")
        assert not np.shares_memory(held, a) and np.array_equal(seen(p, held), a[..., ::-1])
    grey, four = frame[..., 0], np.dstack([frame, frame[..., :1]])
    for a in (grey, grey[..., None]):
        assert np.array_equal(seen(*model.view(a, "bgr")), np.dstack([grey] * 3))
    assert np.array_equal(seen(*model.view(four, "bgr")), frame[..., ::-1])
    fails(TypeError, "cv2.imread() gives None", model.view, None, "bgr")
    fails(TypeError, "* 255", model.view, frame / 255, "bgr")
    fails(TypeError, "int64", model.view, frame.astype(np.int64), "bgr")
    fails(TypeError, "not list", model.view, [1, 2], "bgr")
    fails(ValueError, "numpy.transpose", model.view, frame.transpose(2, 0, 1), "bgr")
    fails(ValueError, "empty", model.view, np.zeros((0, 0, 3), np.uint8), "bgr")
    fails(ValueError, "4 x 4", model.view, frame[:3], "bgr")
    fails(ValueError, "'bgr' or 'rgb'", model.view, frame, "hsv")


def test_files(folder):
    """Files that are no networks: check() says it, load() raises."""
    name = os.path.join(folder, "wrong.onnx")
    for data in (b"", b"no network", os.urandom(1000)):
        with open(name, "wb") as f:
            f.write(data)
        r = rpinf.check(name)
        assert not r and r.problems and "not supported" in str(r)
    assert not rpinf.check(os.path.join(folder, "missing.onnx")) and not rpinf.check(folder)
    for data in (b"", b"RPY6", b"RPY5" + bytes(100), b"RPY6" + b"\xff" * 200):
        with open(os.path.join(folder, "wrong.rpy"), "wb") as f:
            f.write(data)
        assert not rpinf.check(os.path.join(folder, "wrong.rpy"))
    assert files.named({"0": "a", "1": "b"}, 2) == {0: "a", 1: "b"} == files.named(["a", "b"], 2) == files.named({0: "a", 1: "b"}, 2)
    assert files.named(None, 80)[79] == "toothbrush" and files.named({0: "a"}, 2) == {0: "class 0", 1: "class 1"} and files.named(None, 1, 17) == {0: "person"}


def test_check(names, unsupported):
    for n in names:
        r = rpinf.check(n)
        assert r and r.task in ("detect", "segment", "pose", "obb", "classify") and r.width % 32 == 0 and r.names, r
        print("   ", r)
    for n in unsupported:
        r = rpinf.check(n)
        assert not r and r.problems, r
        print(f"    {os.path.basename(n)}: {len(r.problems)} problems, first: {r.problems[0][:120]}")


def test_convert(name, folder):
    """The package writes what the script writes, once."""
    source, out = os.path.join(folder, os.path.basename(name)), os.path.join(folder, "script.rpy")
    with open(name, "rb") as f, open(source, "wb") as t:
        t.write(f.read())
    subprocess.run([sys.executable, os.path.join(HERE, "../tools/convert.py"), source, out], check=True, stdout=subprocess.DEVNULL)
    with contextlib.redirect_stderr(io.StringIO()):
        made = rpinf.convert(source, bits=16)
    assert "-fp16.rpy" in made
    with open(out, "rb") as a, open(made, "rb") as b:
        assert a.read() == b.read(), "not the file that the script writes"
    with open(made[:-4] + ".json", encoding="utf-8") as f:
        assert len(json.load(f)["names"]) == len(rpinf.check(made).names)
    before = os.stat(made).st_mtime_ns
    later = time.time() + 100
    os.utime(source, (later, later))            # copied later, but the same
    assert rpinf.convert(source, bits=16) == made and os.stat(made).st_mtime_ns == before
    with open(source, "ab") as f:               # another file: an unknown field that ONNX skips
        f.write(b"\xfa\x3f\x01x")
    os.utime(source, (later, later))
    with contextlib.redirect_stderr(io.StringIO()):
        assert rpinf.convert(source, bits=16) == made and os.stat(made).st_mtime_ns != before
    fails(FileNotFoundError, "no such folder", rpinf.convert, source, pictures=os.path.join(folder, "nothing"))
    assert not [n for n in os.listdir(folder) if n.startswith(".rpinf")]
    for n in os.listdir(folder):
        os.remove(os.path.join(folder, n))


def test_bits(name, folder):
    """16 and 8 bits without a word from the user, and what changes that. With 4 pictures, for the time."""
    source, said = os.path.join(folder, os.path.basename(name)), io.StringIO()
    shutil.copy(name, source)
    task, torch = rpinf.check(name).task, importlib.util.find_spec("torch")
    here = lambda: sorted(n for n in os.listdir(folder) if n.endswith(".rpy"))
    found, importlib.util.find_spec = importlib.util.find_spec, lambda n, *a: None if n == "torch" else found(n, *a)
    try:
        with contextlib.redirect_stderr(said):
            sixteen = rpinf.convert(source, count=4)
    finally:
        importlib.util.find_spec = found
    assert "-fp16.rpy" in sixteen and len(here()) == 1 and ("pictures from above" if task == "obb" else "pip install torch") in said.getvalue(), said.getvalue()
    fails(ValueError, "bits", rpinf.convert, source, bits=4)
    fails(ValueError, "pictures are for 8 bits", rpinf.convert, source, bits=16, pictures=folder)
    if torch:
        with contextlib.redirect_stderr(said):
            eight = rpinf.convert(source, count=4, **(dict(bits=8) if task == "obb" else {}))
        assert "-int8.rpy" in eight and "photos of COCO" in said.getvalue() and len(here()) == 2, said.getvalue()
        assert rpinf.check(eight).precision == "int8" and rpinf.check(sixteen).precision == "fp16"
        before = os.stat(eight).st_mtime_ns
        assert rpinf.convert(source, count=4, bits=8) == eight and rpinf.convert(source, count=4, bits=16) == sixteen and os.stat(eight).st_mtime_ns == before
        own = os.path.join(folder, "own")
        os.mkdir(own)
        with zipfile.ZipFile(photos.photos()) as z:
            assert len(z.namelist()) == 128
            for n in z.namelist()[:3]:
                z.extract(n, own)
        with contextlib.redirect_stderr(io.StringIO()):
            assert rpinf.convert(source, own) == eight and os.stat(eight).st_mtime_ns != before
        before = os.stat(eight).st_mtime_ns         # better than what the photos would give: stays
        assert rpinf.convert(source, bits=8) == eight and os.stat(eight).st_mtime_ns == before
        shutil.rmtree(own)
    assert not [n for n in os.listdir(folder) if n.startswith(".rpinf")]
    for n in os.listdir(folder):
        os.remove(os.path.join(folder, n))


def test_array(run, name, frames, folder):
    """The main use: make the model, hand it an array as OpenCV gives it, go through the results."""
    m = rpinf.load(name)
    rgb = np.fromfile(frames, np.uint8, m.height * m.width * 3).reshape(m.height, m.width, 3)
    frame = rgb[..., ::-1].copy()
    if importlib.util.find_spec("cv2"):
        import cv2
        assert cv2.imwrite(os.path.join(folder, "street.png"), frame)
        frame = cv2.imread(os.path.join(folder, "street.png"))
    before = frame.copy()
    r = m(frame)
    found = [(m.names.index(name) if isinstance(m.names, list) else next(k for k, v in m.names.items() if v == name), score, *box) for box, score, name in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.names)]
    assert found and np.array_equal(frame, before)
    out = subprocess.run([run, name], input=rgb.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout.decode()
    theirs = np.array([l.split()[1:7] for l in out.splitlines() if l.split()[0] == "0"], float)
    theirs[:, 2:] = theirs[:, 2:].clip(0, [m.width, m.height] * 2)
    assert np.abs(np.array(found, float) - theirs).max() < 0.006, "not the results of the C++ program"


def same(run, name, frames):
    """Results of the package against those of the C++ program, which prints them with 2 to 5 digits."""
    m = rpinf.load(name)
    n = m.width * m.height * 3
    with open(frames, "rb") as f:
        x = np.frombuffer(f.read(24 * n), np.uint8)
    x = x[:len(x) // n * n].reshape(-1, m.height, m.width, 3)
    out = subprocess.run([run, name] + ["-m"] * (m.task == "segment"), input=x.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout.decode()
    lines = [np.array(l.split(), float) for l in out.splitlines()]
    results = [m(a, colours="rgb") for a in x]
    count = 0
    for i, r in enumerate(results):             # after all calls: the arrays have to be copies
        ours = np.array([l[1:] for l in lines if l[0] == i])
        if m.task == "classify":
            assert r.probs.top5 == ours[:, 0].astype(int).tolist() and np.abs(r.probs.top5conf - ours[:, 1]).max() < 1e-5 and abs(r.probs.data.sum() - 1) < 1e-3
            count += 1
            continue
        assert len(r) == len(ours), (name, i, len(r), len(ours))
        count += len(r)
        if not len(r):
            continue
        assert np.array_equal(r.boxes.cls, ours[:, 0]) and np.abs(r.boxes.conf - ours[:, 1]).max() < 1e-5 and r.boxes.names == [r.names[c] for c in r.boxes.cls]
        box, rest = ours[:, 2:6], ours[:, 6:]
        if m.task == "obb":
            assert np.abs(r.obb.angle - rest[:, 0]).max() < 1e-4 and np.abs(r.obb._flat[:, :4] - box).max() < 0.006
            c = r.obb.xyxyxyxy
            assert np.allclose(np.linalg.norm(c[:, 1] - c[:, 0], axis=1), r.obb.xywhr[:, 2], atol=0.01) and np.allclose(c.mean(1), r.obb.xywhr[:, :2], atol=0.01)
            continue
        assert np.abs(r.boxes.xyxy - box.clip(0, [m.width, m.height] * 2)).max() < 0.006
        if m.task == "segment":
            ends = np.cumsum(r.masks.sizes.prod(1))
            area = [(c > 0).sum() for c in np.split(r.masks.cells, ends[:-1])]
            assert np.array_equal(area, rest[:, 0])
            assert r.masks.data.shape == (len(r), m.height, m.width) and np.array_equal(r.masks[-1].data[0], r.masks.data[-1])
            pixels, cell = r.masks.data.sum((1, 2)), (m.width / 160) ** 2
            assert np.all(np.abs(pixels - np.multiply(area, cell)) < 0.35 * np.multiply(area, cell) + 200), "masks in pixels and in cells differ"
        elif m.task == "pose":
            points = rest.reshape(len(r), -1, 3)
            assert np.abs(r.keypoints.xy - points[..., :2]).max() < 0.006 and np.abs(r.keypoints.conf - points[..., 2]).max() < 1e-4
    print(f"    {os.path.basename(name)}: {m.task}, {len(x)} frames, {count} results as in C++")
    return m, x


def test_pictures(m, x, folder):
    """One picture given in every way, and everything a result can do."""
    rgb = max(x, key=lambda a: len(m(a, colours="rgb")))
    bgr = rgb[..., ::-1].copy()
    r = m(bgr)
    rows = lambda r: np.concatenate([r.boxes.data, *([r.keypoints.data.reshape(len(r), -1)] if r.keypoints else [])], 1) if r.probs is None else r.probs.data
    equal = lambda a, b: np.array_equal(rows(a), rows(b))
    big = np.zeros((m.height + 40, m.width + 60, 3), np.uint8)
    big[20:20 + m.height, 30:30 + m.width] = bgr
    fixed = bgr.copy()
    fixed.flags.writeable = False
    from PIL import Image
    file = os.path.join(folder, "picture.png")
    Image.fromarray(rgb).save(file)
    for name, other in dict(rgb=m(rgb, colours="rgb"), reversed=m(rgb[..., ::-1]), part=m(big[20:20 + m.height, 30:30 + m.width]), fixed=m(fixed), pil=m(Image.fromarray(rgb)), file=m(file), four=m(np.dstack([bgr, bgr[..., :1]])),
                            batch=m(bgr[None])[0], several=m([bgr, file])[1], folder=m(folder)[0], other_names=m(rgb, conf=0.25, max_det=300, color_format="rgb")).items():
        assert equal(r, other), name
    kept = rows(r).copy()
    again = bgr.copy()
    late = m(again)
    again[:] = 0                                # the array is the caller's again
    del again
    gc.collect()
    for a in x[:3]:
        m(a)
    assert np.array_equal(rows(late), kept) and equal(m(bgr), r)
    for shape in ((4, 4, 3), (5, 3000, 3), (3000, 5, 3), (33, 47, 3), (1080, 1920, 3)):
        found = m(np.random.default_rng(1).integers(0, 256, shape, np.uint8), threshold=0.01)
        assert found.orig_shape == shape[:2] and (found.boxes is None or not len(found) or (found.boxes.xyxy <= max(shape) * 2).all())
        found.plot()
    assert r.plot().shape == bgr.shape and not np.shares_memory(r.plot(), bgr) and np.array_equal(r.orig_img, bgr) and np.array_equal(r.plot(colours="rgb"), r.plot()[..., ::-1])
    assert (r.plot() != bgr).any()
    r.save(os.path.join(folder, "drawn.png"))
    assert m.names is r.names and repr(r) and repr(m) and len(list(r)) == len(r)
    if m.task != "classify":
        assert len(r) > 1 and len(r[0]) == 1 and len(r[r.boxes.conf > 0.5]) == (r.boxes.conf > 0.5).sum() and r[-1].boxes.names == r.boxes.names[-1:]
        c = int(r.boxes.cls[0])
        assert set(m(bgr, classes=[c]).boxes.cls.tolist()) == {c} and len(m(bgr, most=1)) == 1 and not len(m(bgr, threshold=1.0)) and m(bgr, threshold=1.0).plot().any()
        assert np.allclose(r.boxes.xywh[:, 2], r.boxes.xyxy[:, 2] - r.boxes.xyxy[:, 0]) and r.boxes.xyxyn.max() < 2
        tracked = list(m.track((a[..., ::-1] for a in [rgb] * 4), threshold=0.4))
        ids = [set(t.boxes.id.tolist()) for t in tracked]
        assert ids[0] and ids[0] == ids[1] == ids[3] and len(tracked[0].plot()), ids
    for text, k in (("threshold", dict(threshold=2)), ("threshold", dict(threshold=float("nan"))), ("threshold", dict(threshold="x")), ("iou", dict(iou=-1)), ("most", dict(most=0))):
        fails(ValueError, text, m, bgr, **k)
    fails(TypeError, "uint8", m, bgr / 255)
    fails(TypeError, "None", m, None)
    fails(FileNotFoundError, "", m, os.path.join(folder, "nothing.jpg"))
    with open(os.path.join(folder, "text.jpg"), "w", newline="\n") as f:
        f.write("no picture")
    fails(ValueError, "Pillow", m, os.path.join(folder, "text.jpg"))
    os.remove(os.path.join(folder, "text.jpg"))
    out = []
    many = [threading.Thread(target=lambda: out.extend(equal(m(bgr), r) for _ in range(5))) for _ in range(4)]
    [t.start() for t in many], [t.join() for t in many]
    assert out == [True] * 20, "calls from several threads mix"


def test_supervision():
    """Results of every kind, made here without the engine, as objects of supervision, and its annotators on them."""
    import supervision as sv
    from rpinf.results import Boxes, Keypoints, Obb, Probs, Results
    names, shape, picture = {0: "person", 1: "bicycle", 2: "car"}, (120, 160), (np.full((120, 160, 3), 90, np.uint8), "bgr")
    for n in (3, 0):
        rows = np.float32([[10, 20, 60, 90, 0.9, 2], [30, 10, 100, 70, 0.6, 0], [80, 50, 150, 110, 0.3, 1]])[:n]
        ids, points, mask = np.arange(1, n + 1), np.random.default_rng(0).random((n, 17, 3), np.float32) * 100, np.zeros((n, *shape), bool)
        mask[:, 40:60, 40:60] = True
        for kind, task, more in ((sv.BoxAnnotator, "detect", {}), (sv.MaskAnnotator, "segment", dict(masks=types.SimpleNamespace(data=mask))),
                                 (sv.OrientedBoxAnnotator, "obb", dict(obb=Obb(rows, np.linspace(0, 1, n, dtype=np.float32), ids, names, shape))), (None, "pose", dict(keypoints=Keypoints(points, shape)))):
            r = Results(names, shape, task, boxes=Boxes(rows, ids, names, shape), picture=picture, **more)
            d = r.to_supervision()
            assert len(d) == n and list(d.data["class_name"]) == ["car", "person", "bicycle"][:n] and np.array_equal(d.class_id, rows[:, 5])
            if task == "pose":
                assert isinstance(d, sv.KeyPoints) and np.array_equal(d.xy, points[..., :2])
                drawn = sv.VertexAnnotator().annotate(r.orig_img, d)
            else:
                assert isinstance(d, sv.Detections) and np.array_equal(d.xyxy, rows[:, :4]) and np.array_equal(d.confidence, rows[:, 4]) and np.array_equal(d.tracker_id, ids)
                assert (d.mask is not None) == (task == "segment") and ("xyxyxyxy" in d.data) == (task == "obb") and len(d[d.confidence > 0.5]) == min(n, 2)
                drawn = sv.LabelAnnotator().annotate(kind().annotate(r.orig_img, d), d)
            assert (drawn != picture[0]).any() == bool(n), (task, n)
    d = Results(names, shape, "classify", probs=Probs(np.float32([[1, 0.7], [2, 0.2], [0, 0.1]]), names)).to_supervision()
    assert isinstance(d, sv.Classifications) and d.get_top_k(1)[0][0] == 1


def test_engine(name, folder):
    """Files that the engine refuses, and models that are closed."""
    with open(name, "rb") as f:
        data = f.read()
    for i, b in enumerate((b"", data[:100], data[:-4], b"RPY6" + b"\xff" * 1000, data[:200] + bytes(2000) + data[2200:])):
        broken = os.path.join(folder, "broken.rpy")
        with open(broken, "wb") as f:
            f.write(b)
        fails(ValueError, "broken.rpy", rpinf.load, broken)
    fails(FileNotFoundError, "no such file", rpinf.load, "nothing.rpy")
    fails(FileNotFoundError, "no such file", rpinf.load, "nothing.onnx")
    fails(ValueError, "threads", rpinf.load, name, threads=0)
    fails(ValueError, "converted already", rpinf.load, name, pictures=folder)
    with rpinf.load(name, names=["thing"] * 80, threads=2) as m:
        pass
    fails(RuntimeError, "closed", m, np.zeros((64, 64, 3), np.uint8))
    m.close()


def test_video(video, name):
    m = rpinf.load(name)
    seen, last = 0, None
    for r in m.track(video):
        assert r.number == seen and r.boxes.id is not None and r.orig_shape[0] > 0
        seen, last = seen + 1, r
        if seen == 40:
            break
    ids = last.boxes.id.tolist()
    assert seen == 40 and len(set(ids)) == len(ids) and last.orig_img.shape == (*last.orig_shape, 3) and last.orig_img.std() > 10
    fails(RuntimeError, "", lambda: next(m.track("nothing.mp4")))
    print(f"    {os.path.basename(video)}: {seen} frames of {last.orig_shape[1]}x{last.orig_shape[0]}, {last}")


def test_tail(name):
    """What an InferenceSession computes behind the network, from maps that ONNX Runtime has computed, against ONNX Runtime."""
    import onnx
    import onnxruntime
    how = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) if rpinf.check(name).task == "classify" else {}
    _, _, notes = files._translate(name, raw=True, **how)
    about, values = session.tail(name, **{k: notes[k] for k in ("model", "const", "shape", "cut", "detr")})
    m, names = onnx.load(name), [o[0] for o in about["outputs"]]
    maps = [c[0] for c in about["cut"] if c[0] not in names]
    m.graph.output.extend(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None) for n in maps)
    s = onnxruntime.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    entry, shape = s.get_inputs()[0].name, [d if isinstance(d, int) else 640 for d in s.get_inputs()[0].shape[2:]]
    x = np.random.default_rng(0).random((1, 3, *shape), np.float32)
    right = dict(zip(names + maps, s.run(names + maps, {entry: x})))
    for c, _, rank in about["cut"]:
        assert right[c].ndim == rank, (c, right[c].shape, rank)
        values[c] = right[c]
    for node in about["nodes"]:
        session._compute(node, values, about["opset"])
    for n in names:
        assert values[n].shape == right[n].shape and values[n].dtype == right[n].dtype, (n, values[n].shape, right[n].shape, values[n].dtype)
        u, v = values[n], right[n]
        if any(node[0] == "TopK" for node in about["nodes"]):       # the best rows: scores alike to the last digit may bring others, or in another order
            found = (np.abs(u[0][:, None] - v[0][None]).max(2) < 1e-2).any(1)
            print(f"    {found.sum()} of {len(found)} rows of {n} are among those of ONNX Runtime")
            assert found.sum() > 100
            continue
        off = np.abs(u - v).max()
        assert off <= 2e-5 * max(1, np.abs(right[n]).max()), (n, off)
    print(f"    {len(about['nodes'])} operations behind the network as in ONNX Runtime")


def test_session(name, frames, normal):
    """InferenceSession against ONNX Runtime on 5 pictures."""
    import onnxruntime
    how = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) if normal else {}
    s, o = rpinf.InferenceSession(name, providers=["CPUExecutionProvider"], **how), onnxruntime.InferenceSession(name, providers=["CPUExecutionProvider"])
    for ours, theirs in ((s.get_inputs(), o.get_inputs()), (s.get_outputs(), o.get_outputs())):
        assert [(v.name, v.type, len(v.shape)) for v in ours] == [(v.name, v.type, len(v.shape)) for v in theirs], (ours, theirs)
        for u, v in zip(ours, theirs):          # ONNX Runtime finds the size of some axes that have only a name in the file
            assert all(i == j or isinstance(i, str) and isinstance(j, int) for i, j in zip(u.shape, v.shape)), (u, v.shape)
    assert s.get_modelmeta().custom_metadata_map == o.get_modelmeta().custom_metadata_map
    (h, w), entry, times = s._size, s.get_inputs()[0].name, ([], [])
    x = np.fromfile(frames, np.uint8, 5 * h * w * 3).reshape(-1, h, w, 3)
    names, worst = [v.name for v in s.get_outputs()], {}
    warm = np.float32([np.zeros((3, h, w)) - s._term[:, None, None]]) / s._factor[:, None, None]
    s.run(None, {entry: warm}), o.run(None, {entry: warm})
    for a in x:
        p = ((a if s._kind == library.RGB else a[..., ::-1]).transpose(2, 0, 1)[None] - s._term[:, None, None]) / s._factor[:, None, None]
        for run, t in zip((s, o), times):
            start = time.perf_counter()
            out = run.run(None, {entry: p.astype(np.float32)})
            t.append((time.perf_counter() - start) * 1e3)
            if run is s:
                mine = out
        for n, u, v in zip(names, mine, out):
            assert u.shape == v.shape and u.dtype == v.dtype and np.isfinite(u).all(), (n, u.shape, v.shape, u.dtype, v.dtype)
            worst.setdefault(n, []).append((np.abs(u - v).max(), np.abs(u - v).mean(), np.abs(v).max()))
    pick = np.sort(times, 1)[:, len(x) // 2]
    print(f"    {os.path.basename(name)}: {pick[0]:.1f} ms, ONNX Runtime {pick[1]:.1f} ms")
    for n, v in worst.items():
        v = np.array(v)
        print(f"      {n} {s.run([n], {entry: warm})[0].shape}: difference at most {v[:, 0].max():.4g}, on average {v[:, 1].mean():.2g}, largest value {v[:, 2].max():.4g}")
        assert v[:, 1].mean() < 0.01 * v[:, 2].max(), "far from ONNX Runtime"
    twice = s.run(names[:1], {entry: np.concatenate([p, p]).astype(np.float32)})[0]
    assert len(twice) == 2 and np.array_equal(twice[0], twice[1]) and np.array_equal(twice[0], mine[0][0])
    fails(ValueError, entry, s.run, None, {"nothing": warm})
    fails(ValueError, "float32", s.run, None, {entry: warm.astype(np.float64)})
    fails(ValueError, "shape", s.run, None, {entry: warm[:, :, :-1]})
    fails(ValueError, "nothing", s.run, ["nothing"], {entry: warm})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", nargs="*", default=[])
    ap.add_argument("--unsupported", nargs="*", default=[])
    ap.add_argument("--run", nargs="+", default=[])
    ap.add_argument("--video", nargs=2)
    ap.add_argument("--session", nargs="+", default=[], help="MODEL.onnx:FRAMES.rgb, against onnxruntime; with :normal for the usual mean and deviation of the colours")
    a = ap.parse_args()

    def test(f, *b):
        start = time.time()
        r = f(*b)
        print(f"{f.__name__} {' '.join(os.path.basename(str(v)) for v in b if isinstance(v, str))}: passed, {time.time() - start:.1f} s")
        return r
    with tempfile.TemporaryDirectory() as folder:
        test(test_view)
        test(test_files, folder)
        if importlib.util.find_spec("supervision"):
            test(test_supervision)
        for n in os.listdir(folder):
            os.remove(os.path.join(folder, n))
        if a.onnx or a.unsupported:
            test(test_check, a.onnx, a.unsupported)
        for n in a.onnx:
            test(test_convert, n, folder)
            test(test_bits, n, folder)
            if importlib.util.find_spec("onnxruntime"):
                test(test_tail, n)
        boxes = False
        for pair in a.run[1:]:
            name, frames = pair.rsplit(":", 1)
            m, x = same(a.run[0], name, frames)
            with tempfile.TemporaryDirectory(dir=folder) as mine:
                test(test_pictures, m, x, mine)
            if not boxes and m.task in ("detect", "segment", "pose"):       # once, with the first network that finds boxes
                boxes = True
                test(test_array, a.run[0], name, frames, folder)
                test(test_engine, name, folder)
        for v in a.session:
            name, frames, *normal = v.split(":")
            test(test_session, name, frames, bool(normal))
        if a.video:
            test(test_video, *a.video)


if __name__ == "__main__":
    main()
