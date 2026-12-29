"""A network ready to run."""
import ctypes
import os
import threading
import time

import numpy as np

from .files import _beside, convert, named
from .library import BGR, RGB, Info, Picture, failed, library
from .results import Boxes, Keypoints, Masks, Obb, Probs, Results

ENDINGS = ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".ppm"


def load(model, pictures=None, bits=None, threads=4, colours="bgr", names=None, fps=None, **options):
    """A network from an ONNX export or a converted .rpy file.

    An ONNX file is converted once, in 16 bits and in 8, and runs in 8, which is faster; the results lie beside it.
    pictures: a folder or a zip file with 50 or more pictures like those the network will see. They make 8 bits more accurate for a network
    that looks at something else than the photos of COCO, which are used without them
    bits: 16 for the most accurate results; 8 bits need torch for the conversion, without it the network runs in 16
    colours: order of the channels of numpy arrays, "bgr" as OpenCV gives them or "rgb"
    names: of the classes, a list or {number: name}, instead of those in the file
    fps: frames per second to keep. The network is converted at several levels then, 16 and 8 bits and smaller inputs, and the most accurate
    one that is fast enough runs: every result says which one in .level. model may also be a list of .rpy files, the most accurate one first
    options: see convert()."""
    if fps is not None or isinstance(model, (list, tuple)):
        from .adapt import AdaptiveModel, levels
        if fps is None:
            raise ValueError("several files need a frame rate: load([...], fps=30)")
        if isinstance(model, (list, tuple)):
            if not model or pictures is not None or bits is not None or options or not all(os.fspath(p).lower().endswith(".rpy") for p in model):
                raise ValueError("a list has converted .rpy files, the most accurate one first; pictures and other options belong to an ONNX file")
            return AdaptiveModel(model, fps, threads, colours, names)
        if os.fspath(model).lower().endswith(".rpy"):
            raise ValueError("fps needs the ONNX file, or a list of .rpy files")
        library()
        return AdaptiveModel(levels(model, pictures, bits, **options), fps, threads, colours, names)
    path = os.fspath(model)
    if path.lower().endswith(".rpy"):
        if pictures is not None or bits is not None or options:
            raise ValueError("a .rpy file is converted already: pictures and other options belong to the ONNX file")
    else:
        library()           # says at once if networks cannot run here
        path = convert(path, pictures, bits, **options)
    return Model(path, threads, colours, names)


def view(a, colours):
    """(Picture, array it lies in) for a numpy array; without a copy if its rows are bytes of three colours."""
    if a is None:
        raise TypeError("None is not a picture: cv2.imread() gives None for a file that it cannot read")
    if not isinstance(a, np.ndarray):
        raise TypeError(f"a picture is a numpy array, a file name or a PIL picture, not {type(a).__name__}")
    if a.dtype != np.uint8:
        hint = ": (a * 255).round().astype(numpy.uint8) if the values go from 0 to 1, else a.astype(numpy.uint8)" if a.dtype.kind == "f" else ""
        raise TypeError(f"a picture has uint8 values from 0 to 255, as OpenCV gives them, not {a.dtype}{hint}")
    if a.ndim == 2 or a.ndim == 3 and a.shape[2] == 1:
        a = np.repeat(a.reshape(*a.shape[:2], 1), 3, 2)
    elif a.ndim == 3 and a.shape[2] == 4:
        a = a[..., :3]
    elif a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"a picture has the shape height x width x 3, not {' x '.join(map(str, a.shape))}" + (": numpy.transpose(a, (1, 2, 0)) turns it" if a.ndim == 3 and a.shape[0] == 3 else ""))
    if colours not in ("bgr", "rgb"):
        raise ValueError(f"colours: 'bgr' or 'rgb', not {colours!r}")
    h, w = a.shape[:2]
    if h < 4 or w < 4:
        raise ValueError(f"the picture is empty or smaller than 4 x 4 pixels: {w} x {h}")
    kind = BGR if colours == "bgr" else RGB
    if a.strides[2] == -1:          # the same bytes, read from the other end of each pixel
        a, kind = a[..., ::-1], BGR + RGB - kind
    if a.strides[1:] != (3, 1) or a.strides[0] < 3 * w:
        a = np.ascontiguousarray(a)
    return Picture(y=a.ctypes.data, line=a.strides[0], w=w, h=h, kind=kind, full=1), a


def read(path):
    """A picture file as an RGB array, upright as the camera held it."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        with Image.open(path) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    except UnidentifiedImageError:
        raise ValueError(f"{path} is not a picture that Pillow can read; videos go into track()") from None


class Model:
    """m(picture) finds objects, m.track(video) follows them. task, names, width, height say what the network is."""

    def __init__(self, path, threads=4, colours="bgr", names=None):
        self._handle = None
        if colours not in ("bgr", "rgb"):
            raise ValueError(f"colours: 'bgr' or 'rgb', not {colours!r}")
        if not isinstance(threads, int) or not 1 <= threads <= 64:
            raise ValueError(f"threads: 1 to 64, not {threads!r}")
        self.path, self.colours, self._library, self._lock, self._process = os.fspath(path), colours, library(), threading.Lock(), os.getpid()
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"no such file: {self.path}")
        self._handle = self._library.rpy_open(os.fsencode(self.path), threads, 0)
        if not self._handle:
            raise ValueError(f"{self.path}: {self._library.rpy_error().decode(errors='replace')}")
        self._info = i = Info()
        self._library.rpy_about(self._handle, ctypes.byref(i))
        self.width, self.height = i.width, i.height
        self.names = named(names if names is not None else (_beside(self.path) or {}).get("names"), i.classes, i.points)
        self.task = "classify" if i.whole else "obb" if i.turned else "pose" if i.points else "segment" if i.masks else "detect"

    def close(self):
        """Gives the memory and the threads back at once instead of when the last reference is gone."""
        with self._lock:
            handle, self._handle = self._handle, None
            if handle and os.getpid() == self._process:
                self._library.rpy_close(handle)

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self):
        return f"<Model {os.path.basename(self.path)}: {self.task}, {self.width}x{self.height}, {len(self.names)} classes>"

    def __call__(self, source, threshold=0.25, iou=0.7, most=300, classes=None, colours=None, conf=None, max_det=None, color_format=None):
        """Results for a picture: a numpy array (uint8, height x width x 3, in the order colours), a file name or a PIL picture. A list of them,
        a folder or an array of 4 dimensions gives a list.

        threshold: smallest score; iou: overlap from which on two boxes are the same object; most: number of detections; classes: only these
        numbers. conf, max_det and color_format are other names of threshold, most and colours, as LibreYOLO has them."""
        threshold, most, colours = (b if a is None else a for a, b in ((conf, threshold), (max_det, most), (color_format, colours)))
        colours = self.colours if colours in (None, "auto") else colours
        limits = self._limits(threshold, iou, most)
        again = lambda s: self(s, threshold, iou, most, classes, colours)
        path = None
        if isinstance(source, (str, os.PathLike)):
            path = os.fspath(source)
            if os.path.isdir(path):
                return [again(os.path.join(path, n)) for n in sorted(os.listdir(path)) if n.lower().endswith(ENDINGS)]
            source, colours = read(path), "rgb"
        elif isinstance(source, (list, tuple)) or isinstance(source, np.ndarray) and source.ndim == 4:
            return [again(s) for s in source]
        elif hasattr(source, "convert") and hasattr(source, "mode"):       # PIL, without importing it
            source, colours = np.asarray(source.convert("RGB")), "rgb"
        picture, held = view(source, colours)
        r = self._run(picture, *limits, classes)
        r._picture, r.path = (held, "bgr" if picture.kind == BGR else "rgb"), path
        return r

    predict = __call__

    def _limits(self, threshold, iou, most):
        for name, v in (("threshold", threshold), ("iou", iou)):
            if not isinstance(v, (int, float, np.number)) or not 0 <= v <= 1:
                raise ValueError(f"{name}: a number from 0 to 1, not {v!r}")
        if not isinstance(most, (int, np.integer)) or not 1 <= most <= 100000:
            raise ValueError(f"most: a number from 1 to 100000, not {most!r}")
        return float(threshold), float(iou), int(most)

    def _run(self, picture, threshold, iou, most, classes=None, follow=None):
        """follow(rows) -> (index of the row, number, box) for the objects of a video, or None."""
        l, i, shape = self._library, self._info, (picture.h, picture.w)
        with self._lock:
            if not self._handle:
                raise RuntimeError("the model is closed")
            if os.getpid() != self._process:
                raise RuntimeError("the threads of a model do not survive fork(): load it in the new process")
            start = time.perf_counter()
            if i.whole:
                rows = np.empty((i.classes, 2), np.float32)
                n = l.rpy_classify(self._handle, ctypes.byref(picture), i.classes, rows.ctypes.data)
            else:
                rows = np.empty((most, 7 + 3 * i.points), np.float32)
                n = l.rpy_detect(self._handle, ctypes.byref(picture), threshold, iou, most, rows.ctypes.data)
            ms = (time.perf_counter() - start) * 1e3
            if n < 0:
                raise failed()
            rows, masks = rows[:n].copy(), None
            if i.masks:
                size, place = np.zeros((n, 2), np.int32), np.zeros((n, 4), np.float32)
                count = l.rpy_masks(self._handle, size.ctypes.data, place.ctypes.data)
                if count < 0:
                    raise failed()
                cells = np.empty(count, np.float16)
                l.rpy_cells(self._handle, cells.ctypes.data)
                masks = cells, size, place
        if i.whole:
            return Results(self.names, shape, self.task, probs=Probs(rows, self.names), ms=ms)
        keep, ids = None if classes is None else np.isin(rows[:, 5], classes), None
        if masks:
            masks = Masks(*masks, rows[:, :4], shape)
        if keep is not None:
            rows, masks = rows[keep], masks and masks[keep]
        if follow:
            index, ids, box = follow(rows)
            rows, masks = rows[index], masks and masks[index]
            rows[:, :4] = box
            if masks:
                masks._boxes = rows[:, :4]
        obb = Obb(rows[:, :6], rows[:, 6], ids, self.names, shape) if i.turned else None
        boxes = Boxes(obb.data if i.turned else rows[:, :6], ids, self.names, shape)
        points = Keypoints(rows[:, 7:].reshape(len(rows), i.points, 3), shape) if i.points else None
        return Results(self.names, shape, self.task, boxes, masks, points, obb, ms=ms)

    def track(self, source, threshold=0.5, iou=0.7, most=300, classes=None, colours=None, size=(1280, 720), fps=30, pictures=True, conf=None):
        """Results for one frame after the other, with numbers of the objects in boxes.id.

        source: a video file, an address (rtsp://...), 0 or "/dev/video0" for a USB camera, "pi" for a camera of the board, or anything that
        gives numpy arrays one by one. Videos need ffmpeg, except H.265 on the Pi. A camera never waits: the newest frame counts.
        threshold: score of a sure detection; weaker ones continue objects that are followed already. size, fps: of a camera.
        pictures: keep a copy of each frame of a video for plot() and orig_img."""
        threshold, iou, most = self._limits(threshold if conf is None else conf, iou, most)
        if self.task == "classify":
            raise ValueError("this network classifies whole pictures: there is nothing to follow")
        if isinstance(source, (int, np.integer)):
            source = f"/dev/video{source}"
        return self._frames(source, threshold, iou, most, classes, colours or self.colours, size, fps, pictures)

    def _frames(self, source, threshold, iou, most, classes, colours, size, fps, pictures):
        l, low = self._library, min(0.1, threshold)
        last, number = None, 0
        tracker = l.rpy_track(threshold, low, min(1.0, threshold + 0.1))
        video = None
        if not tracker:
            raise failed()

        def follow(rows):
            out = np.empty((len(rows), 6), np.float32)
            n = l.rpy_follow(tracker, np.ascontiguousarray(rows).ctypes.data, len(rows), rows.shape[1], 1 if last is None else number - last, out.ctypes.data)
            if n < 0:
                raise failed()
            box = out[:n, 2:]
            if not self._info.turned:       # the filter may lead a box over the edge
                box = np.clip(box, 0, np.float32([shape[1], shape[0]] * 2))
            return out[:n, 0].astype(np.int64), out[:n, 1].astype(np.int64), box
        try:
            if isinstance(source, (str, os.PathLike)):
                rate, picture, seconds, count = ctypes.c_double(fps), Picture(), ctypes.c_double(), ctypes.c_int64()
                video = l.rpy_play(os.fsencode(source), *size, ctypes.byref(rate))
                if not video:
                    raise failed()
                while (more := l.rpy_next(video, ctypes.byref(picture), ctypes.byref(seconds), ctypes.byref(count))) > 0:
                    number, shape = count.value, (picture.h, picture.w)
                    r = self._run(picture, low, iou, most, classes, follow)
                    r.number, r.time, r.path, last = number, seconds.value, os.fspath(source), number
                    if pictures:
                        copy = Picture()
                        held = np.empty(l.rpy_copy(ctypes.byref(picture), None, ctypes.byref(copy)), np.uint8)
                        l.rpy_copy(ctypes.byref(picture), held.ctypes.data, ctypes.byref(copy))
                        r._picture = held, copy
                    yield r
                if more < 0:
                    raise failed()
            else:
                for number, frame in enumerate(source):
                    picture, held = view(frame, colours)
                    shape = picture.h, picture.w
                    r = self._run(picture, low, iou, most, classes, follow)
                    r.number, r._picture, last = number, (held, "bgr" if picture.kind == BGR else "rgb"), number
                    yield r
        finally:
            l.rpy_track_end(tracker)
            if video:
                l.rpy_stop(video)
