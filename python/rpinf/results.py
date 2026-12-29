"""What a network found in one picture, as numpy arrays in pixels of that picture. The names of the fields are those of LibreYOLO.
All arrays belong to the result: later calls of the model do not change them."""
import ctypes
import os

import numpy as np

from .library import BGR, RGB, Picture, failed, library


def _at(a):
    return a.ctypes.data


class _Part:
    """Rows that belong to detections: a number, slice or mask picks some of them."""

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{k}={getattr(self, k)!r}' for k in self._shown)})"


def _pick(i):
    return slice(i, i + 1 or None) if isinstance(i, (int, np.integer)) else i


class Boxes(_Part):
    """data: rows of x0, y0, x1, y1, score, class. names: of the class of every detection. id: numbers of tracked objects, else None."""
    _shown = "xyxy", "conf", "cls", "names"

    def __init__(self, data, id, table, shape):
        self.data, self.id, self._table, self.orig_shape = data, id, table, shape

    xyxy = property(lambda s: s.data[:, :4])
    conf = property(lambda s: s.data[:, 4])
    cls = property(lambda s: s.data[:, 5].astype(np.int64))
    names = property(lambda s: [s._table.get(c, f"class {c}") for c in s.cls.tolist()])
    xywh = property(lambda s: np.concatenate([(s.data[:, :2] + s.data[:, 2:4]) / 2, s.data[:, 2:4] - s.data[:, :2]], 1), doc="centre and size")
    xyxyn = property(lambda s: s.xyxy / np.float32([*s.orig_shape[::-1]] * 2), doc="as fractions of the picture")
    xywhn = property(lambda s: s.xywh / np.float32([*s.orig_shape[::-1]] * 2))

    def __getitem__(self, i):
        i = _pick(i)
        return Boxes(self.data[i], None if self.id is None else self.id[i], self._table, self.orig_shape)


class Obb(Boxes):
    """Turned boxes. xywhr: centre, size and angle in radians from 0 to pi, clockwise on the screen; xyxyxyxy: the 4 corners; xyxy: the
    upright box around them."""
    _shown = "xywhr", "conf", "cls", "names"

    def __init__(self, data, angle, id, table, shape):
        self._flat, self.angle = data, angle
        c, half = (data[:, :2] + data[:, 2:4]) / 2, (data[:, 2:4] - data[:, :2]) / 2
        u, v = (np.stack(p, 1) for p in ((half[:, 0] * np.cos(angle), half[:, 0] * np.sin(angle)), (-half[:, 1] * np.sin(angle), half[:, 1] * np.cos(angle))))
        self.xyxyxyxy = np.stack([c - u - v, c + u - v, c + u + v, c - u + v], 1)
        super().__init__(np.concatenate([self.xyxyxyxy.min(1), self.xyxyxyxy.max(1), data[:, 4:6]], 1), id, table, shape)

    xywhr = property(lambda s: np.concatenate([(s._flat[:, :2] + s._flat[:, 2:4]) / 2, s._flat[:, 2:4] - s._flat[:, :2], s.angle[:, None] % np.float32(np.pi)], 1))

    def __getitem__(self, i):
        i = _pick(i)
        return Obb(self._flat[i], self.angle[i], None if self.id is None else self.id[i], self._table, self.orig_shape)


class Keypoints(_Part):
    """data: (detections, points, 3) with x, y and how sure the network is that the point can be seen."""
    _shown = "xy", "conf"

    def __init__(self, data, shape):
        self.data, self.orig_shape = data, shape

    xy = property(lambda s: s.data[..., :2])
    conf = property(lambda s: s.data[..., 2])
    xyn = property(lambda s: s.xy / np.float32(s.orig_shape[::-1]))

    def __getitem__(self, i):
        return Keypoints(self.data[_pick(i)], self.orig_shape)


class Masks(_Part):
    """data: (detections, height, width), true on the object. It is computed when first asked for, with a byte for every pixel of the picture
    and detection; masks[i].data does it for one."""
    _shown = ("orig_shape",)

    def __init__(self, cells, sizes, places, boxes, shape):
        self.cells, self.sizes, self.places, self._boxes, self.orig_shape, self._data = cells, sizes, places, boxes, shape, None

    def __len__(self):
        return len(self.sizes)

    @property
    def data(self):
        if self._data is None:
            (h, w), at = self.orig_shape, 0
            self._data = np.zeros((len(self), h, w), bool)
            for i, n in enumerate((self.sizes[:, 0] * self.sizes[:, 1]).tolist()):
                if library().rpy_fill(self.cells.ctypes.data + 2 * at, _at(self.sizes[i]), _at(self.places[i]), _at(self._boxes[i]), _at(self._data[i]), w, h) < 0:
                    raise failed()
                at += n
        return self._data

    def __getitem__(self, i):
        i, ends = _pick(i), np.cumsum(self.sizes[:, 0] * self.sizes[:, 1])
        parts = [self.cells[a:b] for a, b in zip(np.r_[0, ends[:-1]][i], ends[i])]
        return Masks(np.concatenate(parts) if parts else self.cells[:0], self.sizes[i], self.places[i], self._boxes[i], self.orig_shape)


class Probs:
    """Classes of the whole picture. data: one probability per class; top1, top1conf: the best class; top5, top5conf: the best five, best first."""

    def __init__(self, rows, table):
        order, conf = rows[:, 0].astype(np.int64), rows[:, 1].copy()
        self.data = np.zeros(len(rows), np.float32)
        self.data[order] = conf
        self.top5, self.top5conf = order[:5].tolist(), conf[:5]
        self.top1, self.top1conf = self.top5[0], float(conf[0])
        self.names = [table.get(c, f"class {c}") for c in self.top5]        # of top5

    def __repr__(self):
        return "Probs(" + ", ".join(f"{n} {c:.2f}" for n, c in zip(self.names, self.top5conf)) + ")"


class Results:
    """boxes, masks, keypoints, obb, probs: None where the network has no such thing. names: {number: name} of all classes. ms: time in
    the engine. path: the file, if one was given; number, time: of a frame of a video."""

    def __init__(self, names, shape, task, boxes=None, masks=None, keypoints=None, obb=None, probs=None, picture=None, path=None, ms=0.0, number=None, time=None):
        self.names, self.orig_shape, self.task, self.boxes, self.masks, self.keypoints, self.obb, self.probs = names, shape, task, boxes, masks, keypoints, obb, probs
        self._picture, self.path, self.ms, self.number, self.time = picture, path, ms, number, time

    def __len__(self):
        return len(self.boxes) if self.boxes is not None else 1

    def __getitem__(self, i):
        some = {k: getattr(self, k)[i] for k in ("boxes", "masks", "keypoints", "obb") if getattr(self, k) is not None}
        return Results(self.names, self.orig_shape, self.task, **some, probs=self.probs, picture=self._picture, path=self.path, ms=self.ms, number=self.number, time=self.time)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __repr__(self):
        if self.probs is not None:
            what = repr(self.probs)
        else:
            count = {}
            for n in self.boxes.names:
                count[n] = count.get(n, 0) + 1
            what = ", ".join(f"{v} {k}" for k, v in count.items()) or "nothing found"
        return f"<Results {self.orig_shape[1]}x{self.orig_shape[0]}: {what}>"

    @property
    def orig_img(self):
        """The picture in the order of OpenCV, BGR, as an array of its own. The result only holds on to the array that was given: what has been
        drawn into that since then is here too."""
        if self._picture is None:
            raise ValueError("this result has no picture: use track(..., pictures=True)")
        a, how = self._picture
        out = np.empty((*self.orig_shape, 3), np.uint8)
        if isinstance(how, Picture):        # a frame of a video, as it was decoded
            if library().rpy_colours(ctypes.byref(how), _at(out), 1) < 0:
                raise failed()
        else:
            out[:] = a if how == "bgr" else a[..., ::-1]
        return out

    def plot(self, picture=None, labels=True, conf=True, colours="bgr"):
        """The picture with everything drawn into it, as a new array in the order colours. picture: an array to draw into instead (BGR, uint8)."""
        p = self.orig_img if picture is None else np.array(picture, np.uint8, order="C")
        if p.shape != (*self.orig_shape, 3):
            raise ValueError(f"the picture has to be {self.orig_shape[0]} x {self.orig_shape[1]} x 3, not {' x '.join(map(str, p.shape))}")
        rows, points, ids, texts, lines, masks = np.zeros((0, 7), np.float32), 0, None, [], [], [None] * 3
        if self.probs is not None:
            lines = [f"{n} {c:.2f}" for n, c in zip(self.probs.names, self.probs.top5conf)]
        else:
            b = self.boxes
            turned = self.obb is not None
            rows = np.concatenate([(self.obb._flat if turned else b.data)[:, :6], self.obb.angle[:, None] if turned else np.zeros((len(b), 1))], 1)
            if self.keypoints is not None:
                points = self.keypoints.data.shape[1]
                rows = np.concatenate([rows, self.keypoints.data.reshape(len(b), 3 * points)], 1)
            rows = np.ascontiguousarray(rows, np.float32)
            ids = None if b.id is None else np.ascontiguousarray(b.id, np.int32)
            texts = [(("" if ids is None else f"#{ids[i]} ") + n + (f" {c:.2f}" if conf else "")) if labels else "" for i, (n, c) in enumerate(zip(b.names, b.conf))]
            if self.masks is not None and len(self.masks):
                masks = [np.ascontiguousarray(v) for v in (self.masks.cells, self.masks.sizes, self.masks.places)]
        strings = lambda v: (ctypes.c_char_p * (len(v) + 1))(*(t.encode() for t in v))
        how = Picture(y=_at(p), line=3 * p.shape[1], w=p.shape[1], h=p.shape[0], kind=BGR, full=1)
        if library().rpy_draw(ctypes.byref(how), len(rows), _at(rows), points, None if ids is None else _at(ids), strings(texts), *(None if m is None else _at(m) for m in masks),
                              len(lines), strings(lines)) < 0:
            raise failed()
        return p if colours == "bgr" else p[..., ::-1].copy()

    def save(self, path):
        """Writes plot() into a picture file; the ending says which kind."""
        from PIL import Image
        Image.fromarray(self.plot(colours="rgb")).save(os.fspath(path))

    def to_supervision(self):
        """sv.Detections, sv.KeyPoints for a network with body points, or sv.Classifications."""
        import inspect

        import supervision as sv
        if self.probs is not None:
            return sv.Classifications(class_id=np.arange(len(self.probs.data)), confidence=self.probs.data.copy())
        b, data = self.boxes, {"class_name": np.array(self.boxes.names, dtype=str)}
        if self.keypoints is not None:
            fields = inspect.signature(sv.KeyPoints).parameters
            how = {"keypoint_confidence" if "keypoint_confidence" in fields else "confidence": self.keypoints.conf.copy()}
            if "detection_confidence" in fields:
                how["detection_confidence"] = b.conf.copy()
            return sv.KeyPoints(xy=self.keypoints.xy.copy(), class_id=b.cls, data={**data, "xyxy": b.xyxy.copy()}, **how)
        if self.obb is not None:
            data["xyxyxyxy"] = self.obb.xyxyxyxy.copy()
        return sv.Detections(xyxy=b.xyxy.copy(), confidence=b.conf.copy(), class_id=b.cls, tracker_id=b.id, mask=None if self.masks is None else self.masks.data, data=data)
