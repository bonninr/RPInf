"""Detect objects, and the points of bodies if the network knows them, in the pictures of a folder or a zip file and write them as
COCO results, in pixels of the original pictures.

Usage: coco_run.py model.rpy images out.json [--count N] [--threshold 0.001] [--iou 0.7] [--most 300] [--threads 4] [--dense | --exact]
Runs on the Pi; needs pillow, numpy and build/run_images (--run says where else it is). The names of the pictures are their ids.
The time per frame that run_images prints is too high here, because this script decodes pictures on the same cores.
"""
import argparse
import io
import json
import os
import struct
import subprocess
import tempfile
import zipfile

import numpy as np
from PIL import Image

# the 80 classes of the networks have these numbers in the annotations of COCO
CATEGORY = [i for i in range(1, 91) if i not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)]


def pictures(path, count):
    z = zipfile.ZipFile(path) if os.path.isfile(path) else None
    names = sorted(n for n in (z.namelist() if z else os.listdir(path)) if n.lower().endswith((".jpg", ".jpeg", ".png")))
    for n in names[:count]:
        yield n, Image.open(io.BytesIO(z.read(n)) if z else os.path.join(path, n)).convert("RGB")


def letterbox(im, width, height):
    """The picture in the middle of a grey square, its scale and its corner there."""
    s = min(width / im.width, height / im.height)
    w, h = round(im.width * s), round(im.height * s)
    x, y = (width - w) // 2, (height - h) // 2
    a = np.full((height, width, 3), 114, np.uint8)
    a[y:y + h, x:x + w] = np.asarray(im.resize((w, h), Image.BILINEAR))
    return a, (w / im.width, h / im.height), (x, y)


def result(line, frames):
    """One line of run_images as a COCO result. frames: name, size, scale and corner of every picture."""
    frame, cls, score, *v = line.split()
    name, limit, scale, corner = frames[int(frame)]
    place = lambda i, v: (float(v) - corner[i % 2]) / scale[i % 2]
    x0, y0, x1, y1 = (min(max(place(i, p), 0), limit[i % 2]) for i, p in enumerate(v[:4]))
    r = {"image_id": int(name) if name.isdigit() else name, "category_id": CATEGORY[int(cls)] if int(cls) < 80 else int(cls) + 1,
         "bbox": [round(p, 2) for p in (x0, y0, x1 - x0, y1 - y0)], "score": float(score)}
    rest = v[4:]
    if len(rest) % 3:       # of a turned box, whose corners before turning are those above
        r["angle"] = float(rest.pop(0))
    if rest:
        r["keypoints"] = [float(p) if i % 3 == 2 else round(place(i % 3, p), 2) for i, p in enumerate(rest)]
    return r


def stretch(im, width, height):
    """The picture over the whole input. Linear interpolation without a mean over what a new pixel covers: the networks that want this are trained so."""
    a = np.asarray(im, np.float32)
    for axis, size in enumerate((height, width)):
        n = a.shape[axis]
        x = np.clip((np.arange(size) + 0.5) * n / size - 0.5, 0, n - 1)
        i, share = np.floor(x).astype(int), (x % 1).astype(np.float32).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        a = np.take(a, i, axis) * (1 - share) + np.take(a, np.minimum(i + 1, n - 1), axis) * share
    return a.round().astype(np.uint8), (width / im.width, height / im.height), (0, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("--count", type=int, help="only the first so many")
    ap.add_argument("--threshold", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--most", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dense", action="store_true", help="compute boxes at every position")
    ap.add_argument("--exact", action="store_true", help="compute the network in fp32: slow, the reference for the accuracy of a model in fp16 or 8 bits")
    ap.add_argument("--run", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../build/run_images"))
    a = ap.parse_args()
    with open(a.model, "rb") as f:
        h = struct.unpack("<8I", f.read(36)[4:])
        width, height = h[0], h[7] or h[0]
    command = [a.run, a.model, "-t", str(a.threads), "-c", str(a.threshold), "-i", str(a.iou), "-n", str(a.most)] + ["-d"] * a.dense + ["-x"] * a.exact
    frames = []
    with tempfile.TemporaryFile("w+") as lines:     # a pipe back would block both sides when it is full
        p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=lines)
        for name, im in pictures(a.images, a.count):
            x, scale, corner = (stretch if h[6] & 8 else letterbox)(im, width, height)
            frames.append((os.path.splitext(os.path.basename(name))[0], im.size, scale, corner))
            p.stdin.write(x.tobytes())
        p.stdin.close()
        if p.wait():
            raise SystemExit("run_images failed")
        lines.seek(0)
        found = [result(line, frames) for line in lines]
    with open(a.out, "w", newline="\n") as f:
        json.dump(found, f)
    print(f"{len(frames)} pictures, {len(found)} detections")


if __name__ == "__main__":
    main()
