"""Make clips with known boxes: objects cut out of COCO pictures by their masks move over a still background picture with camera noise.

Usage: make_moving.py annotations.json images.zip detections.json network.onnx OUTDIR [scene ...]
Writes scene.mp4 and scene.txt with a line per object and frame: frame, object, class, visible part, x0 y0 x1 y1.
Only objects are used that a network finds in their own pictures (detections in the format of COCO) and once more, with a score above 0.6,
at their size in the clip: others say nothing about a method. Needs numpy, pillow, onnxruntime and ffmpeg.
"""
import io
import json
import math
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime
from PIL import Image, ImageDraw, ImageFilter

W, H, N = 1920, 1080, 300
# number of objects, how many of them move, frames in which anything moves, pixels the camera moves per frame, noise, disturbances
SCENES = {
    "few": (6, 3, [(0, 300)], 0, 2.0, False),
    "busy": (15, 14, [(0, 300)], 0, 2.0, False),
    "quiet": (6, 4, [(50, 90), (200, 235)], 0, 2.0, False),
    "pan": (12, 7, [(0, 300)], 6, 2.0, False),
    "enter": (16, 16, [(0, 300)], 0, 2.0, False),
    "rough": (8, 4, [(0, 300)], 0, 6.0, True),
}
KINDS = {1: 330, 3: 300, 6: 480, 8: 430, 17: 170, 18: 190, 19: 330, 20: 200, 21: 330, 22: 480, 24: 330, 25: 520}   # COCO id: usual height near the camera


def close(a, b, least=0.85):
    w, h = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]), min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return w > 0 and h > 0 and w * h > least * (a[2] * a[3] + b[2] * b[3] - w * h)


def load(path, found):
    seen = {}
    for q in json.load(open(found)):
        if q["score"] > 0.6:
            seen.setdefault((q["image_id"], q["category_id"]), []).append(q["bbox"])
    d = json.load(open(path)) if not path.endswith(".zip") else json.loads(zipfile.ZipFile(path).read("annotations/instances_val2017.json"))
    order = {c["id"]: i for i, c in enumerate(sorted(d["categories"], key=lambda c: c["id"]))}
    images = {i["id"]: i for i in d["images"]}
    used = {a["image_id"] for a in d["annotations"]}
    empty = [i for i in images.values() if i["id"] not in used and i["width"] >= 600 and i["width"] > i["height"]]
    good = []
    for a in d["annotations"]:
        im = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        if a["iscrowd"] or a["category_id"] not in KINDS or h < 110 or w < 40 or a["area"] < 0.35 * w * h or len(a["segmentation"]) != 1:
            continue
        if x < 3 or y < 3 or x + w > im["width"] - 3 or y + h > im["height"] - 3:
            continue
        if a["category_id"] == 1 and h < 1.6 * w:       # standing people only
            continue
        if any(close(a["bbox"], b) for b in seen.get((a["image_id"], a["category_id"]), [])):
            good.append(a)
    return images, empty, good, order


def sprite(a, image, height):
    x, y, w, h = a["bbox"]
    box = (int(x) - 2, int(y) - 2, int(x + w) + 3, int(y + h) + 3)
    big = Image.new("L", (image.width * 2, image.height * 2))
    ImageDraw.Draw(big).polygon([2 * v for v in a["segmentation"][0]], fill=255)
    mask = big.resize(image.size, Image.BILINEAR).crop(box)
    s = height / h
    size = (max(8, round((box[2] - box[0]) * s)), max(8, round((box[3] - box[1]) * s)))
    return np.asarray(image.crop(box).resize(size, Image.BICUBIC), np.float32), np.asarray(mask.resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(0.7)), np.float32)[..., None] / 255


def finds(net, ground, colour, alpha, x, y, cls):
    pic = ground.copy()
    h, w = colour.shape[:2]
    pic[y:y + h, x:x + w] += alpha * (colour - pic[y:y + h, x:x + w])
    a = np.full((640, 640, 3), 114, np.uint8)
    a[140:500] = np.asarray(Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)).resize((640, 360), Image.BILINEAR))
    o = net.run(None, {net.get_inputs()[0].name: a.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0]
    o = o if o.shape[1] == 84 else o.T
    for q in o[o[:, 4 + cls] > 0.6][:, :4] * 3 - [0, 420, 0, 420]:
        if close([q[0], q[1], q[2] - q[0], q[3] - q[1]], [x, y, w, h], 0.7):
            return True
    return False


class Mover:
    def __init__(self, rng, w, h, moves, times, world, late):
        self.w, self.h, self.moves, self.times, self.world, self.rng = w, h, moves, times, world, rng
        self.y = float(rng.uniform(0.25 * H, H - 0.3 * h) - h * 0.5)
        self.y = min(max(self.y, 10.0), H - h - 5.0) if h < H - 20 else 5.0
        self.x = float(rng.uniform(0, world - w))
        self.start = 0
        self.through = late == 2
        if late:                                        # comes in from a side later on
            self.x = -w - 4.0 if rng.random() < 0.5 else world + 4.0
            a, b = times[int(rng.integers(len(times)))]
            self.start = int(rng.integers(5, 250)) if self.through else int(rng.integers(a, a + (b - a) // 2))
        self.vx = self.vy = 0.0
        self.left = 0

    def step(self, f):
        if not self.moves or f < self.start or not any(a <= f < b for a, b in self.times):
            return
        if self.left <= 0:                              # a new stretch: speed, direction or a stop
            r = self.rng
            self.left = int(r.integers(20, 70))
            speed = r.choice([0, 0.3, 1, 1, 1]) * r.uniform(1.5, 12) * min(1.4, max(0.35, self.h / 250))
            sign = (1 if self.x < self.world / 2 else -1) if self.x < 0 or self.x + self.w > self.world else r.choice([-1, 1])
            if self.x < 0 or self.x + self.w > self.world:
                speed = max(speed, 4)
            if self.through:                            # crosses the picture, now and then slower
                self.side = getattr(self, "side", sign)
                sign, speed = self.side, r.uniform(4, 14) * r.choice([0.3, 1, 1])
            self.tx, self.ty = sign * speed, speed * r.uniform(-0.25, 0.25)
        self.left -= 1
        self.vx += 0.2 * (self.tx - self.vx)
        self.vy += 0.2 * (self.ty - self.vy)
        self.x += self.vx
        self.y = min(max(self.y + self.vy, 0.0), max(0.0, H - self.h - 1.0))


def scene(name, out, images, empty, good, order, pictures, net):
    count, moving, times, pan, noise, rough = SCENES[name]
    rng = np.random.default_rng({'few': 100, 'busy': 101, 'quiet': 102, 'pan': 103, 'rough': 104, 'enter': 105}[name])
    get = lambda i: Image.open(io.BytesIO(pictures.read(f"val2017/{i:012d}.jpg"))).convert("RGB")
    world = W + pan * N if pan else W
    ground = Image.new("RGB", (world, H))
    x, picks = 0, [int(i) for i in rng.permutation(len(empty))]
    while x < world:
        im = get(empty[picks.pop()]["id"])
        s = max(W / im.width, H / im.height)
        im = im.resize((math.ceil(im.width * s), math.ceil(im.height * s)), Image.BICUBIC)
        ground.paste(im.crop((0, (im.height - H) // 2, im.width, (im.height - H) // 2 + H)), (x, 0))
        x += im.width
    ground = np.asarray(ground, np.float32)
    things = []
    i = tries = 0
    while i < count and tries < 400:
        tries += 1
        kinds = [1, 1, 3, 3, 6, 8, 17, 18, 19, 20, 21, 22, 24, 25]
        kind = kinds[int(rng.integers(len(kinds)))]
        some = [a for a in good if a["category_id"] == kind]
        if not some:
            some = [a for a in good if a["category_id"] in (1, 3)]
        a = some[int(rng.integers(len(some)))]
        kind = a["category_id"]
        height = KINDS[kind] * float(rng.choice([0.3, 0.45, 0.6, 0.8, 1.0, 1.3]))
        colour, alpha = sprite(a, get(a["image_id"]), height)
        h, w = colour.shape[:2]
        if h > H - 40 or w > W - 40:
            continue
        x = int(rng.integers(0, world - W + 1))
        if not finds(net, ground[:, x:x + W], colour, alpha, int(rng.integers(0, W - w)), int(rng.integers(0, H - h)), order[kind]):
            continue
        m = Mover(rng, colour.shape[1], colour.shape[0], i < moving, times, world, 2 if name == "enter" else int(i < moving and i % 2 == 1))
        things.append((m, colour, alpha, order[kind], float((alpha > 0.5).sum())))
        i += 1
    things.sort(key=lambda t: t[0].y + t[0].h)          # the lower one is nearer
    grain = [rng.normal(0, noise, (H + 64, W + 64, 1)).astype(np.float32) + rng.normal(0, noise * 0.4, (H + 64, W + 64, 3)).astype(np.float32) for _ in range(4)]
    leaves = None
    if rough:                                           # a textured region that waves
        tex = np.asarray(get(empty[picks.pop()]["id"]).resize((560, 420), Image.BICUBIC), np.float32)
        leaves = (1330, 30, tex)
    args = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v", "libx265", "-preset", "fast", "-crf", "24", "-x265-params", "log-level=error:keyint=60:pools=4", "-colorspace", "bt709", "-tag:v", "hvc1", f"{out}/{name}.mp4"]
    p = subprocess.Popen(args, stdin=subprocess.PIPE)
    truth = open(f"{out}/{name}.txt", "w", newline="\n")
    light = 1.0
    for f in range(N):
        cam = pan * f
        pic = ground[:, cam:cam + W].copy()
        if leaves:
            lx, ly, tex = leaves
            th, tw = tex.shape[:2]
            yy, xx = np.mgrid[0:th, 0:tw]
            dx = 5 * np.sin(f * 0.21 + yy * 0.05) + 3 * np.sin(f * 0.37 + xx * 0.08)
            dy = 3 * np.sin(f * 0.29 + xx * 0.06)
            pic[ly:ly + th, lx:lx + tw] = tex[np.clip(yy + dy, 0, th - 1).astype(int), np.clip(xx + dx, 0, tw - 1).astype(int)]
        ids = np.full((H, W), -1, np.int16)
        for i, (m, colour, alpha, _, _) in enumerate(things):
            m.step(f)
            x, y = round(m.x) - cam, round(m.y)
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + colour.shape[1]), min(H, y + colour.shape[0])
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            c, a = colour[y0 - y:y1 - y, x0 - x:x1 - x], alpha[y0 - y:y1 - y, x0 - x:x1 - x]
            pic[y0:y1, x0:x1] += a * (c - pic[y0:y1, x0:x1])
            ids[y0:y1, x0:x1][a[..., 0] > 0.5] = i
        for i, (m, _, _, cls, area) in enumerate(things):
            ys, xs = np.nonzero(ids == i)
            if len(ys):
                truth.write(f"{f} {i} {cls} {len(ys) / area:.3f} {xs.min()} {ys.min()} {xs.max() + 1} {ys.max() + 1}\n")
        if rough:                                       # flickering light
            light = 1 + 0.035 * math.sin(f * 2.1) + 0.02 * float(rng.normal())
        g = grain[f % 4]
        gx, gy = int(rng.integers(64)), int(rng.integers(64))
        pic = pic * light + g[gy:gy + H, gx:gx + W]
        p.stdin.write(np.clip(pic + 0.5, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")
    truth.close()
    print(name, "done,", len(things), "objects,", tries, "tries", flush=True)


def main():
    ann, pics, found, onnx, out = sys.argv[1:6]
    net = onnxruntime.InferenceSession(onnx)
    images, empty, good, order = load(ann, found)
    print(len(empty), "empty pictures,", len(good), "objects", flush=True)
    with ThreadPoolExecutor(3) as pool:
        for r in [pool.submit(scene, n, out, images, empty, good, order, zipfile.ZipFile(pics), net) for n in sys.argv[6:] or SCENES]:
            r.result()


main()
