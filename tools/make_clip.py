"""Make a test clip from still pictures: a camera that moves slowly along a row of them and zooms in and out.

Usage: make_clip.py images out.mp4 [--ids 139,785,...] [--size 1920x1080] [--fps 30] [--seconds 10] [--codec libx265] [--options "-crf 22"]
images is a folder or a zip file; the names of the pictures are their ids. Needs pillow and ffmpeg.
"""
import argparse
import io
import math
import os
import subprocess
import zipfile

from PIL import Image

STREETS = "55150,38829,26204,50380,54593,22892"      # val2017: streets, animals, a room


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("--ids", default=STREETS)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--codec", default="libx265")
    ap.add_argument("--options", default="-crf 22 -preset medium")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    z = zipfile.ZipFile(a.images) if os.path.isfile(a.images) else None
    names = {int(os.path.splitext(os.path.basename(n))[0]): n for n in (z.namelist() if z else os.listdir(a.images)) if n.endswith(".jpg")}
    row = []
    for i in map(int, a.ids.split(",")):
        im = Image.open(io.BytesIO(z.read(names[i])) if z else os.path.join(a.images, names[i])).convert("RGB")
        row.append(im.resize((round(im.width * h / im.height), h), Image.BICUBIC))
    wide = Image.new("RGB", (sum(i.width for i in row), h))
    x = 0
    for im in row:
        wide.paste(im, (x, 0))
        x += im.width
    frames = round(a.fps * a.seconds)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", a.size, "-r", str(a.fps), "-i", "-",
                          "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                          "-color_range", "tv", "-c:v", a.codec, *a.options.split(), *(["-tag:v", "hvc1"] if "265" in a.codec and not a.out.endswith(".h265") else []), a.out], stdin=subprocess.PIPE)
    for f in range(frames):
        t = f / max(1, frames - 1)
        s = 1 / (1.25 - 0.25 * math.cos(2 * math.pi * 3 * t))      # between 1 and 1.5 times
        cw, ch = w * s, h * s
        left, top = (wide.width - cw) * t, (h - ch) / 2
        p.stdin.write(wide.resize((w, h), Image.BILINEAR, box=(left, top, left + cw, top + ch)).tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")
    print(f"{frames} frames, {os.path.getsize(a.out)} bytes")


if __name__ == "__main__":
    main()
