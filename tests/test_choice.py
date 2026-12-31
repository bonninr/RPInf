"""The engines of the installed package: which one this processor gets, and that all it can run compute the same. Usage: test_choice.py [KIND], the expected one.
Every engine runs in a process of its own a small network that this file writes, whose results numpy knows."""
import ctypes
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

import rpinf
from rpinf import library

SIDE, N, NONE = 32, 8, 0xFFFFFFFF


def network(path):
    """3 x 3 with stride 2 on the picture and 1 x 1 with SiLU, 16 x 16 pixels at the end. Returns the picture and the result."""
    rng = np.random.default_rng(3)
    w, b, w1, b1 = rng.uniform(-0.3, 0.3, (N, 3, 3, 3)), rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, (N, N)), rng.uniform(-0.5, 0.5, N)
    unit = np.maximum(np.abs(w).max((1, 2, 3)) / 127 / 255, 1.1 * np.abs(w).sum((1, 2, 3)) / 2**18)     # the sums fit into 18 bits
    q = np.round(w / 255 / unit[:, None, None, None]).astype(np.int8)
    w = q * unit[:, None, None, None] * 255
    start = 2000 + 128 * np.abs(q.astype(int)).sum((1, 2, 3))
    first = [w, b, np.full(3, 255), np.full(3, -128), unit, start, b]
    values = b"".join(np.asarray(v, np.float32).tobytes() for v in first) + q.tobytes()
    at = len(values) // 4
    values += np.asarray(w1, np.float32).tobytes() + np.asarray(b1, np.float32).tobytes()
    ops = [(0, 0, NONE, 1, 3, 2, 1, 0, 0, 0, w.size + N, 0), (0, 1, NONE, 2, 1, 1, 0, 1, at, 0, NONE, 0)]
    half = SIDE // 2
    words = [SIDE, 3, 3, 2, 1, len(values) // 4, 0, 0] + [3, SIDE, SIDE, N, half, half, N, half, half] + [0, 0, 3, 1, 0, N, 2, 0, N] + [v for o in ops for v in o] + [2, 0, 2]
    with open(path, "wb") as f:
        f.write(b"RPY6" + struct.pack(f"<{len(words)}I", *words) + values)
    picture = rng.integers(0, 256, (SIDE, SIDE, 3), np.uint8)
    x = np.pad(picture / 255., ((1, 1), (1, 1), (0, 0)))
    y = np.zeros((N, half, half))
    for r in range(half):
        for c in range(half):
            y[:, r, c] = np.einsum("nckl,klc->n", w, x[2 * r:2 * r + 3, 2 * c:2 * c + 3]) + b
    y = np.einsum("nm,mrc->nrc", w1, y) + b1[:, None, None]
    return picture, y / (1 + np.exp(-y))


def run():
    l = library.library()
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "small.rpy")
        picture, want = network(path)
        h = l.rpy_open(os.fsencode(path), 2, 1)
        assert h, l.rpy_error()
        p = library.Picture(y=picture.ctypes.data, line=3 * SIDE, w=SIDE, h=SIDE, kind=library.RGB, full=1)
        assert l.rpy_run(h, ctypes.byref(p)) == 0, l.rpy_error()
        got = np.zeros(want.shape, np.float32)
        assert l.rpy_output(h, 0, got.ctypes.data) == 0, l.rpy_error()
        l.rpy_close(h)
    off = float(np.abs(got - want).max())
    assert off < 0.02, off
    # a mask of 16-bit numbers: the left half of 8 x 8 cells is above 0
    cells = np.where(np.arange(8) < 4, 1.5, -1.5)[None].repeat(8, 0).astype(np.float16)
    size, place, box = np.array([8, 8], np.int32), np.array([0, 0, 4, 4], np.float32), np.array([0, 0, 32, 32], np.float32)
    out = np.zeros((32, 32), np.uint8)
    assert l.rpy_fill(cells.ctypes.data, size.ctypes.data, place.ctypes.data, box.ctypes.data, out.ctypes.data, 32, 32) == 0
    assert out[:, :14].all() and not out[:, 18:].any()
    print(f"{rpinf.kernels()}: largest error {off:.5f}")


def main():
    if sys.argv[1:] == ["run"]:
        return run()
    kinds, runs = library.KERNELS[library.platform.machine()], library._runs()
    env = {k: v for k, v in os.environ.items() if k != "RPINF_KERNELS"}
    for k in ["", *kinds]:
        r = subprocess.run([*WRAP, sys.executable, os.path.abspath(__file__), "run"], env={**env, "RPINF_KERNELS": k}, capture_output=True, text=True)
        expected = (k or runs[0]) + ":"
        if k and k not in runs:
            assert r.returncode and "cannot run" in r.stderr, r.stderr
            print(f"{k}: refused, this processor cannot run it")
        else:
            assert r.returncode == 0 and r.stdout.startswith(expected), (r.returncode, r.stdout, r.stderr)
            print(("chosen, " if not k else "") + r.stdout.strip())
    assert len(sys.argv) < 2 or runs[0] == sys.argv[1], f"{runs[0]} instead of {sys.argv[1]}"
    r = subprocess.run([*WRAP, sys.executable, os.path.abspath(__file__), "run"], env={**env, "RPINF_KERNELS": "z80"}, capture_output=True, text=True)
    assert r.returncode and "z80" in r.stderr


WRAP = os.environ.get("WRAP", "").split()       # an emulator, for processes that this one starts
if __name__ == "__main__":
    main()
