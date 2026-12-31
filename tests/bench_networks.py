"""Whole networks on this computer against ONNX Runtime and OpenVINO: python tests/bench_networks.py DIR PICTURE NAME...
DIR holds NAME.onnx, NAME.rpy and the programs run_images-KIND. RPInf goes from the bytes of a picture to boxes, the others only through the network."""
import glob
import os
import struct
import subprocess
import sys
import time

import numpy as np
import onnxruntime as ort
import openvino as ov
import openvino.properties as props
import openvino.properties.hint as hints
from PIL import Image

where, picture, *names = sys.argv[1:]
image = Image.open(picture).convert("RGB")


def framed(side):
    """The picture in the middle of a square."""
    small = image.copy()
    small.thumbnail((side, side))
    f = np.full((side, side, 3), 114, np.uint8)
    f[(side - small.height) // 2:(side - small.height) // 2 + small.height, (side - small.width) // 2:(side - small.width) // 2 + small.width] = np.asarray(small)
    return f


def median(run, seconds=4):
    run(), run()
    times, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end or len(times) < 5:
        t = time.perf_counter()
        run()
        times.append(time.perf_counter() - t)
    return float(np.median(times)) * 1e3


def own(program, model, threads, *more, frames=60):
    r = subprocess.run([program, model, "-t", str(threads), *more], input=frame.tobytes() * frames, capture_output=True, check=True)
    return float(r.stderr.split(b"median")[1].split()[0]), [line.split()[1:] for line in r.stdout.decode().splitlines() if line.startswith("0 ")]


programs = sorted(glob.glob(os.path.join(where, "run_images-*")))
print(f"{'network':14} {'threads':>7} " + " ".join(f"{'RPInf ' + p.rsplit('-', 1)[1]:>12}" for p in programs) + f" {'ONNX Runtime':>12} {'OpenVINO':>12}   ms")
for name in names:
    model, rpy = (os.path.join(where, name + e) for e in (".onnx", ".rpy"))
    with open(rpy, "rb") as f:
        frame = framed(struct.unpack("<2I", f.read(8))[1])
    x = frame.transpose(2, 0, 1)[None].astype(np.float32) / 255
    exact = own(programs[0], rpy, 4, "-x", frames=1)[1]
    for threads in (1, 2, 4):
        rows = []
        for p in programs:
            ms, found = own(p, rpy, threads)
            rows.append(ms)
            # every object of one list needs its like in the other: equal scores may change places, and what lies at the threshold may come and go
            def unlike(a, b):
                return [f for f in a if float(f[1]) > 0.27 and not any(f[0] == e[0] and abs(float(f[1]) - float(e[1])) < 0.02 and max(abs(float(p) - float(q)) for p, q in zip(f[2:6], e[2:6])) < 1 for e in b)]
            wrong = unlike(found, exact) + unlike(exact, found)
            if wrong or not exact:
                print(f"FAIL {name}, {p}: {len(found)} objects, {len(exact)} in fp32, without their like: {wrong[:3]}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        rows.append(median(lambda: session.run(None, {session.get_inputs()[0].name: x})))
        net = ov.Core().compile_model(model, "CPU", {hints.performance_mode: hints.PerformanceMode.LATENCY, hints.inference_precision: ov.Type.f32, props.inference_num_threads(): threads})
        rows.append(median(lambda: net([x])))
        print(f"{name:14} {threads:7} " + " ".join(f"{v:12.2f}" for v in rows), flush=True)
    print(f"{name}: {len(exact)} objects")
