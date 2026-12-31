<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
  <img src="docs/logo-light.svg" alt="RPInf" width="300">
</picture>

# RPInf

Vision inference engine for Raspberry Pi 5: boxes, masks, body points, turned boxes, classes of whole pictures, and a program that takes
pictures, videos and cameras. Written in Cortex-A76 fp16 and 8-bit assembly and C++20 with no dependencies at run time.
Hand-written VideoCore VII QPU kernels are included and tested; the engine itself currently runs on the CPU.

Median time from the RGB bytes of a picture in the size of the network to its results, 4 threads, SoC at 60 °C or less at the start. Detections:
threshold 0.25, overlapping boxes removed, everything computed on demand.

| Network | Finds | Size | fp16 | 8-bit | with predictor |
|---|---|---|---|---|---|
| YOLO9-t | boxes | 640 px | 17.8 ms | 12.6 ms | **11.0 ms** |
| YOLO9-t | boxes | 1088x608 | 30.0 ms | 21.5 ms | **18.8 ms** |
| YOLO26n | boxes | 640 px | 20.5 ms | 13.0 ms | **11.5 ms** |
| LibreYOLO26n | boxes | 640 px | 30.7 ms | **21.1 ms** | |
| LibreYOLO26s | boxes | 640 px | 101.9 ms | **68.8 ms** | |
| YOLO26n-seg | boxes, masks | 640 px | 27.2 ms | **18.5 ms** | |
| YOLO26n-pose | boxes, 17 body points | 640 px | 19.8 ms | **12.0 ms** | |
| YOLOX-n | boxes | 416 px | 4.7 ms | **3.4 ms** | |
| YOLOX-t | boxes | 416 px | 15.6 ms | **9.3 ms** | |
| YOLOX-s | boxes | 640 px | 62.0 ms | **35.3 ms** | |
| YOLOX-Pose-t | boxes, 17 body points | 416 px | 15.5 ms | **9.2 ms** | |
| D-FINE-N | boxes | 640 px | 34.1 ms | **24.8 ms** | |
| D-FINE-S | boxes | 640 px | 98.0 ms | **63.2 ms** | |
| RF-DETR nano | boxes | 384 px | | **78.5 ms** | |
| RF-DETR nano, 100 of its 300 queries | boxes | 384 px | 143 ms | **74.3 ms** | |
| RF-DETR small | boxes | 512 px | 287 ms | **150.5 ms** | |
| RF-DETR small, 100 of its 300 queries | boxes | 512 px | 275 ms | **144 ms** | |
| MobileNetV4-small | class | 224 px | 2.3 ms | **1.8 ms** | |
| MobileNetV4-medium | class | 256 px | 10.1 ms | **7.6 ms** | |
| CS3Darknet-focus-m | class | 256 px | 12.8 ms | **10.1 ms** | |

Accuracy on the Pi, against the original network in ONNX Runtime with fp32 on the same input. Boxes and points: first 500 pictures of COCO val2017
(RF-DETR: first 200), threshold 0.001. "Same best class" is agreement with the original on these pictures, not accuracy on ImageNet:

| Network | Measure | Original | fp16 | 8-bit |
|---|---|---|---|---|
| YOLO9-t | box mAP | 41.38 | 41.50 | 41.37 |
| YOLO26n | box mAP | 45.37 | 45.30 | 44.95 |
| LibreYOLO26n | box mAP | 45.89 | 45.66 | 45.54 |
| LibreYOLO26s | box mAP | 54.34 | 54.24 | 53.62 |
| YOLO26n-seg | box mAP | 44.29 | 44.22 | 43.83 |
| YOLO26n-pose | keypoint AP | 56.92 | 56.94 | 56.38 |
| YOLOX-n | box mAP | 29.30 | 29.49 | 29.14 |
| YOLOX-t | box mAP | 35.37 | 35.35 | 35.50 |
| YOLOX-s | box mAP | 44.57 | 44.50 | 44.75 |
| YOLOX-Pose-t | keypoint AP | 54.17 | 54.09 | 53.88 |
| D-FINE-N | box mAP | 45.77 | 45.80 | 45.84 |
| D-FINE-S | box mAP | 53.38 | 53.48 | 53.26 |
| RF-DETR nano | box mAP | 53.55 | | 53.21 |
| RF-DETR nano, 100 of its 300 queries | box mAP | 53.55 | 53.36 | 53.02 |
| RF-DETR small | box mAP | 56.77 | 56.87 | 56.54 |
| RF-DETR small, 100 of its 300 queries | box mAP | 56.77 | 56.80 | 56.21 |
| MobileNetV4-small | same best class | | 96.0 % | 94.0 % |
| MobileNetV4-medium | same best class | | 98.4 % | 97.0 % |
| CS3Darknet-focus-m | same best class | | 98.6 % | 92.2 % |

All weights are third-party ones; those of YOLO26 were used for these measurements only. LibreYOLO26 has trained weights under Apache-2.0;
`LibreYOLO("LibreYOLO26n.pt").export(format="onnx")` writes the file for `rpinf.load()`, likewise for its YOLO9, D-FINE and RF-DETR networks. LibreYOLO26 n and s for boxes were measured here, times from Python.

## From Python

    import cv2, rpinf

    m = rpinf.load("model.onnx")
    frame = cv2.imread("street.jpg")        # or cap.read(), or any numpy array
    r = m(frame)
    for box, score, name in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.names):
        print(name, score, box)

Install it with `pip install .` in this folder; g++ compiles the engines in one to three minutes. The package holds one for each kind of processor and
takes the right one by itself:

| `rpinf.kernels()` | Processor | Computes in |
|---|---|---|
| `a76` | Raspberry Pi 5, Cortex-A76 and later | 16-bit floats, 8-bit integers |
| `a72` | Raspberry Pi 4 and 3, every other 64-bit Arm | 32-bit floats, 8-bit integers |
| `avx2` | PCs with AVX2 and FMA | 32-bit floats, 16-bit integers |
| `sse` | PCs with SSE4.1 | 32-bit floats, 16-bit integers |

The same model files run on all of them. The environment variable `RPINF_KERNELS` chooses one by hand. On two cores of an EPYC 9V74 (four threads),
from the bytes of the picture to boxes, networks in 16 bits:

| Network | Size | `avx2` | `sse` |
|---|---|---|---|
| YOLO9-t | 640 px | **16.5 ms** | 38.3 ms |
| LibreYOLO26n | 640 px | **23.6 ms** | 52.7 ms |
| D-FINE-N | 640 px | **25.9 ms** | 57.4 ms |
| RF-DETR nano, 100 of its 300 queries | 384 px | **105 ms** | 236 ms |

numpy is the only dependency of running networks.

Median time of `m(frame)` with YOLO9-t in 8 bits and 4 threads, scaling and results included:

| Frame | C++ | Python |
|---|---|---|
| 1920x1080 | 13.6 ms | 13.7 ms |
| 640x640 | 12.7 ms | 12.9 ms |

- **Pictures**: numpy arrays of `uint8`, height x width x 3, any size. They are BGR, as OpenCV gives them (LibreYOLO has the same rule from 1.6 on, 1.5 took them
  as RGB); `rpinf.load(..., colours="rgb")` or `m(frame, colours="rgb")` for others. File names, PIL pictures (always RGB), grey pictures and pictures with a
  fourth channel work too; a list, a folder or an array of 4 dimensions gives a list of results.
- **No copies**: the engine reads the array in place, also a part such as `frame[100:500, 200:900]`. Only rows or pixels in reverse order or with gaps
  between the pixels are copied first. After the call the array is free and results are arrays of their own; only
  `r.plot()`, `r.save()` and `r.orig_img` read it again, so call them before the array gets the next frame.
- **ONNX files are converted once**, in 16 bits and in 8: `model-640-fp16.rpy`, `model-640-int8.rpy` and `.json` files with the names of the classes appear beside
  the source and are used from then on. This needs `pip install onnx pillow torch`, without torch there are 16 bits only. It works on any computer:
  `rpinf.convert("model.onnx")` there, then copy the files.
- **8 bits are the default**, because they are faster; `load("model.onnx", bits=16)` for the most accurate results. The ranges of the values come from 128
  photos of COCO that the first conversion fetches from its server (19 MB, once; without a connection there are 16 bits only). For a network that looks at something else than people, streets, animals and rooms give 50 or more pictures of your own:
  `load("model.onnx", pictures="folder or zip file")`. Networks for turned boxes stay in 16 bits without them.
  Box mAP with the photos and with other pictures of COCO: YOLO9-t 41.27 and 41.36 (500 pictures, computed on a PC). With reduced copies of the photos,
  on the Pi with 200 pictures: RF-DETR nano 52.94 and 53.21, small 56.73 and 56.54, D-FINE-N 46.34 and 46.31, D-FINE-S 54.35 and 54.43.
- **Questions first**: `print(rpinf.check("model.onnx"))` says what the network is, or lists every layer that is not supported. It raises nothing.
- **A frame rate instead of a level**: `rpinf.load("model.onnx", fps=30)` converts the network in 16 bits, in 8 bits and in 8 bits
  with smaller inputs (0.8, 0.65 and 0.5 of the side), and always runs the most accurate one that is fast enough. It goes down within a few frames when the
  program needs more time or the board gets hot, and up again after a second with time to spare. `r.level` is the number of the level, `m.levels` are all of
  them with their times. RF-DETR and networks for whole pictures have a fixed size: 16 and 8 bits only. `load(["a.rpy", "b.rpy"], fps=30)` takes files.

What a result `r` has, in pixels of the picture that was given:

| Field | Content |
|---|---|
| `len(r)`, `r[i]`, `r[r.boxes.conf > 0.5]` | number of objects, some of them |
| `r.boxes` | `.xyxy`, `.xywh`, `.xyxyn`, `.conf`, `.cls`, `.names`, `.id` when tracking |
| `r.masks` | `.data`: true on the object, one picture per object; computed when asked for |
| `r.keypoints` | `.xy`, `.conf` |
| `r.obb` | `.xywhr`, `.xyxyxyxy`; `r.boxes` has the upright boxes around them |
| `r.probs` | `.top1`, `.top5`, `.top5conf`, `.names`, `.data` |
| `r.names`, `r.ms` | names of all classes, time in the engine |
| `r.plot()`, `r.save("out.jpg")` | the picture with the results drawn into it, BGR |
| `r.to_supervision()` | `sv.Detections`, `sv.KeyPoints` or `sv.Classifications` |

Options of a call: `m(frame, threshold=0.25, iou=0.7, most=300, classes=[0, 2])`. Videos and cameras, with the numbers of followed objects:

    for r in m.track("street.mp4"):         # 0 for a USB camera, "pi" for one of the board, or anything that gives arrays
        print(r.number, r.boxes.id, r.boxes.names)

What to change in a program written for another package:

| Written for | Before | Now |
|---|---|---|
| LibreYOLO | `LibreYOLO("model.onnx")` | `rpinf.load("model.onnx")`; `conf=`, `max_det=`, `color_format=` and the fields above keep their names, arrays are numpy |
| RF-DETR, supervision | `model.predict(frame, threshold=0.5)` | `m(frame, threshold=0.5).to_supervision()`; `class_id` counts from 0 to 79, not in COCO numbers from 1 to 90, `data["class_name"]` is the same |
| ONNX Runtime | `import onnxruntime as ort` | `import rpinf as ort` |

`rpinf.InferenceSession` has the inputs and outputs of the ONNX file, for programs that prepare pictures and decode boxes by themselves. The input
values are turned back into bytes: exactly if they come from a picture with 8 bits that has the size of the network, else rounded. What the ONNX file does behind the network is computed in
numpy. This is for compatibility, `load()` is for speed:

| Network, 16 bits, 4 threads | `rpinf.load()` | `rpinf.InferenceSession` | ONNX Runtime 1.32 |
|---|---|---|---|
| YOLO9-t, 640 px | 17.9 ms | 44 ms | 164 ms |
| YOLOX-t, 416 px | 15.8 ms | 25 ms | 99 ms |
| MobileNetV4-small, 224 px | 2.6 ms | 3.2 ms | 8.6 ms |

Difference to ONNX Runtime, which computes in 32 bits, on 5 pictures, for the rows with a score above 0.25:

| Network | Box, on average | Box, at most | Score, at most |
|---|---|---|---|
| YOLO9-t | 0.08 px | 8.1 px | 0.017 |
| YOLOX-t | 0.16 px | 3.6 px | 0.046 |
| YOLOX-Pose-t | 0.05 px | 0.3 px | 0.004 |

## How it works

- **Pixel-by-pixel maps**: channels of a pixel are adjacent, concatenation costs nothing, kernels read pixels through pointers.
- **Stripes instead of layers**: every layer is cut into stripes of a few rows; any core runs any stripe whose inputs are ready.
- **Rolling buffers**: the large maps of the first layers keep only the rows still needed.
- **8-bit integers where they pay**: 1x1 and strided convolutions and the products of large Winograd layers run on `sdot`. Maps that only
  such layers read stay in 8 bits, all others are fp16.
- **Attention in 8 bits**: every query has a scale of its own, keys are centred first. Softmax shares that round to 0 count together as the mean of all values.
- **Weights rounded by least squares**: the rounding error of each input is made up for by the others, measured on sample pictures.
- **Winograd F(4x4, 3x3)** at points 0, ±3/4, ±3/2, ∞: exact constants in fp16 and low rounding error.
- **Boxes on demand**: class scores come first; boxes, angles, points and mask coefficients are computed only at the positions that pass the threshold.
- **Class scores on demand**: an optional predictor in the model file finds the tiles of 4x4 positions where a score can pass the threshold; only these are computed.
- **Objectness first**: where a network has it (YOLOX), its map is scanned and the whole class branch is computed only at the positions found.
- **All queries**: RF-DETR passes its 300 queries through the decoder. `--queries 100` keeps the most likely ones only, which is faster and hardly
  shows in mAP (53.02 against 53.21 on 200 pictures), but at threshold 0.25 finds 87 % of the original's 2063 objects instead of 92 %. D-FINE keeps
  all 300 for the same reason.
- **Pictures of any size**: scaling and colour conversion happen row by row inside the first layer, straight from the camera or decoder buffer.
- **SiLU and GELU by table**: 16 quadratic segments, maximum error 0.0006 and 0.0013.

| Part | File |
|---|---|
| Model loader, memory plan, scheduler | `src/engine.{h,cpp}` |
| Results, overlap of turned boxes | `src/results.h` |
| Detections, masks, points, classes | `src/detect.cpp` |
| Class scores in selected tiles | `src/gate.cpp` |
| Only what changed since the last picture | `src/lazy.cpp`, tests `tests/test_lazy.cpp`, `tests/bench_lazy.cpp` |
| Convolutions, other layers | `src/nhwc.h`, `src/layers.h` |
| Layers of transformer networks | `src/tokens.{h,cpp}` |
| Pictures (NV12, I420, YUYV, RGB, BGR) into the first layer | `src/picture.h` |
| Videos, cameras, picture files | `src/video.{h,cpp}`, `src/hevc.{h,cpp}` |
| Tracking, drawing, overlap of the stages | `src/track.h`, `src/draw.h`, `src/font.h`, `src/flow.h` |
| Which part of a video to examine | `src/watch.h` |
| Program for all of it | `apps/rpy.cpp` |
| C interface, Python package | `src/capi.{h,cpp}`, `python/rpinf` |
| NEON kernel generator | `kernels/neon.py` |
| QPU kernel generator, DRM runtime | `kernels/build.py`, `src/v3d.{h,cpp}` |
| ONNX converter, 8-bit quantization, layer-by-layer check | `tools/convert.py`, `tools/quantize.py`, `tools/check_layers.py` |
| Converter, quantization and layer-by-layer check for RF-DETR | `tools/detr.py`, `tools/check_detr.py` |
| Converter for D-FINE, called by `convert.py` | `tools/dfine.py` |
| Model files, read and checked | `src/model.{h,cpp}` |
| The same networks in fp32, the reference | `src/exact.{h,cpp}` |
| Training of the predictor | `tools/predict.py` |
| COCO results of a folder or zip file | `tools/coco_run.py`, `tests/run_images.cpp` |
| Kernels against scalar code | `tests/test_kernels.cpp`, `tests/test_wino.cpp`, `tests/test_dot.cpp`, `tests/test_layers.cpp`, `tests/test_tokens.cpp`, `tests/test_gemm.cpp` |
| Random networks: every layer against scalar code, stripes on 1 to 4 threads bit by bit, damaged files | `tests/test_engine.cpp` |
| Whole networks against fp32 references | `tests/test_model.cpp` |
| What fp16 and 8 bits cost, layer by layer; the fp32 mode alone, on any computer | `tests/precision.cpp`, `tests/run_exact.cpp` |
| Detections, masks, points, turned boxes and classes against scalar code | `tests/test_detect.cpp` |
| Decoder of the board against ffmpeg, scaling, tracking, parts of videos, drawing | `tests/test_video.cpp`, `tests/test_picture.cpp`, `tests/test_track.cpp`, `tests/test_watch.cpp`, `tests/test_draw.cpp`, `tests/test_flow.cpp` |
| Python package against the C++ program and ONNX Runtime | `tests/test_python.py` |

## Convert a network

    pip install onnx numpy                                       # and torch pillow for the 8-bit form and the predictor
    python tools/convert.py model.onnx model.rpy                 # --size 640 or --size 1088x608 where the graph leaves it open

The converter reads from the graph what each output means and prints it. It needs more only in the last row:

| Task | Networks run here | Command | Call | Result |
|---|---|---|---|---|
| Boxes | YOLO9, YOLO26, LibreYOLO26, YOLOX, RF-DETR, D-FINE | `convert.py yolox.onnx out.rpy` | `detect()` | `x0 y0 x1 y1 score cls` |
| Boxes and masks | YOLO26-seg | `convert.py seg.onnx out.rpy` | `detect()`, `mask(i)` | cells of the prototype map |
| Boxes and body points | YOLO26-pose, YOLOX-Pose | `convert.py pose.onnx out.rpy` | `detect()`, `keypoints(i)` | `points()` times `x y score` |
| Turned boxes | YOLO26-obb, untrained | `convert.py obb.onnx out.rpy` | `detect()` | `angle` of a detection, radians, clockwise around its centre |
| Class of the picture | MobileNetV4, CS3Darknet-focus | `convert.py net.onnx out.rpy --mean .485 .456 .406 --std .229 .224 .225` | `classify(5)` | `score cls`, best first |

Order and range of the colours a network was trained with become part of the converted weights (`--colours`, found by itself for YOLOX), so
the engine takes RGB bytes for every network. ReLU behind an addition (ResNet), squeeze-and-excite and convolutions larger than 3x3
(depthwise: 5x5) are not supported; the converter then names the layer.

Then quantize it with 50 or more pictures like those it will see (a folder or a zip file); classifiers get the middle of each. Without pictures 128 photos
of COCO are fetched and used:

    python tools/quantize.py model.rpy model-q.rpy pictures

As a last step, teach a YOLO9 or YOLO26 where objects cannot be, with 2000 or more pictures without annotations:

    python tools/predict.py model-q.rpy model-p.rpy pictures

`detect()` then leaves out most class scores. The time depends on the picture and on the threshold; below threshold 0.02 everything
is computed. `Engine::gate = false` turns the predictor off, and `run()` never uses it.

RF-DETR (nano and small, detection) is quantized while it is converted. The size comes from the export:

    python tools/detr.py rfdetr.onnx rfdetr-q.rpy --images pictures

D-FINE (N and S, detection, 640 px) takes the two usual steps, `convert.py` and `quantize.py`. In 8 bits the layers that move its scores most
stay in fp16. On 500 pictures of COCO this finds 91.4 % (N) and 89.7 % (S) of the objects that the original finds at threshold 0.25, in fp16
96.6 % and 94.3 %. `--queries 100` passes only the best 100 queries through the decoder:

| Network in 8 bits | Queries | Time | box mAP | Objects of the original at 0.25 |
|---|---|---|---|---|
| D-FINE-N | 300 | 24.8 ms | 45.84 | 91.4 % |
| D-FINE-N | 100 | 21.6 ms | 45.37 | 71.2 % |
| D-FINE-S | 300 | 63.2 ms | 53.26 | 89.7 % |
| D-FINE-S | 100 | 55.8 ms | 52.67 | 73.4 % |

Both kinds see the picture stretched over the whole input (`Engine::stretched()`; `Engine::picture()` does that by itself) and need no removal of overlapping boxes.

## Pictures, videos, cameras

`build/rpy` goes from a file or a camera to a picture with results, for every network above:

    rpy model-q.rpy street.mp4 --track --out result.mp4      # boxes, labels, masks, body points, numbered objects
    rpy model-q.rpy pictures/ --out results/ --json all.json
    rpy model-q.rpy /dev/video0 --size 1280x720 --show       # USB camera; "pi" for a camera of the board
    rpy model-q.rpy street.mp4 --watch 5 --small small-q.rpy   # examine what moves, everything every 5 frames
    rpy                                                      # explains all options

Frames per second from the file to tracked boxes, 8-bit YOLO9-t, video of 1920x1080, 4 threads, 61 °C or less at the start:

| Video | Network 640x384 | Network 1088x608 |
|---|---|---|
| H.265 | **109** | **43** |
| H.264 | **70** | **35** |
| H.265, results drawn and written as H.264 | **45** | **27** |
| H.264, results drawn and written as H.264 | **37** | **24** |

What decoding 1920x1080 costs, milliseconds of one core per frame:

| Way | H.265 | H.264 |
|---|---|---|
| Decoder of the board, read in place | **0.2** | |
| Decoder of the board through ffmpeg | 11.7 | |
| ffmpeg on the CPU | 26.7 | 17.9 |

Box mAP of this network at 640x384 on the first 500 pictures of COCO val2017: 38.86 through `src/picture.h`, 38.82 with pictures scaled
by Pillow.

- **Pictures in place**: H.265 files (MP4, Annex B, 8 bits) go through the decoder of the board without a program between.
  The first convolution reads the decoder's own memory, scales, converts the colours and letterboxes, row by row.
- **Everything else through ffmpeg**: H.264, other containers, 10 bits, network streams, MJPEG cameras and all encoding run in
  `ffmpeg` as a program of its own. Install it with `apt install ffmpeg`; nothing is linked against it.
- **Cameras**: USB through V4L2 (NV12, YUYV in place, MJPEG through ffmpeg), cameras of the board through `rpicam-vid`.
  A live source never waits: the network takes the newest frame, older ones are counted and left out.
- **Stages overlap**: one thread waits for the decoder, one draws and writes. Everything beside the network runs at the lowest
  priority: the network needs 10 ms per frame at 640x384 while a video is encoded, 9 ms without.
- **Tracking** (`src/track.h`): sure detections first, then weak ones for objects that would be lost otherwise, constant velocity,
  optimal assignment. **Drawing** (`src/draw.h`): boxes, turned boxes, masks, body points, labels, into the picture itself
  or into a transparent layer.
- **Only what moves** (`src/watch.h`, `--watch N`): a comparison with the last examined picture (0.3 ms) and the predictions of the tracker
  say where to look. A frame without changes needs no look; otherwise a second model of the same network with a smaller input
  (`--small`, 320x192 fits 640x384) examines a few parts at full detail, or the network the whole picture if that is cheaper. The whole
  picture follows after N frames, or sooner when a known object is gone. With `--fast` the parts take turns where much moves, and the other
  objects move on by prediction: a third less time, but flicker and strong noise cost it objects. Without `--small` only frames without changes are left out; `--predict` also
  moves known objects on without a look. Boxes only: no masks, points or turned boxes. `tests/bench_watch.cpp` compares it with a look at every
  picture, `tools/make_moving.py` makes its clips.

`tools/make_clip.py` makes test videos from still pictures.

## Use it from C++

A picture of any size, or a video; boxes go back to the pixels of the picture:

    rpy::Engine e("model-q.rpy", 4, true, true);      // threads, rolling buffers, results on demand
    rpy::Video in("street.mp4");                      // or rpy::Camera in("/dev/video0", 1280, 720, 30);
    for (rpy::Frame f; in.next(f);) {
        const rpy::Letterbox at = e.picture(f.picture);         // or e.picture({bgr, nullptr, 1920, 1080, 1920 * 3, 0, false, false, rpy::Picture::BGR})
        for (auto& d : e.detect(0.25f)) { auto o = at.back(d); printf("%d %.2f %.0f %.0f %.0f %.0f\n", o.cls, o.score, o.x0, o.y0, o.x1, o.y1); }
    }

The memory of a frame belongs to the decoder, which still needs it: draw into `f.picture.copy(...)`.

RGB bytes in the size of the network, letterboxed for detections (stretched where `e.stretched()`), cut out of the middle for classes:

    std::copy_n(rgb, 640 * 640 * 3, e.input());
    auto& found = e.detect(0.25f, 0.7f);              // threshold, overlap; valid until the next call
    for (size_t i = 0; i < found.size(); i++)
        for (int k = 0; k < e.points(); k++) printf("  %.0f %.0f %.2f\n", e.keypoints(i)[k].x, e.keypoints(i)[k].y, e.keypoints(i)[k].score);

    rpy::Engine whole("mobilenet-q.rpy", 4);          // classes of the whole picture
    std::copy_n(rgb224, 224 * 224 * 3, whole.input());
    for (auto& c : whole.classify(5)) printf("%d %.3f\n", c.cls, c.score);

`e.mask(i)` gives the mask of the i-th detection, `rpy::overlap(a, b)` the overlap of two detections, turned or not.
`tools/coco_run.py model.rpy images.zip out.json` writes COCO results, with body points if the network has them.

No weights are distributed here. Converted weights keep the licence of their source; check it before shipping them.

## Build and test

On a Pi over SSH (Python 3.12+ on the host); `WITH_MODELS=1` adds the networks in `models/`:

    PI=user@host tools/pi.sh

## Hardware notes

- The CPU holds 2.4 GHz up to about 80 °C and then slows down; start benchmarks on a cool board.
- `CORE0_IDENT1` reports the QPU count. The Pi 5 tested reports 16.
- Concurrency follows the batches per supergroup in `CFG3`; one batch per group runs on a single QPU.
- Weights streamed through `ldunifa` broadcast to all 16 lanes without using an ALU slot.
- After an early `thrsw`, end with `barrierid(syncb)` or the job hangs until the kernel resets the GPU.
- `/dev/dma_heap/system` buffers import into v3d as cacheable memory. Use `dc cvac` / `dc civac` around jobs.

## Licence and credits

MIT, see `LICENSE`; parts of others are listed in `NOTICE`. `third_party/videocore7` contains the MIT-licensed QPU assembler from
[py-videocore7](https://github.com/Idein/py-videocore7) (Broadcom, Idein Inc.). That project's examples
documented the TMU and thread-end protocols; none of its GPL-licensed files are included.
