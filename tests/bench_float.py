"""The layers of bench_float.cpp in ONNX Runtime on one core: python tests/bench_float.py"""
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

rng = np.random.default_rng(1)
for c, o, h, k, s, dw in ((64, 64, 80, 1, 1, 0), (128, 128, 40, 1, 1, 0), (256, 256, 20, 1, 1, 0), (64, 128, 80, 3, 2, 0), (32, 32, 80, 3, 1, 0),
                          (64, 64, 80, 3, 1, 0), (128, 128, 40, 3, 1, 0), (128, 128, 40, 3, 1, 1), (128, 128, 40, 5, 1, 1)):
    out = (h + s - 1) // s
    w = (rng.random((o, 1 if dw else c, k, k), np.float32) - 0.5) / 8
    nodes = [helper.make_node("Conv", ["x", "w", "b"], ["a"], kernel_shape=[k, k], strides=[s, s], pads=[k // 2] * 4, group=c if dw else 1),
             helper.make_node("Sigmoid", ["a"], ["g"]), helper.make_node("Mul", ["a", "g"], ["y"])]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, c, h, h])], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, o, out, out])],
                              [numpy_helper.from_array(w, "w"), numpy_helper.from_array(np.zeros(o, np.float32), "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    x, best = {"x": rng.random((1, c, h, h), np.float32) * 2 - 1}, 1e9
    for _ in range(40):
        t = time.perf_counter()
        session.run(None, x)
        best = min(best, time.perf_counter() - t)
    print(f"{'depthwise ' * dw + f'{k}x{k} s{s} {c}->{o} {h}x{h}':32} {best * 1e3:9.3f} {out * out * o * (1 if dw else c) * k * k / best / 1e9:9.1f}")
