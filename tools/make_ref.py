"""Write a reference input and the raw detection maps from ONNX Runtime. Usage: make_ref.py model.onnx image out.bin size"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

path, image, out, size = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
m = onnx.load(path)
const = {i.name: i.dims for i in m.graph.initializer} | {n.output[0]: n.attribute[0].t.dims for n in m.graph.node if n.op_type == "Constant"}
tanh = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Tanh"}    # mask coefficients are compared before it
spatial, names = {m.graph.input[0].name}, []  # detection maps: first reshape of a feature map to anything but 4-D
for n in m.graph.node:
    if n.op_type == "Reshape" and n.input[0] in spatial and not (n.input[1] in const and const[n.input[1]][0] == 4):
        names.append(tanh.get(n.input[0], n.input[0]))
    elif n.op_type not in ("Shape", "Constant") and any(i in spatial for i in n.input):
        spatial.update(n.output)
names += [o.name for o in m.graph.output if o.name in spatial]  # mask prototypes
need, keep = set(names), []  # drop the decoder: it is fixed to the export size
for n in reversed(m.graph.node):
    if need & set(n.output):
        need.update(n.input)
        keep.insert(0, n)
del m.graph.node[:]
m.graph.node.extend(keep)
for d, n in zip(m.graph.input[0].type.tensor_type.shape.dim[2:], "hw"):
    d.dim_param = n
del m.graph.output[:], m.graph.value_info[:]
m.graph.output.extend(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None) for n in names)
im = Image.open(image).convert("RGB")
s = min(size / im.width, size / im.height)
im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
canvas = Image.new("RGB", (size, size), (114, 114, 114))
canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
x = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255
r = ort.InferenceSession(m.SerializeToString()).run(names, {m.graph.input[0].name: x})
with open(out, "wb") as f:
    for a in (x, *r):
        f.write(np.ascontiguousarray(a, np.float32).tobytes())
print([a.shape for a in r], "max class logit", max(float(a[:, {144: 64}.get(a.shape[1], 0):].max()) for a in r))
