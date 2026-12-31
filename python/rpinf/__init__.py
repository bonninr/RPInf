"""Networks that find objects in pictures, fast on a Raspberry Pi 5 or 4 and on PCs.

    import cv2, rpinf
    m = rpinf.load("model.onnx")
    r = m(cv2.imread("street.jpg"))
    for box, score, name in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.names):
        print(name, score, box)

check() and the conversion that load() does work on any computer, networks run on 64-bit Linux. kernels() says which engine the processor got.
"""
import os as _os

_root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
if _os.path.exists(_os.path.join(_root, "tools", "convert.py")):    # used from the repository: rpinf.tools is its folder tools
    __path__.append(_root)

from .files import Report, Unsupported, check, convert
from .library import kernels
from .model import Model, load
from .results import Results
from .session import GraphOptimizationLevel, InferenceSession, SessionOptions, get_available_providers

__version__ = "0.2.0"
__all__ = ["Model", "Report", "Results", "Unsupported", "check", "convert", "kernels", "load",
           "GraphOptimizationLevel", "InferenceSession", "SessionOptions", "get_available_providers"]
