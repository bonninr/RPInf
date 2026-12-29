"""Networks that find objects in pictures, fast on a Raspberry Pi 5.

    import cv2, rpinf
    m = rpinf.load("model.onnx")
    r = m(cv2.imread("street.jpg"))
    for box, score, name in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.names):
        print(name, score, box)

check() and the conversion that load() does work on any computer, networks run on the Pi.
"""
import os as _os

_root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
if _os.path.exists(_os.path.join(_root, "tools", "convert.py")):    # used from the repository: rpinf.tools is its folder tools
    __path__.append(_root)

from .files import Report, Unsupported, check, convert
from .model import Model, load
from .results import Results
from .session import GraphOptimizationLevel, InferenceSession, SessionOptions, get_available_providers

__version__ = "0.1.0"
__all__ = ["Model", "Report", "Results", "Unsupported", "check", "convert", "load",
           "GraphOptimizationLevel", "InferenceSession", "SessionOptions", "get_available_providers"]
