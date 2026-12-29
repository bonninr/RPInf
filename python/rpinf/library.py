"""The engine as a shared library: src/capi.h through ctypes, which releases the lock of the interpreter during every call."""
import ctypes
import os
import platform
from ctypes import POINTER, c_char_p, c_double, c_float, c_int, c_int32, c_int64, c_uint8, c_uint16, c_void_p

VERSION = 1
KINDS = NV12, I420, YUYV, RGB, BGR = range(5)


class Picture(ctypes.Structure):
    _fields_ = [("y", c_void_p), ("uv", c_void_p), ("v", c_void_p), ("line", c_int64), ("column", c_int64)] + [(n, c_int32) for n in ("w", "h", "kind", "bt601", "full")]


class Info(ctypes.Structure):
    _fields_ = [(n, c_int32) for n in ("width", "height", "classes", "points", "whole", "masks", "turned", "stretched", "outputs")]


_p, _f, _i = c_void_p, c_float, c_int      # arrays go in as addresses
_FUNCTIONS = {
    "rpy_error": (c_char_p,), "rpy_version": (_i,),
    "rpy_open": (_p, c_char_p, _i, _i), "rpy_close": (None, _p), "rpy_about": (_i, _p, POINTER(Info)),
    "rpy_detect": (_i, _p, POINTER(Picture), _f, _f, _i, _p), "rpy_classify": (_i, _p, POINTER(Picture), _i, _p),
    "rpy_masks": (c_int64, _p, _p, _p), "rpy_cells": (_i, _p, _p), "rpy_fill": (_i, _p, _p, _p, _p, _p, _i, _i),
    "rpy_bytes": (_f, _p, c_int64, _p, _p, _p), "rpy_run": (_i, _p, POINTER(Picture)), "rpy_shape": (_i, _p, _i, _p), "rpy_output": (_i, _p, _i, _p),
    "rpy_draw": (_i, POINTER(Picture), _i, _p, _i, _p, _p, _p, _p, _p, _i, _p),
    "rpy_track": (_p, _f, _f, _f), "rpy_track_end": (None, _p), "rpy_follow": (_i, _p, _p, _i, _i, _f, _p),
    "rpy_play": (_p, c_char_p, _i, _i, POINTER(c_double)), "rpy_stop": (None, _p), "rpy_next": (_i, _p, POINTER(Picture), POINTER(c_double), POINTER(c_int64)),
    "rpy_copy": (c_int64, POINTER(Picture), _p, POINTER(Picture)), "rpy_colours": (_i, POINTER(Picture), _p, _i),
}
_library = None


def missing():
    """What keeps networks from running on this computer, or None."""
    if platform.system() != "Linux" or platform.machine() != "aarch64" or ctypes.sizeof(c_void_p) != 8:
        return (f"networks run on a Raspberry Pi 5 with a 64-bit system; this is {platform.system()} on {platform.machine()}, {8 * ctypes.sizeof(c_void_p)} bits. "
                "rpinf.check() and rpinf.convert() work here: copy the .rpy file and the .json file beside it to the Pi")
    getauxval = ctypes.CDLL(None).getauxval
    getauxval.restype, getauxval.argtypes = ctypes.c_ulong, (ctypes.c_ulong,)
    features = getauxval(16)        # AT_HWCAP
    lacks = [name for name, bit in (("fp16", 1 << 9 | 1 << 10), ("dotprod", 1 << 20)) if features & bit != bit]
    if lacks:                       # asked before loading: the library may use them at once
        return f"this processor lacks {' and '.join(lacks)}: the kernels are made for the Cortex-A76 of the Raspberry Pi 5"
    if not os.path.exists(_path()):
        return f"{_path()} is missing: install the package on the Pi with pip install . , which compiles it with g++"
    return None


def _path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "librpinf.so")


def library():
    global _library
    if _library is None:
        why = missing()
        if why:
            raise RuntimeError(why)
        l = ctypes.CDLL(_path())
        for name, (result, *arguments) in _FUNCTIONS.items():
            f = getattr(l, name)
            f.restype, f.argtypes = result, arguments
        if l.rpy_version() != VERSION:
            raise RuntimeError("the library belongs to another version of the package: install it again")
        _library = l
    return _library


def failed(kind=RuntimeError):
    """The exception for a call that has just failed on this thread."""
    return kind(library().rpy_error().decode(errors="replace"))
