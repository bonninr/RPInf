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
_library = _kind = None


# The engines of a kind of computer, the fastest first, and the processors that they are made for.
KERNELS = {"aarch64": {"a76": "Cortex-A76 and later, as in the Raspberry Pi 5", "a72": "every 64-bit Arm processor, as in the Raspberry Pi 4"},
           "x86_64": {"avx2": "AVX2 and FMA", "sse": "SSE4.1"}}


def _runs():
    """The kinds that this processor can run, the fastest first. Asked before loading: a library uses its instructions at once."""
    if platform.machine() == "aarch64":
        getauxval = ctypes.CDLL(None).getauxval
        getauxval.restype, getauxval.argtypes = ctypes.c_ulong, (ctypes.c_ulong,)
        need = 1 << 8 | 1 << 9 | 1 << 10 | 1 << 12 | 1 << 15 | 1 << 20      # AT_HWCAP: atomics, fphp, asimdhp, asimdrdm, lrcpc, asimddp
        return ["a76", "a72"] if getauxval(16) & need == need else ["a72"]
    with open("/proc/cpuinfo") as f:
        flags = next((set(line.split()) for line in f if line.startswith("flags")), set())
    return [k for k, need in (("avx2", {"avx2", "fma"}), ("sse", {"sse4_1", "ssse3"})) if need <= flags]


def _choose():
    """(kind, None), or (None, what keeps networks from running on this computer)."""
    if platform.system() != "Linux" or platform.machine() not in KERNELS or ctypes.sizeof(c_void_p) != 8:
        return None, (f"networks run on a Raspberry Pi and other computers with 64-bit Linux; this is {platform.system()} on {platform.machine()}, {8 * ctypes.sizeof(c_void_p)} bits. "
                      "rpinf.check() and rpinf.convert() work here: copy the .rpy file and the .json file beside it to the Pi")
    kinds, runs, wanted = KERNELS[platform.machine()], _runs(), os.environ.get("RPINF_KERNELS", "")
    if wanted and wanted not in kinds:
        return None, f"RPINF_KERNELS is {wanted!r}: on this computer it can be {' or '.join(kinds)}"
    if wanted and wanted not in runs:
        return None, f"RPINF_KERNELS is {wanted!r}, which this processor cannot run: it needs {kinds[wanted]}"
    if not runs:
        return None, "this processor lacks SSE4.1"
    there = [k for k in ([wanted] if wanted else runs) if os.path.exists(_path(k))]
    if not there:
        return None, f"{_path(wanted or runs[0])} is missing: install the package on this computer with pip install . , which compiles it with g++"
    return there[0], None


def missing():
    """What keeps networks from running on this computer, or None."""
    return _choose()[1]


def kernels():
    """The kernels in use: 'a76' on a Raspberry Pi 5, 'a72' on a Raspberry Pi 4 or 3, 'avx2' or 'sse' on a PC. They are chosen by what the processor
    can do; the environment variable RPINF_KERNELS, set before the first network is opened, chooses others."""
    library()
    return _kind


def _path(kind):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"librpinf-{kind}.so")


def library():
    global _library, _kind
    if _library is None:
        kind, why = _choose()
        if why:
            raise RuntimeError(why)
        l = ctypes.CDLL(_path(kind))
        for name, (result, *arguments) in _FUNCTIONS.items():
            f = getattr(l, name)
            f.restype, f.argtypes = result, arguments
        if l.rpy_version() != VERSION:
            raise RuntimeError("the library belongs to another version of the package: install it again")
        _library, _kind = l, kind
    return _library


def failed(kind=RuntimeError):
    """The exception for a call that has just failed on this thread."""
    return kind(library().rpy_error().decode(errors="replace"))
