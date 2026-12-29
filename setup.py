"""Compiles the engine into a shared library beside the Python files. Only on 64-bit ARM Linux: elsewhere the package checks and converts."""
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

BOARD = platform.system() == "Linux" and platform.machine() == "aarch64"
SOURCES = "model exact engine lazy detect gate tokens video hevc capi".split()
FLAGS = "-std=c++20 -O3 -Wall -mcpu=cortex-a76 -pthread -fPIC -fvisibility=hidden -Isrc".split()


class Build(build_py):
    def run(self):
        super().run()
        if not BOARD or self.editable_mode:
            return
        work, compiler = os.path.join("build", "library"), os.environ.get("CXX", "g++")
        os.makedirs(work, exist_ok=True)
        kernels = os.path.join(work, "neon_kernels.S")
        subprocess.check_call([sys.executable, "kernels/neon.py", kernels])
        parts = [(f"src/{s}.cpp", os.path.join(work, s + ".o")) for s in SOURCES] + [(kernels, os.path.join(work, "neon_kernels.o"))]
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda p: subprocess.check_call([compiler, *FLAGS, "-c", p[0], "-o", p[1]]), parts))
        out = os.path.join(self.build_lib, "rpinf", "librpinf.so")
        subprocess.check_call([compiler, "-shared", "-pthread", "-Wl,-Bsymbolic", "-Wl,--no-undefined", *(o for _, o in parts), "-o", out])


class Wheel(bdist_wheel):
    """Any Python 3, but this kind of computer."""

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = not BOARD

    def get_tag(self):
        return ("py3", "none", super().get_tag()[2]) if BOARD else super().get_tag()


setup(packages=["rpinf", "rpinf.tools"], package_dir={"rpinf": "python/rpinf", "rpinf.tools": "tools"},
      package_data={"rpinf.tools": ["photos.txt"]},
      cmdclass={"build_py": Build, "bdist_wheel": Wheel})
