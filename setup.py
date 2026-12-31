"""Compiles the engine into shared libraries beside the Python files, one for each kind of processor; python/rpinf/library.py chooses. On 64-bit Linux:
elsewhere the package checks and converts."""
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

SOURCES = "model exact engine lazy detect gate tokens video hevc capi".split()
FLAGS = "-std=c++20 -O3 -Wall -pthread -fPIC -fvisibility=hidden -Isrc".split()
# Kind of processor: flags of the compiler, more sources, the generator of assembly.
ENGINES = {"aarch64": {"a76": (["-mcpu=cortex-a76"], [], "neon"), "a72": (["-mcpu=cortex-a72"], ["float32"], "a72")},
           "x86_64": {"avx2": (["-mavx2", "-mfma"], ["float32"], None), "sse": (["-msse4.1"], ["float32"], None)}}
BOARD = platform.system() == "Linux" and platform.machine() in ENGINES and sys.maxsize > 2**32


class Build(build_py):
    def run(self):
        super().run()
        if not BOARD or self.editable_mode:
            return
        compiler, jobs, links = os.environ.get("CXX", "g++"), [], []
        for kind, (flags, more, generator) in ENGINES[platform.machine()].items():
            work = os.path.join("build", "library-" + kind)
            os.makedirs(work, exist_ok=True)
            parts = [(f"src/{s}.cpp", os.path.join(work, s + ".o")) for s in SOURCES + more]
            if generator:
                kernels = os.path.join(work, "kernels.S")
                subprocess.check_call([sys.executable, f"kernels/{generator}.py", kernels])
                parts.append((kernels, os.path.join(work, "kernels.o")))
            jobs += [[compiler, *FLAGS, *flags, "-c", a, "-o", b] for a, b in parts]
            links.append([compiler, "-shared", "-pthread", "-Wl,-Bsymbolic", "-Wl,--no-undefined", *(b for _, b in parts), "-o", os.path.join(self.build_lib, "rpinf", f"librpinf-{kind}.so")])
        with ThreadPoolExecutor(min(3, os.cpu_count() or 1)) as pool:
            list(pool.map(subprocess.check_call, jobs))
        for l in links:
            subprocess.check_call(l)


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
