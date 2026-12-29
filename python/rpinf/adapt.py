"""One network at several levels of accuracy, chosen while it runs so that a frame rate is kept."""
import os
import time
from collections import deque
from statistics import median

import numpy as np

from .files import Unsupported, _beside, contents, convert
from .model import Model, view

SMALLER = 0.8, 0.65, 0.5        # sides of the inputs of the faster levels, as shares of the full one


class Pace:
    """Tells which level keeps the time per frame. times: ms of every level, the most accurate and slowest one first.

    What counts is the time in the network and the processor time of the program between two calls. Waiting for a camera is neither: a level
    is not left because frames arrive slowly."""
    FULL, TIGHT, EASY = 0.95, 0.9, 0.85     # of the time per frame: leave a level above the first for one below the second; go up below the third

    def __init__(self, period, times):
        self.period, self.times = period, list(times)
        self.factor, self.other = 1.0, 0.0              # how much slower than in times the network runs now; ms of the program per frame
        self.last = deque([(1.0, 0.0)] * 5, 5)          # both for the last frames: their medians count, so that one late frame is no reason
        self.first = self.patience = max(5, round(1000 / period))       # frames with time to spare before a slower level is tried
        self.over = self.spare = 0
        self.since = 1 << 30                            # frames since a slower level was tried
        self.level = self.best()

    def best(self, share=EASY):
        """The most accurate level that fits into this share of the time per frame, else the fastest one."""
        return next((i for i, t in enumerate(self.times) if self.other + t * self.factor <= share * self.period), len(self.times) - 1)

    def after(self, ms, other):
        """ms: of the last run, other: of the program before it. Sets the level of the next run."""
        self.last.append((ms / self.times[self.level], other))
        self.factor, self.other = (median(v) for v in zip(*self.last))
        self.since += 1
        best = self.best()
        if self.other + self.times[self.level] * self.factor > self.FULL * self.period:
            self.over, self.spare = self.over + 1, 0
            if self.over >= 3 and self.level + 1 < len(self.times):
                self.patience = min(2 * self.patience, 64 * self.first) if self.since <= 2 * self.patience else self.first
                self.level, self.over = max(self.best(self.TIGHT), self.level + 1), 0
        elif best < self.level:
            self.over, self.spare = 0, self.spare + 1
            if self.spare >= self.patience:
                self.level, self.spare, self.since = best, 0, 0
        else:
            self.over = self.spare = 0
        return self.level


def levels(model, pictures=None, bits=None, **options):
    """Names of the converted files of a network for load(..., fps=): in 16 bits and, as convert() decides, in 8, then with smaller inputs."""
    path = os.fspath(model)
    best = convert(path, pictures, bits, **options)
    made = [best] if bits else list(dict.fromkeys([convert(path, bits=16, **options), best]))
    with open(best, "rb") as f:
        smaller = dict(pictures=pictures, bits=8 if contents(f.read())["precision"] == "int8" else 16)
    with open(made[0], "rb") as f:
        found = contents(f.read())
    if found["task"] == "classify" or (_beside(made[0]) or {}).get("network", {}).get("detr"):
        return made             # these take one size only
    for share in SMALLER:
        size = [max(32, 32 * round(share * v / 32)) for v in (found["width"], found["height"])]
        try:
            made.append(convert(path, **{**options, **smaller, "size": size}))
        except Unsupported:
            break               # an export with a fixed size
    return made


class AdaptiveModel(Model):
    """A Model that keeps a frame rate. level: the number of the one in use, 0 is the most accurate; levels: all, with their files and ms."""

    def __init__(self, paths, fps, threads=4, colours="bgr", names=None):
        if not isinstance(fps, (int, float)) or not 0 < fps <= 1000:
            raise ValueError(f"fps: a number above 0, up to 1000, not {fps!r}")
        super().__init__(paths[0], threads, colours, names)
        self._models, kept, times = [self], [], []
        try:
            for p in paths[1:]:
                m = Model(p, threads, colours, self.names)
                self._models.append(m)
                if (m.task, len(m.names)) != (self.task, len(self.names)):
                    raise ValueError(f"{p} is another network than {paths[0]}")
            grey, held = view(np.full((self.height, self.width, 3), 114, np.uint8), "bgr")
            for m in self._models:
                ms = min([Model._run(m, grey, 0.25, 0.7, 300).ms for _ in range(4)][1:])
                if not times or ms < 0.95 * times[-1]:
                    kept.append(m), times.append(ms)
                elif m is not self:
                    m.close()   # neither more accurate nor faster than the one before
        except BaseException:
            self.close()
            raise
        self._models, self._pace, self._left = kept, Pace(1000 / fps, times), None

    @property
    def level(self):
        return self._pace.level

    @property
    def levels(self):
        return [(m.path, round(t * self._pace.factor, 1)) for m, t in zip(self._models, self._pace.times)]

    def close(self):
        for m in getattr(self, "_models", [])[1:]:
            m.close()
        super().close()

    def _run(self, *a, **k):
        wall, cpu = time.perf_counter(), time.thread_time()
        other = 0 if self._left is None else max(0, min(cpu - self._left[1], wall - self._left[0])) * 1e3
        level = self._pace.level
        r = Model._run(self._models[level], *a, **k)
        r.level = level
        self._pace.after(r.ms, other)
        self._left = time.perf_counter(), time.thread_time()
        return r
