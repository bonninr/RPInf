"""The choice of the level, with a simulated network: python tests/test_adapt.py"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from rpinf.adapt import Pace

TIMES = 17.8, 12.6, 8.1, 5.8, 3.7


def drive(pace, frames, slower=1.0, other=0.0, jitter=0.03, late=0.0, seed=1):
    """-> level of every frame, share of the frames that took longer than allowed."""
    rng, seen, over = random.Random(seed), [], 0
    for _ in range(frames):
        ms = pace.times[pace.level] * slower * rng.gauss(1, jitter) * (3 if rng.random() < late else 1)
        seen.append(pace.level)
        over += ms + other > pace.period
        pace.after(ms, other)
    return seen, over / frames


def switches(seen):
    return sum(a != b for a, b in zip(seen, seen[1:]))


def main():
    for fps, level in (30, 0), (50, 1), (60, 1), (100, 2), (140, 3), (200, 4), (1000, 4):       # the most accurate one that fits
        assert Pace(1000 / fps, TIMES).level == level, fps
        seen, over = drive(Pace(1000 / fps, TIMES), 2000)
        assert set(seen) == {level} and (over < 0.01 or fps == 1000), (fps, set(seen), over)
    p = Pace(1000 / 30, TIMES)
    drive(p, 100)
    seen, _ = drive(p, 300, other=22)                   # the program itself needs time: 22 + 5.8 leave a reserve in 33.3 ms, 22 + 8.1 do not
    assert set(seen[:3]) == {0} and set(seen[8:]) == {3}, seen[:20]        # after a few frames
    seen, _ = drive(Pace(1000 / 30, TIMES), 300, other=16.7)        # 16.7 + 12.6 is enough: not lower than needed
    assert set(seen[8:]) == {1}, seen[:20]
    seen, _ = drive(p, 300, other=0)                    # and does not any more
    assert seen[-1] == 0 and switches(seen) <= 3
    seen, over = drive(p, 600, slower=1.8)              # a hot board: 32 ms do not fit, 22.7 do
    assert set(seen[-500:]) == {1} and over < 0.05, (switches(seen), over)
    seen, _ = drive(Pace(1000 / 30, TIMES), 3000, late=0.03)        # frames that are late now and then change nothing
    assert set(seen) == {0}
    for slower in (1.55, 1.6, 1.65, 1.7, 1.75, 1.8):    # near the border: neither to and fro nor late
        seen, over = drive(Pace(1000 / 30, TIMES), 6000, slower=slower, jitter=0.06)
        assert switches(seen) <= 12 and over < 0.1, (slower, switches(seen), over)
    print("PASS choice of the level")


if __name__ == "__main__":
    main()
