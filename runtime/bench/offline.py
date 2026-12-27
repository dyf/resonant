"""How long offline renders take, natively (docs/native.md, "Offline speed"): seconds of time for a second of sound, by how
many threads, and what comes once, before the first sample. Best of three, with nothing else running:

    uv run python runtime/bench/offline.py [threads ...]      (default: 0, one per hardware thread, and 1)

The last column is the sound's own fingerprint: a change meant only to be faster leaves it as it was, and it is the same
for any number of threads. Needs build-native (npm run runtime).
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'build-native' / 'python'))
import resonant  # noqa: E402

DRUMS = ('hihat', 'ride', 'crash', 'snare', 'kick', 'tom1', 'tom2', 'floor')
STRINGS = ('bass', 'guitar')
SHORT, LONG = 0.02, 0.42   # s: the first is nearly all setup, so what the second takes longer is the sound's


def render(pieces, threads, seconds):
    """The best time of three (of one, on a single thread), and the sound."""
    best, x = 1e9, None
    for _ in range(1 if threads == 1 else 3):
        s = resonant.Session(rate=48000, backend='cpu', seed=1, threads=threads)
        for p in pieces:
            s.add(p)
            if p in STRINGS:
                s.note(p, 45, at=.01)
            else:
                s.strike(p, .8, at=.01)
        t = time.perf_counter()
        x = s.render(seconds)
        best = min(best, time.perf_counter() - t)
    return best, np.asarray(x.mix)


if __name__ == '__main__':
    print(f'{"":10}{"threads":>8}{"s a second":>12}{"setup, ms":>11}  sound')
    for threads in [int(a) for a in sys.argv[1:]] or [0, 1]:
        for name, pieces in [('all ten', DRUMS + STRINGS)] + [(p, (p,)) for p in DRUMS + STRINGS]:
            a, _ = render(pieces, threads, SHORT)
            b, x = render(pieces, threads, LONG)
            rate = (b - a) / (LONG - SHORT)
            print(f'{name:10}{threads or "all":>8}{rate:12.2f}{1000 * (a - SHORT * rate):11.0f}  {hashlib.md5(x.tobytes()).hexdigest()[:8]}', flush=True)
