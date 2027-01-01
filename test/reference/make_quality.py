"""
Regenerate src/app/quality.js: what each of the page's options for a piece sounds like against the reference, for
Auto's solver (src/app/solver.js). An option is where the piece runs and its grid size (and, for the whole kit, the
simulation rate). The reference is what the offline renders play: the CPU on the instruments' fine grids at 48 kHz,
the grids the defaults were tuned on against recordings (docs/headless.md, "Against real instruments").

For each option: err, the RMS over octave bands (125 Hz to 8 kHz) and two windows (the stroke's first half second,
then to 2 s; the snare's shorter: QUICK) of its level's difference from the reference's in dB, each band's difference capped at 20 dB (a band
the grid can't play at all counts as 20, not 45), together with how much more tonal it rings than the reference (dB:
flatness, the spectrum's geometric over its arithmetic mean from 1 to 6 kHz while it rings, 0.3-1.5 s; a plate that
rings as a few bare tones, a whistle, can have the right level in every octave), a cymbal's the mean of STROKES
strokes a hair apart (its wash is chaotic: one stroke's err moves by a dB or two); and cost, its render time on one thread relative to the
piece's default CPU option (the page's estimate of an option until it has measured one). The GPU's options need a
GPU (natively, through Dawn); their cost is the GPU's, so none is kept. Each backend's default (the piece's own grid
size there) is marked def: the solver starts from it, and steps down from it when overloaded.

    npm run runtime && uv run python test/reference/make_quality.py [piece ...]

Pieces named: only theirs are measured again, the rest of the table kept.
"""
import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'build-native' / 'python'))
import resonant  # noqa: E402

FS = 48000
BANDS = (125, 250, 500, 1000, 2000, 4000, 8000)
WINDOWS = ((0.0, 0.5), (0.5, 2.0))
QUICK = {'snare': ((0.0, 0.03), (0.03, 0.1), (0.1, 0.2), (0.2, 0.3))}   # a sound that is over sooner: its options differ in how its buzz fades
CAP = 20
FLOOR = 60   # dB under the reference's loudest octave as it is struck: quieter than this is not heard, so it doesn't count
TOP = {'snare': (16000,)}   # octaves counted besides BANDS: the snare's options differ most in its buzz's top
# the options: grid sizes on each backend, coarsest first
PLANS = {
    # (one step a sample up to 52 cells for the crash and 48 for the ride, on both backends; from there on two or three)
    'crash': {'cpu': [36, 44, 48, 52], 'gpu': [36, 48, 52]},
    # (its tap is so quick that from 50 cells up, at two steps a sample, its shimmer is some 6 dB too loud over 5 kHz, which err, an
    # average over the octaves, hardly says: not offered)
    'ride': {'cpu': [36, 44, 48], 'gpu': [36, 48]},
    # (two cymbals of 36 cells each, as the crash's coarsest, and its grid's least; a finer one has no room on the GPU for one step a sample)
    'hihat': {'cpu': [72, 80, 88], 'gpu': [72]},
    # (kHz: how high its bottom head goes; offline to 17. No GPU engine)
    'snare': {'cpu': [4, 6, 8, 10, 12, 14], 'gpu': []},
    'drum': {'cpu': [48, 64], 'gpu': [48, 64]},
}
# each backend's default: the piece's own grid size there (its spec's grid, but the ride's on a GPU)
DEFAULT = {'cpu': {'crash': 48, 'ride': 48, 'hihat': 72, 'snare': 6, 'drum': 64},
           'gpu': {'crash': 52, 'ride': 48, 'hihat': 72, 'drum': 64}}
# costs measured in the page's WebAssembly instead (on a 9900X, the kernel alone): 4 cells to a vector there, 8 natively
PLATE = {36: 0.66, 44: 0.87, 48: 1.0, 52: 1.14}
PAGE_COST = {'hihat': {80: 1.2, 88: 1.4}, 'crash': PLATE, 'ride': PLATE, 'snare': {4: 0.93, 6: 1.0, 8: 1.29, 10: 1.67, 12: 1.86, 14: 2.35}}
RATES = (40000, 32000)
RATE_PIECES = ('kick', 'snare', 'hihat', 'tom1', 'tom2', 'floor', 'crash', 'ride', 'drum', 'bass', 'guitar')


# (of 8, the GPU's hi-hat came out anywhere from 2.9 to 4.3 dB, enough to move it to a CPU too slow for it; of 24,
# within the solver's margin of the CPU's on the same grid. The rest ring alike from strokes a hair apart: one)
STROKES = {'hihat': 24, 'crash': 8, 'ride': 8, 'snare': 8}


def render(piece, backend='cpu', grid=None, rate=None, seconds=2.2, vel=0.7):
    s = resonant.Session(backend=backend, threads=1)
    c = {}
    if grid:
        c['gridSize'] = {backend: grid}
    if rate:
        c['simRate'] = rate
    s.add(piece, **c)
    if piece in ('bass', 'guitar'):
        s.note(piece, 40, at=0.05)
    else:
        s.strike(piece, vel, at=0.05)
    t = time.perf_counter()
    x = np.asarray(s.render(seconds=seconds, stems=True).stems[piece], float)[int(0.05 * FS):]
    return x, time.perf_counter() - t


def octave(x, f0):
    X, f = np.fft.rfft(x, 2 * len(x)), np.fft.rfftfreq(2 * len(x), 1 / FS)
    X[(f < f0 / 2**0.5) | (f >= f0 * 2**0.5)] = 0
    return np.fft.irfft(X)[:len(x)]


def flatness(x, a=0.3, b=1.5, lo=1000, hi=6000, n=4096):
    """how noisy it rings: the power spectrum's geometric over its arithmetic mean from lo to hi Hz, the median over
    frames from a to b s (1 for white noise, near 0 for a few bare tones)"""
    seg = x[int(a * FS):int(b * FS)]
    band = (np.fft.rfftfreq(n, 1 / FS) >= lo) & (np.fft.rfftfreq(n, 1 / FS) < hi)
    vals = []
    for i in range(0, len(seg) - n, n // 2):
        p = np.abs(np.fft.rfft(seg[i:i + n] * np.hanning(n)))[band]**2 + 1e-30
        vals.append(np.exp(np.mean(np.log(p))) / np.mean(p))
    return float(np.median(vals))


def levels(x, piece=None):
    """what err compares: the octave bands' levels by window, and the ring's flatness"""
    oct_ = [octave(x, f) for f in BANDS + TOP.get(piece, ())]
    return (np.array([[10 * np.log10(np.mean(o[int(a * FS):int(b * FS)]**2) + 1e-20) for o in oct_] for a, b in QUICK.get(piece, WINDOWS)]),
            flatness(x))


def heard(piece, backend='cpu', grid=None, rate=None):
    """the piece's levels, the mean over its strokes (dB; the flatness's logs)"""
    n = STROKES.get(piece, 1)
    vels = [0.7 + 0.001 * (i - n // 2) for i in range(n)]
    with ThreadPoolExecutor(8 if backend == 'cpu' else 1) as ex:
        got = list(ex.map(lambda v: levels(render(piece, backend, grid, rate, vel=v)[0], piece), vels))
    return np.mean([L for L, _ in got], 0), float(np.exp(np.mean([np.log(f + 1e-12) for _, f in got])))


def cost(piece, grid):
    """seconds on one thread for two seconds of its ring, without the session's set-up (the best of 3)"""
    t = lambda s: min(render(piece, 'cpu', grid, seconds=s)[1] for _ in range(3))
    return t(2.2) - t(0.2)


def err(got, ref):
    """dB: the octave bands' RMS difference, and how much more tonal it rings than ref (none if as noisy or more)"""
    L, flat = got
    low = ref[0][0].max() - FLOOR
    d = np.clip(np.maximum(L, low) - np.maximum(ref[0], low), -CAP, CAP)
    tone = float(np.clip(10 * np.log10((ref[1] + 1e-12) / (flat + 1e-12)), 0, CAP))
    if ref[0][-1].max() < low or len(ref[0]) > len(WINDOWS):
        tone = 0.0   # (it has rung out before then)
    return float(np.sqrt(np.mean(d**2) + tone**2))


OUT = ROOT / 'src' / 'app' / 'quality.js'


def main(only):
    out = {'pieces': {}, 'rates': {}}
    if only:   # the rest of the table as it is
        t = OUT.read_text(encoding='utf-8')
        out = json.loads(t[t.index('= ') + 2:t.rindex(';')])
    for piece, plan in PLANS.items():
        if only and piece not in only:
            continue
        ref = heard(piece)   # offline: the fine grid
        opts, base = [], None
        for backend in ('cpu', 'gpu'):
            for G in plan[backend]:
                t = cost(piece, G) if backend == 'cpu' else None
                o = {'backend': backend, 'G': G, 'err': round(err(heard(piece, backend, G), ref), 2)}
                if G == DEFAULT[backend].get(piece):
                    o['def'] = True
                    if backend == 'cpu':
                        base = t
                opts.append((o, t))
                print(piece, o, flush=True)
        for o, t in opts:
            if o['backend'] == 'cpu':
                o['cost'] = PAGE_COST.get(piece, {}).get(o['G'], round(t / base, 2))
        out['pieces'][piece] = [o for o, _ in opts]
    for piece in RATE_PIECES:
        if only and piece not in only:
            continue
        ref = heard(piece)   # at 48 kHz, on its own grid
        out['rates'][piece] = {}
        for r in RATES:
            out['rates'][piece][str(r)] = round(err(heard(piece, rate=r), ref), 2)
        print(piece, out['rates'][piece], flush=True)
    js = ('// Generated by test/reference/make_quality.py: what each option for a piece sounds like against the reference\n'
          '// (the offline renders\' fine grids at 48 kHz), for Auto\'s solver (src/app/solver.js). Regenerate after changing\n'
          '// an instrument\'s physics or defaults. err: dB, the RMS of its octave bands\' differences with how much more\n'
          '// tonal it rings (a whistle where a wash should be); cost: CPU time against\n'
          '// the piece\'s default CPU option; def: each backend\'s default; rates: the error a lower simulation rate adds,\n'
          '// by piece.\n'
          f'export const QUALITY = {json.dumps(out, indent=1)};\n')
    OUT.write_text(js, encoding='utf-8')


if __name__ == '__main__':
    main(set(sys.argv[1:]))
