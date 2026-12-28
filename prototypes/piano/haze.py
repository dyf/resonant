"""The haze between the tones: what is there without the lines (the middle of the bins, not their sum), and only where the
recording's haze stands above its own background noise."""
import functools

import numpy as np

import measure as M

BANDS = ((40, 100), (100, 220), (300, 480), (570, 1000), (1000, 2000), (2000, 4000), (4000, 8000))
TIMES = ((0, .1), (.1, .3), (.3, .8))
N = 1 << 15
Q = np.fft.rfftfreq(N, 1 / 48000)


def density(z, keep):
    """dB a hertz in each band, by the middle bin (a haze's mean is 1/ln 2 of its median)"""
    S = (np.abs(np.fft.rfft(z * np.hanning(len(z))[:, None], N, axis=0))**2).sum(1) / len(z)
    out = []
    for lo, hi in BANDS:
        m = (Q >= lo) & (Q < hi)
        k = m & keep
        out.append(10 * np.log10(np.median(S[k]) / np.log(2) + 1e-16) if k.sum() > .25 * m.sum() else np.nan)
    return np.array(out)


def far(f0, B):
    n = np.arange(1, 60)
    return np.min(np.abs(Q[:, None] - (n * f0 * np.sqrt(1 + B * n * n))[None]), 1) > 40


@functools.cache
def floor():
    """the recording's background: the end of the shortest notes, by length of the stretch"""
    out = []
    for a, b in TIMES:
        n = int((b - a) * 48000)
        d = [density(M.take(t)[-k * 24000 - n:][:n], np.ones(len(Q), bool)) for t in ('F#7v16', 'C7v16', 'C7v4', 'F#7v4') for k in (1, 2, 3)]
        out.append(np.median(d, 0))
    return np.concatenate(out)


def haze(x, f0, B):
    """against the first 0.3 s; x from the onset"""
    k = far(f0, B)
    return np.concatenate([density(x[int(a * 48000):int(b * 48000)], k) for a, b in TIMES]) - loud(x)


def loud(x):
    return 10 * np.log10(np.mean(x[:14400]**2) + 1e-20)


def off(got, real, real_loud):
    """rms dB; where the recording has only its background, just what stands above that counts"""
    f = floor() + 3 - real_loud
    d = np.where(real > f, got - real, np.maximum(0, got - f))
    return float(np.sqrt(np.nanmean(np.clip(d, -25, 25)**2)))
