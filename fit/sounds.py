"""Sounds for a fit: reading recordings and clips, and cutting one stroke out the same way every time."""
from pathlib import Path

import numpy as np

from .flac import flac, wav

FS = 48000


def read(path: str | Path) -> np.ndarray:
    """A FLAC or WAV file as one channel at 48 kHz (the mean of its channels)."""
    data = Path(path).read_bytes()
    x, rate = flac(data) if data[:4] == b'fLaC' else wav(data)
    return resample(x.mean(1), rate)

def resample(x: np.ndarray, rate: float) -> np.ndarray:
    if rate == FS or not len(x):
        return x
    n = int(round(len(x) * FS / rate))
    X = np.fft.rfft(x)
    Y = np.zeros(n // 2 + 1, complex)
    m = min(len(X), len(Y))
    Y[:m] = X[:m]
    return np.fft.irfft(Y, n) * n / len(x)


def onset(x: np.ndarray) -> int:
    """The sample a stroke starts at: 1 ms before it first reaches a twentieth of its peak. Two strokes are lined up by
    this, on the blow itself, so a quiet lead-in or a slow swell doesn't move them against each other."""
    a = np.abs(x)
    return max(0, int(np.argmax(a > 0.05 * a.max())) - FS // 1000)


def cut(x: np.ndarray, seconds: float = 2.0) -> np.ndarray:
    """One stroke from its onset, `seconds` long (silence after a shorter one), its last 50 ms faded out."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or not np.abs(x).max(initial=0) > 0:
        raise ValueError('a silent or broken sound')
    n = int(seconds * FS)
    x = x[onset(x):][:n]
    fade = min(len(x), FS // 20)
    x = np.r_[x, np.zeros(n - len(x))]
    if fade:
        x[n - FS // 20:] *= np.linspace(1, 0, FS // 20)
    return x


def ear(f: np.ndarray) -> np.ndarray:
    """How strongly the ear hears a frequency (A-weighting), as a gain: 1 at 1 kHz."""
    q = np.maximum(f, 1.0) ** 2
    return 1.2589 * 12194**2 * q**2 / ((q + 20.6**2) * np.sqrt((q + 107.7**2) * (q + 737.9**2)) * (q + 12194**2))
