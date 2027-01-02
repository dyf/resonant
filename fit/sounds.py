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


def background(x: np.ndarray, seconds: float = 2.0) -> np.ndarray | None:
    """What a recording holds when its stroke is over (the room, the recorder, other drums still ringing), `seconds` of it,
    against the stroke's first 0.3 s at 1: its quietest quarter second, laid over itself at random. None if the stroke has
    not died away by then."""
    n = FS // 4
    y = np.asarray(x, float)[onset(x):]
    strong = np.sqrt(np.mean(y[:int(.3 * FS)]**2))
    parts = [y[a:a + n] for a in range(FS // 2, len(y) - n - FS // 20, n // 2)]
    parts = [p for p in parts if np.abs(p[::50]).max() > 0]   # (not a file's empty end)
    if not parts:
        return None
    quiet = min(parts, key=lambda p: np.mean(p**2)) / strong
    if np.sqrt(np.mean(quiet**2)) > 10**(-30 / 20):
        return None
    rng, w, m = np.random.default_rng(11), np.sqrt(np.hanning(n)), int(seconds * FS)
    out = np.zeros(m + 2 * n)
    for a in range(0, m + n, n // 2):
        out[a:a + n] += np.roll(quiet, int(rng.integers(n))) * w * rng.choice((-1, 1))
    return out[n:n + m]


def in_room(x: np.ndarray, room: tuple[tuple[float, float, float], ...]) -> np.ndarray:
    """A dry sound as a room's microphone has it: with the room's tail. room: (Hz, the tail's energy over the sound's own in
    dB, its 60 dB time in s), lowest first; straight lines between, and nothing of it an octave under the first."""
    if not room:
        return x
    hz, db, t60 = np.array(room).T
    n, m = 1 << int(np.ceil(np.log2(2 * len(x)))), len(x)
    noise = np.fft.rfft(np.random.default_rng(5).standard_normal(m), n)
    f = np.log2(np.maximum(np.fft.rfftfreq(n, 1 / FS), 1))
    at, t, tail = np.log2(hz), np.arange(m) / FS, np.zeros(m)
    for i, T in enumerate(t60):   # (each of them over its share of the pitches: one where it is, none at the next)
        share = np.interp(f, [at[i - 1] if i else at[0] - 1, at[i], at[i + 1] if i + 1 < len(at) else at[i] + 9], [0, 1, 0 if i + 1 < len(at) else 1])
        h = np.fft.irfft(noise * share, n)[:m] * 10**(-3 * t / T)
        tail += h * 10**(db[i] / 20) / np.sqrt(np.sum(h**2) / np.maximum(np.mean(share**2), 1e-12))
    return x + np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(tail, n), n)[:m]


def ear(f: np.ndarray) -> np.ndarray:
    """How strongly the ear hears a frequency (A-weighting), as a gain: 1 at 1 kHz."""
    q = np.maximum(f, 1.0) ** 2
    return 1.2589 * 12194**2 * q**2 / ((q + 20.6**2) * np.sqrt((q + 107.7**2) * (q + 737.9**2)) * (q + 12194**2))
