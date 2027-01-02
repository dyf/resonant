"""The strings of the piano's 88 keys, worked out from its recordings: runtime/src/piano_wires.inc.

    uv run python -m fit.piano_wires            # write it again from what was measured (piano_keys.json)
    uv run python -m fit.piano_wires measure    # measure the recordings again first: `python -m fit fetch wires` gets them
    uv run python -m fit.piano_wires tune [values.json]   # tune the strings again, for the engine's piano or a fit's: build after it,
                                                          # and again until it says that little is left

One note in three was recorded. Each gives its pitch, and how far its overtones are stretched (B), which a string's
length, core and pull decide between them; a wire maker's table and the usual pulls give the rest, and a smooth line the
keys between.

The soundboard gives, and pulls each note a few cents from its strings' own pitch. So they are tuned as a tuner does it, by what
sounds (piano_tuning.json: cents, a key each).
"""
import json
import sys
from pathlib import Path

import numpy as np

from . import recordings
from .sounds import FS, onset

HERE = Path(__file__).parent
MEASURED = HERE / 'piano_keys.json'
TUNING = HERE / 'piano_tuning.json'
INC = HERE.parent / 'runtime' / 'src' / 'piano_wires.inc'
NAMES = {f'{p}{o}': 21 + 3 * i for i, (o, p) in enumerate([(0, 'A'), *((o, p) for o in range(1, 8) for p in ('C', 'D#', 'F#', 'A')), (8, 'C')])}   # their MIDI notes
RECORDINGS = [f'piano-{n}-v10' for n in NAMES]
STEEL, YOUNG = 7850.0, 2.02e11   # piano wire: kg/m3, Pa
WOUND = 26                       # keys up to here have copper round a steel core


def stretch(x: np.ndarray, midi: int) -> tuple[float, float]:
    """a note's pitch (Hz) and B from its overtones, each looked for where the last ones say it is"""
    hz, n = 440 * 2**((midi - 69) / 12), 1 << 16
    s = x[FS // 20:][:n]
    p = np.abs(np.fft.rfft(np.r_[s, np.zeros(n - len(s))] * np.hanning(n), 4 * n))
    df = FS / 4 / n

    def stands(B):   # how far the spectrum stands out where such a string's overtones would lie
        k = np.arange(1, min(40, int(15000 / hz)) + 1)
        f = k * hz * np.sqrt(1 + B * k * k)
        i = (f[f < 15000] / df).astype(int)
        w = np.maximum(3, (.004 * i).astype(int))
        return np.mean([np.log(p[a - b:a + b + 1].max() + 1e-6) - np.log(np.median(p[max(0, a - 12 * b):a + 12 * b]) + 1e-6) for a, b in zip(i, w)])
    B = max(np.geomspace(3e-5, 3e-2, 40), key=stands)
    for r in (.012, .006, .004):
        K, G = [], []
        for k in range(1, 41):
            g = k * hz * np.sqrt(1 + B * k * k)
            if g > 15000:
                break
            i = int(g / df)
            w = max(4, int(r * i))
            j = i - w + int(np.argmax(p[i - w:i + w + 1]))
            a, b, c = np.log(p[j - 1:j + 2] + 1e-9)
            if np.log(p[j] / (np.median(p[max(0, i - 8 * w):i + 8 * w]) + 1e-9) + 1e-9) > 2.5:
                K.append(k)
                G.append((j + .5 * (a - c) / (a - 2 * b + c)) * df)
        if len(K) < 2:
            break
        k, g = np.array(K), np.array(G)
        c = np.polyfit(k**2, (g / k)**2, 1, w=1 / k)
        hz, B = float(np.sqrt(max(c[1], 1))), float(max(c[0] / c[1], 1e-6))
    return hz, float(B)


def measure() -> dict:
    out = {}
    for (name, midi), r in zip(NAMES.items(), RECORDINGS):
        x = recordings.load(r)[:8 * FS]
        hz, B = stretch(x[onset(x):], midi)
        out[name] = {'midi': midi, 'hz': round(hz, 4), 'B': float(f'{B:.5g}')}
    return out


def strings(measured: dict, key: int) -> tuple[int, float, float, float, float]:
    """a key's strings: how many, their pitch, length, core and weight"""
    k = np.array([r['midi'] - 20 for r in measured.values()])
    B = np.array([r['B'] for r in measured.values()])
    cents = np.array([1200 * np.log2(r['hz'] / 440) - 100 * (r['midi'] - 69) for r in measured.values()])
    good = k < 80   # above, too few overtones to tell
    hz = 440 * 2**((key - 49) / 12) * 2**(np.interp(key, k[good], cents[good]) / 1200)   # as this piano was tuned
    count = 1 if key <= 9 else 2 if key <= 18 else 3
    if key > WOUND:   # plain wire: its length from its stretch
        m = (k > WOUND) & good
        b = np.exp(np.polyval(np.polyfit(k[m], np.log(B[m]), 2), key))
        d = np.interp(key, [27, 40, 52, 64, 76, 88], [1.10, 1.0, 0.95, 0.9, 0.85, 0.775]) * 1e-3
        return count, hz, (np.pi**2 * YOUNG * d * d / (64 * STEEL * b * hz**2))**.25, d, STEEL * np.pi / 4 * d * d
    m = k <= WOUND    # wound: its core from its stretch
    b = np.exp(np.polyval(np.polyfit(k[m], np.log(B[m]), 3), key))
    L, T = np.interp(key, [1, 13, WOUND], [1.50, 1.38, 1.15]), np.interp(key, [1, WOUND], [1250, 850])
    return count, hz, L, (64 * b * T * L * L / (np.pi**3 * YOUNG))**.25, T / (2 * L * hz)**2


def off(x: np.ndarray, hz: float, B: float) -> float:
    """how many cents a note sounds from where such a string's tones would lie: its first four, by how strong each is"""
    n = 1 << 16
    z = x[FS // 20:][:n]
    p = np.abs(np.fft.rfft(np.concatenate([z, np.zeros((n - len(z), 2))]) * np.hanning(n)[:, None], 4 * n, axis=0))
    p, df, cents, weight = np.sqrt((p**2).sum(1)), FS / 4 / n, [], []
    for k in range(1, 5):
        f = k * hz * np.sqrt(1 + B * k * k)
        if f > 9000:
            break
        lo, hi = (int(f * 2**(c / 1200) / df) for c in (-40, 40))
        j = lo + int(np.argmax(p[lo:hi + 1]))
        a, b, c = np.log(p[j - 1:j + 2] + 1e-12)
        cents.append(1200 * np.log2((j + .5 * (a - c) / (a - 2 * b + c + 1e-12)) * df / f))
        weight.append(p[j])
    return float(np.average(cents, weights=weight))


def tune(values: dict[str, float] | None = None) -> float:
    """move each string by what its note is off now; the most that one was (cents)"""
    from concurrent.futures import ThreadPoolExecutor

    from .all import FITS
    from .fits import Stroke
    fit, measured, was = FITS['piano'], json.loads(MEASURED.read_text(encoding='utf-8')), json.loads(TUNING.read_text(encoding='utf-8'))

    def one(key):
        _, hz, L, d, mu = strings(measured, key)
        x = fit.play(Stroke('', (), .5, note=key + 20), values, 1.5, both=True)
        return off(x[onset(x.mean(1)):], hz, np.pi**3 * YOUNG * d**4 / (64 * mu * (2 * L * hz)**2 * L**2))
    with ThreadPoolExecutor() as ex:
        now = list(ex.map(one, range(1, 89)))
    TUNING.write_text(json.dumps([round(float(np.clip(a - b, -30, 30)), 2) for a, b in zip(was, now)]) + '\n', encoding='utf-8', newline='\n')
    return max(abs(c) for c in now)


def table(measured: dict, tuning: list[float]) -> str:
    out = ['// Generated by fit/piano_wires.py from what the recordings measure of each key (fit/piano_keys.json): do not edit.',
           '// A key\'s strings: how many, their pitch (Hz; as tuned: fit/piano_tuning.json), sounding length (m), steel core (m), weight (kg/m); how the tuner left the',
           '// second and third against the first; behind the bridge (keys 30 up): the length there (m), and how its three lie (both by',
           '// chance, in standard deviations: this piano\'s, the same each time)']
    r = np.random.default_rng(3)
    r.normal(0, 1, 88)   # (as the values were fitted)
    for key in range(1, 89):
        count, hz, L, d, mu = strings(measured, key)
        a, b = np.random.default_rng(100 * key).normal(0, 1, 2)
        back, o = 0.0, (0, 0, 0)
        if key >= 30:    # 20 cm in the tenor, to 4 at the top
            back = 0.20 * (0.04 / 0.20)**((key - 30) / 58) * (1 + r.uniform(-.12, .12))
            o = [r.normal(0, 1.0) for _ in range(3)]
        hz *= 2**(tuning[key - 1] / 1200)
        out.append(f'{{{count}, {hz:.4f}, {L:.5f}, {d:.4e}, {mu:.5e}, {{{a:.3f}, {b:.3f}}}, {back:.4f}, {{{o[0]:.3f}, {o[1]:.3f}, {o[2]:.3f}}}}},')
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    if sys.argv[1:] == ['measure']:
        MEASURED.write_text('{\n' + ',\n'.join(f'  {json.dumps(n)}: {json.dumps(r)}' for n, r in measure().items()) + '\n}\n', encoding='utf-8', newline='\n')
    if sys.argv[1:2] == ['tune']:
        print(f'the most a note was off: {tune(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["values"] if sys.argv[2:] else None):.1f} cents')
    INC.write_text(table(json.loads(MEASURED.read_text(encoding='utf-8')), json.loads(TUNING.read_text(encoding='utf-8'))), encoding='utf-8', newline='\n')
