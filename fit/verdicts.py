"""The loss against a listener: 54 pairs of clips, each with the one that was said to sound more like the recording. Run it
(`python -m fit verdicts`) on any change to loss.py.

The clips are renders by earlier versions of the instruments, kept out of the repository as the recordings are
(recordings/verdicts/<name>.wav). A clip holds its stroke several times; only the first is compared. The weights of
loss.py were chosen on these same verdicts, so they say it can agree with a listener, not that it will on new sounds.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import recordings
from .loss import BALANCE, CYMBAL, DRUM, HEARD, PASS, Target, weights
from .sounds import FS, background, cut, read

_SNARE = ((8, 3), (8, 6), (12, 3), (12, 6), (13, 3), (13, 6), (13, 12), (13, 8))
# instrument: (lowest pitch, weight of lone tones, the recording and another take, [(closer, further)])
VERDICTS = {
    'open hi-hat': (200, CYMBAL, ('naked-hat-open-oh-v3', 'naked-hat-open-oh-v2'), [
        ('open-OURS-new', 'physics-OURS'), ('open-OURS-new', 'P1'), ('open-OURS-new', 'P2'), ('metal-OURS', 'splash2-OURS'),
        ('splash2-OURS', 'splash-OURS'), ('metal-OURS', 'splash-OURS'), ('splash-OURS', 'fade-OURS'), ('splash-OURS', 'steady-OURS'),
        ('splash-OURS', 'physics-OURS'), ('metal-OURS', 'fade-OURS'), ('metal-OURS', 'physics-OURS'), ('metal-OURS', 'P1'),
        ('metal-OURS', 'J2'), ('metal-OURS', 'hat8-open-OURS'), ('refit-open-OURS', 'hat8-open-OURS'), ('L2', 'L4'), ('L2', 'J2'),
        ('refit-open-OURS', 'physics-OURS'), ('refit-open-OURS', 'fade-OURS'), ('hihat-open-alone-OURS', 'hihat-t4-open-OURS'),
        ('hihat-dish-OURS', 'hihat-pitch-c-OURS'), ('hihat-dish-OURS', 'hihat-t4-open-OURS'),
        *(('hihat-air-OURS', c) for c in ('hihat-pitch-c-OURS', 'hihat-t4-open-OURS'))]),
    'crash': (200, CYMBAL, ('crash-2', 'crash-1'), [('CRASH-OURS-14', 'CRASH-OURS-13'), ('crash2-OURS', 'crash-FITTED'), ('crash3-OURS', 'crash-FITTED'),
        ('crash-splashy-OURS', 'crash-metallic-OURS')]),
    'ride': (200, CYMBAL, ('ride-2', 'ride-3'), [('ride6-OURS', 'ride4-OURS'), ('RIDE-OURS-APPROVED-15', 'RIDE-OURS-NEW-ENGINE')]),
    'high tom': (50, DRUM, ('high-tom-16', 'high-tom-15'), [('hightom2-OURS', 'hightom-OURS'), ('hightom8-OURS', 'hightom-OURS'), ('hightom8-OURS', 'hightom2-OURS')]),
    'low tom': (40, DRUM, ('low-tom-16', 'low-tom-14'), [('lowtom2-OURS', 'lowtom-OURS'), ('lowtom8-OURS', 'lowtom-OURS'), ('lowtom8-OURS', 'lowtom2-OURS'), ('lowtom8-OURS', 'lowtom4-OURS')]),
    'snare': (100, DRUM, ('snare-36', 'snare-34'), [(f'snareon{a}-OURS', f'snareon{b}-OURS') for a, b in _SNARE]),
    'snare, soft': (100, DRUM, ('snare-12', 'snare-10'), [(f'snareon{a}-soft-OURS', f'snareon{b}-soft-OURS') for a, b in _SNARE]),
    'kick': (30, DRUM, ('naked-kick-in-v5', 'naked-kick-in-v4'), [('kick2-OURS', 'kick-FITTED')]),
}
# what a listener said was wrong with a clip, or not: loss.PASS has to say so too
SAID = {
    'open hi-hat': {
        'hihat-t4-open-OURS': {'shimmer': True, 'chord': True, 'pitch': True, 'tuned': True}, 'hihat-open-alone-OURS': {'shimmer': False, 'pitch': True, 'ring': False, 'tuned': True},
        'hihat-open-3-OURS': {'shimmer': False, 'pitch': True},   # (these two at one pitch, both of them high)
        'hihat-pitch-c-OURS': {'ring': True, 'tones': True},
        'hihat-dish-OURS': {'shimmer': False, 'pitch': False, 'ring': False, 'tones': False, 'tuned': False, 'top': False},   # (the one that sounded good)
        'hihat-air-OURS': {'shimmer': False, 'pitch': True, 'ring': False}},   # (good enough, its pitch still off)
    # (the crash as a march plays it, at 0.8: too metallic; and the one fitted after that, which sounded good)
    'crash': {'crash-metallic-OURS': {'shimmer': True, 'centre': True, 'pitch': True},
        'crash-splashy-OURS': {'shimmer': False, 'centre': False, 'pitch': False, 'tones': False, 'top': False, 'hit': False}},
    # (the first was called good; the tone under the shimmer too low in the next two, offline and live, and the last two, a refit, still
    # flat: the loudest of those two's tones had gone up and their notes down. The pitch of the next refit was better, its shimmer too loud)
    'ride': {'RIDE-OURS-APPROVED-15': {'centre': False, 'tones': False, 'tuned': False, 'top': False}, 'ride-low-offline-OURS': {'centre': True}, 'ride-low-live-OURS': {'centre': True},
        'ride-flat-offline-OURS': {'tuned': True}, 'ride-flat-live-OURS': {'tuned': True},
        'ride-bright-offline-OURS': {'tuned': False, 'top': True}, 'ride-bright-live-OURS': {'tuned': False, 'top': True}}}
# as many as loss.py had right when it was made (splash-OURS over splash2-OURS is one it has the wrong way round since `pitch`:
# the listener liked splash2's splash better, and said its main tone wasn't right)
AGREES = 51


def folder():
    return recordings.folder() / 'verdicts'


def clips(what: str) -> list[str]:
    return list(dict.fromkeys(c for pair in VERDICTS[what][3] for c in pair))


def first(name: str) -> np.ndarray:
    """a clip's first stroke, up to where it is played again"""
    x = read(folder() / f'{name}.wav')
    a = np.abs(x)
    x = x[max(0, int(np.argmax(a > .15 * a.max())) - 480):]
    m, n = int(.1 * FS), 1 << 19
    z, q = x[:n // 2], x[:m]
    c = np.fft.irfft(np.fft.rfft(z, n) * np.conj(np.fft.rfft(q, n)), n)[:len(z) - m]
    r = c / np.sqrt(np.maximum(np.convolve(z**2, np.ones(m))[m - 1:][:len(c)], 1e-9) * np.sum(q**2))
    r[:int(.3 * FS)] = 0
    return x[:int(np.argmax(r)) - int(.2 * FS)] if r.max() > .98 else x


def said(what: str) -> dict[str, dict[str, bool]]:
    """of the clips in SAID, what PASS finds wrong with each"""
    low, lone, takes, _ = VERDICTS[what]
    t = Target([recordings.load(r) for r in takes], low=low, lone=lone, background=background(recordings.load(takes[0])))
    return {c: {k: t.terms(first(c))[k] > PASS[k] for k in of} for c, of in SAID[what].items()}


def _score(what: str) -> dict[str, float]:
    low, lone, takes, _ = VERDICTS[what]
    X = {c: cut(first(c))[:len(first(c))] for c in clips(what)}
    n = min(int(HEARD * FS), *(len(x) for x in X.values()))   # all of them as long as the shortest
    end = np.r_[np.ones(n - 2400), np.linspace(1, 0, 2400)]
    t = Target([cut(recordings.load(r))[:n] * end for r in takes], low=low, heard=n / FS, weights=weights(BALANCE if lone == DRUM else 1.0), lone=lone, background=background(recordings.load(takes[0])))
    return {c: t(x[:n] * end) for c, x in X.items()}


def missing() -> list[str]:
    return [c for w in VERDICTS for c in (*clips(w), *SAID.get(w, ())) if not (folder() / f'{c}.wav').exists()] + [t for v in VERDICTS.values() for t in v[2] if not recordings.path(t).exists()]


def agreement() -> tuple[int, int, dict[str, tuple[int, int, list[str]]]]:
    """(agreed, all, each instrument's: agreed, all, those it has the wrong way round)"""
    with ProcessPoolExecutor(min(len(VERDICTS), max(1, (os.cpu_count() or 2) - 1))) as ex:
        scores = dict(zip(VERDICTS, ex.map(_score, VERDICTS)))
    out = {}
    for w, (*_, pairs) in VERDICTS.items():
        wrong = [f'{a} ({scores[w][a]:.2f}) over {b} ({scores[w][b]:.2f})' for a, b in pairs if scores[w][a] >= scores[w][b]]
        out[w] = len(pairs) - len(wrong), len(pairs), wrong
    return sum(o[0] for o in out.values()), sum(o[1] for o in out.values()), out


def main() -> int:
    if gone := missing():
        print(f'{len(gone)} clips are not in {folder()}: {", ".join(gone[:6])}{" ..." if len(gone) > 6 else ""}')
        return 2
    ok, n, by = agreement()
    for w, (a, b, wrong) in by.items():
        print(f'{w}: {a} of {b}' + ''.join(f'\n    the listener preferred {x}' for x in wrong))
    print(f'{ok} of {n} (was {AGREES})')
    return 0 if ok >= AGREES else 1
