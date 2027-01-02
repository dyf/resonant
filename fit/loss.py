"""How far a simulated stroke is from a recorded one, as a listener would say it.

    target = Target([recorded, another_take], low=200)
    target(sound)          # one number, lower is closer; another real take of an open hi-hat is about 0.9
    target.terms(sound)    # its parts

The parts, each in units of how far two real strokes of one open hi-hat are apart (UNITS):

    picture   the whole spectrogram, four window lengths at once (5 to 340 ms), dB, the louder parts more
    balance   each third octave's level through six stretches of time, the overall level left out
    tones     in each third octave, how far single tones stand out of the rest
    motion    how fast each third octave's level wavers (a shimmer, a flutter, a beat)
    steady    whether the tones stay where they are from one moment to a later one
    main      the tones that carry the sound's body: how many octaves they'd have to move
    lone      the strongest tones out of place, by loudness: a hum, a whine, a ping the others average away
    placed    how loud each quarter tone is, at four times: a tone at the wrong pitch, or one that rings on
    wash      how much less noisy than either take it rings on from 1 to 6 kHz, in doublings: a few bare tones, not a splash
    shimmer   how many times faster or slower each part of the top (1.5 to 6, 12 and 18 kHz) rings away than in either take, in doublings
    chord     how much less its tones from 250 Hz to 5 kHz lie at the recording's own pitches than another take's do
    pitch     how many semitones its loudest tones from 700 Hz to 2 kHz, where the ear finds a cymbal's pitch, lie from either
              take's, past what two takes differ by
    centre    how many semitones the middle of what rings on, from 600 Hz to 5 kHz as the ear weighs it, lies from the recording's
    tuned     how many semitones all its tones from 250 Hz to 2 kHz, moved together, would have to go to lie best on the recording's
    ring      how much louder single tones ring on than either take's, in 3 dB: the low ones against all of it and against the
              shimmer, and the loudest one, a whistle
    top       how much louder or quieter all of it over 5 kHz is than in either take, against the rest from 250 Hz up, in 3 dB,
              from 0.1 s on
    hit       how much louder all of it over 8 kHz is than in either take as the stick lands, in the first 0.1 s, in 3 dB
    fade      how many times faster or slower the whole of it dies away, in doublings, at first and then on

It is tested on what a listener said of 54 pairs of clips (verdicts.py): a change that seems plausible can undo that.
What those showed:
  - The units are the same for every instrument. Units from each instrument's own two takes make a term that two takes
    happen to agree on swamp the rest: the snare's verdicts then come out nearly all wrong.
  - `lone` counts 0.3 for cymbals and 1 for drums (DRUM): a drum has few tones, and a wrong one is what is heard.
  - `fade` counts for strings alone (RING). They drop quickly, then ring on, and without it a fit made of that one fade
    twice too fast. The more it counts for a snare, over in a tenth of a second, the fewer verdicts agree.
  - `wash` counts for cymbals alone (WASH). Without it a ride that rang as bare tones on the page's live grid scored no worse.
  - `shimmer` counts for cymbals alone (SHIMMER), and `main` for more (MAIN). Without them an open hi-hat whose top died twice
    too fast scored better than one whose top rang on as the real one's does: fit after fit came out dull.
  - `chord` counts for cymbals alone (CHORD). `main` weighs where the tones lie on average: an open hi-hat's lay 1.6 semitones
    high from 800 Hz to 2 kHz, with one too low beside them, and it was content. A listener was not.
  - `pitch` counts for cymbals alone (PITCH). `chord` counts every tone alike: one open hi-hat came out well nearer by it than
    another, and a listener heard one pitch, too high in both. The loudest tone of both was at 1500 Hz, the recording's at 1370.
  - `centre` counts for cymbals alone (CENTRE). `pitch` stops at 2 kHz, and a ride's ring is loudest at 2200 to 2400: one whose
    loudest tones lay at 800 to 1600 passed by it, and a listener heard the tone under its shimmer as too low. It was 1.5
    semitones low by this, and 4 on the page's live grid; the ride and the crash that were approved are within 0.4, the two
    crashes that were not 1.7 and 2 low.
  - `tuned` counts for cymbals alone (TUNED). `centre` is an average: a ride's search met it with louder high tones while its notes
    went flat, 320 and 430 Hz where the recording has 383 and 461, and a listener heard it as still flat. `chord` sees only how
    well they match, not which way or how far they are off: once half a tone away, further costs nothing more.
  - `ring` counts for cymbals alone (RINGING). A fit put its tones at the right pitch by letting them ring 8 dB over what the
    recording's do, one at 8 kHz with them, and a listener heard a loud ring and little shimmer. `tones` says how bare the tones are, not how loud.
  - `top` counts for cymbals alone (TOP_LOUD). `shimmer` says how fast the top dies away, not how loud it is: a ride with its notes in
    tune at last had a shimmer 5 dB too loud, and a listener heard that. It is heard both ways: hi-hats that weren't shimmery
    enough are 3 and 4 dB short of it.
  - `hit` counts for cymbals alone (HIT). `top` listens from 0.1 s on: a search for a crash's ring met it with a stick so hard that
    each stroke began with 11 dB too much over 8 kHz, a click. The hi-hats, the ride and the crash that were approved are within 1.5 dB.
    Only too bright counts: of two rides, the one the listener liked better had 6 dB too little.
  - `placed` counts for drums and cymbals (PLACED). `main` is where the tones lie on average, up to 3 kHz: a hi-hat whose
    tones were half an octave low, and a snare whose note died at once, did well by it. Strings and the piano are judged
    without it, as they were fitted.
  - Between a string's tones there is only the recorder's noise: how far they stand over that isn't heard (CLEAR).
"""
import numpy as np

from .sounds import FS, cut, ear

SECONDS, HEARD = 2.0, 1.4   # a stroke as cut, and how much of it is compared (s)
N = int(SECONDS * FS)
SILENCE = -62.0             # dB under a stroke's own level: laid under every sound, so nothing is compared below it
EDGES = np.array([0, .003, .006, .012, .025, .05, .1, .15, .2, .3, .4, .55, .7, .9, 1.15, 1.4, 1.7])
STRETCHES = ((.03, .25), (.25, .7), (.7, 1.4))
RATES = ((3, 10), (10, 30), (30, 80), (80, 200))
SPANS = ((0, .01, .3), (.01, .05, 1.), (.05, .15, 1.), (.15, .3, 1.), (.3, .6, 1.), (.6, 1., .6))   # from, to, weight
WINDOWS = (256, 1024, 4096, 16384)
NAMES = ('picture', 'balance', 'tones', 'motion', 'steady', 'main', 'lone', 'placed', 'wash', 'shimmer', 'chord', 'pitch', 'centre', 'tuned', 'ring', 'top', 'hit', 'fade')
WEIGHTS = np.array([1, 2, 1, 1, 1, 2]) / 8
BALANCE = 2.0   # how much more `balance` counts for a drum: a kick fitted without lost its click for the rest
CLEAR = 25.0   # dB: a tone this far over the rest of its third octave is on its own; past it only the rest's quiet counts, a recorder's noise
UNITS = np.array([5.3, 10.72, 1.83, 0.17, 0.0165, 0.17, 0.33, 0.29, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 1.0])   # the six, `lone`, `placed`, `wash`, `shimmer`, `chord`, `pitch`, `centre`, `tuned`, `ring`, `top`, `hit` and `fade`
CYMBAL, DRUM = 0.3, 1.0     # how much `lone` counts
PLACED = 1.0                # how much `placed` counts for a drum or a cymbal
WASH = 0.5                  # how much `wash` counts for a cymbal
SHIMMER = 3.0               # how much `shimmer` counts for a cymbal
CHORD = 3.0                 # how much `chord` counts for a cymbal
PITCH = 2.0                 # how much `pitch` counts for a cymbal
CENTRE = 0.2                # how much `centre` counts for a cymbal (at 0.3 a verdict on a hi-hat is lost); past PASS a search counts it besides
TUNED = 0.5                 # how much `tuned` counts for a cymbal
RINGING = 2.0               # how much `ring` counts for a cymbal
TOP_LOUD = 0.3              # how much `top` counts for a cymbal (at 0.5 a verdict on a ride is lost); past PASS a search counts it besides
HIT = 0.3                   # how much `hit` counts for a cymbal; past PASS a search counts it besides
MAIN = 0.5                  # how much more `main` counts for a cymbal
RING = 2.0                  # how much `fade` counts for a string


# a cymbal past these is heard as wrong, whatever its score: its top dies too soon or rings too long, its tone is off, it rings
# as bare tones. (The physical hi-hat a listener called close enough has a shimmer of 0.08, a main of 0.77 and a chord of 0.44; one
# with a chord of 0.56 was heard as a little high, and so was one of 0.40: their pitch is 1.2 and 1.0. The first was
# said to sound good and has a ring of 0.75; one of 1.95 was heard to ring too loud. Its tones were 5.7 too bare; those that were
# approved are under 3.5. A ride's search had its ring in the right place on average, by one bare tone on every soft stroke. The next had it there
# with its notes 1.7 and 2.0 semitones flat, and was heard as flat; the ride called good is 1.0 off in `tuned`, the hi-hat 0.1.
# The one after was in tune, its shimmer too loud: 1.7 to 2.2 in `top`; the ride and the hi-hat that were called good are 0.9 and 0.7.)
PASS = {'tones': 4.0, 'shimmer': 0.3, 'main': 1.0, 'wash': 0.5, 'chord': 0.5, 'pitch': 0.5, 'centre': 1.0, 'tuned': 1.3, 'ring': 0.8, 'top': 1.2, 'hit': 1.2}


PLAIN = {'main': 'overall pitch', 'chord': 'single notes', 'lone': 'bare tones', 'tones': 'tonal', 'centre': "the ring's pitch", 'tuned': 'tuning', 'top': "the shimmer's loudness", 'hit': "the hit's brightness"}   # as a report calls them


def faults(terms: dict[str, float]) -> list[str]:
    """what of a cymbal's stroke is past PASS"""
    return [f'{PLAIN.get(k, k)} {terms[k]:.2f}, over {v}' for k, v in PASS.items() if terms[k] > v]


def weights(balance: float = 1.0) -> np.ndarray:
    return WEIGHTS * np.array([1, balance, 1, 1, 1, 1])


def _level(x, h):
    """the stretch compared, at one level"""
    x = x[:h]
    return x * .08 / np.sqrt(np.mean(x**2))


def _floored(x, seed, h):
    g = np.sqrt(np.mean(x[:h]**2))
    return x + g * 10**(SILENCE / 20) * np.random.default_rng(seed).normal(size=len(x))


def _spectra(x, n):
    x = np.r_[np.zeros(n // 2), x, np.zeros(n)]
    at = np.arange(0, len(x) - n, n // 4)
    w = np.hanning(n)
    return np.abs(np.fft.rfft(x[at[:, None] + np.arange(n)] * w, axis=1))**2 / np.sum(w**2) + 1e-9


class _Bands:
    """Third octaves from `low` Hz to 16 kHz, each cut out of the spectrum as a signal of its own."""

    def __init__(self, low, heard):
        self.heard = heard
        self.count = int(round(3 * np.log2(200 * 2**(19 / 3) / low))) + 1
        self.centres = 200 * 2**((np.arange(self.count) - self.count + 20) / 3)
        f = np.arange(N // 2 + 1) / SECONDS
        self.at = []
        for i, c in enumerate(self.centres):
            u = 3 * np.log2(np.maximum(f, 1) / c)
            up = lambda v: np.sin(np.pi / 2 * np.clip((v + .65) / .3, 0, 1))
            lo = np.ones_like(f) if i == 0 else up(u)
            hi = np.ones_like(f) if i == self.count - 1 else np.sqrt(1 - up(u - 1)**2)
            w = lo * hi
            if i == 0:
                w = w * (f > low * .6)
            if i == self.count - 1:
                w = w * (f < 21000)
            k = np.flatnonzero(w > 1e-6)
            self.at.append((k[0], w[k[0]:k[-1] + 1]))
        # each band's middle as its spectrum weighs it: what the ear makes of its level
        mid = np.array([(k + np.sum(np.arange(len(w)) * w) / w.sum()) / SECONDS for k, w in self.at])
        self.ear = 20 * np.log10(ear(mid))

    def __call__(self, x):
        X = np.fft.rfft(x)
        return [self._features(np.fft.ifft(X[k:k + len(w)] * w) * len(w) / N * 2) for k, w in self.at]

    def _features(self, z):
        """a band's level by time (dB), how far single tones stand out of it, how it wavers"""
        rate = len(z) / SECONDS
        p = np.abs(z)**2 + 1e-14
        e = np.unique(np.round(EDGES * rate).astype(int))
        level = 10 * np.log10(np.add.reduceat(p, e)[:-1] / np.diff(e))
        tones = []
        for a, b in STRETCHES:
            s = z[int(a * rate):int(min(b, self.heard) * rate)]
            for m in (len(s), len(s) // 3):
                if m < 12:
                    tones += [0, 0]
                    continue
                w = np.hanning(m)
                q = np.mean([np.abs(np.fft.fft(s[j:j + m] * w))**2 for j in range(0, len(s) - m + 1, max(m // 2, 1))], 0)
                k = np.sort(q)[-int(len(q) * .75):] + 1e-16
                tones += [10 * np.log10(k.mean() / np.exp(np.log(k).mean())), 10 * np.log10(k[-1] / k.mean())]
        v = 10 * np.log10(np.convolve(p, np.ones(3) / 3, 'same')[int(.04 * rate):int(min(1., self.heard) * rate)])
        t = np.linspace(-1, 1, len(v))
        v = v - np.polyval(np.polyfit(t, v, min(4, max(len(v) // 4, 1))), t)
        P = np.abs(np.fft.rfft(v * np.hanning(len(v))))**2 / len(v)**2 * 5.33
        f = np.fft.rfftfreq(len(v), 1 / rate)
        return level, np.minimum(tones, CLEAR), np.array([np.sqrt(P[(f >= a) & (f < b)].sum()) if b < rate / 2 else 0. for a, b in RATES])


def _within(stretches, heard):
    """the stretches of time that are heard, the last of them cut short; one with little of it heard is left out"""
    return [(a, min(b, heard), *more) for a, b, *more in stretches if min(b, heard) - a > .3 * (b - a)]


def _spans(x, thirds, heard):
    """third octaves' levels as heard, dB, by the six stretches of SPANS"""
    out = []
    edges = np.r_[thirds / 2**(1 / 6), thirds[-1] * 2**(1 / 6)]
    for a, b, _ in _within(SPANS, heard):
        s = x[int(a * FS):int(b * FS)]
        m = min(len(s) // 4, 240)
        w = np.ones(len(s))
        w[:m], w[-m:] = np.linspace(0, 1, m), np.linspace(1, 0, m)
        n = max(8192, len(s))
        c = np.r_[0, np.cumsum(np.abs(np.fft.rfft(s * w, n))**2 / len(s))]
        out.append(10 * np.log10(np.diff(c[np.searchsorted(np.fft.rfftfreq(n, 1 / FS), edges)]) + 1e-12) + 20 * np.log10(ear(thirds)))
    return np.array(out)


def _balance(p, q):
    w = 10**(.03 * np.maximum(p, q)) * np.array([z[2] for z in SPANS[:len(p)]])[:, None]
    d = np.clip(p - q, -25, 25)
    d = d - np.sum(w * d) / w.sum()
    return np.sum(w * d**2) / w.sum()


STEADY_WINDOW = int(.12 * FS)
STEADY_AT = [int(a * FS) for a in (.01, .08, .16, .3, .5, .8)]
STEADY_PAIRS = ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5))


def _steady(x, bands, heard):
    """does the fine pattern of tones at one time match that at a later one, at the same pitches (1: the same)?"""
    f = np.fft.rfftfreq(2 * STEADY_WINDOW, 1 / FS)
    S = []
    pairs = [p for p in STEADY_PAIRS if STEADY_AT[p[1]] + STEADY_WINDOW <= heard * FS]
    for a in STEADY_AT:
        v = np.log(np.abs(np.fft.rfft(x[a:a + STEADY_WINDOW] * np.hanning(STEADY_WINDOW), 2 * STEADY_WINDOW))**2 + 1e-12)
        c = np.cumsum(np.r_[0, v])
        i = np.arange(len(v))
        lo, hi = np.maximum(i - 24, 0), np.minimum(i + 25, len(v))
        S.append(v - (c[hi] - c[lo]) / (hi - lo))
    return np.array([[np.corrcoef(S[a][m], S[b][m])[0, 1] for a, b in pairs] for m in [(f >= lo) & (f < hi) for lo, hi in bands]])


def _body(x, pitches, heard):
    """where the tones of the sound's body lie, by time: shares over log pitch"""
    out = []
    n = 1 << 17
    f = np.fft.rfftfreq(n, 1 / FS)
    i = np.searchsorted(f, pitches)
    w = ear(np.maximum(f, 1))**2
    for a, b in _within(((0, .05), (.03, .2), (.2, .6), (.6, 1.3)), heard):
        s = x[int(a * FS):int(b * FS)]
        q = np.diff(np.r_[0, np.cumsum(np.abs(np.fft.rfft(s * np.hanning(len(s)), n))**2 * w)][i])**.7
        out.append(q / q.sum())
    return np.array(out)


def _moved(p, q):
    """octaves the body's tones must move, on average, to lie as the other's do"""
    return float(np.mean(np.sum(np.abs(np.cumsum(p - q, 1)), 1)) / 48)


# ---- lone tones, by loudness ----

SIXTHS = 62.5 * 2**(np.arange(0, 49) / 6)
GROWTH = 0.03   # loudness doubles every 10 dB


def _loud(p):
    return np.maximum(10**(GROWTH * 10 * np.log10(np.maximum(p, 1e-12))) - 10**(GROWTH * -75), 0)


def _lone(x, heard):
    """the loudness of each third octave's strongest tone over its neighbourhood, in 85 and 340 ms frames"""
    x = np.r_[np.zeros(4800), x, np.zeros(2 * FS)]
    h = np.convolve(np.abs(np.diff(x[:4 * FS])), np.ones(48), 'same')
    k = max(0, int(np.argmax(h > .2 * h.max())) - 96)
    x = x[k:k + int(1.45 * FS)]
    y = x[:int(.3 * FS)]
    A = 2 * (20 * np.log10(ear(np.fft.rfftfreq(1 << 15, 1 / FS)) / 1.2589 + 1e-9) + 2) / 20
    x = x / np.sqrt((np.abs(np.fft.rfft(y, 1 << 15))**2 * 10**A).sum() / len(y) / (1 << 15))
    T = []
    for n, hop, spans in ((4096, 1024, ((.0, .15), (.15, .35), (.35, .7), (.7, 1.3))), (16384, 4096, ((.1, .6), (.6, 1.3)))):
        w = np.hanning(n)
        z = np.r_[np.zeros(n // 2), x, np.zeros(n)]
        at = np.arange(0, len(z) - n, hop)
        f = np.fft.rfftfreq(n, 1 / FS)
        S = np.abs(np.fft.rfft(z[at[:, None] + np.arange(n)] * w, axis=1))**2 / (w**2).sum()
        S = S * 10**(2 * (20 * np.log10(ear(f) / 1.2589 + 1e-9) + 2) / 20) / n
        for a, b in _within(spans, heard):
            q = np.convolve(S[(at / FS >= a) & (at / FS < b)].mean(0), np.ones(3), 'same')
            row = []
            for lo, hi in zip(SIXTHS[::2], SIXTHS[2::2]):
                j, wide = (f >= lo) & (f < hi), (f >= lo / 1.3) & (f < hi * 1.3)
                row.append(max(q[j].max() - 3 * np.median(q[wide]), 0) if j.any() else 0)
            T.append(np.convolve(_loud(np.array(row)), (.25, .5, .25), 'same'))
    return np.array(T)


PLACES = ((0, .06), (.05, .2), (.2, .45), (.45, .9))   # when `placed` looks (s)


def _placed(x, low, heard):
    """how loud each quarter tone from `low` to 12 kHz is, at each of PLACES, against the stroke's first 0.3 s"""
    x, n = x[:int(heard * FS)], 1 << 17
    f = np.fft.rfftfreq(n, 1 / FS)
    e = ear(np.maximum(f, 1))   # (half the ear's weighting in dB: a hum under a kick counts)
    i = np.searchsorted(f, np.geomspace(low, 12000, int(24 * np.log2(12000 / low)) + 1))
    i = np.maximum(i, np.r_[0, i[:-1] + 1])
    whole = np.sum(np.abs(np.fft.rfft(x[:int(.3 * FS)], n))**2 * e) / (.3 * FS)
    out = []
    for a, b in _within(PLACES, heard):
        s = x[int(a * FS):int(b * FS)]
        w = np.hanning(len(s)) if a else np.hanning(2 * len(s))[len(s):]
        c = np.r_[0, np.cumsum(np.abs(np.fft.rfft(s * w, n))**2 * e) / np.sum(w**2)]
        q = np.convolve((c[i[1:]] - c[i[:-1]]) / whole, (.25, .5, .25), 'same')
        out.append(np.maximum(10**(GROWTH * 10 * np.log10(q + 1e-9)) - 10**(GROWTH * -55), 0))
    return np.array(out)


def _fades(x, heard):
    """dB a second, in doublings: up to 0.4 s and after it, of the sound as it is and as the ear weighs it"""
    n, m = int(heard * FS), FS // 20
    y = np.fft.irfft(np.fft.rfft(x[:n], 2 * n) * ear(np.fft.rfftfreq(2 * n, 1 / FS)))[:n]
    out = []
    for z in (x[:n], y):
        v = 10 * np.log10(np.mean(z[m:n // m * m - m].reshape(-1, m)**2, 1) + 1e-20)   # (its last 50 ms are faded out)
        out += [np.log2(max(-np.polyfit(np.arange(len(s)) / 20, s, 1)[0], 1.0)) for s in (v[:7], v[7:]) if len(s) > 3]
    return np.array(out)


def _wash(x, heard):
    """how noisy it rings from 0.3 s on: from 1 to 6 kHz the spectrum's geometric mean over its arithmetic one, in doublings"""
    n = 4096
    f = np.fft.rfftfreq(n, 1 / FS)
    s = x[int(.3 * FS):int(heard * FS)]
    at = np.arange(0, len(s) - n, n // 2)
    p = np.abs(np.fft.rfft(s[at[:, None] + np.arange(n)] * np.hanning(n), axis=1))[:, (f >= 1000) & (f < 6000)]**2 + 1e-12
    return float(np.median(np.log2(np.exp(np.log(p).mean(1)) / p.mean(1))))


TOP = ((1500, 6000), (6000, 12000), (12000, 18000))


def _tops(x, heard):
    """dB a second, in doublings, that each part of the top loses from 0.3 s on"""
    x, m = x[:int((heard - .06) * FS)], FS // 40   # (its last 50 ms are faded out)
    X, f = np.fft.rfft(x, 2 * len(x)), np.fft.rfftfreq(2 * len(x), 1 / FS)
    out = []
    for a, b in TOP:
        y = np.fft.irfft(np.where((f >= a) & (f < b), X, 0))[int(.3 * FS):len(x)]
        v = 10 * np.log10(np.mean(y[:len(y) // m * m].reshape(-1, m)**2, 1) + 1e-20)
        out.append(np.log2(max(-np.polyfit(np.arange(len(v)) / 40, v, 1)[0], 4.0)))
    return np.array(out)


CHORDS = ((250, 800), (800, 2000), (2000, 5000))
CENTS = 10
_AT = 250 * 2**(np.arange(int(1200 / CENTS * np.log2(5000 / 250)) + 1) * CENTS / 1200)


def _chord(x, heard):
    """how far each pitch stands out of the fifth on either side of it (dB, no less than 0), in each third or so of the sound:
    blurred by 30 cents, and by 100, so that a tone a little off is nearer than one far off"""
    n, f = 1 << 18, np.arange((1 << 17) + 2) * FS / (1 << 18)
    edges = np.r_[_AT, _AT[-1] * 2**(CENTS / 1200)] * 2**(-CENTS / 2400)
    out = []
    for a, b in _within(((.02, .3), (.3, 1.3)), heard):
        s = x[int(a * FS):int(b * FS)]
        q = np.diff(np.interp(edges, f, np.r_[0, np.cumsum(np.abs(np.fft.rfft(s * np.hanning(len(s)), n))**2)]))
        v = 10 * np.log10(np.convolve(q, np.ones(5) / 5, 'same') + 1e-14)
        w = 700 // CENTS
        v = np.maximum(v - np.convolve(np.pad(v, w, 'edge'), np.ones(2 * w + 1) / (2 * w + 1), 'valid'), 0)
        for cents in (30, 100):
            k = np.exp(-.5 * (np.arange(-300, 301, CENTS) / cents)**2)
            out.append(np.convolve(v, k / k.sum(), 'same'))
    return np.array(out)


def notes(x, take, heard=HEARD, count=8) -> tuple[list[float], list[float], list[tuple[float, float, int, float]]]:
    """A cymbal's notes beside a recording's, as cut: (the recording's clearest up to 5 kHz, ours, and for each of CHORDS (from,
    to, the cents ours would move to fit best, up to 300, how alike they'd then be))."""
    p, q = _chord(take, heard), _chord(x, heard)
    fine = [v[::2].mean(0) for v in (p, q)]

    def clear(v):
        tops = [i for i in np.argsort(-v) if v[i] > 0 and v[i] == v[max(i - 7, 0):i + 8].max()]
        return sorted(float(_AT[i]) for i in tops[:count])
    move, near = range(-300 // CENTS, 300 // CENTS + 1), []
    for k, (a, b) in enumerate(CHORDS):
        fit = [_agree(p, np.roll(q, m, 1))[k] for m in move]
        near.append((a, b, move[int(np.argmax(fit))] * CENTS, float(max(fit))))
    return clear(fine[0]), clear(fine[1]), near


def _agree(p, q):
    """how alike two chords are in each of CHORDS (1: the same)"""
    m = [(_AT >= a) & (_AT < b) for a, b in CHORDS]
    alike = lambda u, v: np.sum((u - u.mean()) * (v - v.mean())) / np.sqrt(np.sum((u - u.mean())**2) * np.sum((v - v.mean())**2) + 1e-12)
    return np.mean([[alike(u[k], v[k]) for k in m] for u, v in zip(p, q)], 0)


PITCHED = (700, 2000)


def _pitched(x, heard):
    """the shares of the tones that stand out from 700 Hz to 2 kHz, as the ear weighs them, summed up over pitch"""
    a, b = PITCHED
    n, f = 1 << 18, np.arange((1 << 17) + 2) * FS / (1 << 18)
    edges = a * 2**((np.arange(int(1200 / CENTS * np.log2(b / a)) + 2) - .5) * CENTS / 1200)
    s = x[int(.03 * FS):int(min(1.2, heard) * FS)]
    p = np.abs(np.fft.rfft(s * np.hanning(len(s)), n))**2 * ear(np.maximum(f[:-1], 1))**2
    q = np.convolve(np.diff(np.interp(edges, f, np.r_[0, np.cumsum(p)])), np.ones(5) / 5, 'same')
    w = 400 // CENTS
    rest = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(q, w, 'edge'), 2 * w + 1), 1)
    q = np.maximum(q - 3 * rest, 0) + rest.mean() / 4 + 1e-30   # (over the rest, spread out: a noise has no pitch to be off)
    return np.cumsum(q / q.sum())


RINGS_FROM, RINGS_IN = .3, (600, 5000)


def _centre(x, heard):
    """the middle of what rings on, in semitones: its tones' mean log pitch, each by its power as the ear weighs it"""
    n = 1 << 17
    f, s = np.fft.rfftfreq(n, 1 / FS), x[int(RINGS_FROM * FS):int(heard * FS)]
    k = (f >= RINGS_IN[0]) & (f < RINGS_IN[1])
    p = np.abs(np.fft.rfft(s * np.hanning(len(s)), n))[k]**2 * ear(f[k])**2
    return float(np.sum(p * 12 * np.log2(f[k])) / (np.sum(p) + 1e-30))


TUNE, TUNE_CENTS, TUNE_MOST, TUNE_SURE = (250, 2000), 25, 400, .04


def _tunes(x, heard):
    """how loud each quarter semitone is, blurred by half of one, in three stretches of the sound: from a third under TUNE to one over it"""
    n, f = 1 << 18, np.arange((1 << 17) + 2) * FS / (1 << 18)
    m = TUNE_MOST // TUNE_CENTS
    at = TUNE[0] * 2**((np.arange(-m, int(1200 / TUNE_CENTS * np.log2(TUNE[1] / TUNE[0])) + m + 1) - .5) * TUNE_CENTS / 1200)
    e, k, out = ear(np.maximum(f[:-1], 1))**2, np.exp(-.5 * (np.arange(-12, 13) * TUNE_CENTS / 50)**2), []
    for a, b in _within(((.1, .6), (.3, 1.4), (.6, 1.4)), heard):
        s = x[int(a * FS):int(b * FS)]
        q = np.diff(np.interp(at, f, np.r_[0, np.cumsum(np.abs(np.fft.rfft(s * np.hanning(len(s)), n))**2 * e)]))
        out.append(np.convolve((q / (q.sum() + 1e-30))**.3, k / k.sum(), 'same'))
    return np.array(out)


def _tuning(ours, takes):
    """how many semitones ours lies from the takes: each way of moving it counts by how alike they are there"""
    m, alike = TUNE_MOST // TUNE_CENTS, 0.
    mid = slice(m, ours.shape[1] - m)
    norm = lambda v: (v - v.mean()) / (np.sqrt(np.sum((v - v.mean())**2)) + 1e-12)
    for t in takes:
        alike = alike + np.mean([[np.sum(norm(p[mid.start + d:mid.stop + d]) * norm(q[mid])) for d in range(-m, m + 1)] for p, q in zip(ours, t)], 0) / len(takes)
    w = np.exp((alike - alike.max()) / TUNE_SURE)
    return float(np.sum(w * np.arange(-m, m + 1)) / w.sum() * TUNE_CENTS / 100)


def _rings(x, heard):
    """how loud the tones that stand out from 250 Hz to 2.5 kHz are from 0.4 s on, as the ear weighs them, dB: against all of the
    sound, and against what is over 6 kHz without its loudest tone; and the loudest tone of all against all of it"""
    n, m = 1 << 16, int(.35 * FS)
    f, s = np.fft.rfftfreq(n, 1 / FS), x[int(.4 * FS):int(min(1.3, heard) * FS)]
    p = np.mean([np.abs(np.fft.rfft(s[i:i + m] * np.hanning(m), n))**2 for i in range(0, len(s) - m + 1, m // 2)], 0) * ear(np.maximum(f, 1))**2
    tones, edges = 0., np.searchsorted(f, np.geomspace(250, 2500, 20))
    for a, b in zip(edges, edges[1:]):
        tones += np.sum(np.maximum(p[a:b] - 4 * np.median(p[a:b]), 0))
    def over(lo, hi):   # all of it, and its loudest tone's: what lies within 30 cents
        q, g = p[(f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)]
        c, at = np.r_[0, np.cumsum(q)], int(np.argmax(q))
        a, b = np.searchsorted(g, g[at] * 2**np.array([-1 / 40, 1 / 40]))
        return c[-1] + 1e-12, c[b] - c[a]
    (every, loudest), (top, whistle) = over(250, 16000), over(6000, 16000)
    faint = .02 * every   # tones under this aren't heard in it: how far under says nothing
    return 10 * np.log10((np.array([tones, tones, loudest]) + faint) / np.array([every, top - whistle + faint, every]))


LOUD_FROM, LOUD_OVER = 5000, 250


def _top(x, heard):
    """how loud all of it over LOUD_FROM is as the ear weighs it, against the rest over LOUD_OVER, dB, in three stretches of the sound"""
    n, out = 1 << 17, []
    f = np.fft.rfftfreq(n, 1 / FS)
    w, (a, b, c) = ear(np.maximum(f, 1))**2, np.searchsorted(f, (LOUD_OVER, LOUD_FROM, 16000))
    for s, e in _within(((.1, .4), (.4, .9), (.9, 1.35)), heard):
        y = x[int(s * FS):int(e * FS)]
        p = np.abs(np.fft.rfft(y * np.hanning(len(y)), n))**2 * w
        out.append(10 * np.log10((p[b:c].sum() + 1e-12) / (p[a:b].sum() + 1e-12)))
    return np.array(out)


def _hit(x):
    """how loud all of it over 8 kHz is against all of it over LOUD_OVER, dB, as the stick lands"""
    n = 1 << 14
    p, (a, b) = np.abs(np.fft.rfft(x[:int(.1 * FS)], n))**2, (int(f * n / FS) for f in (LOUD_OVER, 8000))
    return float(10 * np.log10((p[b:].sum() + 1e-12) / (p[a:].sum() + 1e-12)))


def _semitones(p, q):
    """how far the one's tones must move, on average, to lie as the other's do"""
    return float(np.sum(np.abs(p - q)) * CENTS / 100)


def _apart(p, q):
    m = lambda z: np.mean(np.mean(np.abs(z)**4, 1)**.25)
    return float(m(p - q) / max(m(q), 1e-9))


class Target:
    """The recording to come close to: takes = [the one, others of the same stroke (which tones stand out varies)]. low:
    the lowest pitch looked at (Hz): 200 for cymbals; below its lowest note for a drum or a string, so a low end that is
    missing is seen. heard: how much of the stroke is compared (s): no more than is on both, or silence is judged. lone:
    CYMBAL or DRUM. placed: 0 for a string or a piano. fade: RING for a string. background:
    what the recording holds once its stroke is over (sounds.background): laid under ours, or silence is judged against it."""

    def __init__(self, takes, low: float = 200.0, heard: float = HEARD, weights=WEIGHTS, lone: float = CYMBAL, fade: float = 0.0,
                 placed: float = PLACED, background=None):
        if not .3 <= heard <= HEARD:
            raise ValueError(f'heard is {heard}: from 0.3 to {HEARD} s')
        self.heard, self.h = float(heard), int(heard * FS)
        self.background = background
        rings = lone == CYMBAL and heard >= 1
        weights = np.array(weights, float)
        weights[NAMES.index('main')] += MAIN if lone == CYMBAL else 0
        self.low, self.weights = float(low), np.r_[weights, lone, placed, WASH if rings else 0, SHIMMER if rings else 0, CHORD if rings else 0, PITCH if rings else 0, CENTRE if rings else 0, TUNED if rings else 0, RINGING if rings else 0, TOP_LOUD if rings else 0, HIT if rings else 0, fade]
        self.rings = rings
        self.bands = _Bands(self.low, self.heard)
        self.thirds = self.low * 2**(np.arange(int(round(3 * np.log2(20159 / self.low))) + 1) / 3)
        self.pitches = np.geomspace(self.low * 1.25, 3000, int(round(48 * np.log2(3000 / (self.low * 1.25)))) + 1)
        self.octaves = [(a, b) for a, b in ((60, 125), (125, 250), (250, 600), (600, 1200), (1200, 2400), (2400, 4800), (4800, 9600)) if a >= self.low * .9]
        cuts = [cut(t, SECONDS) for t in takes]
        level = [_level(_floored(x, 90 + i, self.h), self.h) for i, x in enumerate(cuts)]
        self._prepare(level[0])
        self.bodies = [_body(x, self.pitches, self.heard) for x in level]   # either take will do: they bring out different tones
        self.lones = [_lone(x, self.heard) for x in cuts]
        self.places = [_placed(x, self.low, self.heard) for x in cuts]
        self.washes = [_wash(x, self.heard) for x in level] if rings else [0.]
        tops = [_tops(x, self.heard) for x in level] if rings else [np.zeros(len(TOP))]
        self.tops = np.min(tops, 0), np.max(tops, 0)
        self.chords = [_chord(x, self.heard) for x in level] if rings else []
        # as near as two takes are: where those differ, or there is no other to tell, nothing is asked
        self.alike = np.maximum(np.mean([_agree(self.chords[0], c) for c in self.chords[1:]], 0), 0) if len(self.chords) > 1 else np.zeros(len(CHORDS))
        self.pitched = [_pitched(x, self.heard) for x in level] if rings and len(level) > 1 else []   # (one alone can't say how much they vary)
        self.wander = max((_semitones(p, self.pitched[0]) for p in self.pitched[1:]), default=0.)
        self.centre = _centre(level[0], self.heard) if rings else 0.   # (the recording's own: it is what ours is held against)
        self.tunes = [_tunes(x, self.heard) for x in level] if rings else []
        self.ringing = np.max([_rings(x, self.heard) for x in level], 0) if rings else np.zeros(3)
        louds = [_top(x, self.heard) for x in level] if rings else [np.zeros(3)]
        self.louds = np.min(louds, 0), np.max(louds, 0)
        self.hits = [_hit(x) for x in level] if rings else [0.]
        self.fades = _fades(level[0], self.heard)

    def _prepare(self, a):
        a = np.r_[a, np.zeros(N - self.h)]
        self.f = self.bands(a)
        self.loud = [10**(.03 * (f[0] + e)) for f, e in zip(self.f, self.bands.ear)]
        self.stretch = [np.repeat([w[(EDGES[:len(w)] >= s) & (EDGES[:len(w)] < e)].mean() if ((EDGES[:len(w)] >= s) & (EDGES[:len(w)] < e)).any() else 0.
                                   for s, e in STRETCHES], 4) for w in self.loud]
        self.pictures = []
        for n in WINDOWS:
            X = _spectra(a[:self.h], n)
            f = np.arange(X.shape[1]) * FS / n
            m = max(3, int(n * 200 / FS))
            S = np.apply_along_axis(lambda r: np.convolve(r, np.ones(m) / m, 'same'), 1, X)
            w = (np.where((f > .75 * self.low) & (f < 19000), 1 / (f + 300), 0)[None] / (np.arange(len(X)) * n / 4 / FS + .05)[:, None]
                 * (S * ear(np.maximum(f, 20))[None]**2)**.3)
            self.pictures.append((X, w / w.sum()))
        self.spans = _spans(a, self.thirds, self.heard)
        self.steadiness = _steady(a, self.octaves, self.heard)

    def _five(self, x):
        """the first five terms, raw"""
        x = np.r_[x, np.zeros(N - self.h)]
        tones = tones_w = motion = 0.
        for i, (p, q) in enumerate(zip(self.bands(x), self.f)):
            w = self.stretch[i][:len(p[1])]
            tones += np.sum(w * (p[1] - q[1])**2)
            tones_w += w.sum()
            motion += np.mean((p[2] - q[2])**2) / self.bands.count
        picture = 0.
        for n, (X, w) in zip(WINDOWS, self.pictures):
            d = np.log(X / _spectra(x[:self.h], n))
            ix = np.arange(0, X.shape[1], 8)
            block = np.repeat(np.add.reduceat(d, ix, 1) / 8, 8, 1)[:, :X.shape[1]]
            w = w * np.exp(-.3 * np.minimum(block, 0))   # where ours is louder than the recording, by ours
            d = d - np.sum(w * d) / w.sum()
            b = np.add.reduceat(w, ix, 1)
            picture += np.sum(w * d**2) + 2 * np.sum(np.add.reduceat(d * w, ix, 1).sum(0)**2 / np.maximum(b.sum(0), 1e-12))
        steady = np.mean((_steady(x, self.octaves, self.heard) - self.steadiness)**2)
        return np.array([picture / len(WINDOWS), _balance(_spans(x, self.thirds, self.heard), self.spans), tones / tones_w, motion, steady])

    def astray(self, x) -> np.ndarray:
        """in each of CHORDS, how much less a stroke's notes lie at the recording's than another take's do"""
        c = _chord(x, self.heard)
        return np.maximum(self.alike - np.max([_agree(c, t) for t in self.chords], 0), 0)

    def off(self, x) -> float:
        """how many semitones a stroke's loudest tones lie from the nearest take's, past what two takes differ by"""
        if not self.pitched:
            return 0.
        ours = _pitched(x, self.heard)
        return max(min(_semitones(ours, p) for p in self.pitched) - self.wander, 0.)

    def tuning(self, x) -> float:
        """how many semitones a stroke's notes lie over the recording's, or under them"""
        return _tuning(_tunes(x, self.heard), self.tunes)

    def brightness(self, x) -> np.ndarray:
        """by stretches, how many dB a stroke's top is louder than in either take, or quieter"""
        v, (low, high) = _top(x, self.heard), self.louds
        return np.maximum(v - high, 0) + np.minimum(v - low, 0)

    def raw(self, sound) -> np.ndarray:
        """the terms, not yet in units"""
        x = cut(sound, SECONDS)
        if self.background is not None:
            x = x + np.r_[self.background, np.zeros(N)][:N] * np.sqrt(np.mean(x[:int(.3 * FS)]**2))
        lone = np.mean([_apart(_lone(x, self.heard), t) for t in self.lones])
        places = _placed(x, self.low, self.heard)
        placed = min(np.sum(np.abs(places - p)) for p in self.places) / np.sum(np.mean(self.places, 0))   # either take will do
        x = _level(_floored(x, 7, self.h), self.h)
        body = _body(x, self.pitches, self.heard)
        fade = np.mean(np.abs(_fades(x, self.heard) - self.fades))
        wash = max(min(self.washes) - _wash(x, self.heard), 0.) if self.rings else 0.
        shimmer = chord = pitch = centre = tuned = ring = top = hit = 0.
        if self.rings:
            t, (slow, fast) = _tops(x, self.heard), self.tops
            shimmer = float(np.mean(np.maximum(np.maximum(slow - t, t - fast), 0)))   # between the takes is as good as either
            chord = float(np.mean(self.astray(x)))
            pitch = self.off(x)
            centre = abs(_centre(x, self.heard) - self.centre)
            tuned = abs(self.tuning(x))
            ring = float(np.mean(np.maximum(_rings(x, self.heard) - self.ringing, 0)))
            top = float(np.mean(np.abs(self.brightness(x))))
            hit = max(_hit(x) - max(self.hits), 0.)
        return np.r_[self._five(x), min(_moved(body, b) for b in self.bodies), lone, placed, wash, shimmer, chord, pitch, centre, tuned, ring, top, hit, fade]

    def terms(self, sound) -> dict[str, float]:
        return dict(zip(NAMES, map(float, self.raw(sound) / UNITS)))

    def __call__(self, sound) -> float:
        return float(self.raw(sound) / UNITS @ self.weights)
