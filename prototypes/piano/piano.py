"""One piano note from physical values (note.c does the stepping)."""
import ctypes as C
import functools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
lib = C.CDLL(str(HERE / 'note.dll'))
D = np.ctypeslib.ndpointer(np.float64)
lib.note.argtypes = [C.c_int, C.c_int, C.c_int, D, C.c_int, D, D, D, C.c_double, C.c_double, C.c_double, D, D, C.c_double, C.c_double, D, D, D, D, C.c_double, C.c_int, D, D, D, D, D, D, D] + [C.c_double] * 6 + [C.c_int, C.c_int, np.ctypeslib.ndpointer(np.float32), D, C.c_int]
RHO, E = 7850.0, 2.02e11   # piano wire

DEFAULT = dict(
    hz=261.6, L=0.64, d=1.02e-3, detune1=0.4, detune2=-0.3,       # cents
    s0=0.02, eta=1.0e-3, Q=12000.0,                               # losses: the ends', 1/s; the wire's where it bends; all of it
    others=0.3, othersLoss=4.0, behind=1.0, knock=0.1, knockMs=5.0, knockAt=1.0, eta1=0.01, lever=0.1, longQ=200.0,
    split=1e-4, lean=0.12,                                        # sideways: how much higher; how much of it the bridge follows
    Mh=8.7e-3, K=4.5e9, p=2.6, felt=0.25, tilt=0.08, at=0.12, width=0.008, even=0.0,
    plateX=1.35, plateY=1.75, thick=0.0085, Ex=1.15e10, Ey=0.95e10, rho=420.0, eta0=0.02, bridgeKg=1.0,
    crown=18.0, rim=0.3, feltLow=12.0, feltMid=2.0, feltTop=1.5, damperAt=0.13, damperLong=0.04, bx=0.42, by=0.55, mx=0.35, my=0.30, gap=0.2, mz=0.25)


def air(f, d, mu):
    """what the air takes from a wire (Stokes; Valette and Cuesta), 1/s: nothing in it to fit"""
    return (2 * np.pi * 1.8e-5 + 2 * np.pi * d * np.sqrt(np.pi * 1.8e-5 * 1.2 * f)) / (2 * mu)


DAMPED = 68         # keys up to here have a damper; the top 20 have none


def felted(P, mu, L, n, key):
    """what a damper takes from each overtone, 1/s: felt lying across the string, by how much of the overtone moves under it"""
    x, w = P['damperAt'] * L, min(P['damperLong'], .5 * L) / 2
    k = n * np.pi / L
    return across(P, 'felt', key) / (mu * L) * (1 - np.cos(2 * k * x) * np.sinc(2 * k * w / np.pi))


def others(P, struck=0, pedal=0.0, over_hz=9000.0):
    """every string but the struck key's, a key's two or three moving as one, and what each has behind the bridge.
    (frequency, loss, mass shared with the bridge) of each mode, and the slack"""
    r = np.random.default_rng(3)   # which wire is how far out of tune: any piano has some such spread
    w, dec, c, slack = [], [], [], 0.0

    def add(hz, L, d, mu, wires, lean, loss, most=400):
        nonlocal slack
        EI = E * np.pi / 64 * d**4
        T = mu * (2 * L * hz)**2
        n = np.arange(1, most + 1)
        k = n * np.pi / L
        f = k * np.sqrt((T + EI * k * k) / mu) / 2 / np.pi
        n, k, f = n[f < over_hz], k[f < over_hz], f[f < over_hz]
        if not len(n):
            n, k, f = np.array([1]), np.array([np.pi / L]), np.array([hz])
        s = np.sqrt(2 * mu / L) * L * -np.cos(n * np.pi) / (n * np.pi) * np.sqrt(wires)
        w.append(2 * np.pi * f)
        dec.append(loss(n, k, f, T, EI))
        c.append(s * lean)
        slack += lean**2 * (wires * mu * L / 3 - np.sum(s**2))
    for key in range(1, 89):
        off = r.normal(0, P['spread'])
        if key == struck:
            continue
        S, hz, L, d, mu = strings(key)

        def own(n, k, f, T, EI):
            got = P['s0'] + np.pi * f * (P['eta'] * EI * k * k / (T + EI * k * k) + (P['copper'] if key <= WOUND else 1) / P['Q']) + air(f, 2 * np.sqrt(mu / np.pi / RHO), mu)
            return got if key > DAMPED else got + (1 - pedal) * felted(P, mu, L, n, key)
        add(hz * 2**(off / 1200), L, d, mu, S, P['others'], own)
    for key in range(30, 89):      # behind the bridge: 20 cm of it in the tenor to 4 cm at the top, tuned by nobody
        hz = 440 * 2**((key - 49) / 12)
        L = min(0.0515 * (4186 / hz)**.94, 1.6)
        back = 0.20 * (0.04 / 0.20)**((key - 30) / 58) * (1 + r.uniform(-.12, .12))
        d = (0.78 + 0.35 * (88 - key) / 58) * 1e-3
        mu = RHO * np.pi / 4 * d * d
        for _ in range(3):
            add(L * hz / back * 2**(r.normal(0, 1.0) / 1200), back, d, mu, 1, P['others'] * P['behind'], lambda n, k, f, T, EI: P['othersLoss'] * (f / 2000)**.5 + air(f, d, mu), 4)
    return np.concatenate(w), np.concatenate(dec), np.concatenate(c), slack


def shape(k, L, x):
    """a glued edge's bending shapes (a beam held flat at both ends), mean square 1; k = (m + 1/2) pi / L"""
    k, x = np.broadcast_arrays(k, x)
    even = np.where(np.round(k * L / np.pi - .5).astype(int) % 2, -1.0, 1.0)
    return np.sqrt(2) * np.sin(k * x - np.pi / 4) + np.exp(-k * x) - even * np.exp(-k * (L - x))


def plate(P, fmax):
    """a spruce plate stiff along the grain, its ribs making up for it across; glued to the rim (Warburton), and
    crowned, part of a sphere, which its lowest modes must stretch"""
    m = np.arange(1, 90) + .5
    a, b, t = P['plateX'], P['plateY'], P['thick']
    Dx, Dy = P['Ex'] * t**3 / 12, P['Ey'] * t**3 / 12
    X, Y = np.meshgrid(m, m, indexing='ij')
    kx, ky = X * np.pi / a, Y * np.pi / b
    jx, jy = kx**2 * (1 - 2 / (X * np.pi)), ky**2 * (1 - 2 / (Y * np.pi))
    sig = P['rho'] * t
    w = np.sqrt((Dx * kx**4 + 1.0 * np.sqrt(Dx * Dy) * jx * jy + Dy * ky**4) / sig + np.sqrt(P['Ex'] * P['Ey']) / P['rho'] / P['crown']**2)
    k = w < 2 * np.pi * fmax
    kx, ky, w = kx[k], ky[k], w[k]
    norm = 1 / np.sqrt(sig * a * b)
    return kx, ky, w, norm, sig


def radiated(P, kx, ky, w, norm, at):
    """what a mic hears of each mode at its own pitch: the plate's points, each by its distance (Rayleigh), less
    what comes from the underside, pushing the other way, round the nearest way past the rim"""
    n = 40
    A, B = P['plateX'], P['plateY']
    x, y = (np.arange(n) + .5) / n * A, (np.arange(n) + .5) / n * B
    R = np.sqrt((x[:, None] - at[0])**2 + (y[None] - at[1])**2 + at[2]**2)
    q, o = np.linspace(0, 1, 30), np.zeros(30)
    ex, ey = np.r_[q * A, q * A, o, o + A], np.r_[o, o + B, q * B, q * B]
    round_ = (np.sqrt((x[:, None, None] - ex)**2 + (y[None, :, None] - ey)**2) + np.sqrt((ex - at[0])**2 + (ey - at[1])**2 + at[2]**2)).min(2) + P['rim']
    dS = A * B / n**2
    SX, SY = shape(kx[:, None], A, x[None]), shape(ky[:, None], B, y[None])
    G = np.empty(len(w), complex)
    for i, om in enumerate(w):
        # points closer than half a wave of the plate can't be told apart on the grid: those modes cancel but for the edge
        G[i] = SX[i] @ (np.exp(-1j * om * R / 343) / R - np.exp(-1j * om * round_ / 343) / round_) @ SY[i]
    return 1.2 / (2 * np.pi) * norm * dS * G


CACHE = {}
KEYS = json.loads((HERE / 'keys.json').read_text())
WOUND = 26          # keys up to here (A#2) have copper round a steel core


@functools.cache
def strings(key):
    """a key's strings, from what the recordings measure (pitch, stretch) and a wire maker's table: how many, their
    pitch, length, core, weight. The rest follows: a plain wire's length from its stretch, a wound one's core"""
    k = np.array([r['midi'] - 20 for r in KEYS])
    cents = np.array([r['cents'] for r in KEYS])
    B = np.array([r['B'] for r in KEYS])
    good = k < 80
    hz = 440 * 2**((key - 49) / 12) * 2**(np.interp(key, k[good], cents[good]) / 1200)   # as this piano was tuned
    count = 1 if key <= 9 else 2 if key <= 18 else 3
    if key > WOUND:
        m = (k > WOUND) & good
        b = np.exp(np.polyval(np.polyfit(k[m], np.log(B[m]), 2), key))
        d = np.interp(key, [27, 40, 52, 64, 76, 88], [1.10, 1.0, 0.95, 0.9, 0.85, 0.775]) * 1e-3
        mu = RHO * np.pi / 4 * d * d
        L = (np.pi**2 * E * d * d / (64 * RHO * b * hz**2))**.25
        return count, hz, L, d, mu
    m = k <= WOUND
    b = np.exp(np.polyval(np.polyfit(k[m], np.log(B[m]), 3), key))
    L = np.interp(key, [1, 13, WOUND], [1.50, 1.38, 1.15])
    T = np.interp(key, [1, WOUND], [1250, 850])
    mu = T / (2 * L * hz)**2
    return count, hz, L, (64 * b * T * L * L / (np.pi**3 * E))**.25, mu


def across(P, name, key):
    """a hammer's value at a key: from the bottom's, the middle's and the top's, by a smooth line through their logs"""
    a, b, c = (np.log(P[f'{name}{q}']) for q in ('Low', 'Mid', 'Top'))
    x = (key - 40) / 48 if key > 40 else (key - 40) / 39
    return float(np.exp(b + (c - b) * x if key > 40 else b + (b - a) * x))


def note(v, key, vel, seconds=2.0, over=2, fmax=15000.0, full=False, seed=0, pedal=0.0):
    P = DEFAULT | v
    fs = 48000 * over
    h = 1 / fs
    S, hz0, L, d, mu = strings(key)
    EI = E * np.pi / 64 * d**4
    T = mu * (2 * L * hz0)**2
    b = EI * np.pi**2 / (T * L * L)
    n = np.arange(1, 400)
    N = max(3, int(np.sum(n * hz0 * np.sqrt(1 + b * n * n) < fmax)))
    n = n[:N]
    k = n * np.pi / L
    r = np.random.default_rng(100 * key + seed)   # what the tuner left: this piano's, the same each time
    det = P.get(f'tune.{key}', None)
    off = np.r_[0, r.normal(0, P['spread'], 2)] if det is None else np.r_[0, det, P[f'tuneB.{key}']]
    at, width = across(P, 'at', key), P['width'] * np.interp(key, [1, 88], [2.0, 0.7])
    W, DEC, HIT, CB = [], [], [], []
    norm = np.sqrt(2 / (mu * L))
    slack = 0.0
    for s in range(S):
        hz = hz0 * 2**(off[s] / 1200)
        Ts = mu * (2 * L * hz)**2
        w = k * np.sqrt((Ts + EI * k**2) / mu)
        dec = P['s0'] + P['eta'] * w / 2 * EI * k**2 / (Ts + EI * k**2) + w / (2 * P['Q']) * (P['copper'] if key <= WOUND else 1) + air(w / 2 / np.pi, 2 * np.sqrt(mu / np.pi / RHO), mu)
        share = mu * norm * L * -np.cos(n * np.pi) / (n * np.pi)
        hit = norm * np.sin(k * at * L) * np.sinc(k * width / 2 / np.pi)
        for lean, up in ((1.0, 1.0), (P['lean'], 0.0)):
            W.append(w * (1 + (0 if up else P['split'])))
            DEC.append(dec)
            HIT.append(hit * (1.0 if up else P['tilt']))
            CB.append(share * lean)
            slack += lean**2 * (mu * L / 3 - np.sum(share**2))
    m = int(P['knockMs'] * 1e-3 * fs)
    pulse = np.sin(np.pi * (np.arange(m) + .5) / m)**2
    pulse *= P['knock'] * 0.1 * vel / 5 / (pulse.sum() * h)
    knock = np.r_[np.zeros(int(P['knockAt'] * 1e-3 * fs)), pulse]
    wl = np.arange(1, 9) * np.pi / L * np.sqrt(E * np.pi / 4 * d * d / mu)
    wl = np.minimum(wl, .9 * np.pi * fs)
    ok = tuple(P[q] for q in ('others', 'othersLoss', 'behind', 's0', 'eta', 'Q', 'copper', 'spread', 'feltLow', 'feltMid', 'feltTop', 'damperAt', 'damperLong')) + (key, pedal)
    if ('o', ok) not in CACHE:
        CACHE['o', ok] = others(P, key, pedal)
    ow, od, oc, osl = CACHE['o', ok]
    slack += osl
    pk = tuple(P[q] for q in ('plateX', 'plateY', 'thick', 'Ex', 'Ey', 'rho', 'mx', 'my', 'gap', 'mz', 'crown', 'rim'))
    if pk not in CACHE:
        if len(CACHE) > 24:
            CACHE.clear()
        kx, ky, w, nm, sig = plate(P, 9000.0)
        CACHE[pk] = kx, ky, w, nm, *(radiated(P, kx, ky, w, nm, (P['mx'] + g, P['my'], P['mz'])) for g in (0, P['gap']))
    kx, ky, wq, nm, GL, GR = CACHE[pk]
    # the bridges, from the bass's far corner to the treble's near one: fractions of the board
    if key <= WOUND:
        x = np.interp(key, [1, WOUND], [P['bassX0'], P['bassX1']])
        y = np.interp(key, [1, WOUND], [P['bassY0'], P['bassY1']])
    else:
        x = np.interp(key, [WOUND + 1, 40, 88], [P['longX0'], P['longX1'], P['longX2']])
        y = np.interp(key, [WOUND + 1, 40, 88], [P['longY0'], P['longY1'], P['longY2']])
    A, B = P['plateX'], P['plateY']
    phi = nm * shape(kx, A, x * A) * shape(ky, B, y * B)
    out = np.zeros(2 * int(seconds * 48000) + 2, np.float32)
    F = np.zeros(int(.02 * fs))
    wh = wq * h
    bad = lib.note(S, N, len(ow), knock, len(knock), nm * shape(kx, A, 0.15) * shape(ky, B, 0.12), P['frame'] * (1 - at) * nm * shape(kx, A, x * A) * shape(ky, B, 0.1), k, 2 / (mu * L), E * np.pi / 4 * d**2, mu, np.arange(1, 9) * np.pi / L, wl,
                   wl[0] / 2 / P['longQ'], P['lever'], np.r_[np.concatenate(W), ow], np.r_[np.concatenate(DEC), od], np.concatenate(HIT), np.r_[np.concatenate(CB), oc], slack + P['bridgeKg'], len(wq), wq,
                   wq * (P['eta0'] + P['eta1'] * wq / 2 / np.pi / 1000) / 2, phi, GL.real.copy(), -GL.imag * wh, GR.real.copy(), -GR.imag * wh,
                   across(P, 'Mh', key), across(P, 'F', key) / 3e-4**across(P, 'p', key), across(P, 'p', key), P['felt'], vel, h, int(seconds * fs), over, out, F, len(F))
    x = out[:2 * int(seconds * 48000)].reshape(-1, 2).astype(float)
    if bad:
        x[:] = 0
    return (x, F, len(wq), N) if full else x


C4 = json.loads((HERE / 'middle_c.json').read_text())
DEFAULT = {k: v for k, v in C4.items() if k in ('s0', 'eta', 'Q', 'others', 'othersLoss', 'behind', 'lever', 'longQ', 'knock', 'knockMs', 'knockAt', 'split', 'lean', 'tilt', 'felt', 'width',
                                               'plateX', 'plateY', 'thick', 'Ex', 'Ey', 'rho', 'eta0', 'eta1', 'bridgeKg', 'mx', 'my', 'gap', 'mz')} | dict(
    crown=18.0, rim=0.3, feltLow=12.0, feltMid=2.0, feltTop=1.5, damperAt=0.13, damperLong=0.04, spread=0.5, copper=1.5, MhLow=11.5e-3, MhMid=C4['Mh'], MhTop=6e-3, FLow=3.2, FMid=C4['K'] * 3e-4**C4['p'], FTop=45.0, frame=0.1,   # N: the felt at 0.3 mm
     pLow=2.4, pMid=C4['p'], pTop=3.0, atLow=0.12, atMid=C4['at'], atTop=0.07,
    bassX0=.75, bassY0=.85, bassX1=.55, bassY1=.75, longX0=.7, longY0=.8, longX1=C4['bx'] / C4['plateX'], longY1=C4['by'] / C4['plateY'], longX2=.2, longY2=.2)

if __name__ == '__main__':
    import time
    for key in (1, 13, 25, 28, 40, 52, 64, 76, 88):
        S, hz, L, d, mu = strings(key)
        t = time.time()
        x, F, P, N = note({}, key, 2.0, full=True)
        c = np.flatnonzero(F > 0)
        lev = [round(float(10 * np.log10(np.mean(x[int(a * 48000):int((a + .1) * 48000)]**2) + 1e-14))) for a in (0, .5, 1, 1.8)]
        print(f'key {key}: {S} x {hz:.1f} Hz, {L * 1000:.0f} mm, steel {d * 1000:.2f} mm, {mu * 1000:.1f} g/m, {mu * (2 * L * hz)**2:.0f} N, {N} overtones; {time.time() - t:.2f} s; hammer {F.max():.0f} N for {(c[-1] - c[0]) / 96:.2f} ms; levels {lev}')
