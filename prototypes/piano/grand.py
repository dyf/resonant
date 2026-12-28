"""The whole piano (grand.c): keys struck, held and let go, dampers and the pedal, from the same physical values as one note."""
import ctypes as C
import functools
from pathlib import Path

import numpy as np

import piano as P9

E, RHO = P9.E, P9.RHO
lib = C.CDLL(str(Path(__file__).with_name('grand.dll')))
I, D = C.POINTER(C.c_int), C.POINTER(C.c_double)


class Piano(C.Structure):
    _fields_ = [(n, C.c_int) for n in 'keys nodes plate events knocks steps skip moves'.split()] + [(n, C.c_double) for n in 'h loss lever decl land kg'.split()] \
        + [(n, I) for n in 'first each lines strings na'.split()] + [('wa', D)] + [(n, D) for n in 'w dec felt hit c slack kn norm2 EA mu kl wl Mh K p wq decq phi phk phf raL rbL raR rbR'.split()] \
        + [(n, I) for n in 'at kind key'.split()] + [(n, D) for n in 'vel knock pedal'.split()] + [('out', C.POINTER(C.c_float))]


lib.play.argtypes = [C.POINTER(Piano)]


def place(P, key):
    """where a key's strings cross the board, as parts of it"""
    W = P9.WOUND
    if key <= W:
        return tuple(np.interp(key, [1, W], [P[f'bass{q}0'], P[f'bass{q}1']]) for q in 'XY')
    return tuple(np.interp(key, [W + 1, 40, 88], [P[f'long{q}{i}'] for i in range(3)]) for q in 'XY')


BASS, LONG = (1, 13, 26), (27, 37, 48, 60, 73, 88)   # keys whose strings cross at a node


BOARD = ('plateX', 'plateY', 'thick', 'Ex', 'Ey', 'rho', 'mx', 'my', 'gap', 'mz', 'crown', 'rim')


@functools.lru_cache(4)
def board(*z):
    P = dict(zip(BOARD, z))
    kx, ky, wq, nm, _ = P9.plate(P, 9000.0)
    return kx, ky, wq, nm, *(P9.radiated(P, kx, ky, wq, nm, (P['mx'] + g, P['my'], P['mz'])) for g in (0, P['gap']))


def play(v, strikes, seconds, pedal=(), over=2, fmax=15000.0, one=None, land=.05, idle_hz=9000.0):
    """strikes: (s, key, m/s, s held); pedal: (s, 0 to 1), straight between; one: put every string at this key's place"""
    P = P9.DEFAULT | v
    fs = 48000 * over
    h = 1 / fs
    played = sorted({k for _, k, _, _ in strikes})
    keys = list(range(1, 89)) + ['behind']
    a = dict(first=[0], each=[], lines=[], strings=[], na=[], wa=[], slack=[], norm2=[], EA=[], mu=[], kl=[], wl=[], Mh=[], K=[], p=[])
    modes = {q: [] for q in ('w', 'dec', 'felt', 'hit', 'c', 'kn')}
    r3 = np.random.default_rng(3)
    nodes = [one] if one else list(BASS + LONG)

    def join(key):
        if one:
            return 0, 1.0
        row, start = (BASS, 0) if key <= P9.WOUND else (LONG, len(BASS))
        i = min(int(np.searchsorted(row, key, 'right')) - 1, len(row) - 2)
        return start + i, float((row[i + 1] - key) / (row[i + 1] - row[i]))

    def push(got, each, lines, S, key, slack, geo):
        for q in modes:
            modes[q].append(got[q])
        a['first'].append(a['first'][-1] + len(got['w']))
        n, x = join(key)
        L, d, mu = geo
        for q, z in dict(each=each, lines=lines, strings=S, na=n, wa=x, slack=slack, norm2=2 / (mu * L), EA=E * np.pi / 4 * d**2, mu=mu,
                         Mh=P9.across(P, 'Mh', key), K=P9.across(P, 'F', key) / 3e-4**P9.across(P, 'p', key), p=P9.across(P, 'p', key)).items():
            a[q].append(z)
        kl = np.arange(1, 9) * np.pi / L
        a['kl'].append(kl)
        a['wl'].append(np.minimum(kl * np.sqrt(E * np.pi / 4 * d * d / mu), .9 * np.pi * fs))

    for key in range(1, 89):
        S, hz0, L, d, mu = P9.strings(key)
        EI = E * np.pi / 64 * d**4
        off3 = r3.normal(0, P['spread'])
        full = key in played
        T0 = mu * (2 * L * hz0)**2
        b = EI * np.pi**2 / (T0 * L * L)
        n = np.arange(1, 400)
        N = max(3 if full else 1, int(np.sum(n * hz0 * np.sqrt(1 + b * n * n) < (fmax if full else idle_hz))))
        n = n[:N]
        k = n * np.pi / L
        felt = P9.felted(P, mu, L, n, key) if key <= P9.DAMPED else 0 * n
        norm = np.sqrt(2 / (mu * L))
        share = mu * norm * L * -np.cos(n * np.pi) / (n * np.pi)
        at, width = P9.across(P, 'at', key), P['width'] * np.interp(key, [1, 88], [2.0, 0.7])
        hit = norm * np.sin(k * at * L) * np.sinc(k * width / 2 / np.pi)
        got, slack = {q: [] for q in modes}, 0.0
        r = np.random.default_rng(100 * key)
        off = np.r_[0, r.normal(0, P['spread'], 2)][:S] if full else [off3]
        for o in off:
            T = mu * (2 * L * hz0 * 2**(o / 1200))**2
            w = k * np.sqrt((T + EI * k**2) / mu)
            dec = P['s0'] + P['eta'] * w / 2 * EI * k**2 / (T + EI * k**2) + w / (2 * P['Q']) * (P['copper'] if key <= P9.WOUND else 1) + P9.air(w / 2 / np.pi, 2 * np.sqrt(mu / np.pi / RHO), mu)
            for lean, up in ((1.0, 1.0), (P['lean'], 0.0)) if full else ((np.sqrt(S) * (P['others'] if one else 1.0), 1.0),):
                got['w'].append(w * (1 + (0 if up else P['split'])))
                got['dec'].append(dec)
                got['felt'].append(felt)
                got['hit'].append(hit * (1.0 if up else P['tilt']) if full else 0 * hit)
                got['c'].append(share * lean)
                got['kn'].append(k)
                slack += lean**2 * (mu * L / 3 - np.sum(share**2))
        push({q: np.concatenate(z) for q, z in got.items()}, N, len(got['w']), S if full else 0, key, slack, (L, d, mu))
    # the lengths behind the bridge
    for key in range(30, 89):
        hz = 440 * 2**((key - 49) / 12)
        L = min(0.0515 * (4186 / hz)**.94, 1.6)
        back = 0.20 * (0.04 / 0.20)**((key - 30) / 58) * (1 + r3.uniform(-.12, .12))
        d = (0.78 + 0.35 * (88 - key) / 58) * 1e-3
        mu = RHO * np.pi / 4 * d * d
        EI = E * np.pi / 64 * d**4
        got, slack = {q: [] for q in modes}, 0.0
        for _ in range(3):
            f1 = L * hz / back * 2**(r3.normal(0, 1.0) / 1200)
            T = mu * (2 * back * f1)**2
            n = np.arange(1, 5)
            k = n * np.pi / back
            f = k * np.sqrt((T + EI * k * k) / mu) / 2 / np.pi
            keep = f < 9000
            if not keep.any():
                n, k, f = np.array([1]), np.array([np.pi / back]), np.array([f1])
            else:
                n, k, f = n[keep], k[keep], f[keep]
            lean = P['behind'] * (P['others'] if one else 1.0)
            s = np.sqrt(2 * mu / back) * back * -np.cos(n * np.pi) / (n * np.pi)
            for q, z in dict(w=2 * np.pi * f, dec=P['othersLoss'] * (f / 2000)**.5 + P9.air(f, d, mu), felt=0 * f, hit=0 * f, c=s * lean, kn=k).items():
                got[q].append(z)
            slack += lean**2 * (mu * back / 3 - np.sum(s**2))
        push({q: np.concatenate(z) for q, z in got.items()}, 1, 1, 0, key, slack, (back, d, mu))
    A, B = P['plateX'], P['plateY']
    kx, ky, wq, nm, GL, GR = board(*(P[q] for q in BOARD))
    cross = lambda key: (lambda x, y: nm * P9.shape(kx, A, x * A) * P9.shape(ky, B, y * B))(*place(P, key))
    phf = np.zeros((len(a['each']), len(wq)))
    for key in played:
        phf[key - 1] = P['frame'] * (1 - P9.across(P, 'at', key)) * nm * P9.shape(kx, A, place(P, key)[0] * A) * P9.shape(ky, B, 0.1)
    m = int(P['knockMs'] * 1e-3 * fs)
    pulse = np.sin(np.pi * (np.arange(m) + .5) / m)**2
    knock = np.r_[np.zeros(int(P['knockAt'] * 1e-3 * fs)), pulse * P['knock'] * 0.1 / 5 / (pulse.sum() * h)]
    ev = sorted([(int(t * fs), 0, k - 1, x) for t, k, x, _ in strikes] + [(int((t + z) * fs), 1, k - 1, 0.) for t, k, _, z in strikes])
    steps = int(seconds * fs)
    pt = np.arange(steps // 64 + 2) * 64 / fs
    ped = np.interp(pt, *zip(*pedal)) if len(pedal) else 0 * pt
    out = np.zeros(2 * int(seconds * 48000) + 4, np.float32)
    keep = []

    def ints(z):
        keep.append(np.ascontiguousarray(z, np.int32))
        return keep[-1].ctypes.data_as(I)

    def dbl(z):
        keep.append(np.ascontiguousarray(z, float))
        return keep[-1].ctypes.data_as(D)
    s = Piano(keys=len(a['each']), nodes=len(nodes), plate=len(wq), events=len(ev), knocks=len(knock), steps=steps, skip=over, moves=0, h=h, loss=P['felt'], lever=P['lever'], decl=.5 / P['longQ'], land=land, kg=P['bridgeKg'],
              **{q: ints(a[q]) for q in ('first', 'each', 'lines', 'strings', 'na')}, **{q: dbl(np.concatenate(z)) for q, z in modes.items()},
              **{q: dbl(a[q]) for q in ('wa', 'slack', 'norm2', 'EA', 'mu', 'kl', 'wl', 'Mh', 'K', 'p')},
              wq=dbl(wq), decq=dbl(wq * (P['eta0'] + P['eta1'] * wq / 2 / np.pi / 1000) / 2), phi=dbl(np.array([cross(k) for k in nodes])), phk=dbl(nm * P9.shape(kx, A, 0.15) * P9.shape(ky, B, 0.12)), phf=dbl(phf),
              raL=dbl(GL.real), rbL=dbl(-GL.imag * wq * h), raR=dbl(GR.real), rbR=dbl(-GR.imag * wq * h),
              at=ints([e[0] for e in ev]), kind=ints([e[1] for e in ev]), key=ints([e[2] for e in ev]), vel=dbl([e[3] for e in ev]), knock=dbl(knock), pedal=dbl(ped), out=out.ctypes.data_as(C.POINTER(C.c_float)))
    if lib.play(C.byref(s)):
        raise ArithmeticError('it blew up')
    return out[:2 * int(seconds * 48000)].reshape(-1, 2).astype(float), a['first'][-1], len(wq)


if __name__ == '__main__':   # one note at one place must be what note() gives
    import json
    import time
    v = json.loads(Path(__file__).with_name('start12.json').read_text())
    for key in (4, 40, 76):
        x = P9.note(v, key, 2.7, 1.0)
        t = time.time()
        y, M, Q = play(v, [(0, key, 2.7, 9)], 1.0, one=key)
        t1 = time.time()
        z, _, _ = play(v, [(0, key, 2.7, 9)], 1.0)
        t2 = time.time()
        db = lambda e: 10 * np.log10(np.sum(e**2) / np.sum(x**2))
        print(f'key {key}: {M} string modes, {Q} of the board; one place: off by {db(x - y):.0f} dB, {t1 - t:.2f} s; along the bridges: loudness {db(z):+.1f} dB, off by {db(x - z):.0f} dB, {t2 - t1:.2f} s')
