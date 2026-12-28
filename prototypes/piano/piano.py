"""One piano note from physical values (note.c does the stepping)."""
import ctypes as C
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
lib = C.CDLL(str(HERE / 'note.dll'))
D = np.ctypeslib.ndpointer(np.float64)
lib.note.argtypes = [C.c_int, C.c_int, C.c_int, D, C.c_int, D, D, C.c_double, C.c_double, C.c_double, D, D, C.c_double, C.c_double, D, D, D, D, C.c_double, C.c_int, D, D, D, D, D, D, D] + [C.c_double] * 6 + [C.c_int, C.c_int, np.ctypeslib.ndpointer(np.float32), D, C.c_int]
RHO, E = 7850.0, 2.02e11   # piano wire

DEFAULT = dict(
    hz=261.6, L=0.64, d=1.02e-3, detune1=0.4, detune2=-0.3,       # cents
    s0=0.02, eta=1.0e-3, Q=12000.0,                               # losses: the ends', 1/s; the wire's where it bends; all of it
    others=0.3, othersLoss=4.0, behind=1.0, knock=0.1, knockMs=5.0, knockAt=1.0, eta1=0.01, lever=0.1, longQ=200.0,
    split=1e-4, lean=0.12,                                        # sideways: how much higher; how much of it the bridge follows
    Mh=8.7e-3, K=4.5e9, p=2.6, felt=0.25, tilt=0.08, at=0.12, width=0.008, even=0.0,
    plateX=1.35, plateY=1.75, thick=0.0085, Ex=1.15e10, Ey=0.95e10, rho=420.0, eta0=0.02, bridgeKg=1.0,
    bx=0.42, by=0.55, mx=0.35, my=0.30, gap=0.2, mz=0.25)


def air(f, d, mu):
    """what the air takes from a wire (Stokes; Valette and Cuesta), 1/s: nothing in it to fit"""
    return (2 * np.pi * 1.8e-5 + 2 * np.pi * d * np.sqrt(np.pi * 1.8e-5 * 1.2 * f)) / (2 * mu)


def others(P, over_hz=9000.0):
    """strings no hammer strikes: the top 20 notes', which have no dampers, and what every string has behind the bridge.
    (frequency, loss, mass shared with the bridge) of each mode, and the slack"""
    r = np.random.default_rng(3)   # which wire is how far out of tune: any piano has some such spread
    w, dec, c, slack = [], [], [], 0.0

    def add(hz, L, d, wires, lean, loss):
        nonlocal slack
        mu = RHO * np.pi / 4 * d * d
        n = np.arange(1, max(2, int(over_hz / hz) + 1))
        n = n[n * hz < over_hz * 1.2][:4]
        B = np.pi**2 * E * d * d / (64 * RHO * L**4 * hz**2)
        for _ in range(wires):
            q = hz * 2**(r.normal(0, 1.0) / 1200)
            f = n * q * np.sqrt(1 + B * n * n)
            s = mu * np.sqrt(2 / (mu * L)) * L * -np.cos(n * np.pi) / (n * np.pi)
            w.append(2 * np.pi * f)
            dec.append(loss * (f / 2000)**.5 + air(f, d, mu))
            c.append(s * lean)
            slack += lean**2 * (mu * L / 3 - np.sum(s**2))
    for key in range(69, 89):      # the top 20 of 88: middle C is the 40th
        hz = 440 * 2**((key - 49) / 12)
        add(hz, 0.0515 * (4186 / hz)**.94, (0.78 + 0.1 * (88 - key) / 20) * 1e-3, 3, P['others'], P['othersLoss'] * .5)
    for key in range(30, 89):      # behind the bridge: 20 cm of it in the tenor to 4 cm at the top, tuned by nobody
        hz = 440 * 2**((key - 49) / 12)
        L = 0.0515 * (4186 / hz)**.94
        L = min(L, 1.6)
        back = 0.20 * (0.04 / 0.20)**((key - 30) / 58) * (1 + r.uniform(-.12, .12))
        add(2 * L * hz / (2 * back), back, (0.78 + 0.35 * (88 - key) / 58) * 1e-3, 3, P['others'] * P['behind'], P['othersLoss'])
    return np.concatenate(w), np.concatenate(dec), np.concatenate(c), slack


def plate(P, fmax):
    """a spruce plate stiff along the grain, its ribs making up for it across; held at the rim"""
    m = np.arange(1, 90)
    a, b, t = P['plateX'], P['plateY'], P['thick']
    Dx, Dy = P['Ex'] * t**3 / 12, P['Ey'] * t**3 / 12
    X, Y = np.meshgrid(m, m, indexing='ij')
    kx, ky = X * np.pi / a, Y * np.pi / b
    sig = P['rho'] * t
    w = np.sqrt((Dx * kx**4 + 1.0 * np.sqrt(Dx * Dy) * kx**2 * ky**2 + Dy * ky**4) / sig)
    k = w < 2 * np.pi * fmax
    kx, ky, w = kx[k], ky[k], w[k]
    norm = 2 / np.sqrt(sig * a * b)
    return kx, ky, w, norm, sig


def radiated(P, kx, ky, w, norm, at):
    """what a mic hears of each mode at its own pitch: the plate's points, each by its distance (Rayleigh)"""
    n = 40
    x, y = (np.arange(n) + .5) / n * P['plateX'], (np.arange(n) + .5) / n * P['plateY']
    R = np.sqrt((x[:, None] - at[0])**2 + (y[None] - at[1])**2 + at[2]**2)
    dS = P['plateX'] * P['plateY'] / n**2
    SX, SY = np.sin(np.outer(kx, x)), np.sin(np.outer(ky, y))
    G = np.empty(len(w), complex)
    for i, om in enumerate(w):
        # points closer than half a wave of the plate can't be told apart on the grid: those modes cancel but for the edge
        G[i] = np.sum(SX[i][:, None] * SY[i][None] * np.exp(-1j * om * R / 343) / R)
    return 1.2 / (2 * np.pi) * norm * dS * G


CACHE = {}


def note(v, vel, seconds=2.0, over=2, fmax=14000.0, full=False, S=3):
    P = DEFAULT | v
    fs = 48000 * over
    h = 1 / fs
    L = P['L']
    mu = RHO * np.pi / 4 * P['d']**2
    N = max(4, int(min(fmax, 16000) / P['hz']))
    n = np.arange(1, N + 1)
    k = n * np.pi / L
    EI = E * np.pi / 64 * P['d']**4
    W, DEC, HIT, CB = [], [], [], []
    norm = np.sqrt(2 / (mu * L))
    slack = 0.0
    for s in range(S):
        hz = P['hz'] * 2**((0, P['detune1'], P['detune2'])[s] / 1200)
        T = mu * (2 * L * hz)**2 / (1 + EI * (np.pi / L)**2 / (mu * (2 * L * hz)**2))
        w = k * np.sqrt((T + EI * k**2) / mu)
        dec = P['s0'] + P['eta'] * w / 2 * EI * k**2 / (T + EI * k**2) + w / (2 * P['Q']) + air(w / 2 / np.pi, P['d'], mu)
        share = mu * norm * L * -np.cos(n * np.pi) / (n * np.pi)   # the mass a mode shares with the bridge's line
        hit = norm * np.sin(k * P['at'] * L) * np.sinc(k * P['width'] / 2 / np.pi)
        for lean, up in ((1.0, 1.0), (P['lean'], 0.0)):
            W.append(w * (1 + (0 if up else P['split'])))
            DEC.append(dec)
            # a string is never struck quite straight: some of the blow goes sideways
            HIT.append(hit * (1.0 if up else P['tilt']))
            CB.append(share * lean)
            slack += lean**2 * (mu * L / 3 - np.sum(share**2))
    wl = np.arange(1, 9) * np.pi / L * np.sqrt(E / RHO)   # 3.7 kHz and up: the speed of sound in steel
    ow, od, oc, osl = others(P)
    slack += osl
    m = int(P['knockMs'] * 1e-3 * fs)
    a0 = int(P['knockAt'] * 1e-3 * fs)   # the key's bottom, after the hammer's touch
    pulse = np.sin(np.pi * (np.arange(m) + .5) / m)**2
    # a key of 0.1 kg at a fifth of the hammer's speed, stopped dead: the part of that the case hands to the board
    pulse *= P['knock'] * 0.1 * vel / 5 / (pulse.sum() * h)
    knock = np.r_[np.zeros(a0), pulse]
    key = tuple(P[q] for q in ('plateX', 'plateY', 'thick', 'Ex', 'Ey', 'rho', 'mx', 'my', 'gap', 'mz'))
    if key not in CACHE:
        if len(CACHE) > 4:
            CACHE.clear()
        kx, ky, w, nm, sig = plate(P, 9000.0)
        CACHE[key] = kx, ky, w, nm, *(radiated(P, kx, ky, w, nm, (P['mx'] + g, P['my'], P['mz'])) for g in (0, P['gap']))
    kx, ky, wq, nm, GL, GR = CACHE[key]
    phi = nm * np.sin(kx * P['bx']) * np.sin(ky * P['by'])
    out = np.zeros(2 * int(seconds * 48000) + 2, np.float32)
    F = np.zeros(int(.02 * fs))
    wh = wq * h   # q' is in steps: its part a quarter turn on
    bad = lib.note(S, N, len(ow), knock, len(knock), nm * np.sin(kx * 0.15) * np.sin(ky * 0.12), k, 2 / (mu * L), E * np.pi / 4 * P['d']**2, mu, np.arange(1, 9) * np.pi / L, wl, wl[0] / 2 / P['longQ'], P['lever'], np.r_[np.concatenate(W), ow], np.r_[np.concatenate(DEC), od], np.concatenate(HIT), np.r_[np.concatenate(CB), oc], slack + P['bridgeKg'], len(wq), wq,
                   wq * (P['eta0'] + P['eta1'] * wq / 2 / np.pi / 1000) / 2, phi, GL.real.copy(), -GL.imag * wh, GR.real.copy(), -GR.imag * wh,
                   P['Mh'], P['K'], P['p'], P['felt'], vel, h, int(seconds * fs), over, out, F, len(F))
    x = out[:2 * int(seconds * 48000)].reshape(-1, 2).astype(float)
    if bad:
        x[:] = 0
    return (x, F, len(wq), N) if full else x


if __name__ == '__main__':
    import time
    for vel in (0.5, 1.5, 4.0):
        t = time.time()
        x, F, P, N = note({}, vel, full=True)
        q = np.abs(np.fft.rfft(x[:48000, 0] * np.hanning(48000)))
        o = [20 * np.log10(q[max(0, int(261.6 * i) - 6):int(261.6 * i * (1 + 4e-4 * i * i)) + 8].max()) for i in (1, 2, 3, 4, 6, 8, 12, 16)]
        lev = [20 * np.log10(np.sqrt(np.mean(x[int(a * 48000):int((a + .1) * 48000)]**2)) + 1e-12) for a in (0, .2, .5, 1, 1.8)]
        c = np.flatnonzero(F > 0)
        print(f'{vel} m/s: {time.time() - t:.2f} s, plate {P}, string {N}; peak {np.abs(x).max():.3g}; hammer {F.max():.0f} N, on for {(c[-1] - c[0]) / 96:.2f} ms; overtones',
              np.round(np.array(o) - o[0]).astype(int), 'levels', np.round(lev, 1))
