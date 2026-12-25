"""
Independent NumPy reference for the instrument physics.

Written directly from the equations, not generated from the instrument
language, so it checks both the physics and the code generators. Differences
from the engine are deliberate re-formulations that must give the same numbers:
  - the cymbal runs in float64 throughout, its twisting stiffness built from corner differences and its sound sent
    from every cell on its own;
  - the previous step's Laplacian and bending are recomputed from u_prev instead of carried;
  - whole-grid array operations instead of per-cell loops.

Grid conventions (shared with the engine): cell (i, j) has unit coordinates
x = (i + 0.5 - G/2) / R, y likewise; cells within 2 of the grid edge are never
inside; displacement outside the mask is always zero.
"""
import numpy as np

import disc
import stick as sticks

f32 = np.float32
EPS = 1e-12


def unit_coords(G, R):
    j, i = np.mgrid[0:G, 0:G]
    return (i + 0.5 - G / 2) / R, (j + 0.5 - G / 2) / R, i, j


def mask(instrument, shape, G, R):
    x, y, i, j = unit_coords(G, R)
    margin = (i >= 2) & (j >= 2) & (i < G - 2) & (j < G - 2)
    r = np.hypot(x, y)
    if instrument == 'cymbal':   # and the ring of cells round it (diagonals too), so that the rim is free
        m = (r < 1) & margin
        m = np.any([shift(m, dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], 0)
    elif shape == 'round':
        m = r < 1
    elif shape == 'square':
        m = (np.abs(x) < 0.886) & (np.abs(y) < 0.886)
    else:
        raise ValueError(shape)
    return m & margin


def shift(a, dx, dy):
    """Value at (i+dx, j+dy) for every cell (zeros wrap in from outside the grid, which is all zero here)."""
    return np.roll(np.roll(a, -dy, 0), -dx, 1)


def lap(a):
    return shift(a, -1, 0) + shift(a, 1, 0) + shift(a, 0, -1) + shift(a, 0, 1) - 4 * a


def stiffness(shape, spots, G, R):
    """The hammered plate's bending stiffness, over the bell's: falling to the rim, uneven by its spots, 0 outside."""
    x, y, _, _ = unit_coords(G, R)
    r, sp = np.hypot(x, y), np.array(spots)
    thick = sum(h * np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * shape['spot'] ** 2)) for a, b, h in sp) / (np.sqrt(len(sp)) * shape['spot'])
    v = np.where(r < shape['bell'], 1, shape['shoulder'] + (shape['rim'] - shape['shoulder']) * (r - shape['bell']) / (1 - shape['bell']))
    return np.where(r < 1, np.minimum(1, v * np.exp(3 * shape['uneven'] * np.clip(thick, -2, 2))), 0)


def arrivals(inside, G, R, mk, height, travel):
    """What the microphone hears of the plate: (cell, delay in samples, weight) arrays. Each cell's sound straight
    (split between two samples), and its other face's, upside down, round the rim in 12 directions, from the middle of
    its square of 2 x 2 cells and to the nearest sample. The microphone is 5 times as far out as the cell mk."""
    x, y, i, j = unit_coords(G, R)
    n, k = inside.sum(), np.flatnonzero(inside)
    mx, my = 5 * x.ravel()[mk], 5 * y.ravel()[mk]
    dist = lambda a, b: np.sqrt((a - mx) ** 2 + (b - my) ** 2 + height ** 2)
    x, y, block = x.ravel()[k], y.ravel()[k], ((j // 2) * G + i // 2).ravel()[k]
    d = dist(x, y)
    _, b = np.unique(block, return_inverse=True)
    bx, by = (np.bincount(b, v) / np.bincount(b) for v in (x, y))
    bx, by, round_ = bx[b], by[b], []
    for a in range(12):
        c, s = np.cos((a + 0.5) * np.pi / 6), np.sin((a + 0.5) * np.pi / 6)
        p = bx * c + by * s
        out = -p + np.sqrt(np.maximum(p * p + np.maximum(1 - bx ** 2 - by ** 2, 0), 0))
        round_.append(out + dist(bx + out * c, by + out * s))
    first = min(d.min(), np.min(round_)) - 3 / travel   # (all of it 3 samples later than it could be)
    t = (d - first) * travel
    f = t - np.floor(t)
    cells, delays, weights = [k, k], [np.floor(t), np.floor(t) + 1], [(1 - f) * 2 / d / n, f * 2 / d / n]
    for e in round_:
        cells.append(k); delays.append(np.floor((e - first) * travel + 0.5)); weights.append(-2 / e / 12 / n)
    return np.concatenate(cells), np.concatenate(delays).astype(int), np.concatenate(weights), first


def through_air(paths, moving, inside, G, R, mk, height, travel, first):
    """What comes by the paths, and each sample's cell speeds (samples x cells): the lows, whose waves are longer than the
    plate, as the exact solution has them (disc.py), the rest by the paths; halved between them by Linkwitz and Riley's
    fourth-order filter at wavenumber x radius = 5."""
    x, y, i, j = unit_coords(G, R)
    k = np.flatnonzero(inside)
    mx, my = 5 * x.ravel()[mk], 5 * y.ravel()[mk]
    out = np.hypot(mx, my)
    c, s, X, Y = mx / out, my / out, x.ravel()[k], y.ravel()[k]
    phi = np.array([disc.shape(n, m, X * c + Y * s, Y * c - X * s) for n, m in disc.SHAPES])
    _, b = np.unique(((j // 2) * G + i // 2).ravel()[k], return_inverse=True)   # (each 2 x 2 cells take their mean)
    phi = np.array([(np.bincount(b, p) / np.bincount(b))[b] for p in phi]) / len(k)
    N, n = 2048, len(paths)
    w = 2 * np.pi * np.arange(N // 2 + 1) / N
    ka, z = w * travel, 1j * np.tan(np.minimum(w / 2, 1.57)) / np.tan(5 / travel / 2)
    low = 1 / (z * z + np.sqrt(2) * z + 1) ** 2
    q = np.flatnonzero(ka <= 15)
    H = np.zeros((N // 2 + 1, len(phi)), complex)
    H[q] = np.conj(disc.gains(np.maximum(ka[q], 1e-6), out, height)) * (np.exp(1j * ka[q] * first) * low[q] * np.clip((15 - ka[q]) / 5, 0, 1))[:, None]
    h = np.fft.irfft(H, N, axis=0)
    p = moving @ phi.T
    lows = sum(np.convolve(p[:, a], h[:n, a])[:n] for a in range(len(phi)))
    # the filter's high half, twice a second-order step from rest
    g = np.tan(5 / travel / 2)
    for _ in range(2):
        b0, a1, a2 = 1 / (1 + np.sqrt(2) * g + g * g), 2 * (g * g - 1), 1 - np.sqrt(2) * g + g * g
        o = np.zeros(n)
        for t in range(n):
            o[t] = b0 * (paths[t] - 2 * (paths[t - 1] if t > 0 else 0) + (paths[t - 2] if t > 1 else 0) - a1 * (o[t - 1] if t > 0 else 0) - a2 * (o[t - 2] if t > 1 else 0))
        paths = o
    return paths + lows


def stretchless(inside, G, R):
    """What a curved plate with a free rim bends in without stretching: r^n cos n(angle), r^n sin n(angle), n to 10, as
    orthonormal columns over the inside cells."""
    x, y, _, _ = unit_coords(G, R)
    z = (x + 1j * y)[inside]
    return np.linalg.qr(np.array([z.real ** 0] + [f(z ** n) for n in range(1, 11) for f in (np.real, np.imag)]).T)[0]


def run_cymbal(sc):
    """The cymbal: a dished, hammered plate with a free rim, struck by a stick, heard by a microphone in the air."""
    G, R, K, P, stick, shape = sc['G'], sc['R'], sc['K'], sc['params'], sc['stick'], sc['shape_values']
    x, y, i, j = unit_coords(G, R)
    inside = mask('cymbal', '', G, R)
    D, r = stiffness(shape, sc['spots'], G, R), np.hypot(x, y)
    clamp, felt = (inside & (r < 0.0863)) * 1.0, (inside & (r < 0.1863)) * 1.0
    dt = 1 / (sc['fs'] * K)

    def corner(a):   # the difference across each cell's upper right corner
        return shift(a, 1, 1) - shift(a, 1, 0) - shift(a, 0, 1) + a
    Dq = (D + shift(D, 1, 0) + shift(D, 0, 1) + shift(D, 1, 1)) / 4

    def bending(u):
        """div div of the moments, Poisson's ratio 0.3: lap(D lap u) - 0.7 (dyy(D dxx u) + dxx(D dyy u) - 2 dxy(D dxy u))"""
        xx, yy = shift(u, 1, 0) + shift(u, -1, 0) - 2 * u, shift(u, 0, 1) + shift(u, 0, -1) - 2 * u
        a, b, q = D * xx, D * yy, Dq * corner(u)
        twist = q - shift(q, -1, 0) - shift(q, 0, -1) + shift(q, -1, -1)
        return lap(D * (xx + yy)) - 0.7 * (shift(b, 1, 0) + shift(b, -1, 0) - 2 * b + shift(a, 0, 1) + shift(a, 0, -1) - 2 * a - 2 * twist)

    # the stick: its tip on a spring, and its bending shapes
    hz, tip = np.array(stick['hz']), np.array(stick['tip'])
    sw, sl = 4 * np.sin(np.pi * hz * dt) ** 2, np.exp(-2 * dt * (6.9 / stick['hand'] + np.pi * stick['wood'] * hz))
    sg = tip / (P['stm'] * stick['rigid'])
    hits = []
    for h in sc['hits']:
        g = np.exp(-((i + 0.5 - h['x']) ** 2 + (j + 0.5 - h['y']) ** 2) / (2 * max(0.6, h['w']) ** 2))
        hits.append(dict(start=h['startS'] * K, steps=h['durS'] * K, g=g, w=g * inside / (g * inside).sum(), over=(g * inside).sum(), amp=h['amp'], z=0.0, v=0.0,
                         q=np.zeros(len(hz)), p=np.zeros(len(hz))))
    cells, delays, weights, first = arrivals(inside, G, R, sc['mic'], P['eh'], P['er'])
    heard, moving = np.zeros(sc['samples'] + delays.max() + 1), np.zeros((sc['samples'], inside.sum()))
    speeds = np.zeros((sc['samples'], len(hz)))   # the stick's shapes'
    S, smooth, grows, before = stretchless(inside, G, R), np.zeros((G, G)), np.zeros((G, G)), None

    sd = P['s0'] + P['sf'] * felt
    ud = inside / (1 + sd)
    s1, s2 = P['s1'] * (D > 0), P['s2'] * (D > 0)
    u, up, hb, Q2, sav = np.zeros((G, G)), np.zeros((G, G)), np.zeros((G, G)), 0.0, np.sqrt(2 * EPS)
    for s in range(sc['samples'] * K):
        force = np.zeros((G, G))
        for h in hits:
            ph = s - h['start']
            if not 0 <= ph < h['steps']: continue
            f = 0.0
            if ph == 0: h['z'], h['v'] = -(h['w'] * u).sum(), h['amp'] * P['stv']
            if ph * dt < stick['contact'] * (1 - 1e-9):
                d = max(0.0, h['z'] + h['q'].sum() + (h['w'] * u).sum())
                f = P['stk'] * d ** 1.5
                h['v'] -= f / P['stm']; h['z'] += h['v']
            h['p'] = (h['p'] - sw * h['q'] - f * sg) * sl
            h['q'] = h['q'] + h['p']
            force += f / h['over'] * h['g']
        if s % K == 0:
            at = s // K
            speeds[at] = sum(h['p'] for h in hits)
            np.add.at(heard, at + delays, weights * (u - up).ravel()[cells])
            moving[at] = (u - up)[inside]
            # the part of the bending that does not stretch the plate: found once a sample, then on in a straight line
            much = S.T @ u[inside]
            much[:3] *= 1 - P['kr']   # (bobbing and rocking, which the stand holds)
            now = S @ much
            smooth[inside], grows[inside] = now, 0 if before is None else (now - before) / K
            before = now
        b, was = bending(u) * inside, bending(up) * inside
        un = u + (((1 - sd) * (u - up) - P['mu2'] * b - P['hd'] * (b - hb) + s1 * (lap(u) - lap(up)) - s2 * (b - was) - P['rk'] * clamp * u - P['sh'] * (u - smooth)) / (1 + sd) - force) * inside
        smooth = smooth + grows
        hb += P['hr'] * (b - hb)
        if P['vk'] > 0:
            # stretching, with a scalar auxiliary variable (src/engine/coupling.js, cStretch)
            tgt = np.sqrt(2 * (0.5 * P['vk'] * Q2 + EPS))
            sav = min(sav, 2 * tgt)
            gx, gy = 0.5 * (shift(u, 1, 0) - shift(u, -1, 0)), 0.5 * (shift(u, 0, 1) - shift(u, 0, -1))
            q = (D > 0) * (0.5 * (gx * gx + gy * gy))   # (the metal: not the ring outside its rim)
            Q2 = (q * q).sum()
            fx, fy = q * gx, q * gy
            gv = inside * (-P['vk'] / tgt) * (0.5 * (shift(fx, 1, 0) - shift(fx, -1, 0)) + 0.5 * (shift(fy, 0, 1) - shift(fy, 0, -1)))
            q1, q2 = (gv * (un - up)).sum(), (ud * gv * gv).sum()
            a = q1 - sav * q2; beta = a / (4 + q2)
            un = un - ud * gv * (sav + beta)
            sav = max(0.0, sav + 0.5 * (a - beta * q2))
        up, u = u, un
    air = through_air(heard[:sc['samples']], moving, inside, G, R, sc['mic'], P['eh'], P['er'], first)
    x, y, _, _ = unit_coords(G, R)
    H = sticks.heard(P['es'], (5 * x.ravel()[sc['mic']], 5 * y.ravel()[sc['mic']]), P['eh'], first, P['er'], sc['fs'], sticks.shapes()[2])
    air += sum(np.convolve(speeds[:, m], H[:, m])[:len(air)] for m in range(len(hz)))
    return air / (48000 * dt), int(inside.sum())


def run(sc):
    """Simulate a scenario dict (see make_golden.py). Returns the mic samples (a drum's: displacement)."""
    if sc['instrument'] == 'cymbal': return run_cymbal(sc)
    G, R, K = sc['G'], sc['R'], sc['K']
    inside = mask(sc['instrument'], sc.get('shape', 'round'), G, R)
    P = {k: f32(v) for k, v in sc['params'].items()}
    j, i = np.mgrid[0:G, 0:G]
    qx, qy = (i + 0.5).astype(f32), (j + 0.5).astype(f32)
    hits = []
    for h in sc['hits']:
        steps = h['durS'] * K
        w = max(0.7, h['w'])
        g = np.exp(-((qx - h['x']) ** 2 + (qy - h['y']) ** 2) / (2 * w * w)).astype(f32)
        hits.append((f32(h['amp'] / K * 2 / steps), steps, h['startS'] * K, g))
    mj, mi = divmod(sc['mic'], G)
    u = np.zeros((G, G), f32); up = np.zeros((G, G), f32)
    out, acc = [], 0.0
    for s in range(sc['samples'] * K):
        acc += u[mj, mi] + 0.5 * (u[mj, mi - 1] + u[mj, mi + 1] + u[mj - 1, mi] + u[mj + 1, mi])
        L, Lp = lap(u), lap(up)
        un = (2 * u - (1 - P['s0']) * up + P['c2'] * L + P['s1'] * (L - Lp)) / (1 + P['s0'])
        for peak, steps, start, g in hits:
            ph = (s - start) / steps
            if 0 <= ph < 1:
                un = un - f32(peak * np.sin(np.pi * ph) ** 2) * g
        up, u = u, np.where(inside, un, 0).astype(f32)
        if (s + 1) % K == 0:
            out.append(acc / (3 * K)); acc = 0.0
    return np.array(out), int(inside.sum())
