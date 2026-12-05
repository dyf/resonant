"""
Independent NumPy reference for the instrument physics.

Written directly from the equations, not generated from the instrument
language, so it checks both the physics and the code generators. Differences
from the engine are deliberate re-formulations that must give the same numbers:
  - the previous step's Laplacian is recomputed from u_prev instead of carried;
  - whole-grid array operations instead of per-cell loops.

Grid conventions (shared with the engine): cell (i, j) has unit coordinates
x = (i + 0.5 - G/2) / R, y likewise; cells within 2 of the grid edge are never
inside; displacement outside the mask is always zero.
"""
import numpy as np

f32 = np.float32


def unit_coords(G, R):
    j, i = np.mgrid[0:G, 0:G]
    return (i + 0.5 - G / 2) / R, (j + 0.5 - G / 2) / R, i, j


def mask(instrument, shape, G, R):
    x, y, i, j = unit_coords(G, R)
    margin = (i >= 2) & (j >= 2) & (i < G - 2) & (j < G - 2)
    r = np.hypot(x, y)
    if instrument == 'cymbal':
        m = (r < 1) & (r > 0.1)
    elif shape == 'round':
        m = r < 1
    elif shape == 'square':
        m = (np.abs(x) < 0.886) & (np.abs(y) < 0.886)
    else:
        raise ValueError(shape)
    return m & margin


def stiffness(G, R, inside):
    x, y, _, _ = unit_coords(G, R)
    r = np.hypot(x, y)
    return np.where(inside, np.where(r < 0.3, 1.0, 0.42 - 0.15 * (r - 0.3) / 0.7), 0.0).astype(f32)


def shift(a, dx, dy):
    """Value at (i+dx, j+dy) for every cell (zeros wrap in from outside the grid, which is all zero here)."""
    return np.roll(np.roll(a, -dy, 0), -dx, 1)


def lap(a):
    return shift(a, -1, 0) + shift(a, 1, 0) + shift(a, 0, -1) + shift(a, 0, 1) - 4 * a


def run(sc):
    """Simulate a scenario dict (see make_golden.py). Returns the mic samples (displacement)."""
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
    mk = sc['mic']
    mj, mi = divmod(mk, G)
    plate = sc['instrument'] == 'cymbal'
    dk = stiffness(G, R, inside) if plate else None
    nla = P.get('nla', f32(0))

    def nf(a):
        q = nla * a * a
        return a * q * f32(0.15) / (f32(0.15) + q)

    u = np.zeros((G, G), f32); up = np.zeros((G, G), f32)
    out, acc = [], 0.0
    for s in range(sc['samples'] * K):
        acc += u[mj, mi] + 0.5 * (u[mj, mi - 1] + u[mj, mi + 1] + u[mj - 1, mi] + u[mj + 1, mi])
        L, Lp = lap(u), lap(up)
        if plate:
            Lc = lambda dx, dy: shift(L, dx, dy)  # Laplacian at a neighbour
            bi = (shift(dk, -1, 0) * Lc(-1, 0) + shift(dk, 1, 0) * Lc(1, 0) + shift(dk, 0, -1) * Lc(0, -1)
                  + shift(dk, 0, 1) * Lc(0, 1) - 4 * dk * L)
            nl = (nf(shift(u, 1, 0) - u) - nf(u - shift(u, -1, 0)) + nf(shift(u, 0, 1) - u) - nf(u - shift(u, 0, -1))) if nla > 0 else 0
            slope2 = (shift(u, 1, 0) - shift(u, -1, 0)) ** 2 + (shift(u, 0, 1) - shift(u, 0, -1)) ** 2
            sd = P['s0'] + f32(0.002) * np.minimum(f32(1), nla * slope2 / f32(0.6))
            un = (2 * u - (1 - sd) * up - P['mu2'] * bi + nl + P['s1'] * (L - Lp)) / (1 + sd)
        else:
            un = (2 * u - (1 - P['s0']) * up + P['c2'] * L + P['s1'] * (L - Lp)) / (1 + P['s0'])
        for peak, steps, start, g in hits:
            ph = (s - start) / steps
            if 0 <= ph < 1:
                un = un - f32(peak * np.sin(np.pi * ph) ** 2) * g
        un = np.where(inside, un, 0).astype(f32)
        up, u = u, un
        if (s + 1) % K == 0:
            out.append(acc / (3 * K)); acc = 0.0
    return np.array(out), int(inside.sum())
