"""
Independent NumPy reference for the instrument physics.

Written directly from the equations, not generated from the instrument
language, so it checks both the physics and the code generators. Differences
from the engine are deliberate re-formulations that must give the same numbers:
  - the plate coupling's smoothing is applied as separate passes, and its sums in float64;
  - the previous step's Laplacian is recomputed from u_prev instead of carried;
  - whole-grid array operations instead of per-cell loops.

Grid conventions (shared with the engine): cell (i, j) has unit coordinates
x = (i + 0.5 - G/2) / R, y likewise; cells within 2 of the grid edge are never
inside; displacement outside the mask is always zero.
"""
import numpy as np

f32 = np.float32
EPS = 1e-12


def smoothed_d2(a):
    """Cxx, Cyy, Cxy: second differences of the 3x3-binomial-smoothed field (5x5 stencils)."""
    def sm(b, axis):   # [1, 2, 1] / 4 along an axis (0 = y, 1 = x)
        dx, dy = (1, 0) if axis == 1 else (0, 1)
        return (shift(b, -dx, -dy) + 2 * b + shift(b, dx, dy)) / 4
    s = sm(sm(a, 0), 1)
    xx = shift(s, -1, 0) - 2 * s + shift(s, 1, 0)
    yy = shift(s, 0, -1) - 2 * s + shift(s, 0, 1)
    xy = (shift(s, 1, 1) + shift(s, -1, -1) - shift(s, 1, -1) - shift(s, -1, 1)) / 4
    return xx, yy, xy


def stress_modes(inside, n_want):
    """Lowest in-plane stress modes (clamped biharmonic: Laplacian over inside cells, squared), scaled by 1/sqrt(mu)."""
    idx = np.flatnonzero(inside.ravel()); G = inside.shape[0]
    pos = -np.ones(G * G, int); pos[idx] = np.arange(len(idx))
    L = np.zeros((len(idx), len(idx)))
    for n, k in enumerate(idx):
        L[n, n] = -4
        for d in (-1, 1, -G, G):
            if pos[k + d] >= 0: L[n, pos[k + d]] = 1
    mu, psi = np.linalg.eigh(L.T @ L)
    na = n_want
    while mu[na] - mu[na - 1] < 1e-6 * mu[na]: na += 1
    out = np.zeros((na, G, G))
    for a in range(na): out[a].ravel()[idx] = psi[:, a] / np.sqrt(mu[a])
    return out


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
    vk = float(P.get('vk', 0))
    stretch = sc.get('coupling') == 'stretch'
    psi = stress_modes(inside, sc.get('airyModes', 8)) if plate and vk > 0 and not stretch else None
    Q2 = 0.0                                  # local stretching: sum of q^2 of the latest state
    r = np.sqrt(2 * EPS)                     # SAV variable (float64 here; float32 in the engines)

    u = np.zeros((G, G), f32); up = np.zeros((G, G), f32)
    out, acc = [], 0.0
    for s in range(sc['samples'] * K):
        acc += u[mj, mi] + 0.5 * (u[mj, mi - 1] + u[mj, mi + 1] + u[mj - 1, mi] + u[mj + 1, mi])
        L, Lp = lap(u), lap(up)
        if plate:
            # biharmonic with variable stiffness, from a Laplacian (the Laplacian at each neighbour)
            B = lambda La: (shift(dk, -1, 0) * shift(La, -1, 0) + shift(dk, 1, 0) * shift(La, 1, 0)
                            + shift(dk, 0, -1) * shift(La, 0, -1) + shift(dk, 0, 1) * shift(La, 0, 1) - 4 * dk * La)
            bi, bp = B(L), B(Lp)                         # the engines carry the previous step's
            sd = P['s0']
            un = (2 * u - (1 - sd) * up - P['mu2'] * bi + P['s1'] * (L - Lp) - P.get('s2', 0) * (bi - bp)) / (1 + sd)
        else:
            un = (2 * u - (1 - P['s0']) * up + P['c2'] * L + P['s1'] * (L - Lp)) / (1 + P['s0'])
        for peak, steps, start, g in hits:
            ph = (s - start) / steps
            if 0 <= ph < 1:
                un = un - f32(peak * np.sin(np.pi * ph) ** 2) * g
        un = np.where(inside, un, 0).astype(f32)
        if plate and vk > 0 and stretch:
            # local stretching with a scalar auxiliary variable (src/engine/coupling.js, cStretch)
            m = inside.astype(np.float64); ud = 1 / (1 + float(P['s0'])); uu = u.astype(np.float64)
            tgt = np.sqrt(2 * (0.5 * vk * Q2 + EPS))
            r = min(r, 2 * tgt)
            gx = 0.5 * (shift(uu, 1, 0) - shift(uu, -1, 0)); gy = 0.5 * (shift(uu, 0, 1) - shift(uu, 0, -1))
            q = m * 0.5 * (gx * gx + gy * gy)
            Q2 = float((q * q).sum())
            qx, qy = q * gx, q * gy
            gv = m * (-vk / tgt) * (0.5 * (shift(qx, 1, 0) - shift(qx, -1, 0)) + 0.5 * (shift(qy, 0, 1) - shift(qy, 0, -1)))
            xl = un.astype(np.float64) - up
            q1, q2 = (gv * xl).sum(), (ud * gv * gv).sum()
            gy_ = q1 - r * q2; beta = gy_ / (4 + q2)
            un = (un - ud * gv * (r + beta)).astype(f32)
            r = max(0.0, r + 0.5 * (gy_ - beta * q2))
        if psi is not None:
            # von Karman coupling with a scalar auxiliary variable (src/engine/coupling.js)
            m = inside.astype(np.float64); ud = 1 / (1 + float(P['s0']))
            xx, yy, xy = (m * v for v in smoothed_d2(u.astype(np.float64)))
            g = np.einsum('aij,ij->a', psi, 2 * (xx * yy - xy * xy))
            V = 0.5 * vk * g @ g
            r = min(r, 2 * np.sqrt(2 * (V + EPS)))          # relaxation cap (coupling.js RELAX)
            S = np.einsum('a,aij->ij', vk * g, psi)
            p1, p2, p3 = S * xx, S * yy, S * xy
            gv = m * (2 / np.sqrt(2 * (V + EPS))) * (smoothed_d2(p1)[1] + smoothed_d2(p2)[0] - 2 * smoothed_d2(p3)[2])
            xl = un.astype(np.float64) - up
            q1, q2 = (gv * xl).sum(), (ud * gv * gv).sum()
            gy = q1 - r * q2; beta = gy / (4 + q2)
            un = (un - ud * gv * (r + beta)).astype(f32)
            r = r + 0.5 * (gy - beta * q2)
        up, u = u, un
        if (s + 1) % K == 0:
            out.append(acc / (3 * K)); acc = 0.0
    return np.array(out), int(inside.sum())
