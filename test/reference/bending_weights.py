"""
The weights of the plates' corrected bending (WEIGHTS in runtime/src/plate_step.hpp).

A wave of wavenumber k (a cell being 1 long) on a plate swings through omega = c k^2 in a step, c = mu sqrt(D). The grid's bending
gives the square of its Laplacian instead, X^2, X = 4 sin^2(kx/2) + 4 sin^2(ky/2), and the step hears a spring of w^2 a step as
2 asin(w / 2). With the displacement sent through S = 1 + e X + d Q before and after the bending (Q = 16 sin^2 sin^2, the
Laplacian's two halves one after the other), w = c X S. For each c this finds the e and d that bring c X S nearest to 2 sin(c k^2 / 2),
what the true tone needs, over all the waves a grid holds, the long ones counting the most, with none past LIMIT.

    uv run python test/reference/bending_weights.py        (it prints the table to put there)
"""
import numpy as np

LIMIT = 1.8   # radians or so a step; the scheme's end is 2, and the rest is for the felts, the air and the stick
STEP, COUNT = 0.025, 33

n = 33
a, b = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n)))   # sin^2 of half the wavenumbers, each way
a, b = a[a >= b], b[a >= b]
KK = (2 * np.arcsin(np.sqrt(a)))**2 + (2 * np.arcsin(np.sqrt(b)))**2
X, Q = 4 * (a + b), 16 * a * b


def weights(c, limit=LIMIT):
    """e and d for waves of c k^2 a step"""
    want = 2 * np.sin(np.minimum(c * KK, 2 * np.arcsin(limit / 2)) / 2) / c
    counts = np.sqrt(1 / (X + .15))
    (e0, e1), (d0, d1) = (-.14, .2), (-.12, .04)
    for _ in range(4):   # finer and finer round the best
        E, D = np.meshgrid(np.linspace(e0, e1, 41), np.linspace(d0, d1, 41), indexing='ij')
        S = 1 + E[..., None] * X + D[..., None] * Q
        got = X * S
        bad = (c * got > limit).any(-1) | (S < .05).any(-1)
        off = np.where(bad, np.inf, np.sum((counts * (got - want))**2, -1))
        i, j = np.unravel_index(np.argmin(off), off.shape)
        de, dd = (e1 - e0) / 10, (d1 - d0) / 10
        e0, e1, d0, d1 = E[i, j] - de, E[i, j] + de, D[i, j] - dd, D[i, j] + dd
    return E[i, j], D[i, j]


def table():
    """e, then d, by c = 0, STEP.. (0 itself: as good as 0.01)"""
    return np.array([weights(max(k * STEP, .01)) for k in range(COUNT)]).T


if __name__ == '__main__':
    for row in table():
        print('    {' + ', '.join(f'{x:.4f}f' for x in row) + '},')
