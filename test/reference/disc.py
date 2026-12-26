"""
The exact sound of a bare disc (radius 1) moving in free air, from a few smooth shapes.

The pressure difference across the disc is a sum of shapes sqrt(1 - r^2) r^n P_m^(n, 1/2)(1 - 2 r^2) cos n(angle), whose
plane-wave parts are spherical Bessel functions, so the wave equation outside the disc is one small matrix for each
frequency and n. What a cell's motion gives at the microphone is then the sum over shapes of gain(frequency) times the
shape at the cell; 2 / distance is a cell in an endless wall. k: wavenumber times radius; time goes as exp(-i w t).
"""
from math import factorial, gamma, pi, sqrt

import numpy as np

TOP = 6
SHAPES = [(n, m) for n in range(TOP + 1) for m in range((TOP - n) // 2 + 1)]


def jacobi(m, a, b, x):
    """P_m^(a, b)(x), by its finite sum."""
    c = lambda t, s: gamma(t + 1) / (gamma(s + 1) * gamma(t - s + 1))
    return sum(c(m + a, m - s) * c(m + b, s) * ((x - 1) / 2) ** s * ((x + 1) / 2) ** (m - s) for s in range(m + 1))


def shape(n, m, x, y):
    """At (x, y), x towards the microphone; 0 beyond the rim."""
    r2 = np.minimum(x * x + y * y, 1)
    return np.sqrt(1 - r2) * jacobi(m, n, 0.5, 1 - 2 * r2) * ((x + 1j * y) ** n).real


def bessels(top, x):
    """Spherical Bessel functions j_0 ... j_top at x > 0, by downward recurrence."""
    a, b, o = np.zeros_like(x), np.full_like(x, 1e-30), np.zeros((top + 1, len(x)))
    for v in range(int(max(top, x.max())) + 30, 0, -1):
        a, b = b, (2 * v + 1) / x * b - a
        if v - 1 <= top: o[v - 1] = b
        s = np.where(np.abs(b) > 1e100, 1e-100, 1.0)
        a, b, o = a * s, b * s, o * s
    j0, j1 = np.sin(x) / x, np.sin(x) / x ** 2 - np.cos(x) / x
    return o * np.where(np.abs(j0) > np.abs(j1), j0 / np.where(o[0] == 0, 1, o[0]), j1 / np.where(o[1] == 0, 1, o[1]))


def gains(k, out, height):
    """Each shape's gain at each wavenumber: len(k) x len(SHAPES), complex."""
    norm = lambda m: sqrt(2) * gamma(m + 1.5) / factorial(m) * sqrt(2 / pi)
    gx, gw = np.polynomial.legendre.leggauss(16)
    a, t = (gx + 1) * pi / 4, (np.arange(48) + 0.5) * 2 * pi / 48
    x, y = np.outer(np.sin(a), np.cos(t)).ravel(), np.outer(np.sin(a), np.sin(t)).ravel()
    area = np.repeat(gw * pi / 4 * np.cos(a) * np.sin(a), 48) * 2 * pi / 48
    d = np.sqrt((x - out) ** 2 + y ** 2 + height ** 2)
    F = np.array([shape(n, m, x, y) for n, m in SHAPES])
    qx, qw = np.polynomial.legendre.leggauss(40)
    result = np.zeros((len(k), len(SHAPES)), complex)
    for i, kk in enumerate(k):
        sent = F @ (area * height * (1 - 1j * kk * d) * np.exp(1j * kk * d) / (4 * pi * d ** 3))
        # sqrt(q^2 - k^2) - q, over the waves slower than k and faster
        a = (qx + 1) * pi / 4
        edges = np.linspace(0, np.arccosh(max(60.0, 6 * kk) / kk), 13)
        half = (edges[1] - edges[0]) / 2
        u, wu = np.concatenate([(p + q) / 2 + half * qx for p, q in zip(edges, edges[1:])]), np.tile(qw * half, 12)
        q = np.r_[kk * np.sin(a), kk * np.cosh(u)]
        w = np.r_[qw * pi / 4 * kk * np.cos(a), wu * kk * np.sinh(u)]
        rest = np.r_[-1j * kk * np.cos(a) - kk * np.sin(a), kk * np.sinh(u) - kk * np.cosh(u)]
        J = bessels(TOP + 1, q)
        for n in range(TOP + 1):
            js = [s for s, v in enumerate(SHAPES) if v[0] == n]
            v = [n + 2 * SHAPES[s][1] + 1 for s in js]
            size = np.array([norm(SHAPES[s][1]) for s in js])
            A = np.array([[(w * rest * J[p] * J[r] / q).sum() + (pi / (2 * (2 * p + 1)) if p == r else 0) for r in v] for p in v])
            result[i, js] = 4 * pi * np.linalg.solve(A * np.outer(size, size) * pi / 2 * (2 if n == 0 else 1), sent[js])
    return result
