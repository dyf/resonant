"""What a fit may change, and the search over it."""
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class Param:
    """A value a fit may change: its name (the engine's, as resonant.physics gives it, `mount.1` for one of several;
    or a control's; `high:<stroke>` for one stroke alone, `velocity:<stroke>` how hard that is), and the range real instruments lie in. The search uses whatever range
    it is given, so work that out from the real thing first, and say from what in `why`."""
    id: str
    low: float
    high: float
    why: str
    log: bool = True
    around: bool = False   # an angle: its two ends are one place

    def __post_init__(self):
        if not self.low < self.high or (self.log and self.low <= 0):
            raise ValueError(f'{self.id}: a range from {self.low} to {self.high}')

    def value(self, u: float) -> float:
        u = min(max(float(u), 0.0), 1.0)
        return float(self.low * (self.high / self.low)**u if self.log else self.low + (self.high - self.low) * u)

    def place(self, v: float) -> float:
        """where a value lies in the range, 0 to 1 (at an end if it is outside)"""
        u = np.log(max(v, 1e-300) / self.low) / np.log(self.high / self.low) if self.log else (v - self.low) / (self.high - self.low)
        return float(np.clip(u, 0, 1))

    def at_limit(self, v: float) -> bool:
        return not self.around and not 0.02 < self.place(v) < 0.98


def cma(cost: Callable[[np.ndarray], Sequence[float]], start: np.ndarray, evaluations: int, sigma: float = 0.15,
        size: int = 20, seed: int = 1, say: Callable[[int, float], None] | None = None) -> tuple[np.ndarray, float, int]:
    """CMA-ES in the unit box: (best place, its cost, evaluations made). cost takes a whole generation (rows) and may
    work them out in parallel, in any order: only its answers count, so the same seed finds the same place on any number
    of processes. It stops by evaluations, never by the clock, for the same reason."""
    rng = np.random.default_rng(seed)
    d = len(start)
    mu = size // 2
    w = np.log(mu + .5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    me = 1 / np.sum(w**2)
    cs, cc = (me + 2) / (d + me + 5), (4 + me / d) / (d + 4 + 2 * me / d)
    ds = 1 + cs + 2 * max(0, np.sqrt((me - 1) / (d + 1)) - 1)
    c1 = 2 / ((d + 1.3)**2 + me)
    cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((d + 2)**2 + me))
    expected = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d**2))
    mean, C, ps, pc = np.clip(np.asarray(start, float), 0, 1), np.eye(d), np.zeros(d), np.zeros(d)
    best, low = mean.copy(), float(cost(mean[None])[0])
    made = 1
    while made + size <= evaluations and sigma > 1e-4:
        e, Q = np.linalg.eigh((C + C.T) / 2)
        e = np.sqrt(np.maximum(e, 1e-14))
        Y = (rng.normal(size=(size, d)) * e) @ Q.T
        X = mean + sigma * Y
        inside = np.clip(X, 0, 1)
        f = np.asarray(cost(inside), float)
        made += size
        f = np.where(np.isfinite(f), f, 1e6)
        i = int(np.argmin(f))
        if f[i] < low:
            best, low = inside[i].copy(), float(f[i])
        o = np.argsort(f + 20 * np.sum((X - inside)**2, 1), kind='stable')[:mu]   # outside the box: played at its edge, and dearer
        y = w @ Y[o]
        mean = mean + sigma * y
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (Q @ ((Q.T @ y) / e))
        far = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs)**(2 * made / size)) < (1.4 + 2 / (d + 1)) * expected
        pc = (1 - cc) * pc + far * np.sqrt(cc * (2 - cc) * me) * y
        C = (1 - c1 - cm) * C + c1 * np.outer(pc, pc) + cm * (Y[o].T * w) @ Y[o]
        sigma *= float(np.exp(min(1.0, cs / ds * (np.linalg.norm(ps) / expected - 1))))
        if say:
            say(made, low)
    return best, low, made
