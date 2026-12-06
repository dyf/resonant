"""
Kick drum prototype: two circular membranes (batter, resonant) coupled through
the air in a rigid cylindrical shell, with an optional port in the resonant head,
tension modulation (pitch glide) per head, and a physical beater.

State: head modes (in vacuo, fixed rim, cos(m theta) parity only: the beater and
port lie on the x axis, so sin modes are never excited), cavity pressure modes
(rigid shell, heads treated as rigid for the mode shapes), and a port plug.
All in mass-normalised coordinates; one explicit step per sample, each mode
with its exact free frequency and decay, coupling forces explicit, the tension
modulation by SAV (energy-stable).
"""
import numpy as np
from scipy.special import jv, jn_zeros, jnp_zeros
from dataclasses import dataclass, field

RHO, C_AIR = 1.21, 343.0


@dataclass
class Kick:
    a: float = 0.2794            # head radius (22")
    L: float = 0.4064            # shell depth (16")
    sig_b: float = 0.53          # batter areal density kg/m^2 (2-ply 7.5 mil Mylar)
    sig_r: float = 0.35          # resonant head (single-ply 10 mil)
    H_b: float = 0.38e-3         # thickness (for tension modulation)
    H_r: float = 0.254e-3
    E: float = 4.5e9             # Mylar Young's modulus
    nu: float = 0.3
    f_b: float = 50.0            # batter in-vacuo fundamental (sets tension)
    f_r: float = 50.0            # resonant head in-vacuo fundamental
    port_r: float = 0.0          # port radius (0 = no port)
    port_x: float = 0.15         # port centre, distance from axis
    fmax_b: float = 5000.0       # batter modes kept up to
    fmax_r: float = 1500.0       # resonant head modes kept up to
    fmax_cav: float = 1200.0     # cavity modes kept up to
    mmax: int = 40
    beat_x: float = 0.03         # beater centre offset from the axis
    beat_rad: float = 0.03       # beater face radius
    t60_fund: float = 0.8        # decay of the lowest modes (pillow etc.)
    hf_db_per_s: float = 120.0   # extra decay at 1 kHz, dB/s, grows with f
    cav_q: float = 30.0
    port_q: float = 4.0
    fs: float = 48000.0
    exterior_mass: bool = False

    def build(self):
        a, L = self.a, self.L
        self.c_b = 2 * np.pi * a * self.f_b / 2.404826
        self.c_r = 2 * np.pi * a * self.f_r / 2.404826
        self.T_b, self.T_r = self.sig_b * self.c_b ** 2, self.sig_r * self.c_r ** 2
        heads = []   # (head 0/1, m, n, j, omega)
        for h, (c, fmax) in enumerate([(self.c_b, self.fmax_b), (self.c_r, self.fmax_r)]):
            for m in range(self.mmax + 1):
                kmax = 2 * np.pi * fmax / c * a
                nz = int(kmax / np.pi + m / 2 + 4)
                for n, j in enumerate(jn_zeros(m, nz), 1):
                    if j > kmax: break
                    heads.append((h, m, n, j, c * j / a))
        self.hm = np.array([x[1] for x in heads]); self.hh = np.array([x[0] for x in heads])
        self.hj = np.array([x[3] for x in heads]); self.hw = np.array([x[4] for x in heads])
        nh = len(heads)
        # quadrature on the disc for overlap integrals: radial Gauss-Legendre, angular exact by parity
        rq, wq = np.polynomial.legendre.leggauss(400)
        rq = 0.5 * a * (rq + 1); wq = 0.5 * a * wq * rq      # includes r dr
        sig = np.where(self.hh == 0, self.sig_b, self.sig_r)
        ang = np.where(self.hm == 0, 2 * np.pi, np.pi)
        self.norm = 1 / np.sqrt(sig * ang * a * a / 2 * jv(self.hm + 1, self.hj) ** 2)   # mass-normalised amplitude
        self.lam = (self.hj / a) ** 2 / sig                    # int |grad phi|^2 for mass-normalised modes
        # cavity modes (cos parity), with uniform-pressure mode
        cav = []
        for m in range(0, self.mmax + 1):
            zs = [0.0] if m == 0 else []
            zs += list(jnp_zeros(m, 30)) if m > 0 else list(jnp_zeros(0, 30))
            for s in zs:
                for p in range(0, 40):
                    w = C_AIR * np.sqrt((s / a) ** 2 + (p * np.pi / L) ** 2)
                    if w / (2 * np.pi) > self.fmax_cav: break
                    cav.append((m, s, p, w))
        self.cav = cav
        nc = len(cav)
        Bc = np.zeros((nc, nh)); s_k = np.zeros(nc)
        cm = np.array([c[0] for c in cav]); self.cw = np.array([c[3] for c in cav])
        for k, (m, s, p, w) in enumerate(cav):
            angk = 2 * np.pi if m == 0 else np.pi
            radial = jv(m, s * rq / a)
            Nk = L * (1 if p == 0 else 0.5) * angk * np.sum(wq * radial ** 2)
            s_k[k] = RHO * C_AIR ** 2 / Nk
            idx = np.where(self.hm == m)[0]
            for i in idx:
                face = 1.0 if self.hh[i] == 0 else (-1.0) ** p
                Bc[k, i] = face * angk * self.norm[i] * np.sum(wq * radial * jv(m, self.hj[i] * rq / a))
        # port plug: a piston on the resonant head, displacement into the cavity, mass-normalised
        self.has_port = self.port_r > 0
        if self.has_port:
            Ap = np.pi * self.port_r ** 2
            leff = 1.5 * self.port_r                          # both end corrections, thin head
            mp = RHO * Ap * leff
            col = np.array([Ap * (-1.0) ** cv[2] * jv(cv[0], cv[1] * self.port_x / a) for cv in cav]) / np.sqrt(mp)
            Bc = np.hstack([Bc, col[:, None]])
            self.port_m = mp; self.port_A = Ap
        self.Bc, self.s_k = Bc, s_k
        self.C = np.sqrt(s_k)[:, None] * Bc                    # c_k vectors
        n = Bc.shape[1]
        w = np.concatenate([self.hw, [0.0] if self.has_port else []])
        # exterior air: acoustic mass of each head's volume motion (unflanged piston end correction), diagonal approximation
        vol = np.zeros(n)
        vol[:nh] = np.where(self.hm == 0, 2 * np.pi * self.norm * np.array([np.sum(wq * jv(0, j * rq / a)) for j in self.hj]), 0)
        self.vol = vol
        if self.exterior_mass:
            MA = RHO * 0.6133 * a / (np.pi * a * a)
            w = w / np.sqrt(1 + MA * vol ** 2)
        self.w = w
        # decay rates
        f = w / (2 * np.pi)
        sig0 = 6.9 / self.t60_fund
        dec = sig0 + (self.hf_db_per_s / 8.686) * (f / 1000.0) ** 2 / (1 + (f / 4000.0))
        if self.has_port: dec[-1] = max(w[-1], 2 * np.pi * 60) / (2 * self.port_q)
        self.dec = dec
        self.cdec = self.cw / (2 * self.cav_q) + 3.0
        self.nh, self.n, self.nc = nh, n, nc
        # beater face: disc-averaged mode shapes at the beater
        self.kin = np.zeros(n)
        bx = self.beat_x
        rr, tt = np.meshgrid(np.linspace(0, self.beat_rad, 24), np.linspace(0, 2 * np.pi, 48, endpoint=False))
        xs, ys = bx + rr * np.cos(tt), rr * np.sin(tt); wts = rr / rr.sum()
        R_, T_ = np.hypot(xs, ys), np.arctan2(ys, xs)
        for i in range(nh):
            if self.hh[i] == 0:
                self.kin[i] = self.norm[i] * np.sum(wts * jv(self.hm[i], self.hj[i] * R_ / a) * np.cos(self.hm[i] * T_))
        self.beta = np.array([self.E * self.H_b / (8 * (1 - self.nu) * np.pi * a * a), self.E * self.H_r / (8 * (1 - self.nu) * np.pi * a * a)])
        return self

    def run(self, seconds, v0=3.0, beater_mass=0.1, K_felt=4e7, p_felt=2.3, lam=0.1, hold=0.0, nonlinear=True, mic_x=(0.05, 0.0, 0.12)):
        """One stroke at speed v0 (m/s). hold > 0: the foot keeps pushing (N), a buried stroke."""
        h = 1 / self.fs; n, nh, nc = self.n, self.nh, self.nc
        # per-mode scheme (1+s0) u' = (2 - Kt) u - (1 - s0) u_ + ud * F h^2 matched to exact decay and frequency
        def coefs(w, dec):
            R = np.exp(-dec * h); wd = np.sqrt(np.maximum(w ** 2 - dec ** 2, 0))
            s0 = (1 - R ** 2) / (1 + R ** 2); Kt = 2 - 2 * R * np.cos(wd * h) * (1 + s0)
            return s0, Kt
        s0, Kt = coefs(self.w, self.dec); cs0, cKt = coefs(self.cw, self.cdec)
        ud = 1 / (1 + s0); cud = 1 / (1 + cs0)
        u = np.zeros(n); up = np.zeros(n); q = np.zeros(nc); qp = np.zeros(nc)
        lamv = np.zeros(n); lamv[:nh] = self.lam
        heads = [np.where(self.hh == 0)[0], np.where(self.hh == 1)[0]]
        r = np.sqrt(2 * 1e-12); eps = 1e-12
        zb = -0.002; vb = v0                    # beater 2 mm before the head
        Ns = int(seconds * self.fs)
        out_in = np.zeros(Ns); out_front = np.zeros(Ns); contact = np.zeros(Ns); G0 = np.zeros(Ns)
        mm = np.array([c[0] for c in self.cav]); ms = np.array([c[1] for c in self.cav]); mp_ = np.array([c[2] for c in self.cav])
        mx, my, mz = mic_x
        psi_mic = jv(mm, ms * np.hypot(mx, my) / self.a) * np.cos(mm * np.arctan2(my, mx)) * np.cos(mp_ * np.pi * mz / self.L)
        Fh = 0.0
        vol_b = self.vol * (self.hh_ext() == 0); vol_r = self.vol * (self.hh_ext() == 1)
        hist_b = np.zeros(Ns); hist_r = np.zeros(Ns)
        for t in range(Ns):
            # forces at time n (explicit): cavity, beater
            z = self.C @ u
            F = -(self.C.T @ (self.cw * q + z))
            wb = self.kin @ u
            delta = zb - wb
            Fc = 0.0
            if delta > 0:
                dd = (delta - (zb - vb * h - self.kin @ up)) / h if False else 0.0
                Fc = K_felt * delta ** p_felt
            F += self.kin * Fc
            # beater: pushed back by the head, by the foot if holding
            ab = (-Fc + hold) / beater_mass
            vb += ab * h; zb += vb * h
            if hold == 0 and zb < -0.01 and vb < 0: vb = 0.0      # beater gone back
            ulin = ud * ((2 - Kt) * u - (1 - s0) * up + h * h * F)
            # tension modulation, SAV
            if nonlinear:
                Gs = [np.sum(lamv[hd] * u[hd] ** 2) for hd in heads]
                V = h * h * sum(self.beta[i] * Gs[i] ** 2 for i in range(2))
                g = np.zeros(n)
                for i, hd in enumerate(heads): g[hd] = h * h * 4 * self.beta[i] * Gs[i] * lamv[hd] * u[hd]
                g /= np.sqrt(2 * (V + eps))
                p1 = g @ (ulin - up); p2 = np.sum(ud * g * g)
                gy = p1 - r * p2; bet = gy / (4 + p2)
                un = ulin - ud * g * (r + bet)
                r = max(0.0, r + 0.5 * (gy - bet * p2))
                G0[t] = Gs[0]
            else:
                un = ulin
            qn = cud * ((2 - cKt) * q - (1 - cs0) * qp - h * h * self.cw * z)
            up, u = u, un; qp, q = q, qn
            P = np.sqrt(self.s_k) * (self.cw * q + self.C @ u) / np.sqrt(self.s_k).clip(1e-30) * np.sqrt(self.s_k) if False else np.sqrt(self.s_k) * (self.cw * q + z)
            out_in[t] = psi_mic @ P
            hist_b[t] = vol_b @ u; hist_r[t] = vol_r @ u + (self.port_A / np.sqrt(self.port_m) * u[-1] if self.has_port else 0)
            contact[t] = Fc
        # far field in front (1 m): monopoles of outward volume acceleration, batter delayed by the shell
        acc = lambda x: np.gradient(np.gradient(x)) * self.fs ** 2
        d = int(round(self.L / C_AIR * self.fs))
        front = -(acc(hist_r) + np.concatenate([np.zeros(d), acc(hist_b)[:Ns - d]])) * RHO / (4 * np.pi)
        return dict(inside=out_in, front=front, contact=contact, G=G0)

    def hh_ext(self):
        return np.concatenate([self.hh, [1] if self.has_port else []])
