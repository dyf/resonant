"""Fast-ish time stepping of the prototype: prune modes the beater and the air can't reach, sparse coupling."""
import numpy as np, scipy.sparse as sp
from kick import Kick, RHO, C_AIR
from scipy.special import jv

def simulate(k, seconds, v0=3.0, mb=0.1, Kf=4e7, pf=2.3, hold=0.0, nonlinear=True, mic=(0.05, 0.0, 0.12), thr=1e-3, radiation=True):
    h = 1 / k.fs
    kin = np.abs(k.kin)
    keep = (kin > thr * kin.max()) | (np.abs(k.C).max(0) > 1e-6 * np.abs(k.C).max())
    idx = np.where(keep)[0]
    C = sp.csr_matrix(k.C[:, idx]); CT = C.T.tocsr()
    w, dec, kn = k.w[idx], k.dec[idx], k.kin[idx]
    hh = k.hh_ext()[idx]; ispt = np.zeros(len(idx), bool)
    if k.has_port: ispt = idx == k.n - 1
    lam = np.zeros(len(idx)); hm = idx < k.nh; lam[hm] = k.lam[idx[hm]]
    heads = [np.where((hh == 0) & ~ispt)[0], np.where((hh == 1) & ~ispt)[0]]
    def coefs(w, dec):
        R = np.exp(-dec * h); wd = np.sqrt(np.maximum(w ** 2 - dec ** 2, 0))
        s0 = (1 - R ** 2) / (1 + R ** 2); return s0, 2 - 2 * R * np.cos(wd * h) * (1 + s0)
    s0, Kt = coefs(w, dec); cs0, cKt = coefs(k.cw, k.cdec)
    ud = 1 / (1 + s0); cud = 1 / (1 + cs0)
    A1, A2 = ud * (2 - Kt), ud * (1 - s0); B1, B2 = cud * (2 - cKt), cud * (1 - cs0)
    n = len(idx); u = np.zeros(n); up = np.zeros(n); q = np.zeros(k.nc); qp = np.zeros(k.nc)
    r, eps = np.sqrt(2e-12), 1e-12
    zb, vb = -0.001, v0
    Ns = int(seconds * k.fs)
    mm = np.array([c[0] for c in k.cav]); ms = np.array([c[1] for c in k.cav]); mp_ = np.array([c[2] for c in k.cav])
    psi = jv(mm, ms * np.hypot(mic[0], mic[1]) / k.a) * np.cos(mm * np.arctan2(mic[1], mic[0])) * np.cos(mp_ * np.pi * mic[2] / k.L)
    sq = np.sqrt(k.s_k)
    volb = k.vol[idx] * (hh == 0) * ~ispt; volr = k.vol[idx] * (hh == 1) * ~ispt
    if k.has_port: volr = volr + ispt * k.port_A / np.sqrt(k.port_m)
    # direct field at the mic from head modes above the cavity-mode range (Rayleigh integral, batter only):
    # per mode a complex gain at its own frequency, applied to its acceleration and its quadrature
    direct = np.zeros(n, complex); fc = k.fmax_cav
    rq, wr = np.polynomial.legendre.leggauss(160); rq = 0.5 * k.a * (rq + 1); wr = 0.5 * k.a * wr * rq
    tq = np.linspace(0, 2 * np.pi, 128, endpoint=False); wt = 2 * np.pi / 128
    RR, TT = np.meshgrid(rq, tq, indexing='ij'); W2 = wr[:, None] * wt
    dist = np.sqrt((RR * np.cos(TT) - mic[0]) ** 2 + (RR * np.sin(TT) - mic[1]) ** 2 + mic[2] ** 2)
    for j, i in enumerate(idx):
        if i < k.nh and k.hh[i] == 0 and k.w[i] > 2 * np.pi * fc:
            kk = k.w[i] / C_AIR
            phi = k.norm[i] * jv(k.hm[i], k.hj[i] * RR / k.a) * np.cos(k.hm[i] * TT)
            direct[j] = RHO / (2 * np.pi) * np.sum(W2 * phi * np.exp(-1j * kk * dist) / dist)
    # p = Re{G e^{iwt}} for a = Re{e^{iwt}}, acceleration -w^2: p = -w^2 (Gr a - Gi adot / w)
    dA = -(w ** 2) * direct.real; dV = w * direct.imag
    o_in = np.zeros(Ns); vb_ = np.zeros(Ns); vr_ = np.zeros(Ns); Fc_ = np.zeros(Ns); G_ = np.zeros(Ns)
    beta = k.beta
    # radiation: a monopole network on the total outward volume velocity (mass in parallel with a resistance:
    # low-frequency resistance rho w^2 / (4 pi c), the free-field monopole), and per face a passive network
    # (mass in parallel with resistance + compliance) whose resistance rises as w^4 (the faces' opposed motion
    # cancels at low frequency) and tends to rho c / area above ka ~ 1
    a = k.a; Mm = RHO * 0.6133 / (np.pi * a); Rm = 4 * np.pi * C_AIR * Mm ** 2 / RHO
    Rf = RHO * C_AIR / (np.pi * a * a); Mf = Mm; Cf = (a / C_AIR) / Rf
    UMm = 0.0; UMf = [0.0, 0.0]; Qf = [0.0, 0.0]
    face = [volb, volr]
    for t in range(Ns):
        z = C @ u
        F = -(CT @ (k.cw * q + z))
        delta = zb - kn @ u
        Fc = Kf * delta ** pf if delta > 0 else 0.0
        F += kn * Fc
        if radiation:
            Uf = [-(fv @ (u - up)) / h for fv in face]       # outward volume velocity of each face
            pm = Rm * (Uf[0] + Uf[1] - UMm); UMm += h * pm / Mm
            F += (volb + volr) * pm
            for j in range(2):
                pf_ = Rf * (Uf[j] - UMf[j]) + Qf[j] / Cf
                UMf[j] += h * pf_ / Mf; Qf[j] += h * (Uf[j] - UMf[j])
                F += face[j] * pf_
        vb += (-Fc + hold) / mb * h; zb += vb * h
        ulin = A1 * u - A2 * up + ud * (h * h) * F
        if nonlinear:
            g = np.zeros(n); V = 0.0
            for i, hd in enumerate(heads):
                Gi = lam[hd] @ (u[hd] ** 2); V += beta[i] * Gi * Gi
                g[hd] = 4 * beta[i] * Gi * lam[hd] * u[hd]
                if i == 0: G_[t] = Gi
            V *= h * h; g *= h * h / np.sqrt(2 * (V + eps))
            p1 = g @ (ulin - up); p2 = ud @ (g * g); gy = p1 - r * p2; bt = gy / (4 + p2)
            un = ulin - ud * g * (r + bt); r = max(0.0, r + 0.5 * (gy - bt * p2))
        else:
            un = ulin
        qn = B1 * q - B2 * qp - cud * (h * h) * k.cw * z
        up, u, qp, q = u, un, q, qn
        o_in[t] = psi @ (sq * (k.cw * q + C @ u)) + dA @ u + dV @ ((u - up) / h)
        vb_[t] = volb @ u; vr_[t] = volr @ u; Fc_[t] = Fc
    acc = lambda x: np.gradient(np.gradient(x)) * k.fs ** 2
    d = int(round(k.L / C_AIR * k.fs))
    front = -(acc(vr_) + np.concatenate([np.zeros(d), acc(vb_)[:Ns - d]])) * RHO / (4 * np.pi)
    return dict(inside=o_in, front=front, contact=Fc_, G=G_, n=n)
