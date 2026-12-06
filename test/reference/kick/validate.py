import numpy as np
from kick import Kick
def linmodes(k, mmax=4, fmax=400):
    sel = np.where((np.concatenate([k.hm, [0]*(k.n-k.nh)]) <= mmax) & (k.w/(2*np.pi) < 3*fmax))[0]
    C = k.C[:, sel]; W = k.w[sel]; cw = k.cw
    A = np.block([[np.diag(W**2) + C.T @ C, C.T * cw], [cw[:, None] * C, np.diag(cw**2)]])
    ev, V = np.linalg.eigh(A)
    f = np.sqrt(np.maximum(ev, 0))/(2*np.pi)
    m = np.concatenate([np.concatenate([k.hm, [0]*(k.n-k.nh)])[sel], [c[0] for c in k.cav]])
    dom = np.argmax(np.abs(V), axis=0)
    keep = f < fmax
    return [(round(x,1), int(m[d]), ('B' if d < len(sel) and k.hh_ext()[sel[d]]==0 else 'R' if d < len(sel) else 'air')) for x, d, kp in zip(f, dom, keep) if kp]
# Fletcher & Bassett orchestral bass drum: R 0.45 m, heads 0.41 m apart, 0.412 kg/m^2, both ~40 Hz in the drum
for fv in [30, 35, 40]:
    k = Kick(a=0.45, L=0.41, sig_b=0.412, sig_r=0.412, f_b=fv, f_r=fv, fmax_b=600, fmax_r=600, fmax_cav=1200, exterior_mass=False).build()
    print('in-vacuo', fv, 'Hz ->', linmodes(k, fmax=190))
