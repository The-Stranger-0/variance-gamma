import sys; sys.path.insert(0, ".")
import numpy as np
import src.return_models as rm
from scripts.phase3 import load_returns
r = load_returns(); x = r[:"2019-12-31"].values
print("VG fit on train vs density floor (the floor only matters if mu sits on a data point):")
for fl in (1e-2, 1e-3, 1e-4):
    rm.VG_FLOOR = fl; p = rm.fit_vg(x); ll = rm.vg_logpdf(x, p).sum()
    print(f"  floor={fl:g}: mu={p[0]:.4f} sigma={p[1]:.4f} theta={p[2]:.4f} nu={p[3]:.4f} LL={ll:.2f}; min|x-mu|={np.abs(x-p[0]).min():.4f}")
rm.VG_FLOOR = 1e-3
# profile likelihood over nu (reoptimise the other 3 params): how sharp is nu?
from scipy import optimize
print("profile LL over nu:")
for nu in (0.3, 0.6, 0.9, 1.0, 1.06, 1.2, 1.5, 2.0, 3.0):
    f = lambda q: -rm.vg_logpdf(x, (q[0], np.exp(q[1]), q[2], nu)).sum()
    best = min((optimize.minimize(f, s0, method="Nelder-Mead") for s0 in ([0.05, 0.2, -0.05], [0.05, 0.2, 0.05])), key=lambda r_: r_.fun)
    print(f"  nu={nu:4.2f}: LL={-best.fun:.2f}")
# GBM-nested check: VG with nu->0 approaches normal
p = rm.fit_vg(x); mu_, s_, th_, nu_ = p
vk = (3 * s_**4 * nu_ + 12 * th_**2 * s_**2 * nu_**2 + 6 * th_**4 * nu_**3) / (s_**2 + th_**2 * nu_) ** 2
from scipy import stats as st
print(f"fitted VG excess kurtosis (exact, incl. theta) = {vk:.2f}; sample = {st.kurtosis(x):.2f}; sample after dropping 1/2/5 largest |r| days:",
      [round(st.kurtosis(np.delete(x, np.argsort(-np.abs(x))[:k])), 2) for k in (1, 2, 5)],
      "(sample kurtosis is dominated by a handful of days; Student-t with nu<4 has infinite kurtosis, so use tail quantiles / QQ, not kurtosis)")
print("VG density at mu (floor-free), fitted nu:", float(np.exp(rm.vg_logpdf(np.array([mu_ + 1e-8]), p))[0]) if nu_ < 2 else "unbounded", " nu<2:", nu_ < 2)
