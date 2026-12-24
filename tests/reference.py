"""Independent reference pricers used ONLY by tests/checks (never by the calibration code)."""
import numpy as np
from scipy.integrate import quad
from src.pricing import CF


def lewis_otm(model, p, F, K, T, df):
    """OTM option price under `model` (any key of src.pricing.CF; the characteristic function is the only shared ingredient) (put if K<F else call) by Lewis' (2001) Fourier integral C = df*(F - sqrt(F K)/pi * int_0^inf Re[e^{iuk} phi(u - i/2)]/(u^2+1/4) du), k = ln(F/K),
    evaluated with QUADPACK's oscillatory (cos/sin weight) integrator. A different algorithm from the COS expansion, with no truncation interval. K must not equal F."""
    k = np.log(F / K); cf = lambda u: CF[model](np.array([u - 0.5j]), T, p)[0]
    fr = lambda u: cf(u).real / (u * u + 0.25); fi = lambda u: cf(u).imag / (u * u + 0.25)
    I = quad(fr, 0, np.inf, weight="cos", wvar=k, limlst=200)[0] - quad(fi, 0, np.inf, weight="sin", wvar=k, limlst=200)[0]
    call = df * (F - np.sqrt(F * K) / np.pi * I)
    return call if K >= F else call - df * (F - K)


def lewis_vg_otm(p, F, K, T, df):
    return lewis_otm("vg", p, F, K, T, df)
