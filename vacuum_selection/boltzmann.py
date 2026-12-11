import numpy as np
from scipy.integrate import solve_ivp
from .darksector import masses8, GI

M_PL = 1.2209e19
G_STAR = 86.25
OMEGA_TARGET_CAL = 0.1199


def _yeq_factory(th):
    M = masses8(th)
    r = M / M[:, :1]

    def yeq(x):
        ge = np.sum(GI * r ** 1.5 * np.exp(-(r - 1.0) * x), axis=1)
        return 0.145 * ge / G_STAR * x ** 1.5 * np.exp(-x)
    return yeq


def relic_batch(th, K, x0=8.0, x1=120.0, steps=1500):
    m0 = masses8(th)[:, 0]
    sig = K * th[:, 7] ** 4 / th[:, 8] ** 2
    lam0 = np.sqrt(np.pi / 45.0) * np.sqrt(G_STAR) * M_PL * m0 * sig
    lx = np.linspace(np.log(x0), np.log(x1), steps + 1)
    yeq = _yeq_factory(th)
    Y = yeq(np.exp(lx[0]))
    for i in range(steps):
        xn = np.exp(lx[i + 1])
        h = lx[i + 1] - lx[i]
        hl = h * lam0 / xn
        ye = yeq(xn)
        c = Y + hl * ye ** 2
        Y = (-1.0 + np.sqrt(1.0 + 4.0 * hl * c)) / (2.0 * hl)
    return 2.755e8 * m0 * Y


def relic_radau(th_row, K, x0=8.0, x1=120.0):
    th = np.asarray(th_row, dtype=float)[None, :]
    m0 = masses8(th)[0, 0]
    sig = K * th[0, 7] ** 4 / th[0, 8] ** 2
    lam0 = np.sqrt(np.pi / 45.0) * np.sqrt(G_STAR) * M_PL * m0 * sig
    yeq = _yeq_factory(th)

    def f(x, y):
        return [-lam0 / x ** 2 * (y[0] ** 2 - yeq(x)[0] ** 2)]
    s = solve_ivp(f, [x0, x1], [yeq(x0)[0]], method="Radau", rtol=1e-10, atol=1e-30)
    return 2.755e8 * m0 * s.y[0, -1]


def calibrate_K(theta_star, target=OMEGA_TARGET_CAL):
    th = np.asarray(theta_star, dtype=float)[None, :]
    lo, hi = 1e-8, 1e-3
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if relic_batch(th, mid)[0] > target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))
