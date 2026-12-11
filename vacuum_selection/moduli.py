import numpy as np
from scipy.integrate import solve_ivp
from .config import ModuliConfig

M_Z = 91.1876
M_PL_GEV = 1.2209e19
M_TOP = 172.57


def alpha_s_planck(alpha_mz: float = 0.1180) -> float:
    def rhs(t, a, nf):
        b0 = 11 - 2 * nf / 3
        b1 = 102 - 38 * nf / 3
        return [-(a[0] ** 2 / (4 * np.pi)) * (b0 + b1 * a[0] / (4 * np.pi))]
    t_top = 2 * np.log(M_TOP / M_Z)
    t_pl = 2 * np.log(M_PL_GEV / M_Z)
    s = solve_ivp(rhs, [0, t_top], [alpha_mz], args=(5,), rtol=1e-10, atol=1e-12)
    s = solve_ivp(rhs, [t_top, t_pl], [s.y[0, -1]], args=(6,), rtol=1e-10, atol=1e-12)
    return float(s.y[0, -1])


class ModuliSector:
    def __init__(self, omega, n_star, cfg: ModuliConfig = ModuliConfig(), alpha_s=None):
        self.cfg = cfg
        self.omega = np.asarray(omega, dtype=float)
        self.n_star = np.asarray(n_star, dtype=float)
        self.alpha_s = alpha_s_planck() if alpha_s is None else alpha_s
        self.c_alpha = np.pi ** 2 / 720.0 * (1.0 + self.alpha_s / np.pi)
        self.W0_star = -self._g(cfg.T_star)
        self.eps_min = self.eps(cfg.T_max)

    @classmethod
    def from_rng(cls, rng, n_star, cfg: ModuliConfig = ModuliConfig(), alpha_s=None):
        return cls(rng.normal(size=len(n_star)) * cfg.omega_scale, n_star, cfg, alpha_s)

    def _g(self, T):
        return self.cfg.A * np.exp(-self.cfg.a * T) * (1.0 + 2.0 * self.cfg.a * T / 3.0)

    def W0(self, N):
        return self.W0_star + (np.asarray(N, dtype=float) - self.n_star) @ self.omega

    def T0(self, W0):
        W0 = np.atleast_1d(np.asarray(W0, dtype=float))
        T = np.full(W0.shape, np.nan)
        ok = (W0 < 0) & (np.abs(W0) < self.cfg.A)
        lo = np.zeros(int(ok.sum()))
        hi = np.full(int(ok.sum()), 60.0)
        target = np.abs(W0[ok])
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            big = self._g(mid) > target
            lo = np.where(big, mid, lo)
            hi = np.where(big, hi, mid)
        T[ok] = 0.5 * (lo + hi)
        return T

    def eps(self, T):
        return -self.c_alpha / np.asarray(T, dtype=float)

    def e_neg(self, T):
        T = np.asarray(T, dtype=float)
        out = np.full(T.shape, self.cfg.penalty)
        ok = ~np.isnan(T)
        viol = np.maximum(0.0, self.eps(T[ok]) - self.eps_min)
        scale = self.cfg.tau * abs(self.eps_min)
        out[ok] = (viol / scale) ** 2 + np.where(T[ok] < self.cfg.T_min, self.cfg.penalty, 0.0)
        return out

    def admissible(self, T):
        T = np.asarray(T, dtype=float)
        return (self.e_neg(T) == 0.0) & ~np.isnan(T) & (T >= self.cfg.T_min)
