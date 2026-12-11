import numpy as np
from .config import LossConfig


class LossFunction:
    def __init__(self, cfg: LossConfig, weights, n0_top: int):
        self.cfg = cfg
        self.weights = np.asarray(weights, dtype=float)
        self.n0 = n0_top

    def hh(self, N):
        return 0.5 * np.sum(self.weights * np.asarray(N, dtype=float) ** 2, axis=-1)

    def top(self, n1):
        return self.cfg.alpha_q * (np.asarray(n1, dtype=float) - self.n0) ** 2

    def total(self, chi2, N, eneg=0.0):
        N = np.asarray(N, dtype=float)
        return chi2 + self.cfg.lam_reg * self.hh(N) + eneg + self.top(N[..., 0])

    def relaxed(self, n, r, dr):
        chi = float(np.sum(r ** 2))
        g = 2.0 * dr.T @ r
        G = np.diag(self.weights)
        L = chi + self.cfg.lam_reg * self.hh(n) + self.top(n[0])
        g = g + self.cfg.lam_reg * G @ n
        g[0] += 2.0 * self.cfg.alpha_q * (n[0] - self.n0)
        F = 2.0 * dr.T @ dr + self.cfg.lam_reg * G
        F[0, 0] += 2.0 * self.cfg.alpha_q
        return float(L), g, F, chi
