import numpy as np
from .config import FluxMapConfig

PAR_NAMES = ["M0", "beta", "gamma", "delta", "eta", "vDelta", "ychi", "gd", "mZp"]
THETA_STAR = np.array([208.67, -15.0, 8.0, 5.0, 8.0, 17.0, 0.10, 0.64, 17.5])
PEXP = np.array([0, 0, 0, 0, 0, 0, 0, 0.5, 0.0])


class FluxMap:
    def __init__(self, W, n_star, T_star, theta_star=THETA_STAR, pexp=PEXP):
        self.W = np.asarray(W, dtype=float)
        self.n_star = np.asarray(n_star, dtype=float)
        self.T_star = float(T_star)
        self.theta_star = np.asarray(theta_star, dtype=float)
        self.pexp = np.asarray(pexp, dtype=float)

    @classmethod
    def from_rng(cls, rng, T_star, cfg: FluxMapConfig = FluxMapConfig()):
        W = rng.normal(size=(len(THETA_STAR), len(cfg.n_star))) * cfg.w_scale
        return cls(W, cfg.n_star, T_star)

    def theta(self, N, T0):
        d = (np.asarray(N, dtype=float) - self.n_star) @ self.W.T
        return self.theta_star * (self.T_star / np.asarray(T0))[:, None] ** self.pexp * np.exp(d)
