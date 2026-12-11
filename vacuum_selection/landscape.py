import numpy as np
from .config import RunConfig
from .lattice import enumerate_lattice, nflux, index_of
from .moduli import ModuliSector
from .fluxmap import FluxMap, THETA_STAR
from .darksector import observables_cheap
from .boltzmann import relic_batch, calibrate_K


class Landscape:
    def __init__(self, cfg: RunConfig = RunConfig(), rng=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed) if rng is None else rng
        self.top = cfg.topology
        self.n_star = np.array(cfg.fluxmap.n_star)
        self.lat = enumerate_lattice(self.top)
        self.weights = self.top.weights()
        self.nf = nflux(self.lat, self.weights)
        self.moduli = ModuliSector.from_rng(self.rng, self.n_star, cfg.moduli)
        self.fluxmap = FluxMap.from_rng(self.rng, cfg.moduli.T_star, cfg.fluxmap)
        self.K = calibrate_K(THETA_STAR)
        latf = self.lat.astype(float)
        self.W0 = self.moduli.W0(latf)
        self.T0 = self.moduli.T0(self.W0)
        self.eneg = self.moduli.e_neg(self.T0)
        self.top_ok = self.lat[:, 0] == cfg.fluxmap.n0_top
        self.adm = self.moduli.admissible(self.T0)
        self.i_star = index_of(self.lat, self.n_star)

    def theta(self, idx):
        return self.fluxmap.theta(self.lat[idx].astype(float), self.T0[idx])

    def observables(self, idx, relic=True):
        th = self.theta(idx)
        O = observables_cheap(th)
        if relic:
            O[:, 0] = relic_batch(th, self.K)
        return O
