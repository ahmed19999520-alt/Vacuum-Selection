from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class Topology:
    h11: int = 2
    h21: int = 482
    chi: int = -960

    @property
    def tadpole(self) -> int:
        return abs(self.chi) // 24

    @property
    def rank(self) -> int:
        return 2 * self.h11 + 2

    def weights(self) -> np.ndarray:
        return np.array([1.0] + [float(self.h11)] * (2 * self.h11) + [1.0])

    def check(self) -> None:
        if self.chi != 2 * (self.h11 - self.h21):
            raise ValueError("chi must equal 2(h11 - h21)")


@dataclass(frozen=True)
class ModuliConfig:
    a: float = np.pi
    A: float = 1.0
    T_star: float = 3.5
    T_min: float = 1.0
    T_max: float = 4.0
    tau: float = 0.05
    omega_scale: float = 4.0e-5
    penalty: float = 1.0e4


@dataclass(frozen=True)
class FluxMapConfig:
    w_scale: float = 0.02
    n_star: tuple = (1, -1, 3, 1, -2, 1)
    n0_top: int = 1


@dataclass(frozen=True)
class LossConfig:
    lam_reg: float = 0.05
    alpha_q: float = 2.0
    chi2_vacuum: float = 12.0


@dataclass(frozen=True)
class SurrogateConfig:
    n_train: int = 4000
    train_fraction: float = 0.9
    hidden: tuple = (128, 128, 64)
    epochs: int = 1500
    lr: float = 2.0e-3
    batch: int = 256
    net_seed: int = 1
    T_pool_min: float = 1.0
    T_pool_max: float = 8.0


@dataclass(frozen=True)
class SearchConfig:
    n_starts: int = 300
    iters: int = 80
    eta_ng: float = 0.7
    eta_gd: float = 0.004
    damping: float = 1.0e-3
    reach_threshold: float = 20.0


@dataclass(frozen=True)
class RunConfig:
    seed: int = 20260101
    topology: Topology = field(default_factory=Topology)
    moduli: ModuliConfig = field(default_factory=ModuliConfig)
    fluxmap: FluxMapConfig = field(default_factory=FluxMapConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    surrogate: SurrogateConfig = field(default_factory=SurrogateConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
