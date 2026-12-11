import pytest
from vacuum_selection import Landscape, RunConfig, LossFunction


@pytest.fixture(scope="session")
def cfg():
    return RunConfig()


@pytest.fixture(scope="session")
def land(cfg):
    return Landscape(cfg)


@pytest.fixture(scope="session")
def loss(cfg, land):
    return LossFunction(cfg.loss, land.weights, cfg.fluxmap.n0_top)
