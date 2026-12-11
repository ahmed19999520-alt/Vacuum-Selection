import numpy as np
from dataclasses import replace
from vacuum_selection import (MLP, Surrogate, RelaxedSearch, LossFunction, ExactCensus,
                              surrogate_selection, SurrogateConfig)


def test_loss_terms(loss):
    N = np.array([1, -1, 3, 1, -2, 1], dtype=float)
    assert loss.hh(N) == 16
    assert loss.top(1.0) == 0.0
    assert loss.top(3.0) == 8.0
    assert abs(loss.total(2.0, N) - (2.0 + 0.05 * 16)) < 1e-12


def test_mlp_jacobian_matches_finite_difference():
    net = MLP([6, 16, 16, 12], seed=5)
    x = np.random.default_rng(0).normal(size=(1, 6))
    _, J = net.jacobian(x)
    h = 1e-6
    fd = np.zeros((12, 6))
    for j in range(6):
        e = np.zeros((1, 6))
        e[0, j] = h
        fd[:, j] = ((net.forward(x + e) - net.forward(x - e)) / (2 * h))[0]
    assert np.allclose(J[0], fd, atol=1e-6)


def test_relaxed_gradient_matches_finite_difference(land, loss, cfg):
    rng = np.random.default_rng(1)
    idx = rng.choice(np.where(~np.isnan(land.T0))[0], size=300, replace=False)
    sur = Surrogate(6, SurrogateConfig(epochs=30)).fit(land.lat[idx], land.observables(idx), rng)
    search = RelaxedSearch(sur, loss, cfg.topology, cfg.search)
    n = land.n_star + 0.3
    L, g, F, _ = search.evaluate(n)
    h = 1e-5
    fd = np.zeros(6)
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        fd[j] = (search.evaluate(n + e)[0] - search.evaluate(n - e)[0]) / (2 * h)
    assert np.allclose(g, fd, rtol=1e-4, atol=1e-6)
    assert np.all(np.linalg.eigvalsh(F) > 0)


def test_surrogate_training_reduces_loss(land):
    rng = np.random.default_rng(2)
    idx = rng.choice(np.where(~np.isnan(land.T0) & (land.T0 < 8))[0], size=500, replace=False)
    sur = Surrogate(6, SurrogateConfig(epochs=100)).fit(land.lat[idx], land.observables(idx), rng)
    assert sur.history[-1][1] < 0.2 * sur.history[0][1]


def test_exact_census(land, loss):
    c = ExactCensus(land, loss)
    vidx, vchi = c.vacua()
    assert len(vidx) == 8
    assert land.i_star in vidx
    cl = c.clusters()
    assert len(cl) == 2
    assert [x["n_points"] for x in cl] == [7, 1]
    assert abs(cl[1]["chi2_per_N"] - 0.953) < 0.01
    assert c.threshold_scan()["12.0"]["n_points"] == 8
    assert (land.nf[vidx] < 40).all()


def test_natural_gradient_beats_plain(land, loss, cfg):
    rng = np.random.default_rng(4)
    idx = rng.choice(np.where(~np.isnan(land.T0) & (land.T0 < 8))[0], size=1200, replace=False)
    sur = Surrogate(6, SurrogateConfig(epochs=300)).fit(land.lat[idx], land.observables(idx), rng)
    search = RelaxedSearch(sur, loss, cfg.topology, cfg.search)
    starts = land.lat[rng.choice(np.where(land.adm)[0], size=10, replace=False)].astype(float)
    _, p_ng = search.batch(starts, "ng", iters=30)
    _, p_gd = search.batch(starts, "gd", iters=30)
    assert np.median(p_ng[:, -1]) < np.median(p_gd[:, -1])
