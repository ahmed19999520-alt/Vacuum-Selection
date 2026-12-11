import numpy as np
from vacuum_selection import Topology, enumerate_lattice, nflux, lattice_round
from vacuum_selection.lattice import shell_count, project_tadpole, connected_clusters


def test_topology_consistency():
    t = Topology()
    assert t.chi == 2 * (t.h11 - t.h21)
    assert t.tadpole == 40
    assert t.rank == 6


def test_lattice_counts(land, cfg):
    assert land.lat.shape[0] == 347313
    assert shell_count(land.lat, cfg.topology) == 26520


def test_all_points_admissible(land):
    nf = nflux(land.lat, land.weights)
    assert nf.max() <= 40
    assert np.allclose(nf, np.round(nf))
    assert np.all((land.lat[:, 0] - land.lat[:, 5]) % 2 == 0)


def test_no_duplicates(land):
    assert np.unique(land.lat, axis=0).shape[0] == land.lat.shape[0]


def test_benchmark_in_lattice(land):
    assert tuple(land.lat[land.i_star]) == (1, -1, 3, 1, -2, 1)
    assert nflux(land.n_star, land.weights) == 16


def test_rounding_preserves_integrality(cfg):
    rng = np.random.default_rng(3)
    for _ in range(50):
        n = rng.normal(size=6) * 3
        r = lattice_round(n, cfg.topology)
        v = nflux(r, cfg.topology.weights())
        assert np.isclose(v, np.round(v))


def test_projection_enforces_bound(cfg):
    n = np.full(6, 20.0)
    p = project_tadpole(n, cfg.topology)
    assert nflux(p, cfg.topology.weights()) <= 40 + 1e-9


def test_clusters_adjacency():
    pts = np.array([[0, 0, 0], [1, 1, 0], [5, 5, 5]])
    n, lab = connected_clusters(pts)
    assert n == 2 and lab[0] == lab[1] != lab[2]
