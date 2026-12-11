import numpy as np
from vacuum_selection import ModuliSector, alpha_s_planck


def test_alpha_s_planck():
    assert abs(alpha_s_planck() - 0.018861) < 2e-5


def test_w0_star(land):
    assert abs(land.moduli.W0_star + 1.3975e-4) < 1e-7


def test_root_inverts_condition(land):
    W0 = land.W0[:5000]
    T = land.T0[:5000]
    ok = ~np.isnan(T)
    g = np.exp(-np.pi * T[ok]) * (1 + 2 * np.pi * T[ok] / 3)
    assert np.allclose(g, np.abs(W0[ok]), rtol=1e-9)


def test_root_at_star(land):
    assert abs(land.T0[land.i_star] - 3.5) < 1e-9


def test_positive_w0_has_no_minimum(land):
    T = land.moduli.T0(np.array([1e-4, 0.0]))
    assert np.all(np.isnan(T))


def test_casimir_window(land):
    m = land.moduli
    assert abs(m.eps_min + 3.448e-3) < 2e-6
    assert m.e_neg(np.array([3.5]))[0] == 0.0
    assert m.e_neg(np.array([4.5]))[0] > 0.0
    assert m.e_neg(np.array([0.9]))[0] >= m.cfg.penalty
    assert m.e_neg(np.array([np.nan]))[0] == m.cfg.penalty


def test_hinge_sign(land):
    m = land.moduli
    inside = m.eps(3.0) <= m.eps_min
    outside = m.eps(5.0) > m.eps_min
    assert inside and outside
    assert m.e_neg(np.array([5.0]))[0] > m.e_neg(np.array([4.2]))[0] > 0


def test_admissible_count(land):
    assert int(land.adm.sum()) == 190030
    assert int((land.adm & land.top_ok).sum()) == 18869
