import numpy as np
from vacuum_selection import (THETA_STAR, masses8, geff, OBS_NAMES, TARG, SIGO,
                              relic_batch, relic_radau, calibrate_K)
from vacuum_selection.darksector import observables_cheap, residuals


def test_benchmark_masses():
    m = masses8(THETA_STAR[None, :])[0]
    ref = [165.67, 167.37, 168.67, 180.37, 192.67, 195.67, 207.37, 208.67]
    assert np.allclose(m, ref, atol=1e-9)


def test_geff_value():
    assert abs(geff(THETA_STAR[None, :], 25.0)[0] - 5.165) < 5e-3


def test_cheap_observables_hit_targets():
    O = observables_cheap(THETA_STAR[None, :])[0]
    r = residuals(O[None, :])[0]
    assert np.all(np.abs(r[1:]) < 0.5)


def test_calibration_and_solver_agreement():
    K = calibrate_K(THETA_STAR)
    assert abs(K - 4.132e-6) < 2e-9
    th = THETA_STAR[None, :]
    a = relic_batch(th, K)[0]
    b = relic_radau(THETA_STAR, K)
    assert abs(a - 0.1199) < 1e-4
    assert abs(a - b) / b < 0.01


def test_relic_monotone_in_cross_section():
    th = THETA_STAR[None, :]
    assert relic_batch(th, 1e-5)[0] < relic_batch(th, 4e-6)[0] < relic_batch(th, 1e-6)[0]


def test_benchmark_chi2(land):
    O = land.observables(np.array([land.i_star]))
    chi2 = float(np.sum(residuals(O) ** 2))
    assert chi2 < 0.02
    assert abs(O[0, 0] - 0.1199) < 2e-4
