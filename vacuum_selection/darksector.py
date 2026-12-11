import numpy as np

HBAR_GEV_S = 6.582119569e-25
GI = np.array([2, 2, 2, 2, 1, 1, 1, 1], dtype=float)
OBS_NAMES = ["Omega_h2", "sm10", "sm30", "sm1000", "Mchi0", "dMplus", "dMminus",
             "r21", "r31", "r41", "log10_tau", "r_DAO"]
TARG = np.array([0.1200, 0.47, 0.13, 0.0044, 165.67, 1.70, 3.00,
                 1.089, 1.163, 1.260, -16.54, 2.3])
SIGO = np.array([0.0012, 0.09, 0.03, 0.0009, 2.65, 0.07, 0.07,
                 0.005, 0.006, 0.008, 0.25, 0.4])
SIGM_X = np.array([5.0, 10.0, 30.0, 200.0, 1000.0, 1500.0])
SIGM_Y = np.array([0.88, 0.47, 0.13, 0.025, 0.0044, 0.0021])


def masses8(th):
    M0, b, g, d, e, vD, y = [th[:, i] for i in range(7)]
    m0 = M0 + b - 3.5 * g
    dp = y * vD
    chi = np.stack([m0, m0 + dp, m0 + e - d, m0 + d + e + dp], axis=1)
    sig = np.stack([M0 - 2 * g, M0 - 2 * g - d + e, M0 - 2 * g + d + e + dp, M0], axis=1)
    return np.concatenate([chi, sig], axis=1)


def geff(th, x):
    m = masses8(th)
    r = m / m[:, :1]
    return np.sum(GI * r ** 1.5 * np.exp(-(r - 1.0) * x), axis=1)


def sigma_over_m(v_kms, mchi0):
    p = np.interp(np.log(v_kms), np.log(SIGM_X), np.log(SIGM_Y))
    return np.exp(p) * (mchi0 / 165.67)


def log10_tau(th, g_phi=0.5, m_phi=1.0):
    m = masses8(th)
    m0, mp = m[:, 0], m[:, 1]
    kal = 1.0 - ((m0 + m_phi) / mp) ** 2
    out = np.full(th.shape[0], 5.0)
    ok = kal > 0
    gam = g_phi ** 2 / (16 * np.pi * mp[ok]) * kal[ok] ** 1.5
    out[ok] = np.log10(HBAR_GEV_S / gam)
    return out


def r_dao(th):
    return 2.3 * (th[:, 7] / 0.64) ** 8 * (17.5 / th[:, 8]) ** 4


def observables_cheap(th):
    M0, b, g, d, e, vD, y = [th[:, i] for i in range(7)]
    m0 = M0 + b - 3.5 * g
    dp = y * vD
    O = np.zeros((th.shape[0], 12))
    O[:, 1] = sigma_over_m(10.0, m0)
    O[:, 2] = sigma_over_m(30.0, m0)
    O[:, 3] = sigma_over_m(1000.0, m0)
    O[:, 4] = m0
    O[:, 5] = dp
    O[:, 6] = e - d
    O[:, 7] = 1 + (d + e + dp) / m0
    O[:, 8] = 1 + (-b + 1.5 * g) / m0
    O[:, 9] = M0 / m0
    O[:, 10] = log10_tau(th)
    O[:, 11] = r_dao(th)
    return O


def residuals(O, targ=TARG, sig=SIGO):
    return (O - targ) / sig


def chi2(O, columns=None):
    r = residuals(O)
    if columns is not None:
        r = r[:, columns]
    return np.sum(r ** 2, axis=1)
