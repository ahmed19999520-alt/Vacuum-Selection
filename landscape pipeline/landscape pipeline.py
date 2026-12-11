import json, time, itertools
import os
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


_default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "landscape_outputs")
OUT = os.environ.get("LANDSCAPE_OUT", _default_out)
os.makedirs(OUT, exist_ok=True)
OUT = OUT + os.sep if not OUT.endswith(os.sep) else OUT
print(f"[landscape] outputs -> {OUT}")

t_start = time.time()
rng = np.random.default_rng(20260101)

# ---------------------------------------------------------------- topology
H11, H21, CHI = 2, 482, -960
TAD = abs(CHI) // 24                      # 40
RANK = 2 * H11 + 2                        # 6 integral RR flux quanta
GW = np.array([1, H11, H11, H11, H11, 1], dtype=float)   # tadpole weights
NSTAR = np.array([1, -1, 3, 1, -2, 1])
N0TOP = 1

def nflux(N):
    return 0.5 * np.sum(GW * N.astype(float) ** 2, axis=-1)

def enumerate_lattice():
    r1 = np.arange(-8, 9)
    r2 = np.arange(-6, 7)
    pts = []
    for a in r1:
        for f in r1:
            if (a - f) % 2:
                continue
            g = np.array(list(itertools.product(r2, r2, r2, r2)))
            nf = 0.5 * (a * a + f * f + 2 * np.sum(g * g, axis=1))
            m = nf <= TAD
            gg = g[m]
            blk = np.empty((gg.shape[0], 6), dtype=np.int8)
            blk[:, 0] = a; blk[:, 5] = f; blk[:, 1:5] = gg
            pts.append(blk)
    return np.concatenate(pts, axis=0)

LAT = enumerate_lattice()
NF = nflux(LAT)
n_lat = LAT.shape[0]
n_shell = int(np.sum(NF == TAD))

# ---------------------------------------------------------------- moduli
A_NP, A_CC = 1.0, np.pi                   # SU(2) gaugino condensate, a = 2 pi / 2
T_STAR = 3.5
W0_STAR = -A_NP * np.exp(-A_CC * T_STAR) * (1 + 2 * A_CC * T_STAR / 3)
OMEGA = rng.normal(size=6) * 4.0e-5

def W0_of(Nf):
    return W0_STAR + (Nf - NSTAR) @ OMEGA

def T0_of(W0):
    W0 = np.atleast_1d(W0)
    T = np.full(W0.shape, np.nan)
    ok = (W0 < 0) & (np.abs(W0) < 1)
    lo = np.zeros(ok.sum()); hi = np.full(ok.sum(), 60.0)
    target = np.abs(W0[ok])
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = A_NP * np.exp(-A_CC * mid) * (1 + 2 * A_CC * mid / 3)
        big = val > target
        lo = np.where(big, mid, lo); hi = np.where(big, hi, mid)
    T[ok] = 0.5 * (lo + hi)
    return T

def alpha_s_planck():
    mz, mpl = 91.1876, 1.2209e19
    def rhs(t, a, nf):
        b0 = 11 - 2 * nf / 3; b1 = 102 - 38 * nf / 3
        return [-(a[0] ** 2 / (4 * np.pi)) * (b0 + b1 * a[0] / (4 * np.pi))]
    a = 0.1180; t0 = 0.0
    for (mu, nf) in [(172.57, 5), (mpl, 6)]:
        t1 = 2 * np.log(mu / mz) if mu < 1e3 else 2 * np.log(mu / mz)
        if mu == 172.57:
            s = solve_ivp(rhs, [0, 2 * np.log(172.57 / mz)], [a], args=(5,), rtol=1e-10, atol=1e-12)
            a = s.y[0, -1]; t0 = 2 * np.log(172.57 / mz)
        else:
            s = solve_ivp(rhs, [t0, 2 * np.log(mpl / mz)], [a], args=(6,), rtol=1e-10, atol=1e-12)
            a = s.y[0, -1]
    return float(a)

ALPHA_PL = alpha_s_planck()
CAS_COEF = np.pi ** 2 / 720 * (1 + ALPHA_PL / np.pi)
def eps_cas(T):
    return -CAS_COEF / T
T_MIN, T_MAX = 1.0, 4.0
EPS_MIN = eps_cas(T_MAX)
TOLE = 0.05

def e_neg(T):
    out = np.full(T.shape, 1.0e4)
    ok = ~np.isnan(T)
    viol = np.maximum(0.0, eps_cas(T[ok]) - EPS_MIN)
    out[ok] = (viol / (TOLE * abs(EPS_MIN))) ** 2 + np.where(T[ok] < T_MIN, 1.0e4, 0.0)
    return out

# ---------------------------------------------------------------- dark sector
PAR_NAMES = ["M0", "beta", "gamma", "delta", "eta", "vDelta", "ychi", "gd", "mZp"]
THETA_STAR = np.array([208.67, -15.0, 8.0, 5.0, 8.0, 17.0, 0.10, 0.64, 17.5])
PEXP = np.array([0, 0, 0, 0, 0, 0, 0, 0.5, 0.0])
WMAP = rng.normal(size=(9, 6)) * 0.02

def theta_of(Nf, T0):
    d = (Nf - NSTAR) @ WMAP.T
    return THETA_STAR * (T_STAR / T0)[:, None] ** PEXP * np.exp(d)

MPL = 1.2209e19; GSTAR = 86.25; HBAR_GEV_S = 6.582119569e-25

def masses8(th):
    M0, b, g, d, e, vD, y = [th[:, i] for i in range(7)]
    m0 = M0 + b - 3.5 * g
    dp = y * vD
    mchi = np.stack([m0, m0 + dp, m0 + e - d, m0 + d + e + dp], axis=1)
    msig = np.stack([M0 - 2 * g, M0 - 2 * g - d + e, M0 - 2 * g + d + e + dp, M0], axis=1)
    return np.concatenate([mchi, msig], axis=1)

GI = np.array([2, 2, 2, 2, 1, 1, 1, 1], dtype=float)

def geff(th, x):
    m = masses8(th); r = m / m[:, :1]
    return np.sum(GI * r ** 1.5 * np.exp(-(r - 1.0) * x), axis=1)

def relic_batch(th, K, x0=8.0, x1=120.0, steps=1500):
    n = th.shape[0]
    m0 = masses8(th)[:, 0]
    sig = K * th[:, 7] ** 4 / th[:, 8] ** 2
    lam0 = np.sqrt(np.pi / 45.0) * np.sqrt(GSTAR) * MPL * m0 * sig
    lx = np.linspace(np.log(x0), np.log(x1), steps + 1)
    M = masses8(th); r = M / M[:, :1]
    def yeq(x):
        ge = np.sum(GI * r ** 1.5 * np.exp(-(r - 1.0) * x), axis=1)
        return 0.145 * ge / GSTAR * x ** 1.5 * np.exp(-x)
    Y = yeq(np.exp(lx[0]))
    for i in range(steps):
        xn = np.exp(lx[i + 1]); h = lx[i + 1] - lx[i]
        hl = h * lam0 / xn
        ye = yeq(xn)
        c = Y + hl * ye ** 2
        Y = (-1.0 + np.sqrt(1.0 + 4.0 * hl * c)) / (2.0 * hl)
    return 2.755e8 * m0 * Y

def calibrate_K():
    th = THETA_STAR[None, :]
    lo, hi = 1e-8, 1e-3
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        om = relic_batch(th, mid)[0]
        if om > 0.1199: lo = mid
        else: hi = mid
    return np.sqrt(lo * hi)

K_ANN = calibrate_K()

def relic_check_radau(th_row, K):
    th = th_row[None, :]
    m0 = masses8(th)[0, 0]
    M = masses8(th)[0]; r = M / M[0]
    sig = K * th[0, 7] ** 4 / th[0, 8] ** 2
    lam0 = np.sqrt(np.pi / 45.0) * np.sqrt(GSTAR) * MPL * m0 * sig
    def yeq(x):
        return 0.145 * np.sum(GI * r ** 1.5 * np.exp(-(r - 1) * x)) / GSTAR * x ** 1.5 * np.exp(-x)
    def f(x, y):
        return [-lam0 / x ** 2 * (y[0] ** 2 - yeq(x) ** 2)]
    s = solve_ivp(f, [8.0, 120.0], [yeq(8.0)], method="Radau", rtol=1e-10, atol=1e-30)
    return 2.755e8 * m0 * s.y[0, -1]

SIGM_X = np.array([5.0, 10.0, 30.0, 200.0, 1000.0, 1500.0])
SIGM_Y = np.array([0.88, 0.47, 0.13, 0.025, 0.0044, 0.0021])
def sigm(v, mchi0):
    p = np.interp(np.log(v), np.log(SIGM_X), np.log(SIGM_Y))
    return np.exp(p) * (mchi0 / 165.67)

def tau_chi(th):
    m = masses8(th); m0 = m[:, 0]; mp = m[:, 1]
    kal = 1.0 - ((m0 + 1.0) / mp) ** 2
    out = np.full(th.shape[0], 5.0)
    ok = kal > 0
    gam = 0.25 / (16 * np.pi * mp[ok]) * kal[ok] ** 1.5
    out[ok] = np.log10(HBAR_GEV_S / gam)
    return out

def rdao(th):
    return 2.3 * (th[:, 7] / 0.64) ** 8 * (17.5 / th[:, 8]) ** 4

OBS_NAMES = ["Omega_h2", "sm10", "sm30", "sm1000", "Mchi0", "dMplus", "dMminus",
             "r21", "r31", "r41", "log10_tau", "r_DAO"]
TARG = np.array([0.1200, 0.47, 0.13, 0.0044, 165.67, 1.70, 3.00, 1.089, 1.163, 1.260, -16.54, 2.3])
SIGO = np.array([0.0012, 0.09, 0.03, 0.0009, 2.65, 0.07, 0.07, 0.005, 0.006, 0.008, 0.25, 0.4])

def obs_cheap(th):
    M0, b, g, d, e, vD, y = [th[:, i] for i in range(7)]
    m0 = M0 + b - 3.5 * g
    dp = y * vD
    O = np.zeros((th.shape[0], 12))
    O[:, 1] = sigm(10.0, m0); O[:, 2] = sigm(30.0, m0); O[:, 3] = sigm(1000.0, m0)
    O[:, 4] = m0; O[:, 5] = dp; O[:, 6] = e - d
    O[:, 7] = 1 + (d + e + dp) / m0; O[:, 8] = 1 + (-b + 1.5 * g) / m0; O[:, 9] = M0 / m0
    O[:, 10] = tau_chi(th); O[:, 11] = rdao(th)
    return O

def resid(O):
    return (O - TARG) / SIGO

LAM_REG, ALPHA_Q = 0.05, 2.0
CHI2_VAC = 12.0

# ---------------------------------------------------------------- exact scan
W0_all = W0_STAR + (LAT.astype(float) - NSTAR) @ OMEGA
T0_all = T0_of(W0_all)
EN_all = e_neg(T0_all)
top_ok = (LAT[:, 0] == N0TOP)
adm = (EN_all == 0.0) & ~np.isnan(T0_all) & (T0_all >= T_MIN)
n_adm = int(adm.sum()); n_adm_top = int((adm & top_ok).sum())

idx_adm = np.where(adm)[0]
TH_adm = theta_of(LAT[idx_adm].astype(float), T0_all[idx_adm])
Och = obs_cheap(TH_adm)
chi_cheap = np.sum(resid(Och)[:, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]] ** 2, axis=1)

# exact L_AI on admissible points whose cheap chi2 is within reach
cand = np.where((chi_cheap <= 4 * CHI2_VAC) & top_ok[idx_adm])[0]
OM_c = relic_batch(TH_adm[cand], K_ANN)
chi_full_c = chi_cheap[cand] + ((OM_c - TARG[0]) / SIGO[0]) ** 2
idx_c = idx_adm[cand]
LAI_exact_c = chi_full_c + LAM_REG * NF[idx_c] + ALPHA_Q * (LAT[idx_c, 0] - N0TOP) ** 2

def count_clusters(points):
    if points.shape[0] == 0:
        return 0, np.array([], dtype=int)
    tree = cKDTree(points.astype(float))
    pairs = tree.query_pairs(r=1.0 + 1e-9, p=np.inf, output_type="ndarray")
    n = points.shape[0]
    if pairs.shape[0] == 0:
        return n, np.arange(n)
    g = coo_matrix((np.ones(pairs.shape[0]), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)

thr_scan = {}
for thr in [6.0, 12.0, 24.0, 48.0]:
    sel = chi_full_c <= thr
    nc, lab = count_clusters(LAT[idx_c[sel]])
    thr_scan[str(thr)] = {"chi2_max": thr, "chi2_per_N_max": thr / 12.0,
                          "n_points": int(sel.sum()), "n_clusters": int(nc)}

sel_vac = chi_full_c <= CHI2_VAC
vac_idx = idx_c[sel_vac]
nclu, labels = count_clusters(LAT[vac_idx])
vac_chi = chi_full_c[sel_vac]
clusters = []
for c in range(nclu):
    m = labels == c
    j = np.argmin(vac_chi[m])
    pts = LAT[vac_idx][m]
    clusters.append({"id": c + 1, "n_points": int(m.sum()),
                     "N_best": pts[j].tolist(), "chi2_min": float(vac_chi[m][j]),
                     "chi2_per_N": float(vac_chi[m][j] / 12.0),
                     "nflux_best": float(nflux(pts[j])),
                     "T0_best": float(T0_all[vac_idx][m][j])})
clusters.sort(key=lambda d: d["chi2_min"])
for k, c in enumerate(clusters):
    c["rank"] = k + 1

# benchmark check
istar = np.where(np.all(LAT == NSTAR.astype(np.int8), axis=1))[0][0]
th_s = theta_of(NSTAR[None, :].astype(float), T0_all[[istar]])
O_s = obs_cheap(th_s); O_s[0, 0] = relic_batch(th_s, K_ANN)[0]
om_radau = relic_check_radau(th_s[0], K_ANN)
geff25 = float(geff(th_s, 25.0)[0])
M8 = masses8(th_s)[0]

# ---------------------------------------------------------------- surrogate
def full_obs_for(idx):
    th = theta_of(LAT[idx].astype(float), T0_all[idx])
    O = obs_cheap(th); O[:, 0] = relic_batch(th, K_ANN)
    return O

pool = np.where(~np.isnan(T0_all) & (T0_all >= 1.0) & (T0_all <= 8.0))[0]
NTRAIN = 4000
tr_idx = rng.choice(pool, size=NTRAIN, replace=False)
O_tr = full_obs_for(tr_idx)
R_tr = np.arcsinh(resid(O_tr))
X_tr = LAT[tr_idx].astype(float) / 8.0

class MLP:
    def __init__(self, sizes, seed=0):
        r = np.random.default_rng(seed)
        self.W = [r.normal(size=(sizes[i], sizes[i + 1])) * np.sqrt(1.0 / sizes[i]) for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]
    def forward(self, X, keep=False):
        hs = [X]; h = X
        for i in range(len(self.W) - 1):
            h = np.tanh(h @ self.W[i] + self.b[i]); hs.append(h)
        out = h @ self.W[-1] + self.b[-1]
        return (out, hs) if keep else out
    def jac(self, X):
        out, hs = self.forward(X, keep=True)
        n = X.shape[0]
        J = np.broadcast_to(self.W[-1].T, (n,) + self.W[-1].T.shape).copy()
        for i in range(len(self.W) - 2, -1, -1):
            d = 1.0 - hs[i + 1] ** 2
            J = (J * d[:, None, :]) @ self.W[i].T
        return out, J

net = MLP([6, 128, 128, 64, 12], seed=1)
def adam_train(net, X, Y, epochs=1500, lr=2e-3, bs=256):
    params = net.W + net.b
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    hist = []; t = 0
    n = X.shape[0]
    for ep in range(epochs):
        perm = rng.permutation(n)
        lr_e = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)) * 0.98 + 0.02)
        for s in range(0, n, bs):
            ib = perm[s:s + bs]; xb, yb = X[ib], Y[ib]
            out, hs = net.forward(xb, keep=True)
            g = 2 * (out - yb) / xb.shape[0]
            gW, gb = [None] * len(net.W), [None] * len(net.W)
            for i in range(len(net.W) - 1, -1, -1):
                gW[i] = hs[i].T @ g; gb[i] = g.sum(0)
                if i > 0:
                    g = (g @ net.W[i].T) * (1 - hs[i] ** 2)
            grads = gW + gb
            t += 1
            for k, (p, gk) in enumerate(zip(params, grads)):
                m[k] = 0.9 * m[k] + 0.1 * gk
                v[k] = 0.999 * v[k] + 0.001 * gk ** 2
                p -= lr_e * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if ep % 25 == 0 or ep == epochs - 1:
            hist.append((ep, float(np.mean((net.forward(X) - Y) ** 2))))
    return hist

split = int(0.9 * NTRAIN)
hist = adam_train(net, X_tr[:split], R_tr[:split])
val_mse = float(np.mean((net.forward(X_tr[split:]) - R_tr[split:]) ** 2))
pred_val = np.sinh(net.forward(X_tr[split:])); true_val = np.sinh(R_tr[split:])
rel_scatter = [float(np.std(pred_val[:, i] - true_val[:, i])) for i in range(12)]

# surrogate-based selection on the full admissible top-sector lattice
sel_pool = np.where(adm & top_ok)[0]
Xall = LAT[sel_pool].astype(float) / 8.0
Rhat = np.sinh(net.forward(Xall))
chi_hat = np.sum(Rhat ** 2, axis=1)
LAI_hat = chi_hat + LAM_REG * NF[sel_pool] + ALPHA_Q * (LAT[sel_pool, 0] - N0TOP) ** 2
vac_hat = sel_pool[chi_hat <= CHI2_VAC]
exact_set = set(vac_idx.tolist()); hat_set = set(vac_hat.tolist())
tp = len(exact_set & hat_set)
precision = tp / max(len(hat_set), 1); recall = tp / max(len(exact_set), 1)
nclu_hat, _ = count_clusters(LAT[vac_hat])

# ---------------------------------------------------------------- natural gradient
GMAT = np.diag(GW)
def lai_and_grad(n):
    x = n / 8.0
    out, J = net.jac(x[None, :]); out = out[0]; J = J[0] / 8.0
    r = np.sinh(out); dr = np.cosh(out)[:, None] * J
    chi = float(np.sum(r ** 2)); g = 2 * dr.T @ r
    nf = 0.5 * n @ GMAT @ n
    L = chi + LAM_REG * nf + ALPHA_Q * (n[0] - N0TOP) ** 2
    g = g + LAM_REG * GMAT @ n
    g[0] += 2 * ALPHA_Q * (n[0] - N0TOP)
    F = 2 * dr.T @ dr + LAM_REG * GMAT
    F[0, 0] += 2 * ALPHA_Q
    return L, g, F, chi

def project_tadpole(n):
    nf = 0.5 * n @ GMAT @ n
    if nf > TAD:
        n = n * np.sqrt(TAD / nf)
    return n

def run_search(n0, mode, iters=80, eta_ng=0.7, eta_gd=0.004):
    n = n0.copy(); path = []
    for it in range(iters):
        L, g, F, chi = lai_and_grad(n)
        path.append(L)
        if mode == "ng":
            step = np.linalg.solve(F + 1e-3 * np.eye(6), g); n = n - eta_ng * step
        else:
            n = n - eta_gd * g
        n = project_tadpole(n)
    L, g, F, chi = lai_and_grad(n); path.append(L)
    return n, np.array(path)

starts = LAT[rng.choice(np.where(adm)[0], size=300, replace=False)].astype(float)
ng_final, gd_final, ng_paths, gd_paths = [], [], [], []
for s in starts:
    nf_, p1 = run_search(s, "ng"); ng_final.append(nf_); ng_paths.append(p1)
    gf_, p2 = run_search(s, "gd", iters=80); gd_final.append(gf_); gd_paths.append(p2)
ng_paths = np.array(ng_paths); gd_paths = np.array(gd_paths)

def lattice_round(n):
    r = np.round(n).astype(np.int8)
    if (r[0] - r[5]) % 2:
        cands = []
        for a in [0, 5]:
            for sgn in [-1, 1]:
                q = r.copy(); q[a] += sgn; cands.append(q)
        d = [np.sum((c - n) ** 2) for c in cands]
        r = cands[int(np.argmin(d))]
    return r

def found_set(finals):
    out = set()
    key = {tuple(LAT[i]): i for i in vac_idx}
    for n in finals:
        r = lattice_round(n)
        if tuple(r) in key:
            out.add(key[tuple(r)])
    return out

ng_found = found_set(ng_final); gd_found = found_set(gd_final)
_key = {tuple(LAT[i]): i for i in vac_idx}
ng_hits = int(sum(tuple(lattice_round(n)) in _key for n in ng_final))
gd_hits = int(sum(tuple(lattice_round(n)) in _key for n in gd_final))
ng_L = np.array([p[-1] for p in ng_paths]); gd_L = np.array([p[-1] for p in gd_paths])
def iters_to(paths, thr):
    res = []
    for p in paths:
        w = np.where(p <= thr)[0]
        res.append(int(w[0]) if len(w) else len(p))
    return float(np.median(res)), float(np.mean(np.array(res) < len(paths[0])))
ng_it, ng_succ = iters_to(ng_paths, 20.0)
gd_it, gd_succ = iters_to(gd_paths, 20.0)

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7, "font.family": "serif"})
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.6))
a = ax[0, 0]
ep = [h[0] for h in hist]; ms = [h[1] for h in hist]
a.semilogy(ep, ms, color="k", lw=1.2)
a.set_xlabel("epoch"); a.set_ylabel("surrogate loss  (units of $\\sigma_i$, asinh)")
a.set_title("(a) surrogate training", fontsize=8)
a = ax[0, 1]
med_ng = np.median(ng_paths, axis=0); med_gd = np.median(gd_paths, axis=0)
a.semilogy(np.arange(len(med_ng)), med_ng, color="C3", lw=1.4, label="natural gradient")
a.semilogy(np.arange(len(med_gd)), med_gd, color="C0", lw=1.4, ls="--", label="plain gradient")
a.axhline(CHI2_VAC, color="gray", lw=0.6, ls=":")
a.set_xlabel("iteration"); a.set_ylabel("median $\\mathcal{L}_{\\rm AI}$")
a.legend(frameon=False); a.set_title("(b) relaxed vacuum search", fontsize=8)
a = ax[1, 0]
ths = sorted(thr_scan.values(), key=lambda d: d["chi2_max"])
a.plot([d["chi2_per_N_max"] for d in ths], [d["n_clusters"] for d in ths], "o-", color="k", ms=4, label="clusters")
a.plot([d["chi2_per_N_max"] for d in ths], [d["n_points"] for d in ths], "s--", color="C3", ms=4, label="lattice points")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel("$\\chi^2_{\\max}/N_{\\rm obs}$"); a.set_ylabel("count")
a.legend(frameon=False); a.set_title("(c) exact vacuum census", fontsize=8)
a = ax[1, 1]
sc = a.scatter(LAT[idx_c, 1], LAT[idx_c, 2], c=np.log10(np.maximum(chi_full_c, 1e-2)), s=6, cmap="viridis_r")
vi = vac_idx
a.scatter(LAT[vi, 1], LAT[vi, 2], s=26, facecolors="none", edgecolors="C3", lw=0.8)
a.scatter([NSTAR[1]], [NSTAR[2]], marker="*", s=70, color="gold", edgecolors="k", zorder=5)
plt.colorbar(sc, ax=a, label="$\\log_{10}\\chi^2$")
a.set_xlabel("$N_2$"); a.set_ylabel("$N_3$"); a.set_title("(d) lattice projection", fontsize=8)
plt.tight_layout()
plt.savefig(OUT + "fig_landscape.pdf"); plt.savefig(OUT + "fig_landscape.png", dpi=170)

# ---------------------------------------------------------------- results
res = {
    "topology": {"h11": H11, "h21": H21, "chi": CHI, "tadpole_bound": TAD, "rank": RANK,
                 "weights": GW.tolist(), "lattice_points": int(n_lat),
                 "shell_nflux_eq_40": n_shell, "admissible_after_constraints": n_adm,
                 "admissible_n_eq_1": n_adm_top},
    "moduli": {"W0_star": float(W0_STAR), "T_star": T_STAR, "alpha_s_Planck": ALPHA_PL,
               "eps_cas_Tstar": float(eps_cas(T_STAR)), "eps_min": float(EPS_MIN)},
    "annihilation_K": float(K_ANN),
    "benchmark": {"N_star": NSTAR.tolist(), "obs": dict(zip(OBS_NAMES, map(float, O_s[0]))),
                  "chi2": float(np.sum(resid(O_s) ** 2)), "geff_x25": geff25,
                  "masses8": M8.tolist(), "relic_radau": float(om_radau),
                  "relic_implicit": float(O_s[0, 0])},
    "census": {"threshold_chi2": CHI2_VAC, "n_vacua": int(len(vac_idx)), "n_clusters": int(nclu),
               "clusters": clusters, "scan": thr_scan},
    "surrogate": {"n_train": split, "val_mse_asinh": val_mse, "scatter_sigma_units": rel_scatter,
                  "selected": int(len(hat_set)), "precision": precision, "recall": recall,
                  "clusters_found": int(nclu_hat)},
    "search": {"n_starts": 300, "ng_found": len(ng_found), "gd_found": len(gd_found),
               "exact_total": len(exact_set), "ng_median_iters": ng_it, "gd_median_iters": gd_it,
               "ng_success": ng_succ, "gd_success": gd_succ,
               "ng_hits": ng_hits, "gd_hits": gd_hits,
               "ng_final_L_median": float(np.median(ng_L)), "gd_final_L_median": float(np.median(gd_L))},
    "runtime_s": time.time() - t_start,
}
with open(OUT + "results.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1)[:6000])