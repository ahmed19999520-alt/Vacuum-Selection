import numpy as np
from .lattice import connected_clusters, nflux
from .darksector import residuals, chi2, observables_cheap
from .boltzmann import relic_batch
from .darksector import TARG, SIGO


class ExactCensus:
    def __init__(self, land, loss, cheap_factor=4.0):
        self.land = land
        self.loss = loss
        self.thr = loss.cfg.chi2_vacuum
        adm_idx = np.where(land.adm)[0]
        th = land.theta(adm_idx)
        O = observables_cheap(th)
        chi_cheap = np.sum(residuals(O)[:, 1:] ** 2, axis=1)
        cand = np.where((chi_cheap <= cheap_factor * self.thr) & land.top_ok[adm_idx])[0]
        om = relic_batch(th[cand], land.K)
        self.idx = adm_idx[cand]
        self.chi2 = chi_cheap[cand] + ((om - TARG[0]) / SIGO[0]) ** 2
        self.lai = loss.total(self.chi2, land.lat[self.idx].astype(float))
        self.adm_idx = adm_idx

    def vacua(self, thr=None):
        thr = self.thr if thr is None else thr
        sel = self.chi2 <= thr
        return self.idx[sel], self.chi2[sel]

    def clusters(self, thr=None):
        vidx, vchi = self.vacua(thr)
        n, lab = connected_clusters(self.land.lat[vidx])
        out = []
        for c in range(n):
            m = lab == c
            j = int(np.argmin(vchi[m]))
            pts = self.land.lat[vidx][m]
            out.append({"n_points": int(m.sum()), "N_best": pts[j].tolist(),
                        "chi2_min": float(vchi[m][j]), "chi2_per_N": float(vchi[m][j] / 12.0),
                        "nflux_best": float(nflux(pts[j], self.land.weights)),
                        "T0_best": float(self.land.T0[vidx][m][j])})
        out.sort(key=lambda d: d["chi2_min"])
        for k, c in enumerate(out):
            c["rank"] = k + 1
        return out

    def threshold_scan(self, thresholds=(6.0, 12.0, 24.0, 48.0)):
        res = {}
        for t in thresholds:
            vidx, _ = self.vacua(t)
            n, _ = connected_clusters(self.land.lat[vidx])
            res[str(t)] = {"chi2_max": t, "chi2_per_N_max": t / 12.0,
                           "n_points": int(len(vidx)), "n_clusters": int(n)}
        return res


def surrogate_selection(land, loss, sur, exact_idx, thr=None):
    thr = loss.cfg.chi2_vacuum if thr is None else thr
    pool = np.where(land.adm & land.top_ok)[0]
    r = sur.residuals(land.lat[pool])
    chi_hat = np.sum(r ** 2, axis=1)
    sel = pool[chi_hat <= thr]
    es, hs = set(exact_idx.tolist()), set(sel.tolist())
    tp = len(es & hs)
    nclu, _ = connected_clusters(land.lat[sel])
    return {"selected": len(hs), "precision": tp / max(len(hs), 1),
            "recall": tp / max(len(es), 1), "clusters_found": int(nclu),
            "selected_idx": sel}
