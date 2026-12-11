import json
import os
import time
import numpy as np
from dataclasses import replace
from .config import RunConfig, SurrogateConfig
from .landscape import Landscape
from .loss import LossFunction
from .surrogate import Surrogate
from .natgrad import RelaxedSearch
from .census import ExactCensus, surrogate_selection
from .boltzmann import relic_radau
from .darksector import OBS_NAMES, residuals, geff, masses8
from .lattice import shell_count
from .figures import landscape_figure


def benchmark_report(land):
    i = land.i_star
    th = land.theta(np.array([i]))
    O = land.observables(np.array([i]))
    return {"N_star": land.n_star.tolist(),
            "obs": dict(zip(OBS_NAMES, map(float, O[0]))),
            "chi2": float(np.sum(residuals(O) ** 2)),
            "geff_x25": float(geff(th, 25.0)[0]),
            "masses8": masses8(th)[0].tolist(),
            "relic_radau": float(relic_radau(th[0], land.K)),
            "relic_implicit": float(O[0, 0])}


def step_size_scan(search, starts, vacua_pts, etas, iters=80):
    rows = []
    for eta in etas:
        finals, paths = search.batch(starts, "gd", iters=iters, eta=eta)
        hits, _ = search.hits(finals, vacua_pts)
        rows.append({"eta": eta, "hits": hits, "n": len(starts),
                     "median_final_L": float(np.median(paths[:, -1]))})
    return rows


def run(cfg: RunConfig = RunConfig(), out_dir="output", extras=False, figure=True,
        verbose=True):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    land = Landscape(cfg)
    loss = LossFunction(cfg.loss, land.weights, cfg.fluxmap.n0_top)
    say("lattice points:", land.lat.shape[0])
    census = ExactCensus(land, loss)
    vidx, vchi = census.vacua()
    clusters = census.clusters()
    scan = census.threshold_scan()
    bench = benchmark_report(land)

    sc = cfg.surrogate
    pool = np.where(~np.isnan(land.T0) & (land.T0 >= sc.T_pool_min) & (land.T0 <= sc.T_pool_max))[0]
    tr_idx = land.rng.choice(pool, size=sc.n_train, replace=False)
    O_tr = land.observables(tr_idx)
    sur = Surrogate(cfg.topology.rank, sc).fit(land.lat[tr_idx], O_tr, land.rng)
    sel = surrogate_selection(land, loss, sur, vidx)
    say("surrogate precision/recall:", sel["precision"], sel["recall"])

    search = RelaxedSearch(sur, loss, cfg.topology, cfg.search)
    starts = land.lat[land.rng.choice(np.where(land.adm)[0], size=cfg.search.n_starts,
                                      replace=False)].astype(float)
    vpts = land.lat[vidx]
    ng_f, ng_p = search.batch(starts, "ng")
    gd_f, gd_p = search.batch(starts, "gd")
    ng_hits, ng_distinct = search.hits(ng_f, vpts)
    gd_hits, gd_distinct = search.hits(gd_f, vpts)
    ng_it, ng_succ = search.iterations_to(ng_p, cfg.search.reach_threshold)
    gd_it, gd_succ = search.iterations_to(gd_p, cfg.search.reach_threshold)

    res = {
        "topology": {"h11": cfg.topology.h11, "h21": cfg.topology.h21, "chi": cfg.topology.chi,
                     "tadpole_bound": cfg.topology.tadpole, "rank": cfg.topology.rank,
                     "weights": land.weights.tolist(), "lattice_points": int(land.lat.shape[0]),
                     "shell_nflux_eq_40": shell_count(land.lat, cfg.topology),
                     "admissible_after_constraints": int(land.adm.sum()),
                     "admissible_n_eq_1": int((land.adm & land.top_ok).sum())},
        "moduli": {"W0_star": float(land.moduli.W0_star), "T_star": cfg.moduli.T_star,
                   "alpha_s_Planck": float(land.moduli.alpha_s),
                   "eps_cas_Tstar": float(land.moduli.eps(cfg.moduli.T_star)),
                   "eps_min": float(land.moduli.eps_min)},
        "annihilation_K": float(land.K),
        "benchmark": bench,
        "census": {"threshold_chi2": cfg.loss.chi2_vacuum, "n_vacua": int(len(vidx)),
                   "n_clusters": len(clusters), "clusters": clusters, "scan": scan},
        "surrogate": {"n_train": sur.n_fit, "val_mse_asinh": sur.val_mse,
                      "scatter_sigma_units": sur.val_scatter, "selected": sel["selected"],
                      "precision": sel["precision"], "recall": sel["recall"],
                      "clusters_found": sel["clusters_found"]},
        "search": {"n_starts": cfg.search.n_starts, "ng_found": ng_distinct,
                   "gd_found": gd_distinct, "exact_total": int(len(vidx)),
                   "ng_median_iters": ng_it, "gd_median_iters": gd_it,
                   "ng_success": ng_succ, "gd_success": gd_succ,
                   "ng_hits": ng_hits, "gd_hits": gd_hits,
                   "ng_final_L_median": float(np.median(ng_p[:, -1])),
                   "gd_final_L_median": float(np.median(gd_p[:, -1]))},
    }
    if extras:
        sub = starts[:60]
        res["extras"] = {
            "condition_median": float(np.median(search.condition_numbers(starts[:100]))),
            "condition_max": float(np.max(search.condition_numbers(starts[:100]))),
            "step_scan_80": step_size_scan(search, sub, vpts,
                                           [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]),
            "step_scan_2000": step_size_scan(search, sub, vpts, [1e-4, 3e-4], iters=2000),
            "vacuum_nflux": sorted(float(x) for x in land.nf[vidx]),
        }
    res["runtime_s"] = time.time() - t0
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    if figure:
        landscape_figure(os.path.join(out_dir, "fig_landscape"), sur.history, ng_p, gd_p,
                         scan, land, census, cfg.loss.chi2_vacuum)
    return res


def quick_config():
    return replace(RunConfig(), surrogate=SurrogateConfig(n_train=600, epochs=60),
                   search=replace(RunConfig().search, n_starts=20))
