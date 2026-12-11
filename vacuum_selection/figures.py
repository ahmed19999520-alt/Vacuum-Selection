import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def landscape_figure(path_stem, hist, ng_paths, gd_paths, scan, land, census, chi2_vac):
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7, "font.family": "serif"})
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.6))
    a = ax[0, 0]
    a.semilogy([h[0] for h in hist], [h[1] for h in hist], color="k", lw=1.2)
    a.set_xlabel("epoch")
    a.set_ylabel("surrogate loss  (units of $\\sigma_i$, asinh)")
    a.set_title("(a) surrogate training", fontsize=8)
    a = ax[0, 1]
    a.semilogy(np.median(ng_paths, axis=0), color="C3", lw=1.4, label="natural gradient")
    a.semilogy(np.median(gd_paths, axis=0), color="C0", lw=1.4, ls="--", label="plain gradient")
    a.axhline(chi2_vac, color="gray", lw=0.6, ls=":")
    a.set_xlabel("iteration")
    a.set_ylabel("median $\\mathcal{L}_{\\rm AI}$")
    a.legend(frameon=False)
    a.set_title("(b) relaxed vacuum search", fontsize=8)
    a = ax[1, 0]
    ths = sorted(scan.values(), key=lambda d: d["chi2_max"])
    x = [d["chi2_per_N_max"] for d in ths]
    a.plot(x, [d["n_clusters"] for d in ths], "o-", color="k", ms=4, label="clusters")
    a.plot(x, [d["n_points"] for d in ths], "s--", color="C3", ms=4, label="lattice points")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("$\\chi^2_{\\max}/N_{\\rm obs}$")
    a.set_ylabel("count")
    a.legend(frameon=False)
    a.set_title("(c) exact vacuum census", fontsize=8)
    a = ax[1, 1]
    lat = land.lat
    sc = a.scatter(lat[census.idx, 1], lat[census.idx, 2],
                   c=np.log10(np.maximum(census.chi2, 1e-2)), s=6, cmap="viridis_r")
    vidx, _ = census.vacua()
    a.scatter(lat[vidx, 1], lat[vidx, 2], s=26, facecolors="none", edgecolors="C3", lw=0.8)
    a.scatter([land.n_star[1]], [land.n_star[2]], marker="*", s=70, color="gold",
              edgecolors="k", zorder=5)
    plt.colorbar(sc, ax=a, label="$\\log_{10}\\chi^2$")
    a.set_xlabel("$N_2$")
    a.set_ylabel("$N_3$")
    a.set_title("(d) lattice projection", fontsize=8)
    plt.tight_layout()
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=170)
    plt.close(fig)
