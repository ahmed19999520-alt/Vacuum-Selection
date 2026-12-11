import numpy as np
from .config import SearchConfig, Topology
from .lattice import lattice_round, project_tadpole


class RelaxedSearch:
    def __init__(self, surrogate, loss, top: Topology, cfg: SearchConfig = SearchConfig()):
        self.sur = surrogate
        self.loss = loss
        self.top = top
        self.cfg = cfg

    def evaluate(self, n):
        r, dr = self.sur.residual_jacobian(n)
        return self.loss.relaxed(n, r, dr)

    def run(self, n0, mode="ng", iters=None, eta=None):
        iters = self.cfg.iters if iters is None else iters
        if eta is None:
            eta = self.cfg.eta_ng if mode == "ng" else self.cfg.eta_gd
        n = np.asarray(n0, dtype=float).copy()
        path = []
        for _ in range(iters):
            L, g, F, _ = self.evaluate(n)
            path.append(L)
            if mode == "ng":
                n = n - eta * np.linalg.solve(F + self.cfg.damping * np.eye(len(n)), g)
            else:
                n = n - eta * g
            n = project_tadpole(n, self.top)
        path.append(self.evaluate(n)[0])
        return n, np.array(path)

    def batch(self, starts, mode="ng", iters=None, eta=None):
        finals, paths = [], []
        for s in starts:
            n, p = self.run(s, mode, iters, eta)
            finals.append(n)
            paths.append(p)
        return np.array(finals), np.array(paths)

    def hits(self, finals, vacuum_points):
        key = {tuple(p) for p in np.asarray(vacuum_points).tolist()}
        found = [tuple(lattice_round(n, self.top).tolist()) for n in finals]
        n_hit = sum(f in key for f in found)
        distinct = {f for f in found if f in key}
        return int(n_hit), len(distinct)

    def iterations_to(self, paths, thr):
        res = []
        for p in paths:
            w = np.where(p <= thr)[0]
            res.append(int(w[0]) if len(w) else len(p))
        return float(np.median(res)), float(np.mean(np.array(res) < paths.shape[1]))

    def condition_numbers(self, points):
        out = []
        for s in points:
            _, dr = self.sur.residual_jacobian(np.asarray(s, dtype=float))
            sv = np.linalg.svd(dr, compute_uv=False)
            out.append(float(sv[0] / sv[-1]))
        return np.array(out)
