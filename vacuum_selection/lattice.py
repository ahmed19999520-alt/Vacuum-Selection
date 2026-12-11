import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .config import Topology


def nflux(N, weights):
    N = np.asarray(N, dtype=float)
    return 0.5 * np.sum(weights * N ** 2, axis=-1)


def coordinate_bounds(top: Topology):
    w = top.weights()
    return np.floor(np.sqrt(2.0 * top.tadpole / w)).astype(int)


def enumerate_lattice(top: Topology) -> np.ndarray:
    top.check()
    w = top.weights()
    b = coordinate_bounds(top)
    r = top.rank
    mid = [np.arange(-b[i], b[i] + 1) for i in range(1, r - 1)]
    grid = np.stack(np.meshgrid(*mid, indexing="ij"), axis=-1).reshape(-1, r - 2)
    wm = w[1:-1]
    base = 0.5 * np.sum(wm * grid.astype(float) ** 2, axis=1)
    blocks = []
    for a in range(-b[0], b[0] + 1):
        for f in range(-b[-1], b[-1] + 1):
            nf = base + 0.5 * (w[0] * a * a + w[-1] * f * f)
            keep = (nf <= top.tadpole) & np.isclose(nf, np.round(nf))
            g = grid[keep]
            blk = np.empty((g.shape[0], r), dtype=np.int8)
            blk[:, 0] = a
            blk[:, -1] = f
            blk[:, 1:-1] = g
            blocks.append(blk)
    return np.concatenate(blocks, axis=0)


def shell_count(lat: np.ndarray, top: Topology) -> int:
    return int(np.sum(nflux(lat, top.weights()) == top.tadpole))


def index_of(lat: np.ndarray, point) -> int:
    hit = np.where(np.all(lat == np.asarray(point, dtype=lat.dtype), axis=1))[0]
    if hit.size == 0:
        raise KeyError("point not in lattice")
    return int(hit[0])


def connected_clusters(points: np.ndarray):
    n = points.shape[0]
    if n == 0:
        return 0, np.array([], dtype=int)
    tree = cKDTree(points.astype(float))
    pairs = tree.query_pairs(r=1.0 + 1e-9, p=np.inf, output_type="ndarray")
    if pairs.shape[0] == 0:
        return n, np.arange(n)
    g = coo_matrix((np.ones(pairs.shape[0]), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)


def lattice_round(n: np.ndarray, top: Topology) -> np.ndarray:
    r = np.round(n).astype(np.int8)
    w = top.weights()
    nf = 0.5 * np.sum(w * r.astype(float) ** 2)
    if np.isclose(nf, np.round(nf)):
        return r
    best, bd = None, np.inf
    for a in range(top.rank):
        for s in (-1, 1):
            q = r.copy()
            q[a] += s
            qf = 0.5 * np.sum(w * q.astype(float) ** 2)
            if np.isclose(qf, np.round(qf)):
                d = float(np.sum((q - n) ** 2))
                if d < bd:
                    best, bd = q, d
    return best if best is not None else r


def project_tadpole(n: np.ndarray, top: Topology) -> np.ndarray:
    nf = 0.5 * float(np.sum(top.weights() * n ** 2))
    return n * np.sqrt(top.tadpole / nf) if nf > top.tadpole else n
