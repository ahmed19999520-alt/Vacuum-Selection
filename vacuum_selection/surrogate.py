import numpy as np
from .config import SurrogateConfig
from .darksector import residuals


class MLP:
    def __init__(self, sizes, seed=0):
        r = np.random.default_rng(seed)
        self.W = [r.normal(size=(sizes[i], sizes[i + 1])) * np.sqrt(1.0 / sizes[i])
                  for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]

    def forward(self, X, keep=False):
        hs = [X]
        h = X
        for i in range(len(self.W) - 1):
            h = np.tanh(h @ self.W[i] + self.b[i])
            hs.append(h)
        out = h @ self.W[-1] + self.b[-1]
        return (out, hs) if keep else out

    def jacobian(self, X):
        out, hs = self.forward(X, keep=True)
        n = X.shape[0]
        J = np.broadcast_to(self.W[-1].T, (n,) + self.W[-1].T.shape).copy()
        for i in range(len(self.W) - 2, -1, -1):
            d = 1.0 - hs[i + 1] ** 2
            J = (J * d[:, None, :]) @ self.W[i].T
        return out, J


def adam_train(net, X, Y, rng, epochs, lr, batch):
    params = net.W + net.b
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    hist = []
    t = 0
    n = X.shape[0]
    for ep in range(epochs):
        perm = rng.permutation(n)
        lr_e = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)) * 0.98 + 0.02)
        for s in range(0, n, batch):
            ib = perm[s:s + batch]
            xb, yb = X[ib], Y[ib]
            out, hs = net.forward(xb, keep=True)
            g = 2 * (out - yb) / xb.shape[0]
            gW, gb = [None] * len(net.W), [None] * len(net.W)
            for i in range(len(net.W) - 1, -1, -1):
                gW[i] = hs[i].T @ g
                gb[i] = g.sum(0)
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


class Surrogate:
    def __init__(self, rank, cfg: SurrogateConfig = SurrogateConfig(), n_out=12):
        self.cfg = cfg
        self.scale = 8.0
        self.net = MLP([rank, *cfg.hidden, n_out], seed=cfg.net_seed)
        self.history = []
        self.n_fit = 0

    def fit(self, N, O, rng):
        X = np.asarray(N, dtype=float) / self.scale
        Y = np.arcsinh(residuals(O))
        split = int(self.cfg.train_fraction * X.shape[0])
        self.history = adam_train(self.net, X[:split], Y[:split], rng,
                                  self.cfg.epochs, self.cfg.lr, self.cfg.batch)
        self.n_fit = split
        pred = self.net.forward(X[split:])
        self.val_mse = float(np.mean((pred - Y[split:]) ** 2))
        self.val_scatter = [float(np.std(np.sinh(pred[:, i]) - np.sinh(Y[split:, i])))
                            for i in range(Y.shape[1])]
        return self

    def residuals(self, N):
        return np.sinh(self.net.forward(np.asarray(N, dtype=float) / self.scale))

    def residual_jacobian(self, n):
        out, J = self.net.jacobian((np.asarray(n, dtype=float) / self.scale)[None, :])
        out = out[0]
        J = J[0] / self.scale
        return np.sinh(out), np.cosh(out)[:, None] * J
