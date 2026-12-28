"""Compare inverse density estimation with forward emulation at equal simulation budgets."""

import os
import time
from multiprocessing import get_context

import numpy as np
import polars as pl
from parcel import P
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr, softmax


def category(x):
    return np.where(x < -20, 0, np.where(x > 20, 2, 1))


def quantile(p, x, q):
    idx = np.argsort(x, kind="stable")
    return x[idx[np.argmax(np.cumsum(p[:, idx], axis=1) >= q, axis=1)]]


def cost(X, y):
    return ((X[None, :, :] - y[:, None, :]) ** 2).sum(axis=-1)


cols = ["r", "cc10", "share", "cc18"]
errs = np.array([0.032, 35.0, 0.02, 50.0])
channels = {
    "bulk": [0, 1],
    "size": [0, 1, 2],
    "near": [0, 1, 3],
    "both": [0, 1, 2, 3],
}
YS = 70.0
GRID = np.linspace(-450, 650, 2201)


def latent(d):
    one = np.eye(4)[d["profile"].to_numpy()] * d["contrast"].to_numpy()[:, None]
    return np.c_[
        (d["r"].to_numpy() - 0.24) / 0.16, d["g"].to_numpy() / 0.7, one / 0.8
    ]


def finish(cdf):
    # cdf on GRID -> class probability, mean, 90% interval
    at = lambda v: cdf[:, np.searchsorted(GRID, v)]
    pdf = np.diff(cdf, axis=1)
    lo = GRID[np.argmax(cdf >= 0.05, axis=1)]
    hi = GRID[np.argmax(cdf >= 0.95, axis=1)]
    p = np.c_[at(-20.0), at(20.0) - at(-20.0), 1 - at(20.0)]
    return np.clip(p, 0, 1), pdf @ ((GRID[1:] + GRID[:-1]) / 2), lo, hi


def weighted(prob, x, sd=None):
    if sd is None:
        order = np.argsort(x)
        c = np.c_[np.zeros(len(prob)), np.cumsum(prob[:, order], axis=1)]
        return finish(
            np.minimum(c[:, np.searchsorted(x[order], GRID, side="right")], 1)
        )
    return finish(
        prob @ ndtr((GRID[None] - x[:, None]) / np.maximum(sd, 0.5)[:, None])
    )


def enumerate_(d, y, c):
    X = d.select(cols).to_numpy()[:, c] / errs[c]
    return weighted(
        softmax(-0.5 * cost(X, y / errs[c]), axis=1), d["delta"].to_numpy()
    )


def kern(A, B, t):
    L = np.exp(np.r_[t[0], t[1], np.repeat(t[2], 4)])
    q = np.sqrt(5 * np.maximum(cost(A / L, B / L).T, 0))
    return np.exp(2 * t[3]) * (1 + q + q * q / 3) * np.exp(-q)


def gp(Z, y, Q, rng):
    """Fit a linear mean and Matérn residual to one forward response."""
    H = np.c_[np.ones(len(Z)), Z]
    HQ = np.c_[np.ones(len(Q)), Q]
    beta = np.linalg.solve(H.T @ H + 1e-3 * np.eye(H.shape[1]), H.T @ y)
    e = y - H @ beta
    s = e.std() + 1e-9
    e = e / s
    ix = rng.permutation(len(Z))[:200]

    def nll(t):
        K = kern(Z[ix], Z[ix], t) + (np.exp(2 * t[4]) + 1e-6) * np.eye(len(ix))
        try:
            cf = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e6
        return (
            0.5 * e[ix] @ cho_solve(cf, e[ix])
            + np.log(np.diag(cf[0])).sum()
            + 0.05 * np.sum(t[:3] ** 2)
        )

    t = minimize(
        nll,
        [0, 0, 0, 0, -2.0],
        method="L-BFGS-B",
        bounds=[(-2.5, 3)] * 3 + [(-3, 3), (-6, 1)],
        options=dict(maxiter=40),
    ).x
    cf = cho_factor(
        kern(Z, Z, t) + (np.exp(2 * t[4]) + 1e-6) * np.eye(len(Z)), lower=True
    )
    K = kern(Q, Z, t)
    var = (
        np.exp(2 * t[3])
        + np.exp(2 * t[4])
        - np.einsum("ij,ji->i", K, cho_solve(cf, K.T))
    )
    return HQ @ beta + s * K @ cho_solve(cf, e), s * np.sqrt(
        np.maximum(var, 1e-9)
    )


def dense(d, rng, m=4096):
    from parcel import G, config

    u = rng.uniform(0, 1, m)
    r = rng.uniform(0.08, 0.4, m)
    b = rng.choice(G, m)
    k = rng.integers(4, size=m)
    a = rng.uniform(-0.8, 0.8, m)
    g = np.array([config(x)[1] for x in zip(u, r, b, k, a)])
    Q = latent(pl.DataFrame(dict(profile=k, contrast=a, r=r, g=g)))
    Z = latent(d)
    out = [r]
    sd = [np.zeros(m)]
    for name in cols[1:] + ["delta"]:
        mu, s = gp(Z, d[name].to_numpy(), Q, rng)
        out.append(mu)
        sd.append(s)
    return np.array(out).T, np.array(sd).T


def surrogate(D, S, y, c):
    v = errs[c] ** 2 + S[:, c] ** 2
    ll = -0.5 * (
        ((y[:, None, :] - D[None][:, :, c]) ** 2 / v).sum(axis=2)
        + np.log(v).sum(axis=1)
    )
    return weighted(softmax(ll, axis=1), D[:, 4], S[:, 4])


def mdn(X, t, y, c, seed, steps=3000, size=16, K=3, decay=3e-3):
    """Return the mixture CDF on the droplet-change grid."""
    # conditional density network. Fresh measurement noise each batch, stop on held-out histories.
    rng = np.random.default_rng(seed)
    e = errs[c]
    center = X.mean(axis=0)
    scale = np.sqrt(e**2 + X.var(axis=0))
    t = t / YS
    perm = rng.permutation(len(X))
    nv = max(6, len(X) // 5)
    iv, it = perm[:nv], perm[nv:]
    d = X.shape[1]
    W = [
        rng.normal(0, 1 / np.sqrt(d), (d, size)),
        np.zeros(size),
        rng.normal(0, 0.1 / np.sqrt(size), (size, 3 * K)),
        np.r_[np.zeros(K), np.linspace(-2, 2, K), np.full(K, -0.3)],
    ]
    m = [np.zeros_like(w) for w in W]
    s = [w.copy() for w in m]
    Xv = np.repeat(X[iv], 24, axis=0)
    Xv = (Xv + rng.normal(size=Xv.shape) * e - center) / scale
    tv = np.repeat(t[iv], 24)

    def fwd(z):
        a = np.tanh(z @ W[0] + W[1])
        o = a @ W[2] + W[3]
        return (
            a,
            o[:, :K] - logsumexp(o[:, :K], axis=1, keepdims=True),
            o[:, K : 2 * K],
            np.clip(o[:, 2 * K :], -4, 2),
        )

    def lik(o, t):
        _, lw, mu, ls = o
        return lw - ls - 0.5 * ((t[:, None] - mu) * np.exp(-ls)) ** 2

    best = np.inf
    keep = None
    b = min(256, 8 * len(it))
    for j in range(1, steps + 1):
        ix = rng.choice(it, b)
        z = (X[ix] + rng.normal(size=(b, d)) * e - center) / scale
        o = fwd(z)
        a, lw, mu, ls = o
        q = lik(o, t[ix])
        g = softmax(q, axis=1)
        r = (t[ix][:, None] - mu) * np.exp(-ls)
        go = np.c_[np.exp(lw) - g, -g * r * np.exp(-ls), g * (1 - r * r)] / b
        h = (go @ W[2].T) * (1 - a * a)
        grads = [
            z.T @ h + decay * W[0],
            h.sum(axis=0),
            a.T @ go + decay * W[2],
            go.sum(axis=0),
        ]
        rate = 0.006 * (0.1 + 0.9 * (1 - j / steps))
        for i, gr in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * gr
            s[i] = 0.999 * s[i] + 0.001 * gr * gr
            W[i] = W[i] - rate * np.sqrt(1 - 0.999**j) / (1 - 0.9**j) * m[i] / (
                np.sqrt(s[i]) + 1e-8
            )
        if j % 100 == 0:
            v = -logsumexp(lik(fwd(Xv), tv), axis=1).mean()
            if v < best:
                best = v
                keep = [w.copy() for w in W]
    W = keep
    _, lw, mu, ls = fwd((y - center) / scale)
    cdf = np.zeros((len(y), len(GRID)))
    for k in range(K):
        cdf += np.exp(lw[:, k])[:, None] * ndtr(
            (GRID[None] / YS - mu[:, k][:, None]) * np.exp(-ls[:, k])[:, None]
        )
    return cdf


def pair_net(*a, seed):
    return finish(0.5 * (mdn(*a, seed) + mdn(*a, seed + 500)))


def fit(d, obs, seed):
    """Charge shared emulator fitting time to each method that uses it."""
    # every method, every channel, one library
    rng = np.random.default_rng(seed)
    res = []
    t0 = time.process_time()
    D, S = dense(d, rng)
    shared = time.process_time() - t0
    X = d.select(cols).to_numpy()
    t = d["delta"].to_numpy()
    for name, c in channels.items():
        y = obs[:, c]
        for method in ["table", "emulator", "network", "hybrid"]:
            clk = time.process_time()
            if method == "table":
                out = enumerate_(d, y, c)
            if method == "emulator":
                out = surrogate(D, S, y, c)
            if method == "network":
                out = pair_net(X[:, c], t, y, c, seed=seed + 1)
            if method == "hybrid":
                out = pair_net(
                    D[:, c] + rng.normal(size=D[:, c].shape) * S[:, c],
                    D[:, 4] + rng.normal(size=len(D)) * S[:, 4],
                    y,
                    c,
                    seed=seed + 2,
                )
            cpu = (
                time.process_time()
                - clk
                + (shared if method in ("emulator", "hybrid") else 0)
            )
            assert cpu < 90
            p, mean, lo, hi = out
            assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)
            res.append((name, method, cpu, p, mean, lo, hi))
    return res


def blocks(n, total=4096, cap=8):
    return [(n, i) for i in range(min(cap, total // n))]


SIZES = [32, 64, 128, 256, 512, 1024, 2048]


def job(arg):
    n, i, mode = arg
    lib = pl.read_csv(P / "cont.csv").sort("id")
    obs = np.load(P / f"scarce_obs_{mode}.npy")
    return n, i, fit(lib[n * i : n * (i + 1)], obs, 1000 * n + i)


def truths(mode):
    if mode == "tune":
        # separate BDF histories, never the Particula challenge
        d = pl.read_csv(P / "cont.csv").sort("id")[3072:3328]
    else:
        from parcel import params, table

        a = table("test")
        xs = params(False)
        a = a.with_columns(
            pl.Series("contrast", [x[4] for x in xs]),
            pl.Series("profile", [x[3] for x in xs]),
        )
        b = pl.read_csv(P / "more.csv").sort("id")
        names = [
            "u",
            "r",
            "g",
            "contrast",
            "profile",
            "share",
            "cc10",
            "cc18",
            "nd",
            "control",
            "delta",
            "crit",
            "n3",
            "cc20",
        ]
        d = pl.concat(
            [a.select(names).cast({"profile": pl.Int64}), b.select(names)]
        )
    return d


def go(mode, sizes, workers=int(os.environ.get("W", 1))):
    d = truths(mode)
    obs = (
        d.select(cols).to_numpy()
        + np.random.default_rng(66120 + (mode == "tune")).normal(
            size=(len(d), 4)
        )
        * errs
    )
    np.save(P / f"scarce_obs_{mode}.npy", obs)
    full = pl.read_csv(P / "cont.csv").sort("id")
    full = full[:3072] if mode == "tune" else full
    ref = {c: enumerate_(full, obs[:, ix], ix)[0] for c, ix in channels.items()}
    jobs = [
        (*b, mode)
        for n in sizes
        for b in blocks(
            n, 3072 if mode == "tune" else 4096, 4 if mode == "tune" else 8
        )
    ]
    with get_context("spawn").Pool(workers) as pool:
        got = pool.map(job, jobs[::-1], chunksize=1)
    t = category(d["delta"].to_numpy())
    L = np.eye(3)[t]
    rows = []
    for n, i, res in got:
        for c, m, cpu, p, mean, lo, hi in res:
            x = d["delta"].to_numpy()
            o = ref[c]
            rows.append(
                pl.DataFrame(
                    dict(
                        case=np.arange(len(d)),
                        n=np.full(len(d), n),
                        block=np.full(len(d), i),
                        channel=[c] * len(d),
                        method=[m] * len(d),
                        cpu=np.full(len(d), cpu),
                        p0=p[:, 0],
                        p1=p[:, 1],
                        p2=p[:, 2],
                        mean=mean,
                        lo=lo,
                        hi=hi,
                        brier=((p - L) ** 2).sum(1),
                        hit=(p.argmax(1) == t) * 1.0,
                        flip=(abs(p.argmax(1) - t) == 2) * 1.0,
                        cover=((lo <= x) & (x <= hi)) * 1.0,
                        width=hi - lo,
                        mae=abs(mean - x),
                        supported=(o >= 0.1).sum(1),
                        miss=((o >= 0.1) & (p < 0.05)).sum(1),
                        extra=((o < 0.01) & (p >= 0.05)).sum(1),
                    )
                )
            )
    s = pl.concat(rows).sort("n", "block", "channel", "method", "case")
    s.write_parquet(P / f"scarce_{mode}.parquet")
    refs = pl.DataFrame(
        [
            dict(
                channel=c,
                brier=((p - L) ** 2).sum(1).mean(),
                hit=(p.argmax(1) == t).mean(),
            )
            for c, p in ref.items()
        ]
    )
    refs.write_csv(P / f"scarce_ref_{mode}.csv")

    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    print(refs)
    print(
        s.group_by("channel", "n", "method")
        .agg(
            pl.col("brier", "hit", "cover", "width", "mae", "cpu").mean(),
            pl.col("miss", "supported", "extra").sum(),
        )
        .sort("channel", "n", "method")
    )


def scarce(baseline=None):
    """Bootstrap case and library differences at each simulation budget."""
    s = pl.read_parquet(P / "scarce_final.parquet")
    rng = np.random.default_rng(404)
    rows = []
    ref = dict(
        pl.read_csv(P / "scarce_ref_final.csv")
        .select("channel", "brier")
        .iter_rows()
    )
    for c in channels:
        for n in sorted(s["n"].unique()):
            g = s.filter((pl.col("channel") == c) & (pl.col("n") == n)).sort(
                "method", "block", "case"
            )
            nb = g["block"].n_unique()
            nc = g["case"].n_unique()
            get = (
                lambda m, k: g.filter(pl.col("method") == m)[k]
                .to_numpy()
                .reshape(nb, nc)
            )
            conv = baseline or min(
                ["table", "emulator"], key=lambda m: get(m, "brier").mean()
            )
            for m in ("network", "hybrid"):
                d = get(m, "brier") - get(conv, "brier")
                boot = []
                for _ in range(2000):
                    boot.append(
                        d[rng.integers(nb, size=nb)]
                        .mean(0)[rng.integers(nc, size=nc)]
                        .mean()
                    )
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rate = (
                    lambda q: get(q, "miss").sum() / get(q, "supported").sum()
                )
                rows.append(
                    dict(
                        channel=c,
                        n=n,
                        libraries=nb,
                        learned=m,
                        conventional=conv,
                        brier_learned=get(m, "brier").mean(),
                        brier_conv=get(conv, "brier").mean(),
                        reference=ref[c],
                        diff=d.mean(),
                        lo=lo,
                        hi=hi,
                        miss_learned=rate(m),
                        miss_conv=rate(conv),
                        cover_learned=get(m, "cover").mean(),
                        cover_conv=get(conv, "cover").mean(),
                        win=bool(
                            hi < 0
                            and rate(m) <= rate(conv)
                            and get(m, "cover").mean() >= 0.85
                        ),
                        loss=bool(lo > 0),
                    )
                )
    d = pl.DataFrame(rows)
    if baseline:
        return d.filter(learned="network")
    d.write_csv(P / "scarce_decision.csv")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(230)
    pl.Config.set_float_precision(3)
    print(d.sort("learned", "channel", "n"))


def comparisons():
    """Keep the original comparison and score each fixed baseline separately."""
    scarce()
    pl.concat([scarce("emulator"), scarce("table")]).write_csv(P / "fixed.csv")


if __name__ == "__main__":
    go("final", SIZES)
    comparisons()
