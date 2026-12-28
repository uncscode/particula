"""Generate both CUDA response libraries and estimate posterior correlations."""

import argparse

import numpy as np
import polars as pl
from parcel import P, base, grid, hi, lo, modes, parcel, save
from scipy.special import logsumexp, ndtr, softmax
from scipy.stats import multivariate_t, qmc

edges = np.geomspace(2, 36, 21)


def measure(i, x, device, b=128):
    """Apply lognormal broadening to counts above 2 µm wet diameter."""
    d, n, k = grid(i, x, b)
    a, y = parcel(d, n, k, device=device)
    D = y.wet_radius[-1] * 2e6
    m = D > 2
    channels = (
        np.diff(ndtr(np.log(edges[:, None] / D[m]) / 0.08), axis=0)
        @ n[m]
        / y.volume[-1]
    )
    return channels, a


NAMES = ["N", "radius", "gsd", "fraction"]


def load(i):
    a = pl.read_csv(P / f"direct{i}.csv")
    f = P / f"adapt{i}.csv"
    b = pl.read_csv(f) if f.exists() else None
    q = lambda d: (
        (d.select(NAMES).to_numpy() - lo[i]) / (hi[i] - lo[i]),
        d.select([f"c{l}" for l in range(20)]).to_numpy(),
    )
    z, v = q(a)
    rnd = np.zeros(len(z), int)
    if b is not None:
        z2, v2 = q(b)
        z = np.r_[z, z2]
        v = np.r_[v, v2]
        rnd = np.r_[rnd, b["round"].to_numpy()]
    return z, v, rnd


def observations(i):
    # Leave the first target unperturbed, then draw seven noisy spectra.
    target = np.load(P / f"bank{i}_3.npz")["x"][0, 7:]
    keep = target > target.max() * 0.02
    rng = np.random.default_rng(7300 + i)
    return keep, [
        target[keep] * (1 + 0.1 * rng.normal(size=keep.sum()) * (k > 0))
        for k in range(8)
    ]


def logq(z, rnd, props):
    # balance heuristic. Uniform bounded prior and first Sobol design have density one.
    n = np.bincount(rnd, minlength=len(props) + 1)
    terms = [np.full(len(z), np.log(n[0]))]
    for k, (m, C) in enumerate(props):
        if n[k + 1]:
            terms.append(
                np.log(n[k + 1]) + multivariate_t(m, C, df=5).logpdf(z)
            )
    return logsumexp(terms, axis=0) - np.log(n.sum())


def weights(i, z, v, rnd, props, temper=1.0):
    keep, obs = observations(i)
    base = logq(z, rnd, props)
    return [
        softmax(
            -0.5 * temper * (((v[:, keep] - o) / (0.1 * o)) ** 2).sum(1) - base
        )
        for o in obs
    ]


def main(i, rounds=3, m=320):
    pf = P / f"adapt{i}.npz"
    props = []
    if pf.exists():
        s = np.load(pf)
        props = [(s["m"][k], s["C"][k]) for k in range(len(s["m"]))]
    for k in range(rounds):
        z, v, rnd = load(i)
        if len(props) <= k:
            W = np.mean(
                weights(i, z, v, rnd, props, 0.35 if k == 0 else 0.8), axis=0
            )
            mu = W @ z
            C = ((z - mu).T * W) @ (z - mu) * 1.3 + 1e-5 * np.eye(4)
            props.append((mu, C))
            np.savez(pf, m=[p[0] for p in props], C=[p[1] for p in props])
        have = (rnd == k + 1).sum()
        rng = np.random.default_rng(9100 + 10 * i + k)
        x = multivariate_t(*props[k], df=5).rvs(4 * m * 4, random_state=rng)
        # rejection to the bounded prior changes only a constant within each round
        inside = ((x > 0) & (x < 1)).all(axis=1)
        x = x[inside][:m]
        print(modes[i], "round", k, "inside", inside.mean(), flush=True)

        for j in range(have, len(x)):
            vv, a = measure(i, lo[i] + x[j] * (hi[i] - lo[i]), "cuda:0")
            save(
                P / f"adapt{i}.csv",
                dict(
                    round=k + 1,
                    **dict(zip(NAMES, lo[i] + x[j] * (hi[i] - lo[i]))),
                    **a,
                    **{f"c{l}": c for l, c in enumerate(vv)},
                ),
            )


def simulate(i):
    """Recompute the reference spectrum and all CUDA proposals."""
    target = measure(
        i,
        lo[i] + ((base[i] - lo[i]) / (hi[i] - lo[i])) * (hi[i] - lo[i]),
        "cuda:0",
    )[0]
    np.savez(P / f"bank{i}_3.npz", x=[np.r_[np.zeros(7), target]])
    for j, u in enumerate(
        qmc.Sobol(4, scramble=True, seed=2012 + i).random_base2(11)
    ):
        x = lo[i] + u * (hi[i] - lo[i])
        v, a = measure(i, x, "cuda:0")
        save(
            P / f"direct{i}.csv",
            dict(
                id=j,
                **dict(zip(NAMES, x)),
                **a,
                **{f"c{l}": z for l, z in enumerate(v)},
            ),
        )
    main(i)


def local(i, z, v, keep, t):
    # residual of a local quadratic response, relative to each target channel
    mu = weights(i, z, v, RND, [(m, C) for m, C in PROPS], 0.3)
    w = np.mean(mu, axis=0)
    c = w @ z
    s = np.sqrt(w @ (z - c) ** 2) + 1e-9
    near = np.argsort((((z - c) / s) ** 2).sum(1))[:250]
    x = ((z - c) / s)[near]
    y = v[near][:, keep] / t[keep]
    p, q = np.triu_indices(4)
    H = np.c_[np.ones(len(x)), x, x[:, p] * x[:, q]]
    r = y - H @ np.linalg.lstsq(H, y, rcond=None)[0]
    return r.std(0) * np.sqrt(len(x) / (len(x) - 15))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--simulate", action="store_true")
rows = []
rebuild = parser.parse_args().simulate
for i in (3, 1):
    if rebuild:
        if any(P.glob(f"direct{i}.csv")) or any(P.glob(f"adapt{i}.*")):
            raise FileExistsError("Use an empty directory")
        simulate(i)
    z, v, RND = load(i)
    s = (
        np.load(P / f"adapt{i}.npz")
        if (P / f"adapt{i}.npz").exists()
        else dict(m=[], C=[])
    )
    PROPS = list(zip(s["m"], s["C"]))[: RND.max()]
    t = np.load(P / f"bank{i}_3.npz")["x"][0, 7:]
    keep, obs = observations(i)
    e = local(i, z, v, keep, t)
    print(modes[i], "relative numerical sd", e.round(3))
    n = np.bincount(RND)
    acc = [
        ((d := multivariate_t(*q, df=5).rvs(200000, random_state=1)) > 0)
        .all(1)
        .__and__((d < 1).all(1))
        .mean()
        for q in PROPS
    ]
    log_density = logsumexp(
        [np.full(len(z), np.log(n[0]))]
        + [
            np.log(n[k + 1])
            - np.log(acc[k])
            + multivariate_t(*PROPS[k], df=5).logpdf(z)
            for k in range(len(PROPS))
        ],
        axis=0,
    )
    X = lo[i] + z * (hi[i] - lo[i])
    half = np.random.default_rng(3).permutation(len(z)) % 2
    for name, extra, use in [
        ("as specified", 0 * e, e > -1),
        ("numerical error added", e, e > -1),
        ("rough channels removed", 0 * e, e < 0.05),
    ]:
        for rep, o in enumerate(obs):
            L = (
                -0.5
                * (
                    (
                        (v[:, keep] - o) ** 2
                        / ((0.1 * o) ** 2 + (extra * t[keep]) ** 2)
                    )[:, use]
                ).sum(1)
                - log_density
            )

            def f(ix):
                w = softmax(L[ix])
                m = w @ z[ix]
                C = ((z[ix] - m).T * w) @ (z[ix] - m)
                return (
                    C[0, 3] / np.sqrt(C[0, 0] * C[3, 3]),
                    1 / (w @ w),
                    w @ X[ix],
                )

            r, ess, m = f(np.arange(len(z)))
            rows.append(
                dict(
                    env=modes[i],
                    likelihood=name,
                    rep=rep,
                    channels=int(use.sum()),
                    ess=ess,
                    rho=r,
                    half_a=f(half == 0)[0],
                    half_b=f(half == 1)[0],
                    N=m[0],
                    fraction=m[3],
                )
            )

pl.DataFrame(rows).write_csv(P / "rough.csv")
