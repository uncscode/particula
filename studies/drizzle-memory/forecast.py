"""Train on simulated spectra, then predict from noisy histories alone."""

import numpy as np
from cloud import DELAYS, diam, gen, mass, rate, scale, sweep, trajectories, v
from scipy.linalg import solve
from scipy.spatial.distance import cdist

V = np.linspace(-0.6, 1, 48)


def line(u, sd):
    """Discretize a Gaussian return on the velocity grid."""
    g = np.exp(-0.5 * ((V - u[..., None]) / sd[..., None]) ** 2)
    return g / g.sum(-1, keepdims=True)


def truth(x, s):
    """Log water, count and average mass gain per second."""
    water, n, z = s[:, -1].T
    return np.log(np.c_[water, n, (water - x[:, 3]) / 600])


def observe(x, s, r):
    """Generate five Rayleigh spectra per training or tuning case."""
    liquid, number, height, seed_water, diameter, *_ = x.T
    b = diam(liquid / number)
    sd = r.uniform(0.065, 0.19, (len(x), 1))
    u = r.normal(0, 0.045, (len(x), 5))
    noise = 1e-4 / len(V)
    base = (number * (b * 0.001) ** 6)[:, None, None] * line(
        v(b)[:, None] + u, sd
    )
    d = diam(s[:, :, 0] / s[:, :, 1])
    big = (s[:, :, 1] * (d * 0.001) ** 6)[:, :, None] * line(v(d) + u, sd)
    obs = (noise + base + big) * r.gamma(30, 1 / 30, base.shape)
    # nuisance shift available from an independent motion reference
    features = np.c_[
        np.log(obs).reshape(len(x), -1), np.log(liquid), np.log(number), sd, u
    ]
    return features, (obs, base, u, sd, noise)


def inversion(x, data):
    """Fit the initial water amplitude at each candidate diameter."""
    # Fit diameter at known background and shift. Estimate amplitude using
    # inverse observed power weighting for multiplicative speckle.
    obs, base, u, sd, noise = data
    out = []
    for j in range(0, len(x), 48):
        sl = slice(j, j + 48)
        liquid, number = x[sl, :2].T[:, :, None]
        b = diam(liquid / number)
        d0 = np.arange(52.0, 95.0, 1.0)[None, :]
        m = mass(d0) + np.zeros_like(liquid)
        times = []
        for t in range(0, 601, 15):
            if t % 150 == 0:
                times.append(diam(m))
            if t == 600:
                break
            a = m + 7.5 * rate(diam(m), b, number) * mass(b)
            m += 15 * rate(diam(a), b, number) * mass(b)
        d = np.stack(times, 2)
        shape = (d * 0.001) ** 6 / mass(d0)[:, :, None]
        templates = shape[..., None] * line(
            v(d) + u[sl, None, :], sd[sl, None, :]
        )
        background = base[sl, None] + noise
        observed = obs[sl, None]
        w = 1 / observed**2
        q = np.clip(
            (w * templates * (observed - background)).sum((2, 3))
            / (w * templates * templates).sum((2, 3)),
            0.0015,
            0.012,
        )
        for _ in range(2):
            w = 1 / (background + templates * q[:, :, None, None]) ** 2
            q = np.clip(
                (w * templates * (observed - background)).sum((2, 3))
                / (w * templates * templates).sum((2, 3)),
                0.0015,
                0.012,
            )
        p = background + templates * q[:, :, None, None]
        winner = (np.log(p) + observed / p).sum((2, 3)).argmin(1)
        idx = np.arange(len(liquid)), winner
        n = q[idx] / mass(d0[0, winner])
        water = n * m[idx]
        out.append(np.log(np.c_[water, n, (water - q[idx]) / 600]))
    return np.vstack(out)


def mlp(inputs, targets, tr, seed):
    """Fit a joint tanh regressor by Adam and return three candidate epochs."""
    r = np.random.default_rng(seed)
    w = [
        r.normal(size=(inputs.shape[1], 64)) / np.sqrt(inputs.shape[1]),
        np.zeros(64),
        r.normal(size=(64, 3)) / 8,
        np.zeros(3),
    ]
    a = [0] * 4
    v2 = [0] * 4
    k = 0
    for epoch in range(100):
        for i in np.array_split(r.permutation(tr), 16):
            k += 1
            h = np.tanh(inputs[i] @ w[0] + w[1])
            g = (h @ w[2] + w[3] - targets[i]) / len(i)
            u = g @ w[2].T * (1 - h * h)
            for j, q in enumerate(
                (inputs[i].T @ u, u.sum(0), h.T @ g, g.sum(0))
            ):
                q += 0.001 * w[j]
                a[j] = 0.9 * a[j] + 0.1 * q
                v2[j] = 0.999 * v2[j] + 0.001 * q * q
                w[j] -= (
                    0.002
                    * a[j]
                    / (1 - 0.9**k)
                    / (np.sqrt(v2[j] / (1 - 0.999**k)) + 1e-8)
                )
        if epoch in [19, 49, 99]:
            yield np.tanh(inputs @ w[0] + w[1]) @ w[2] + w[3]


def fit(raw, state, tr, va):
    """Tune both spectral estimators on the same independent cases."""
    inputs = (raw - raw[tr].mean(0)) / raw[tr].std(0)
    mu = state[tr].mean(0)
    sd = state[tr].std(0)
    targets = (state - mu) / sd
    d = cdist(inputs, inputs[tr], "sqeuclidean") / inputs.shape[1]

    def kernels():
        for width in [1, 4, 16, 64]:
            kernel = np.exp(-d / width)
            for reg in [0.0001, 0.01, 0.1]:
                yield kernel @ solve(
                    kernel[tr] + np.eye(len(tr)) * reg,
                    targets[tr],
                    assume_a="pos",
                )

    def select(ps):
        return mu + sd * min(
            ps, key=lambda p: np.mean((p[va] - targets[va]) ** 2)
        )

    return select(kernels()), select(
        np.mean(
            [list(mlp(inputs, targets, tr, k)) for k in (70, 71, 72)], axis=0
        )
    )


def variable_fit(x, data):
    """Choose the better of two efficiencies by gamma likelihood."""
    observed, background, u, sd, floor = data
    vals = []
    obj = []
    for e in [0.25, 1.0]:
        a = scale(x, e)
        t = inversion(a, data)
        water, n, g = np.exp(t.T)
        q = water - 600 * g
        if not (q.min() > 0):
            raise ValueError("Nonpositive starting water")
        a[:, 3] = q
        a[:, 4] = diam(q / n)
        # generate only the first 600 s of model spectra
        b = diam(a[:, 0] / a[:, 1])
        m = q / n
        d = []
        for k in range(40):
            if k % 10 == 0:
                d.append(diam(m))
            h = m + 7.5 * rate(diam(m), b, a[:, 1]) * mass(b)
            m += 15 * rate(diam(h), b, a[:, 1]) * mass(b)
        d = np.column_stack([*d, diam(m)])
        p = (
            floor
            + background
            + (n[:, None] * (d * 0.001) ** 6)[:, :, None] * line(v(d) + u, sd)
        )
        obj.append((np.log(p) + observed / p).sum((1, 2)))
        vals.append(t)
    win = np.argmin(obj, axis=0)
    return np.array(vals)[win, np.arange(len(x))]


def project(a, state):
    """Compare nominal and persistent rates at the same issue size."""
    water, n, g = np.exp(state.T)
    b = diam(a[:, 0] / a[:, 1])
    diameter = np.clip(diam(water / n), 50, 160)
    n = water / mass(diameter)

    def back(e):
        m = mass(diameter)
        z = np.zeros_like(m)
        for _ in range(30):
            h = m - 10 * e * rate(diam(m), b, a[:, 1]) * mass(b)
            z += 20 * v(diam(h))
            m -= 20 * e * rate(diam(h), b, a[:, 1]) * mass(b)
        return water - m * n, z

    def forecast(e):
        z = np.minimum(back(e)[1], a[:, 2] - 101)
        return sweep(a, 10, (mass(diameter), n, z, e))[1][:, -1] >= 1

    lo = np.full_like(water, 0.25)
    hi = np.ones_like(water)
    for _ in range(12):
        mid = (lo + hi) / 2
        up = back(mid)[0] < 600 * g
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    e = (lo + hi) / 2
    return forecast(1.0), forecast(e)


def projections(x, s, seed):
    """Cross-fit on whole pairs. Only tuning cases choose hyperparameters."""
    state = truth(x, s)
    raw, obs = observe(x, s, np.random.default_rng(seed))
    physical = variable_fit(x, obs)
    kernel = np.zeros_like(state)
    neural = np.zeros_like(state)
    ids = np.arange(1536)
    for fold in range(4):
        mask = (ids // 2) % 4 == fold
        t = ids[~mask]
        i = ids[mask]
        if np.intersect1d(t // 2, i // 2).size:
            raise ValueError("Paired arms crossed a fold boundary")
        k, a = fit(raw, state, t, np.arange(1536, 2048))
        kernel[i] = k[i]
        neural[i] = a[i]
    methods = [physical, kernel, neural]
    errors = np.stack(
        [abs(o[ids] - state[ids]).mean(0) / np.log(10) for o in methods]
    )
    events = [project(x[ids], o[ids]) for o in [state, *methods]]
    return np.column_stack(
        [column for pair in events for column in pair]
    ), errors


def history(inputs, training):
    """Select one kernel per target by validation Brier score."""
    n = 1536
    m = 512
    inputs = (inputs - inputs[:n].mean(0)) / inputs[:n].std(0)
    d = cdist(inputs, inputs[:n], "sqeuclidean")
    targets = training[:n]
    mu = targets.mean(0)
    best = np.full_like(mu, np.inf)
    out = np.zeros((len(inputs) - n - m, len(mu)))
    for h in [0.5, 2, 8, 32, 128]:
        kernel = np.exp(-d / h)
        for r in [0.001, 0.03, 0.5, 3.0]:
            w = solve(kernel[:n] + np.eye(n) * r, targets - mu, assume_a="pos")
            v = np.clip(mu + kernel[n : n + m] @ w, 0, 1)
            score = np.mean((v - training[n:]) ** 2, 0)
            win = score < best
            if np.any(win):
                best[win] = score[win]
                out[:, win] = np.clip(
                    mu[win] + kernel[n + m :] @ w[:, win], 0, 1
                )
    return out


def direct(a, s, yy, reset):
    """Simulate outcome labels for each recovery delay."""
    # Continuous simulator, stepwise change exactly on 10 s step.
    result = []
    water, number, z = s[:, -1].T
    for delay in DELAYS:
        if delay == 0:
            g = reset
        elif delay == 60:
            g = yy
        else:
            g = sweep(
                a,
                10,
                (
                    water / number,
                    number,
                    z,
                    lambda t, delay=delay: a[:, 7]
                    if t < 600 + 60 * delay
                    else 1.0,
                ),
            )[1]
        result.append(g[:, -1] >= 1)
    return np.array(result).T


def predictors(x, water, seed):
    """Only noisy proxies and prescribed forcing enter the history forecast."""
    liquid, number, height, seed_water, _, cue, supply, _, efficiency = x.T
    loss = (water - seed_water) / liquid
    if not (loss.min() > 0 and loss.max() < 1):
        raise ValueError("Captured fraction outside (0, 1)")
    err = np.random.default_rng(seed).normal(size=(2, len(liquid))) * 0.01
    diagnostic = np.log1p(-loss) + err[1] - err[0]
    return np.c_[
        np.log(liquid),
        np.log(number),
        np.log(height),
        cue,
        supply,
        np.arcsinh(-diagnostic / 1e-3),
        efficiency,
    ]


def predict(seed, cases, issue_water):
    """No future observations, test spectra or recovery time enter fitting."""
    a = np.vstack([gen(seed, 768), gen(seed + 1000, 256)])
    s, yy, reset = trajectories(a)
    projected, errors = projections(a, s, seed + 2000)
    x = np.vstack([a, cases])
    features = predictors(x, np.r_[s[:, -1, 0], issue_water], seed + 3000)
    direct_events = direct(a, s, yy, reset)
    targets = np.tile(direct_events[:, [-1]], (1, 8))
    targets[:1536] = projected
    p = history(
        features, np.column_stack([targets, direct_events]).astype(float)
    )
    if not (np.isfinite(p).all()):
        raise ValueError("Nonfinite forecast")
    # Last 13 columns are independent direct forecasts for specified delays.
    direct_grid = p[:, 8:]
    fixed = np.column_stack([p[:, :8], direct_grid[:, -1], direct_grid.mean(1)])
    return fixed, direct_grid, errors
