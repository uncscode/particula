# %% Reverse-mode inverse experiment for the Hyytiälä ground flux
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from study import altitude, cases, cpu_one, events, quantiles, write_rows  # noqa: E402

F = wp.float64
FAMILIES = (
    "constant",
    "routing",
    "source",
    "arrival",
    "flex_source",
    "flex_arrival",
    "flex_routing",
)
ROUTES = (0.5, 1.0, 1.5)
HOLD = (30, 70, 100, 130)
SIZE = np.array([0.00055, 0.00085])


@wp.func
def sigmoid(z: F):
    return wp.float64(1.0) / (wp.float64(1.0) + wp.exp(-z))


@wp.func
def gate(t: F, p: wp.array(dtype=F)):
    left = wp.float64(100.0) * p[2]
    right = left + wp.float64(8.0) + wp.float64(100.0) * p[3]
    rise = wp.float64(1.0) + wp.float64(14.0) * p[4]
    fall = wp.float64(1.0) + wp.float64(14.0) * p[5]
    return sigmoid((t - left) / rise) * sigmoid((right - t) / fall)


@wp.kernel
def prediction(
    p: wp.array(dtype=F),
    ops: wp.array3d(dtype=F),
    src: wp.array(dtype=F),
    arrival: wp.array(dtype=F),
    mode: int,
    out: wp.array(dtype=F),
):
    a, s = wp.tid()
    amp = wp.float64(35.0) * p[0]
    val = ops[1, a, s]
    if mode == 1:
        g = gate(src[s], p)
        mix = (wp.float64(1.0) - g) * p[6] + g * p[7]
        val = (wp.float64(1.0) - mix) * ops[0, a, s] + mix * ops[2, a, s]
    elif mode == 2:
        amp += wp.float64(55.0) * p[1] * gate(src[s], p)
    elif mode == 3:
        amp += wp.float64(55.0) * p[1] * gate(arrival[a], p)
    elif mode == 4:
        cell = wp.min(int(src[s] / wp.float64(10.0)), 14)
        u = src[s] / wp.float64(10.0) - wp.float64(cell)
        amp = wp.float64(55.0) * ((wp.float64(1.0) - u) * p[cell] + u * p[cell + 1])
    elif mode == 5:
        at = wp.min(arrival[a], wp.float64(150.0))
        cell = wp.min(int(at / wp.float64(10.0)), 14)
        u = at / wp.float64(10.0) - wp.float64(cell)
        amp = wp.float64(55.0) * ((wp.float64(1.0) - u) * p[cell] + u * p[cell + 1])
    elif mode == 6:
        cell = wp.min(int(src[s] / wp.float64(10.0)), 14)
        u = src[s] / wp.float64(10.0) - wp.float64(cell)
        mix = (wp.float64(1.0) - u) * p[cell] + u * p[cell + 1]
        amp = wp.float64(35.0) * p[16]
        val = (wp.float64(1.0) - mix) * ops[0, a, s] + mix * ops[2, a, s]
    wp.atomic_add(out, a, val * amp)


@wp.kernel
def objective(
    pred: wp.array(dtype=F),
    obs: wp.array(dtype=F),
    use: wp.array(dtype=F),
    loss: wp.array(dtype=F),
):
    a = wp.tid()
    e = (pred[a] - obs[a]) / wp.float64(1000.0)
    wp.atomic_add(loss, 0, use[a] * e * e)


@wp.kernel
def curvature(p: wp.array(dtype=F), loss: wp.array(dtype=F)):
    i = wp.tid()
    second = p[i] - wp.float64(2.0) * p[i + 1] + p[i + 2]
    wp.atomic_add(loss, 0, wp.float64(55.0) / wp.float64(1000.0) * second * second)


def gate_np(t, p):
    onset = 100 * p[2]
    end = onset + 8 + 100 * p[3]
    return expit((t - onset) / (1 + 14 * p[4])) * expit((end - t) / (1 + 14 * p[5]))


def design(split, dt=1.0, nq=64, depth=1.0, routefactor=1.0):
    ev = events()
    t, k, v, f, d = ev
    pop = k == 1
    train = (t >= 20) & (t < 160) & pop
    hold = () if split == "all" else HOLD if split == "blocked" else HOLD + (80,)
    for b in hold:
        train &= ~((t >= b) & (t < b + 10))
    c = cases(True)[-1].copy()
    c["depth"] = depth
    source, _ = cpu_one(c, ev)
    ok = (k == 0) & np.isfinite(source)
    tau = np.arange(dt / 2, 150, dt)
    supply = np.bincount(
        (source[ok] / dt).astype(int), weights=f[ok] / 2, minlength=len(tau)
    )
    h = altitude("central_m", tau) * depth
    # Columns are 1 source interval, rows 1 arrival minute. Conserve the
    # unit-yield mass of counts across all represented times including tails.
    obs = np.zeros((3, 209))
    groups = np.searchsorted(SIZE, d)
    op = np.zeros((3, 3, 209, len(tau)))
    tail = np.zeros((3, len(tau)))
    for g in range(3):
        hit = pop & (groups == g)
        obs[g] = np.bincount(t[hit].astype(int), weights=f[hit], minlength=209)
        selected = train & (groups == g)
        prop = f[selected].sum() / f[train].sum()
        vs = quantiles(v[selected], f[selected], (np.arange(nq) + 0.5) / nq)
        for r, ratio in enumerate(ROUTES):
            a = tau[:, None] + h[:, None] / (60 * vs) * ratio * routefactor
            ix = np.floor(a).astype(int)
            mass = np.broadcast_to(supply[:, None] * prop / nq, a.shape)
            inside = ix < 209
            rows = np.broadcast_to(np.arange(len(tau))[:, None], a.shape)
            np.add.at(op[r, g], (ix[inside], rows[inside]), mass[inside])
            tail[r] += np.where(inside, 0.0, mass).sum(1)
    np.testing.assert_allclose(
        op.sum((1, 2)) + tail,
        np.broadcast_to(supply, tail.shape),
        rtol=2e-12,
        atol=1e-10,
    )
    return tau, supply, op, obs, hold


def predict_numpy(family, p, tau, op):
    t = np.arange(209) + 0.5
    beta = 35 * p[0]
    if family == "routing":
        g = gate_np(tau, p)
        mix = p[6] * (1 - g) + p[7] * g
        return beta * ((op[0] * (1 - mix) + op[2] * mix).sum(-1))
    if family == "flex_arrival":
        return np.interp(t, np.arange(16) * 10, 55 * p) * op[1].sum(-1)
    if family == "flex_routing":
        mix = np.interp(tau, np.arange(16) * 10, p[:16])
        return 35 * p[16] * (op[0] * (1 - mix) + op[2] * mix).sum(-1)
    if family == "flex_source":
        return op[1] @ np.interp(tau, np.arange(16) * 10, 55 * p)
    if family == "source":
        return op[1] @ (beta + 55 * p[1] * gate_np(tau, p))
    pred = beta * op[1].sum(-1)
    if family == "arrival":
        pred += 55 * p[1] * gate_np(t, p) * op[1].sum(-1)
    return pred


def masked(hold):
    starts = np.arange(0, 205, 5)
    use = (starts >= 20) & (starts < 160)
    test = np.zeros(len(starts), bool)
    for b in hold:
        test |= (starts >= b) & (starts < b + 10)
    return starts, use & ~test, test


class Fit:
    def __init__(self, tau, ops, obs, train, family):
        self.family = family
        self.mode = FAMILIES.index(family)
        self.tau = tau
        self.mat = ops
        self.y = obs
        self.train = train

        def a(x):
            return wp.array(np.ascontiguousarray(x), dtype=F, device="cuda:0")

        self.src = a(tau)
        self.t = a(np.arange(209) + 0.5)
        self.ops = a(ops)
        self.ygpu = a(obs[:205].reshape(-1, 5).mean(1))
        self.mask = a(train / train.sum())

    def fun(self, p):
        dev = "cuda:0"
        pg = wp.array(p, dtype=F, device=dev, requires_grad=True)
        pred = wp.zeros(209, dtype=F, device=dev, requires_grad=True)
        bins = wp.zeros(41, dtype=F, device=dev, requires_grad=True)
        loss = wp.zeros(1, dtype=F, device=dev, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(
                prediction,
                dim=(209, len(self.tau)),
                inputs=[pg, self.ops, self.src, self.t, self.mode, pred],
                device=dev,
            )
            wp.launch(pool, dim=41, inputs=[pred, bins], device=dev)
            wp.launch(
                objective, dim=41, inputs=[bins, self.ygpu, self.mask, loss], device=dev
            )
            if self.mode >= 4:
                wp.launch(curvature, dim=14, inputs=[pg, loss], device=dev)
        tape.backward(loss)
        return loss.numpy()[0], pg.grad.numpy()

    def value(self, p):
        y = predict_numpy(self.family, p, self.tau, self.mat)
        err = (y[:205] - self.y[:205]).reshape(-1, 5).mean(1)[self.train] / 1000
        return np.mean(err**2) + (
            0.055 * np.sum(np.diff(p[:16], 2) ** 2) if self.mode >= 4 else 0
        )


@wp.kernel
def pool(pred: wp.array(dtype=F), bins: wp.array(dtype=F)):
    a = wp.tid()
    acc = wp.float64(0.0)
    for j in range(5):
        acc += pred[5 * a + j]
    bins[a] = acc / wp.float64(5.0)


def initials(family, seed):
    rng = np.random.default_rng(seed)
    if family.startswith("flex_"):
        return rng.uniform(0.05, 0.25, 17 if family == "flex_routing" else 16)
    p = np.array([0.10, 0.30, 0.42, 0.45, 0.35, 0.35, 0.15, 0.8])
    if seed > 0:
        p = rng.uniform(0.07, 0.9, len(p))
    return p


def dofit(family, data, split, setting, nstarts, check):
    tau, supply, op, obs, hold = data
    starts, train, test = masked(hold)
    fun = Fit(tau, op.sum(1), obs.sum(0), train, family)
    best = None
    runs = []
    if check:
        sample = initials(family, 0)
        val, grad = fun.fun(sample)
        eye = np.eye(len(sample)) * 1e-5
        fd = np.array(
            [(fun.value(sample + e) - fun.value(sample - e)) / 2e-5 for e in eye]
        )
        np.testing.assert_allclose(val, fun.value(sample), rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(grad, fd, rtol=2e-5, atol=2e-6)
    for seed in range(
        nstarts if family not in ("constant", "flex_source", "flex_arrival") else 1
    ):
        res = minimize(
            fun.fun,
            initials(family, seed),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, 1)] * len(initials(family, seed)),
            options=dict(maxiter=240, ftol=1e-12, gtol=1e-7, maxls=35),
        )
        runs.append(
            dict(
                seed=seed,
                objective=res.fun,
                success=bool(res.success),
                iterations=int(res.nit),
                reason=str(res.message),
            )
        )
        if best is None or best.fun > res.fun:
            best = res
    p = best.x
    pred = predict_numpy(family, p, tau, op)
    y = obs[:, :205].reshape(3, -1, 5).mean(2)
    yh = pred[:, :205].reshape(3, -1, 5).mean(2)
    key = dict(setting=setting, split=split, model=family)
    history = [
        dict(
            **key,
            start=int(b),
            held=int(test[a]),
            used=int(train[a]),
            observed=y[:, a].sum(),
            predicted=yh[:, a].sum(),
            **{f"obs_size{g}": y[g, a] for g in range(3)},
            **{f"pred_size{g}": yh[g, a] for g in range(3)},
        )
        for a, b in enumerate(starts)
    ]
    delta = (yh - y).sum(0)
    valid = train | test
    peak = np.argmax(np.where(valid, yh.sum(0), -np.inf))
    meas = np.argmax(np.where(valid, y.sum(0), -np.inf))
    late = (starts >= 130) & (starts < 140)
    score = dict(
        **key,
        train_rmse=np.sqrt(np.mean(delta[train] ** 2)),
        held_rmse=np.sqrt(np.mean(delta[test] ** 2)) if test.any() else "",
        peak_start=int(starts[peak]),
        peak_flux=yh[:, peak].sum(),
        obs_peak_start=int(starts[meas]),
        obs_peak_flux=y[:, meas].sum(),
        late_flux=yh[:, late].sum(0).mean(),
        obs_late_flux=y[:, late].sum(0).mean(),
        converged=int(best.success),
    )
    pars = dict(
        **key,
        base=(
            35 * p[16]
            if family == "flex_routing"
            else ("" if family.startswith("flex_") else 35 * p[0])
        ),
        added=55 * p[1] if family in ("source", "arrival") else "",
        start=100 * p[2] if family in ("source", "arrival", "routing") else "",
        end=100 * p[2] + 8 + 100 * p[3]
        if family in ("source", "arrival", "routing")
        else "",
        rise=1 + 14 * p[4] if family in ("source", "arrival", "routing") else "",
        fall=1 + 14 * p[5] if family in ("source", "arrival", "routing") else "",
        slow_out=p[6] if family == "routing" else "",
        slow_in=p[7] if family == "routing" else "",
        parameters=json.dumps(p.tolist()),
    )
    return score, pars, history, [dict(**key, **r) for r in runs]


def run(dest, pilot=False):
    wp.init()
    assert wp.get_device("cuda:0").is_cuda
    t0 = perf_counter()
    scores = []
    parameters = []
    hist = []
    runs = []
    settings = [("central", 1.0, 64, 1.0, 1.0)]
    if not pilot:
        settings += [
            ("refined", 0.5, 128, 1.0, 1.0),
            ("half_depth", 1.0, 64, 0.5, 1.0),
            ("slow", 1.0, 64, 1.0, 1.4),
        ]
    for label, dt, nq, depth, stretch in settings:
        for split in (
            ["blocked"]
            if pilot
            else (["blocked", "peak_gap", "all"] if label == "central" else ["blocked"])
        ):
            data = design(split, dt, nq, depth, stretch)
            for family in FAMILIES:
                s, p, h, r = dofit(
                    family,
                    data,
                    split,
                    label,
                    1 if pilot else 5,
                    label == "central" and split == "blocked",
                )
                scores.append(s)
                parameters.append(p)
                hist.extend(h)
                runs.extend(r)
    dest.mkdir(exist_ok=True, parents=True)
    for f, rr in [
        ("scores", scores),
        ("parameters", parameters),
        ("flux", hist),
        ("optimizations", runs),
    ]:
        write_rows(dest / (f + ".csv"), rr)
    (dest / "run.json").write_text(
        json.dumps(
            dict(
                device=wp.get_device("cuda:0").name,
                warp=wp.__version__,
                fitted_models=len(scores),
                optimizer_runs=len(runs),
                finite_difference_checked=list(FAMILIES),
                elapsed_seconds=perf_counter() - t0,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--dest", type=Path, default=HERE)
    arg = p.parse_args()
    run(arg.dest, arg.pilot)
