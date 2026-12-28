"""Repeat the CPU checks against saved Graciosa estimates."""

from itertools import product

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar, nnls
from scipy.stats import t as student
from transfer import C, bins, capacity, discretize, frac, ppt_ng, relay, table

V = 11.5
air = 13.5
sweep = 3.0
b = sweep / air
kmax = 1.8 / V


def concentration(t, k, c=C):
    a = c * V * k * (np.exp(-k * t) - np.exp(-b * t)) / (b - k)
    return a * 500 / air / ppt_ng


def envelope(x):
    ans = minimize_scalar(
        lambda k: -concentration(x, k).mean(),
        bounds=(0, kmax),
        method="bounded",
        options={"xatol": 1e-13},
    )
    k = max([ans.x, kmax], key=lambda k: concentration(x, k).mean())
    return concentration(x, k).mean(), k


def bound(y, x):
    latest = brentq(lambda t: envelope(x + t)[0] - y, 10.0, 900.0)
    return latest, envelope(x + latest)[1]


def fitbasis(x, y, mode, tau):
    air = 270.0
    e = np.exp(-x / air)
    # wall impulse, arbitrary initial gas and wall inventory. Observable gas only.
    # A continuing floor enters independently of decaying initial gas
    resp = (
        x * e / air
        if tau == air
        else tau / (tau - air) * (np.exp(-x / tau) - e)
    )
    mat = {
        "wash": e[:, None],
        "floor": np.c_[e, 1 - e],
        "wall": np.c_[e, resp],
        "fixed": np.ones_like(e)[:, None],
    }[mode]
    coeff, r = nnls(mat[:-3], y[:-3])
    return mat @ coeff, r


def absorb(Fo):
    if Fo < 0.005:
        return 6 * np.sqrt(Fo / np.pi) - 3 * Fo
    n = np.arange(1, 64)
    return 1 - 6 / np.pi**2 * np.sum(np.exp(-Fo * (n * np.pi) ** 2) / n**2)


def response(ka, kd, storage, off, fill=3600, lag=120.0):
    # mass units for a constant unit input per second, response in fraction
    # [upstream reservoir, head, reversible sink, vented, detector, source rate]
    a = np.zeros((6, 6))
    a[0 if storage else 1, -1] = 1
    if storage:
        a[0, 0] = -1 / storage
        a[1, 0] = 1 / storage
    a[1, 1] = -1 / 270 - ka
    a[1, 2] = kd
    a[2, 1] = ka
    a[2, 2] = -kd
    a[3, 1] = 1 / 270
    a[4, 1] = 1 / (270 * lag)
    a[4, 4] = -1 / lag
    y = expm(a * fill)[:, -1]
    y[-1] = 0.0
    z = expm(a * off) @ y
    assert np.allclose([y[:4].sum(), z[:4].sum()], fill) and np.all(z >= -1e-8)
    return np.array([y[4], z[4], y[2] / fill, z[2] / fill])


def cascade(durations, seconds=3600):
    times = np.array(durations)
    n = len(times)
    # States are normalized concentration, with a unit forcing in last coordinate
    a = np.zeros((n + 1, n + 1))
    for i, s in enumerate(times):
        a[i, i] = -1 / s
        a[i, i - 1 if i else n] = 1 / s
    u = expm(a * seconds)[:, -1]
    u[-1] = 0
    return np.array([u[n - 1], (expm(a * 900) @ u)[n - 1]])


def loading(days, checks):
    """Cross the endpoints of the loading and background assumptions."""
    ions = {}
    for date, sample, *values in table("ions.csv", True).iter_rows():
        ions.setdefault(date, []).append(
            sum(float(x) for x in values if x != "n.a.") / 1000
        )
    ratios = []
    estimates = []
    for row in table("flanks.csv", True).iter_rows(named=True):
        if row["window"] != 60:
            continue
        salinity = ions.get(row["day"].strftime("%d/%m/%Y"), [])
        ratios.extend(
            row["tank_ppt"] * ppt_ng * s / (888e-6 * C) for s in salinity
        )
        for sal, kap, rho, water, scale, gas, vol in product(
            salinity or [35.0, 38.0],
            [1.0, 1.3],
            [2000, 2160],
            [102, 108],
            [22.0, 41.0],
            [row["low"], row["high"]],
            [3.0, 6.0],
        ):
            salt = water / (9 * kap) * rho / 1000 * scale
            estimates.append(gas * 0.006 * ppt_ng / (salt / sal * vol * 0.001))
    np.testing.assert_allclose(ratios, checks["same_date_ratio"])
    np.testing.assert_allclose(
        [min(estimates), max(estimates)], checks["bound_mg_L"]
    )
    draw = np.random.default_rng(281226).choice(days, (100000, 7)).mean(1)
    print(
        "Gas demand, central 95% (ng/min)",
        np.percentile(draw, [2.5, 97.5]) * ppt_ng * 0.006,
    )
    print("Loading extremes (mg/L)", min(estimates), max(estimates))
    spectrum = table("spectrum.csv", True)
    d, n = spectrum["d_um"].to_numpy(), spectrum["dNdlog10"].to_numpy()
    for sign in [-1, 0, 1]:
        diameter = d * 10 ** (sign * 2 / 536)
        volume = bins(diameter, n + sign * 5) * np.pi / 6 * diameter**3
        print("Water at 90% RH, full bins (µg/m³)", volume.sum() * 9.9)
        if sign == 0:
            volume[[0, -1]] *= 0.5
            print("Half endpoints", volume.sum() * 9.9)
    print("Gas fractions", frac(4100, 5.0), frac(370, 5.0))
    print("Evaporation budget (mL/min)", capacity(293.25, 3.0) * 0.9)
    d, q = discretize(240)
    np.testing.assert_allclose(
        [relay(d, q, delay)["total_ppt"] for delay in (270.0, 1e10)],
        checks["relay_ppt"],
    )
    required = (
        202.00922241
        * ppt_ng
        * 0.006
        / C
        * 1000
        / absorb(1e-9 * 0.25 / (50e-6) ** 2)
    )
    np.testing.assert_allclose(
        [required, required * (1 + 10 ** (2 - 0.54))], checks["surface_mL_min"]
    )


def predict(bursts):
    """Use only early readings on other days to choose each decay time."""

    def fit(y, mode, tau):
        return fitbasis(np.arange(len(y)) * 10.0, y, mode, tau)

    grid = [
        30.0,
        60.0,
        120.0,
        270.0,
        540.0,
        900.0,
        1800.0,
        3600.0,
        7200.0,
        14400.0,
    ]
    scores = np.array(
        [[fit(y, "wall", tau)[1] ** 2 for tau in grid] for y in bursts]
    )
    windows = table("windows.csv")
    for mode in ("wash", "floor", "fixed", "wall"):
        errors = []
        for i, y in enumerate(bursts):
            tau = (
                grid[np.argmin(np.delete(scores, i, axis=0).sum(axis=0))]
                if mode == "wall"
                else 270.0
            )
            pred = fit(y, mode, tau)[0][-3:].mean()
            row = windows.filter(
                (windows["day"] == i) & (windows["mode"] == mode)
            ).row(0, named=True)
            np.testing.assert_allclose(
                [tau, pred, y[-3:].mean()],
                [row["tau_s"], row["predicted_ppt"], row["observed_ppt"]],
            )
            errors.append(abs(pred - y[-3:].mean()))
        print(
            mode,
            "mean and largest absolute error (ppt)",
            np.mean(errors),
            max(errors),
        )
    for tau in (14400.0, 86400.0):
        masses = []
        for y in bursts:
            x = np.arange(len(y)) * 10.0
            e = np.exp(-x / 270.0)
            basis = tau / (tau - 270.0) * (np.exp(-x / tau) - e)
            amplitude = np.linalg.lstsq(
                np.c_[e, basis], fit(y, "wall", tau)[0], rcond=None
            )[0][1]
            masses.append(amplitude * ppt_ng * 0.006 * tau / 60)
        store = table("storage.csv")
        np.testing.assert_allclose(
            masses, store.filter(store["tau"] == tau)["mass_ng"]
        )
    mean = np.concatenate(bursts).mean()
    print("Latest bath age (min)", bound(mean, np.array([0.0]))[0])
    for minute, maximum, rate, minimum in table("bath.csv").iter_rows():
        z, k = envelope(np.array([minute]))
        np.testing.assert_allclose(
            [z, k, C * mean / z], [maximum, rate, minimum]
        )


def label(days, checks):
    """Calculate paired t intervals with four independent endpoint errors."""
    n = 24
    critical = student.ppf(0.975, n - 1)

    def experiment(seed):
        rng = np.random.default_rng(seed)
        amp = rng.choice(days, (20000, n)) * 0.035
        noise = rng.normal(0, 5, size=(4, 20000, n))

        def test(x, r, fixed=False):
            ratio = (
                r[1] / r[0]
                if fixed
                else (100 * r[1] + noise[3]) / (100 * r[0] + noise[2])
            )
            sig = x[1] * amp + noise[1] - ratio * (x[0] * amp + noise[0])
            lower = sig.mean(1) - critical * sig.std(1, ddof=1) / np.sqrt(n)
            return (lower > 0).mean()

        return amp.mean(), test

    amplitude, test = experiment(107)
    for ka, extra, gas, signal, power in table("label.csv").iter_rows():
        x = response(ka, 1 / 2105, extra, 900)
        r = response(ka if gas == "acid" else 0.0, 1 / 2105, 0.0, 900)
        predicted = amplitude * (x[1] - x[0] * r[1] / r[0])
        detected = test(x, r)
        print(
            "Label delay (s), excess (ppt), detection fraction",
            extra,
            predicted,
            detected,
        )
        np.testing.assert_allclose(
            [predicted, detected], [signal, power], atol=1e-10
        )
    _, test = experiment(410)
    slow = cascade([270, 900])
    np.testing.assert_allclose(
        [test(slow, cascade([270, 120]), True), test(slow, slow)],
        checks["detector_false_positive"],
    )
    _, test = experiment(178)
    slow = cascade([540, 120])
    np.testing.assert_allclose(
        [test(slow, cascade([120])), test(slow, slow)],
        checks["port_false_positive"],
    )


if __name__ == "__main__":
    tank = table("tank.csv", True).sort("datetime")
    bursts = [
        g["TFA"].to_numpy()
        for g in tank.with_columns(day=tank["datetime"].dt.date()).partition_by(
            "day"
        )
    ]
    days = np.array([x.mean() for x in bursts])
    checks = table("checks.json")
    loading(days, checks)
    predict(bursts)
    label(days, checks)
