"""Profile the graphitic-to-aromatic area ratio with a separate peak fit.

Sharpe supplement Note 2 and Table S3 specify the peak family but not
all adjustable parameters. These explicit bounds are study choices.
The purpose is to test what the archived scans and total curves resolve.
"""

import numpy as np
import polars as pl
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, nnls
from scipy.special import erf
from spectra import area, normalized, read_panels

# Column 7 is the continuum. Thickness is inferred from the 320 eV jump.
CENTRES = np.array(
    [
        285.4,
        286.7,
        287.5,
        288.3,
        288.5,
        289.5,
        290.0,
        290.4,
        292.0,
        297.1,
        299.7,
        301.0,
        307.0,
    ]
)
WIDTHS = np.array(
    [1.5, 1.3, 1.2, 1.0, 1.0, 1.5, 3.0, 1.4, 3.2, 0.65, 0.65, 7.0, 6.0]
)
LO = np.array(
    [0.6, 0.5, 0.5, 0.4, 0.4, 0.5, 1.0, 0.4, 1.0, 0.25, 0.25, 3.0, 1.5]
)
HI = np.array(
    [2.8, 2.5, 2.5, 2.0, 2.0, 3.0, 7.0, 3.0, 6.0, 1.8, 1.8, 14.0, 10.0]
)
DELTA = np.array(
    [0.55, 0.4, 0.4, 0.3, 0.3, 0.4, 0.7, 0.4, 1.0, 0.35, 0.35, 1.5, 1.5]
)
RATIOS = (None, 0.0, 0.20, 0.45, 0.8)


def basis(e, p, w, d):
    """Return shape and partial derivatives at the requested energies."""
    u = (e[:, None] - p) / w
    k = 2 * np.sqrt(np.log(2))
    g = np.exp(-((k * u) ** 2))
    dp = 2 * k**2 * u * g / w
    dw = dp * u
    excess = e - p[6] - w[6]
    tail = np.maximum(excess, 0.0)
    decay = np.exp(-d * tail)
    sig = 0.5 * (1 + erf(k * u[:, 6])) * decay
    rise = k * g[:, 6] * decay / (np.sqrt(np.pi) * w[6])
    dp[:, 6] = -rise + d * sig * (excess > 0)
    dw[:, 6] = -rise * u[:, 6] + d * sig * (excess > 0)
    g[:, 6] = sig
    return g, dp, dw, -tail * sig


def evaluate(e, z, ratio):
    """Use h13 = ratio * h1 * width1 / width13 to constrain Gaussian area."""
    h, p, w, d = z[:13].copy(), z[13:26], z[26:39], z[-1]
    g, dp, dw, dd = basis(e, p, w, d)
    if ratio is not None:
        fac = ratio * w[0] / w[12]
        h[12] = h[0] * fac
    values = g @ h
    jac = np.column_stack((g, dp * h, dw * h, dd * h[6]))
    if ratio is not None:
        jac[:, 0] += g[:, 12] * fac
        jac[:, 12] = 0.0
        jac[:, 26] += g[:, 12] * h[12] / w[0]
        jac[:, 38] -= g[:, 12] * h[12] / w[12]
    return values, jac


def fit(e, y, ratio, seed, start=None, constraint="base"):
    """Bounded heights, widths (FWHM), centres and positive tail decay."""
    w = WIDTHS.copy()
    p = CENTRES.copy()
    d = 0.006
    if seed:
        w[[6, 11, 12]] = [4.8, 10.0, 4.0]
        p[[0, 11, 12]] = [285.15, 300.0, 306.5]
        d = 0.013
    g = basis(e, p, w, d)[0]
    if ratio is not None:
        g[:, 0] += g[:, 12] * ratio * w[0] / w[12]
        g[:, 12] = 0.0
    h = nnls(g, y)[0]
    z = np.r_[np.clip(h, 0.005, 3.99), p, w, d]
    lower = np.r_[np.zeros(13), CENTRES - DELTA, LO, 0.0]
    upper = np.r_[np.full(13, 4.0), CENTRES + DELTA, HI, 0.03]

    if start is not None:
        z = np.clip(start, lower, upper)
    active = np.ones(len(z), bool)
    if constraint == "centres":
        z[24:26] = CENTRES[11:13]
        active[24:26] = False
    elif constraint != "base":
        z[-1] = float(constraint)
        active[-1] = False
    if ratio is not None:
        active[12] = False
        if ratio == 0:
            active[[25, 38]] = False

    return _optimize(e, y, z, lower, upper, active, ratio)


def _optimize(e, y, z, lower, upper, active, ratio):
    """Pass only adjustable parameters to nonlinear least squares."""

    def full(a):
        vec = z.copy()
        vec[active] = a
        return vec

    def fun(a):
        return evaluate(e, full(a), ratio)[0] - y

    def jac(a):
        return evaluate(e, full(a), ratio)[1][:, active]

    opt = least_squares(
        fun,
        z[active],
        jac=jac,
        x_scale=(upper - lower)[active],
        bounds=(lower[active], upper[active]),
        max_nfev=1500,
        ftol=1.0e-8,
        xtol=1.0e-8,
        gtol=1.0e-8,
    )
    opt.x = full(opt.x)
    return opt


def sources(data):
    """Resample references and keep both ray groups separate."""
    p = read_panels(data)
    t = pl.read_csv(data / "bands.csv")
    e = t["ev"].unique().sort().to_numpy()
    for tag in ["tag", "other"]:
        r = t.filter(
            (pl.col("field") == 93)
            & (pl.col("particle") == 7)
            & (pl.col("group") == tag)
        ).sort("ev")
        v = r["od_sum"].to_numpy()
        yield tag, 0, None, e, (v - v[0]) / (v[-1] - v[0])
    for i in range(1, 38):
        yield p[i][0]["group"], i, area(p[i]), e, normalized(p[i], e)


def analyze(data, out):
    """Compare native channel weights with an interpolated uniform grid."""
    rows = []
    fits = []
    parameters = []
    for kind, i, measured, e, y in sources(data):
        for uniform in (
            (False, True) if i in (0, 2, 8, 15, 25, 33) else (False,)
        ):
            grid = np.linspace(278, 320, 421) if uniform else e
            curve = CubicSpline(e, y)(grid) if uniform else y
            starts = []
            for ratio in [*RATIOS[1:], None]:
                candidates = [fit(grid, curve, ratio, seed) for seed in (0, 1)]
                if ratio is None:
                    start = min(starts, key=lambda v: v[0])[1]
                    candidates.append(fit(grid, curve, None, 0, start=start))
                opt = min(candidates, key=lambda v: v.cost)
                z = opt.x
                if ratio is not None:
                    z[12] = ratio * z[0] * z[26] / z[38]
                    starts.append((opt.cost, z.copy()))
                m = evaluate(e, z, ratio)[0]
                np.testing.assert_allclose(
                    m, evaluate(e, z, None)[0], atol=1e-12
                )
                a = z[0] * z[26]
                r = (
                    ratio
                    if ratio is not None
                    else (z[12] * z[38] / a if a > 0.01 else None)
                )
                name = "free" if ratio is None else str(ratio)
                rows.append(
                    dict(
                        group=kind,
                        panel=i,
                        uniform=uniform,
                        profile=name,
                        visible=measured,
                        area_ratio=r,
                        rms=np.mean((m - y) ** 2) ** 0.5,
                        post=np.mean((m - y)[e >= 295] ** 2) ** 0.5,
                        maximum=abs(m - y).max(),
                        decay=z[-1],
                        width1=z[26],
                        width13=z[38],
                        area1=a,
                        success=opt.success,
                        trials_ok=sum(u.success for u in candidates),
                        steps=opt.nfev,
                        objective=opt.cost,
                    )
                )
                if i == 0 and kind == "tag":
                    parameters.extend(
                        dict(
                            uniform=uniform,
                            profile=name,
                            peak=j + 1,
                            height=z[j],
                            centre=z[13 + j],
                            width=z[26 + j],
                            decay=z[-1],
                        )
                        for j in range(13)
                    )
                    fits.extend(
                        dict(
                            uniform=uniform, profile=name, ev=x, obs=v, model=u
                        )
                        for x, v, u in zip(e, y, m, strict=True)
                    )
    pl.DataFrame(rows, infer_schema_length=None).write_csv(out / "profiles.csv")
    pl.DataFrame(parameters).write_csv(out / "parameters.csv")
    pl.DataFrame(fits).write_csv(out / "profile_curves.csv")
