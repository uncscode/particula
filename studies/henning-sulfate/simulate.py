"""Reconstruct paired HCCT activation scans and test individual sulfate caps."""

from datetime import datetime
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import polars as pl
from particula.particles import (
    get_kappa_kohler_critical_dry_diameter as critical,
)
from scipy.optimize import brentq, least_squares, linprog
from scipy.sparse import csr_matrix, eye, kron, vstack
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/henning-sulfate"
with ZipFile(DATA / "source-data.zip") as archive:
    with archive.open("table2.csv") as stream:
        table = pl.read_csv(stream)
    with archive.open("windows.csv") as stream:
        windows = pl.read_csv(stream, schema_overrides={"event": pl.String})
if not (
    table.unique(["flow", "ss"]).height == 7
    and not sum(table.null_count().row(0))
):
    raise ValueError("Expected seven complete, distinct counter settings")


field = table.filter(flow="FCE").sort("ss")
ss, up, cloud = field.select("ss", "up", "down").to_numpy().T
A = 2.10


def sulfur_range():
    """Check UTC overlap and transfer the fine mixed class from event 11.3."""
    duration = 0
    overlaps = {}
    for event, begin, end, first, last, _gain in windows.iter_rows():
        start, stop = map(datetime.fromisoformat, (begin, end))
        duration += (stop - start).total_seconds() / 60
        if first:
            a, b = map(datetime.fromisoformat, (first, last))
            common = min(stop, b) - max(start, a)
            overlaps[event] = max(0, common.total_seconds() / 60)
    if duration != 3260 or overlaps != {"11.2": 280, "11.3": 330}:
        raise ValueError("Unexpected sulfur sampling windows")
    bound = windows.filter(event="11.3")["mixed_pct"].item()
    return tuple(float(value) / 100 for value in bound.split("–"))


LOW, HIGH = sulfur_range()


def dc(k, s):
    """Return the dry threshold in nm for supersaturation in percent."""
    return 1e9 * critical(k, 1 + np.asarray(s) / 100, A * 1e-9)


def infer(d, s):
    """Infer dimensionless hygroscopicity at a specified midpoint."""
    return brentq(lambda k: dc(k, s) - d, 1e-4, 3.0)


def response(centres, lo, hi, threshold, g):
    # dN/dlnD constant per cell. Common factors cancel within each DMA setting.
    """Integrate total and activated counts in log diameter."""
    x = np.log(np.array(centres))[:, None]
    a = ndtr((lo - x) / g)
    b = ndtr((hi - x) / g)
    total = b - a
    act = np.maximum(0, b - ndtr((np.maximum(lo, np.log(threshold)) - x) / g))
    return total, act


class Model:
    """Distribute each starting bin over composition and growth paths."""

    def __init__(self, n, share, peak, shares=None):
        """Construct composition paths and number and volume weights."""
        span = (55.0, 270.0)
        median, width = 115.0, 1.55
        ks, kn, base = 0.61, 0.67, 0.1
        self.n = n
        self.g = 0.045
        self.edges = np.linspace(*np.log(span), n + 1)
        step = self.edges[1] - self.edges[0]
        counts = np.diff(ndtr((self.edges - np.log(median)) / np.log(width)))
        self.N = counts / counts.sum()
        self.v = np.diff(np.exp(3 * self.edges)) / (3 * step)
        self.v /= self.N @ self.v
        levels = np.linspace(
            0.03, 0.98, 7 if shares else 9
        )  # dry volume fraction of salts
        if shares is not None:
            share = np.tile(shares, len(levels))
            levels = np.repeat(levels, len(shares))
        ka = base + (ks * share + kn * (1 - share) - base) * levels

        gains = np.unique(np.minimum([0.0, 0.4, 0.72, 1.5, 3.0], peak))
        adds = [0.0, 0.12]
        ix, gs, yn = np.meshgrid(np.arange(len(ka)), gains, adds, indexing="ij")
        self.j = len(ka)
        self.ix = ix.ravel()
        self.vs = (levels * share)[self.ix]
        self.vn = (levels * (1 - share))[self.ix]
        self.vo = 1 - levels[self.ix]
        self.x = self.vs * gs.ravel()
        self.y = yn.ravel()
        self.factor = 1 + self.x + self.y
        self.k = [
            ka[self.ix],
            (ka[self.ix] + self.x * ks + self.y * kn) / self.factor,
        ]
        self.r = len(self.x)
        self.los = [
            self.edges[:-1, None] + np.log(a)[None, :] / 3
            for a in (np.ones(self.r), self.factor)
        ]
        self.his = [lo + step for lo in self.los]
        self.k.append((self.k[0] + ks * self.x) / (1 + self.x))
        self.los.append(self.edges[:-1, None] + np.log1p(self.x) / 3)
        self.his.append(self.edges[1:, None] + np.log1p(self.x) / 3)
        # unknowns conditional fractions at each initial bin
        self.eq = kron(eye(n), np.ones((1, self.r)), format="csr")
        diff = eye(n, format="csr")[1:] - eye(n, format="csr")[:-1]
        self.diff = kron(
            diff,
            (np.arange(self.j)[:, None] == self.ix).astype(float),
            format="csr",
        )
        self.smooth = 4 * step
        self.ns = self.N[:, None]
        self.weight = self.ns * self.v[:, None]
        self.source = (self.weight * self.y).ravel()

    def probe(self, stage, s, centres):
        """Weight each path by its contribution to a counter scan."""
        cutoff = dc(self.k[stage], s)
        t, a = response(
            centres,
            self.los[stage].ravel(),
            self.his[stage].ravel(),
            np.tile(cutoff, self.n),
            self.g,
        )

        wt = np.broadcast_to(self.ns, (self.n, self.r)).ravel()
        return t * wt, a * wt


def build(
    m,
    targets=cloud,
    settings=None,
    err=2.0,
    spread=0.14,
    band=0.12,
    floor=0.5,
    increment=6.0,
    amin=LOW,
    amax=HIGH,
):
    """Constrain transitions, number signal and class sulfate gain."""
    if settings is None:
        settings = [ss, ss]
    blocks = [m.diff, -m.diff]
    rhs = [np.full(m.diff.shape[0] * 2, m.smooth)]

    def add(rows, b):
        rows = np.atleast_2d(rows)
        blocks.append(csr_matrix(np.where(abs(rows) < 1.0e-7, 0.0, rows)))
        rhs.append(np.broadcast_to(b, len(rows)))

    add((m.weight * (m.x - amax * m.vs)).ravel(), 0.0)
    add((m.weight * (amin * m.vs - m.x)).ravel(), 0.0)
    for st in range(3):
        for point, s in zip(
            targets if st else up, settings[int(st > 0)], strict=True
        ):
            p = np.r_[np.arange(72, 241, increment), point - err, point + err]
            t, a = m.probe(st, s, p)
            norm = m.probe(0, s, p)[0][:, :: m.r].sum(1)
            f = ndtr((p - point) / (spread * point))
            hi = np.minimum(1.0, f + band)
            lo = np.maximum(0.0, f - band)
            hi[p <= point - err] = np.minimum(hi[p <= point - err], 0.49)
            lo[p >= point + err] = np.maximum(lo[p >= point + err], 0.51)
            add(((a - hi[:, None] * t) / norm[:, None])[hi < 1], 0.0)
            add(((lo[:, None] * t - a) / norm[:, None])[lo > 0], 0.0)
            if st:
                add(-t / norm[:, None], -floor)
    return vstack(blocks, format="csr"), np.concatenate(rhs)


def moments(
    m,
    targets=cloud,
    settings=None,
    spread=0.12,
    tol=0.001,
    **kw,
):
    """Limit residual projections on the centre and width derivatives."""
    if settings is None:
        settings = [ss, ss]
    eq = []
    for st in range(3):
        for point, s in zip(
            targets if st else up, settings[int(st > 0)], strict=True
        ):
            p = np.arange(72, 241, 3.0)
            t, a = m.probe(st, s, p)
            norm = m.probe(0, s, p)[0][:, :: m.r].sum(1)
            sig = spread
            z = (p - point) / (sig * point)
            v = np.exp(-0.5 * z**2)
            e = (a - ndtr(z[:, None]) * t) / norm[:, None]
            eq.extend([v @ e / v.sum(), (v * z) @ e / v.sum()])
    eq = np.array(eq)
    return csr_matrix(np.where(abs(eq) > 1.0e-8, eq, 0.0)), np.full(
        len(eq), tol
    )


def solve(m, settings, band, amp, *, nitrate_floor=None, downwind_plateau=True):
    """Maximize nitrate or minimize high sulfate gains at a given dose."""
    obs = dict(
        settings=settings, targets=cloud, spread=0.12, band=band, increment=4.0
    )
    a, b = build(m, **obs)
    e, c = moments(m, **obs)
    rows = []
    rhs = []
    for st in range(3):
        for channel, point, s in zip(
            ss,
            obs["targets"] if st else up,
            settings[int(st > 0)],
            strict=True,
        ):
            x = np.arange(60.0, 271.0, 3.0)
            total, act = m.probe(st, s, x)
            norm = m.probe(0, s, x)[0][:, :: m.r].sum(1)
            f = ndtr((x - point) / (obs["spread"] * point))
            score = f @ ((act - total * f[:, None]) / norm[:, None]) / f.sum()
            rows.extend([score, -score])
            rhs.extend([amp] * 2)
            if channel == 0.07 and (st == 0 or downwind_plateau):
                rows.extend(((0.95 * total - act) / norm[:, None])[x >= 252])
                rhs.extend([0.0] * sum(x >= 252))
    mat = vstack(
        [
            a,
            e,
            -e,
            csr_matrix(np.where(abs(np.array(rows)) < 1.0e-7, 0.0, rows)),
        ],
        format="csr",
    )

    rhs = np.r_[b, c, c, rhs]
    objective = -m.source
    bounds = (0, None)
    if nitrate_floor is not None:
        # Minimize the fraction by number above the class upper endpoint.
        objective = (m.ns * (m.x > HIGH * m.vs)).ravel()
        if nitrate_floor == 0:
            # Force zero addition, rather than merely permitting it.
            upper = np.tile((m.y == 0).astype(float), m.n)
            bounds = np.column_stack((np.zeros_like(upper), upper))
        else:
            mat = vstack([mat, -m.source[None, :]], format="csr")
            rhs = np.r_[rhs, -nitrate_floor]
    result = linprog(
        objective,
        bounds=bounds,
        A_ub=mat,
        b_ub=rhs,
        A_eq=m.eq,
        b_eq=np.ones(m.n),
        method="highs-ipm",
    )
    if result.status == 2:
        return None
    if not (result.success):
        raise ValueError(result.message)
    if not ((mat @ result.x - rhs).max() < 2e-6):
        raise ValueError("Failed check: (mat @ result.x - rhs).max() < 2e-06")
    w = result.x.reshape(m.n, m.r)
    if not (w.min() >= -2e-6 and abs(w.sum(1) - 1).max() < 2e-6):
        raise ValueError("Invalid conditional path weights")
    return np.maximum(w, 0) / np.maximum(w, 0).sum(1)[:, None]


def search():
    """Run the nominal pair, the changed station and the 16 cap searches."""
    clear = table.filter(flow="NCE").sort("ss").head(3)
    shifted = []
    for s, u, d in clear.select("ss", "up", "down").iter_rows():
        k = infer(d, s)
        shifted.append(
            (s + brentq(lambda x, k=k, u=u: dc(k, x) - u, 0.025, 0.4)) / 2
        )
    for name, m, settings, band, amp in [
        ("nominal", Model(84, 0.5, 3.0), [ss, ss], 0.10, 0.004),
        (
            "offset",
            Model(74, None, 0.72, [0.35, 0.90]),
            [ss, shifted],
            0.12,
            0.008,
        ),
    ]:
        # Keep the original offset design's upper-tail constraint only
        # upstream. Use the same mask when resetting the instruments.
        w = solve(m, settings, band, amp, downwind_plateau=(name != "offset"))
        if w is None:
            raise ValueError("Selected population infeasible")
        yield name, m, w, settings
    reset = Model(74, None, HIGH, [0.35, 0.90])
    control = solve(reset, [ss, ss], 0.12, 0.008, downwind_plateau=False)
    if control is not None:
        raise ValueError("Unexpected feasible fit after resetting settings")
    print("Offset case at nominal settings: infeasible")
    # Keep the nominal population grid and all counter constraints fixed.
    m = Model(84, 0.5, 3.0)
    for floor in (0.1179, 0.117, 0.11, 0.0):
        w = solve(m, [ss, ss], 0.10, 0.004, nitrate_floor=floor)
        if w is None:
            raise ValueError("No feasible population for nitrate comparison")
        dose = (w * m.weight * m.y).sum()
        if dose < floor - 1e-7 or (floor == 0 and dose > 1e-9):
            raise ValueError("Nitrate restriction violated")
        yield f"low_tail_{floor:.4f}", m, w, [ss, ss]
    for n, share, amp in product(
        [64, 84], [0.85, 0.5, 0.7, 0.35], [0.004, 0.015]
    ):
        w = solve(Model(n, share, 0.72), [ss, ss], 0.10, amp)
        print(
            n, share, amp, "infeasible" if w is None else "feasible", flush=True
        )
        if w is not None:
            raise ValueError("Unexpected feasible cap search")


def readout(name, m, w, settings):
    """Refit the dry-size scans, preserving the population across readouts."""
    number = w * m.ns
    vol = w * m.weight
    sulfate = (vol * m.x).sum()
    nitrate = (vol * m.y).sum()
    gain = sulfate / (vol * m.vs).sum()
    np.testing.assert_allclose(
        [number.sum(), vol.sum(), (vol * m.factor).sum()],
        [1, 1, 1 + sulfate + nitrate],
    )
    if not (LOW <= gain <= HIGH and 0 <= nitrate <= 0.12):
        raise ValueError(
            "Failed check: LOW <= gain <= HIGH and 0 <= nitrate <= 0.12"
        )
    doses = np.round(100 * m.x / m.vs).astype(int)
    histogram = [
        dict(
            case=name,
            gain_pct=int(d),
            number_fraction=number[:, doses == d].sum(),
        )
        for d in np.unique(doses)
    ]
    print(name, sulfate, nitrate, gain, histogram, flush=True)
    fits = []
    i, j = np.where(number > 1.0e-14)
    for st, label in enumerate(["incoming", "both", "sulfate"]):
        for nominal, s, target in zip(
            ss, settings[int(st > 0)], cloud if st else up, strict=True
        ):
            for g, h in [
                (0.03, 0.5),
                (0.045, 0.5),
                (0.06, 0.5),
                (0.045, 0.125),
            ]:
                d = np.arange(25.0, 300.01, h)
                t, a = response(
                    d, m.los[st][i, j], m.his[st][i, j], dc(m.k[st][j], s), g
                )
                total = t @ number[i, j]
                active = a @ number[i, j]
                for window in (
                    ["core"] if h < 0.5 else ["core", "tails", "free"]
                ):
                    keep = (
                        (d >= 72) & (d <= 240)
                        if window == "core"
                        else total >= 0.01 * total.max()
                    )
                    f = active[keep] / total[keep]
                    if not (
                        np.isfinite(f).all()
                        and f.min() >= 0
                        and f.max() < 1 + 1e-10
                    ):
                        raise ValueError("Invalid activated fraction")

                    free = window == "free"

                    def residual(q, free=free, d=d, keep=keep, f=f):
                        return (q[2] if free else 1) * ndtr(
                            (d[keep] - q[0]) / q[1]
                        ) - f

                    fit = least_squares(
                        residual,
                        [target, 0.12 * target] + [1.0] * free,
                        bounds=(
                            [50.0, 0.5] + [0.65] * free,
                            [300.0, 150.0] + [1.15] * free,
                        ),
                    )
                    if not (fit.success and abs(fit.x[0] - target) < 2.0):
                        raise ValueError("Fit failed or missed the 2 nm target")
                    fits.append(
                        dict(
                            case=name,
                            stage=label,
                            ss_pct=nominal,
                            effective_pct=s,
                            width=g,
                            step_nm=h,
                            window=window,
                            target_nm=target,
                            centre_nm=fit.x[0],
                            sigma_nm=fit.x[1],
                            amplitude=fit.x[2] if free else 1.0,
                        )
                    )
    return (
        fits,
        histogram,
        dict(
            case=name,
            added_sulfate=sulfate,
            added_nitrate=nitrate,
            relative_gain=gain,
        ),
    )


def allocation(name, m, w):
    """Split high-gain paths at 100 nm by incoming number and sulfate."""
    lo, hi = m.edges[:-1], m.edges[1:]
    cut = np.clip(np.log(100.0), lo, hi)
    below_n = (cut - lo) / (hi - lo)
    below_v = np.expm1(3 * (cut - lo)) / np.expm1(3 * (hi - lo))
    number = w * m.ns
    initial = w * m.weight * m.vs
    added = w * m.weight * m.x
    high = m.x > HIGH * m.vs
    for group, fn, fv in [
        ("below_100_nm", below_n, below_v),
        ("at_least_100_nm", 1 - below_n, 1 - below_v),
    ]:
        for over in (True, False):
            mask = high == over
            yield dict(
                case=name,
                size=group,
                above_72=over,
                number_share=(number[:, mask] * fn[:, None]).sum(),
                initial_sulfate_share=(initial[:, mask] * fv[:, None]).sum()
                / initial.sum(),
                added_sulfate_share=(added[:, mask] * fv[:, None]).sum()
                / added.sum(),
            )


def main():
    """Write reproducible summaries only after all feasibility checks finish."""
    fits, hist, budgets = [], [], []
    shares = []
    for args in search():
        portions = list(allocation(*args[:3]))
        for key in (
            "number_share",
            "initial_sulfate_share",
            "added_sulfate_share",
        ):
            np.testing.assert_allclose(sum(row[key] for row in portions), 1)
        shares.extend(portions)
        rows, counts, budget = readout(*args)
        fits.extend(rows)
        hist.extend(counts)
        budgets.append(budget)
    results = pl.DataFrame(fits)
    keys = ["case", "ss_pct", "width", "step_nm", "window"]
    paired = results.pivot(on="stage", index=keys, values="centre_nm")
    for case in results["case"].unique(maintain_order=True):
        z = paired.filter(case=case)
        print(case, z.filter(step_nm=0.125))
        print("Largest separation (nm)", abs(z["both"] - z["sulfate"]).max())
        core = z.filter(width=0.045, window="core").sort(["step_nm", "ss_pct"])
        a = core.select("incoming", "both", "sulfate").to_numpy()
        print("Scan refinement (nm)", abs(a[:3] - a[3:]).max())
    with ZipFile(DATA / "figure-data.zip", "w") as archive:
        for filename, rows in [
            ("fits", fits),
            ("uptake", hist),
            ("budget", budgets),
            ("allocation", shares),
        ]:
            archive.writestr(
                ZipInfo(filename + ".csv"),
                pl.DataFrame(rows).write_csv(),
                ZIP_DEFLATED,
            )


if __name__ == "__main__":
    main()
