"""Control fits on oxygen images and tests using a common host response.

The Gaussian width is an empirical mismatch scale fitted only on unmarked
objects. It is not a measured instrument response. Fit signed coefficients
and retain physically impossible solutions to expose model failures.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from archive import PAIRS
from columns import contrast, oxygen
from scipy import ndimage as ndi
from scipy.optimize import minimize_scalar

from optics import absorption, diameter, inventory

# Carbon contribution at the O edge relative to the C edge. Independent
# atom sensitivity from Henke f2. This is not a near-edge calibration.
CARBON_SLOPE = -2.46407769791 / 75.3103905826


def blur(a, sigma):
    """Additional spatial spread of a predictor, in native pixels."""
    return ndi.gaussian_filter(a, sigma, mode="constant")


def fit_width(base, observed, mask):
    """Fit scale at each width then minimize residual on control area."""

    def evaluate(sigma):
        z = blur(base, sigma)
        u = z[mask]
        y = observed[mask]
        gain = (u @ y) / (u @ u)
        return np.sqrt(np.mean((gain * u - y) ** 2)), gain * z

    res = minimize_scalar(
        lambda s: evaluate(s)[0], bounds=(0, 5), method="bounded"
    )
    if not res.success:
        raise ArithmeticError(res.message)
    return res.x, *evaluate(res.x)


def masks(data):
    """Construct target, clean control and support sets for a single image."""
    labels = data["labels"]
    tag = data["soot"] > 0
    carrier = np.isin(labels, np.unique(labels[tag]))
    mask = labels > 0
    valid, _, _, o = oxygen(data["raw"], data["shifts"], mask)
    ctrl = (
        valid
        & ndi.binary_dilation(mask & ~carrier, iterations=3)
        & ~ndi.binary_dilation(carrier, iterations=4)
    )
    return labels, tag, carrier, mask, ctrl, o


def controls(key, data):
    """Fit separately to each image using five independent mask regions.

    Each region is held out in turn as a stability check. The particles
    belong to the same field and share the same acquisition.
    """
    labels, tag, carrier, mask, ctrl, o = masks(data)
    c = data["c"]
    rest = carrier & ~tag
    for name, base in [
        ("exclusive", np.maximum(data["org"], 0)),
        ("shared", data["b"][0]),
        ("carbon", np.maximum(c * mask, 0)),
    ]:
        for i in [0, *np.unique(labels[mask & ~carrier])]:
            select = (
                ctrl
                if i == 0
                else ctrl & ~ndi.binary_dilation(labels == i, iterations=3)
            )
            w, err, z = fit_width(base, o, select)
            yield dict(
                field=int(key),
                model=name,
                omit=i,
                pixels=select.sum(),
                sigma=w,
                rmse=err,
                d=contrast(c, z, tag, rest),
                tag_ratio=z[tag].sum() / o[tag].sum(),
                rest_ratio=z[rest].sum() / o[rest].sum(),
            )


def _forward(row, assigned, total, va, gamma):
    """Report matched-volume optics only for feasible assignments."""
    implied = (total - assigned) + assigned / gamma
    f = (assigned / gamma) / implied
    row["relative_volume"] = implied.sum() / total.sum()
    row["weighted_share"] = f @ va / va.sum()
    for wave in (450, 870):
        for how in (
            "external",
            "dispersed",
            "core",
            "skin",
        ):
            val = absorption(diameter(va), wave, f, how)
            row[f"{how}_{wave}"] = val.mean() * 1e14


def common(key, data, width, table):
    """Conditional inversion of two integrated O observations.

    C is the positive part of the carbon jump. W is an assumed spatial
    profile normalized to the tagged jump. Solve O = q*C + (s-q)*x*W
    after blurring, summed over tagged rays and the other carrier rays.
    Fix the same relative jump per volume for both assumed profiles.
    """
    labels, t, carrier, mask, _, _ = masks(data)
    r = carrier & ~t
    c = np.maximum(data["c"] * mask, 0)

    def sums(a):
        return np.array([a[t].sum(), a[r].sum()])

    def objects(a):
        return np.bincount(labels.ravel(), a.ravel())[1:]

    va = inventory(table)[0]
    total = objects(c)
    if np.any(total <= 0):
        raise ValueError("Nonpositive object jump")
    for profile, z in [
        ("a", data["soot"]),
        ("b", data["b"][2]),
        ("jump", c * t),
    ]:
        if not z.any():
            continue
        weight = z * c[t].sum() / z.sum()
        cap = np.min(c[z > 0] / weight[z > 0])
        for w in [0.0, width]:
            design = np.stack([sums(blur(u, w)) for u in (c, weight)], axis=1)
            for dy, dx in [
                (0.0, 0.0),
                (0.5, 0.0),
                (-0.5, 0.0),
                (0.0, 0.5),
                (0.0, -0.5),
            ]:
                _, _, _, o = oxygen(
                    data["raw"], data["shifts"], mask, post=(dy, dx)
                )
                for slope, gamma in product(
                    (CARBON_SLOPE, 0.0), (1.0, 2.0, 3.0)
                ):
                    q, coef = np.linalg.solve(design, sums(o))
                    x = coef / (slope - q)
                    valid = 0 <= x <= cap and q > 0
                    # Summing the shares at a common host response anchors
                    # the aggregate unit of volume. Same diameters in all
                    # fixed-size optical calculations.
                    row = dict(
                        field=int(key),
                        profile=profile,
                        sigma=w,
                        dy=dy,
                        dx=dx,
                        slope=slope,
                        host=q,
                        x=x,
                        cap=cap,
                        feasible=valid,
                        gamma=gamma,
                    )
                    if valid:
                        _forward(row, x * objects(weight), total, va, gamma)
                    yield row


def analyze(source, out):
    """Save controls and all feasible and infeasible common-response tests."""
    fits, results = [], []
    table = pl.read_csv(source / "inventory.csv").sort(["field", "particle"])
    for key in PAIRS:
        with np.load(source / f"maps{key}.npz") as data:
            rows = list(controls(key, data))
            fits.extend(rows)
            width = next(
                r["sigma"]
                for r in rows
                if r["model"] == "carbon" and r["omit"] == 0
            )
            results.extend(
                common(
                    key, data, width, table.filter(pl.col("field") == int(key))
                )
            )
    pl.DataFrame(fits).write_csv(out / "blur.csv")
    pl.DataFrame(results, infer_schema_length=None).write_csv(
        out / "common.csv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.source, args.out)
