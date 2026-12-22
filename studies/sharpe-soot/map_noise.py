"""Sensitivity of inferred classifications to noise on two displayed spectra."""

import numpy as np
import polars as pl
from scipy.special import ndtri
from scipy.stats import qmc


def energies():
    """Return the illustrative 96-energy acquisition grid."""
    e = np.concatenate(
        [
            np.linspace(a, b, n)
            for a, b, n in [
                (278, 284, 13),
                (284.5, 292, 51),
                (292.5, 295.5, 7),
                (295.6, 302, 15),
                (303, 320, 10),
            ]
        ]
    )
    # Move nearest sites to diagnostic energies so they are measured directly
    # in this experiment. The other sites determine the maximum.
    target = np.array([278.0, 285.4, 288.5, 307.0, 320.0])
    idx = np.abs(e[:, None] - target).argmin(0)
    return np.r_[target, np.delete(e, idx)]


def spectra(root, kind="blue"):
    """Normalize the two published traces on the illustrative grid."""
    a = pl.read_csv(root / "anchors.csv").filter(pl.col("kind") == kind)
    for i in [1, 2]:
        p = a.filter(pl.col("panel") == i)
        w = np.interp(energies(), p["energy"].to_numpy(), p["od"].to_numpy())
        yield w / w.max()


def channel_summary(raw, peak, pre, aromatic, gated):
    """Return joint gate probabilities at fixed peak signal."""
    p = raw[0] if pre else 0.0
    a, c, g, j = raw[1:5] - p
    other = raw[5:].max(0) - p
    nuc = np.maximum.reduce([a, c, g, j])
    use = (j > 0) & (a > aromatic * j) & (c > 0) & (g > 0)
    ok = use & (a > 3 * np.sqrt(2)) if gated else use
    n = len(j)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = (g - c) / (g + c) * a * g / j
    for name, b in [
        ("known", peak),
        ("four", nuc),
        ("scan", np.maximum(nuc, other)),
        ("jump", j),
    ]:
        yield name, ok.sum() / n, np.sum(ok & (score > 0.1 * b)) / n


def sweep(root, seed=7711, exponent=15):
    # Each case uses common random numbers within a scrambled Sobol draw.
    """Evaluate four scale choices with common Gaussian draws."""
    curves = list(spectra(root))
    z = ndtri(
        qmc.Sobol(d=96, scramble=True, seed=seed).random_base2(exponent)
    ).T.copy()
    for i, s in enumerate(curves):
        for h in (
            np.r_[
                np.arange(0.5, 10, 0.25),
                10.0,
                12,
                14.0,
                16.0,
                18.0,
                np.arange(19.0, 29.5, 0.5),
                30.0,
                35.0,
                45.0,
                60.0,
            ]
            if not i
            else np.r_[
                np.arange(0.5, 10, 0.125),
                10,
                11,
                12,
                14,
                16,
                18,
                20,
                25,
                30,
                40,
                60,
            ]
        ):
            raw = s[:, None] * h + z
            for pre, fac, gate in [
                (True, 2.338, False),
                (True, 2.338, True),
                (True, 0.8656 / 0.4512, True),
                (False, 2.338, False),
            ]:
                for scale, eligible, both in channel_summary(
                    raw, h, pre, 0.35 * fac, gate
                ):
                    yield dict(
                        panel=i + 1,
                        snr=h,
                        scale=scale,
                        subtract=pre,
                        reference=fac,
                        gate=gate,
                        eligible=eligible,
                        both=both,
                        conditional=both / eligible if eligible else None,
                        seed=seed,
                    )


def wilson(n, p, z=1.95996398):
    """Return reference score bounds using the effective site count."""
    w = 1 + z * z / n
    mean = (p + z * z / (2 * n)) / w
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / w
    return mean - r, mean + r


def minimize(v, f):
    # lower convex envelope at fixed marginal f
    """Mix two signal levels to minimize hits at fixed eligibility."""
    x, y = v.select("eligible", "both").to_numpy().T
    if f > x.max() or f < x.min():
        return None
    i, j = np.where((x[:, None] <= f) & (x[None, :] >= f))
    z = (f - x[i]) / (x[j] - x[i])
    m = (1 - z) * y[i] + z * y[j]
    k = m.argmin()
    h = v["snr"].to_numpy()
    return m[k] / f, h[i[k]], h[j[k]], z[k]


def compare(t):
    """Find single-signal and variable-thickness compatibility limits."""
    cols = ["scale", "subtract", "reference", "gate"]
    fraction_b = 917 / 1517
    for group in t.partition_by(cols):
        a, b = group.sort(["panel", "snr"]).partition_by("panel")
        for divisor in [1, 4, 16]:
            count_a = 1526 / divisor
            upper = 1 - 0.05 ** (1 / count_a)
            low, hi = wilson(1517 / divisor, fraction_b)
            v = a.filter(pl.col("conditional") <= upper)
            w = b.filter(pl.col("conditional").is_between(low, hi))
            row = {k: a[k][0] for k in cols}
            row.update(
                div=divisor,
                count_a=count_a,
                limit=upper,
                lo=low,
                hi=hi,
                min_a=v["snr"].min() if v.height else None,
                max_b=w["snr"].max() if w.height else None,
            )
            for s, key, f in [(a, "a", 1526 / 2237), (b, "b", 1517 / 2299)]:
                sol = minimize(s, f)
                if sol:
                    row.update(
                        zip(
                            [
                                key + "_" + k
                                for k in ["lowest", "first", "second", "share"]
                            ],
                            sol,
                            strict=True,
                        )
                    )
            yield row


def main(root):
    """Check sensitivity to four independent Sobol scrambles."""
    rows = []
    for seed in [7711, 15073, 81420, 52123]:
        t = pl.DataFrame(list(sweep(root, seed=seed)))
        if seed == 7711:
            t.write_csv(root / "noise_map.csv")
        for row in compare(t):
            rows.append(dict(seed=seed, **row))
    pl.DataFrame(rows, infer_schema_length=None).write_csv(
        root / "noise_min.csv"
    )
