"""Use composition proxies to challenge the constructed slow-mixing rival."""

import numpy as np
import polars as pl
from oracle import match
from scipy.constants import Boltzmann


def descriptor(rows):
    """Summarize signals for each matrix, retaining no full mass spectra."""
    profiles = {}
    anchors = {}
    for cell in rows:
        sample = cell.get("B", "")
        if not sample.startswith(("B", "F", "W")) or sample == "Sample ID":
            continue
        if cell.get("E") == "C6H10O5":
            anchors[sample] = 10 ** float(cell["AB"])
        profiles.setdefault(sample, []).append(
            [float(cell[c]) for c in ("J", "K", "R", "Y", "AB")]
        )
    stats = []
    for sample, profile in profiles.items():
        m, x, t, average, logs = np.asarray(profile).T
        assert abs(x.sum() - 1) < 0.001
        assert np.max(abs(np.average(t, weights=x) - average)) < 0.01
        weights = m * x
        if sample not in anchors:
            continue
        c = anchors[sample]
        bounds = {}
        if c < 13:
            for key, diff in [("matched", match(c)), ("blocked", 1e-23)]:
                for f in (10.0, 20.0):
                    bound = threshold(diff, f)
                    bounds[f"max_fraction_{key}_{int(f)}"] = maximum_retention(
                        weights, t, bound
                    )
        stats.append(
            dict(
                sample=sample,
                n=len(t),
                mean_mw=x @ m,
                tg_mole=average[0],
                tg_mass=np.average(t, weights=weights),
                max_tg=t.max(),
                high_volatile=weights[logs > 4].sum() / weights.sum(),
                vapor_ug_m3=x @ 10**logs,
                **bounds,
            )
        )
    return pl.DataFrame(stats)


def maximum_retention(weights, tg, bound):
    """Largest retained mass fraction with mass-weighted mean Tg >= bound.

    For a fixed retained mass, the highest possible mean uses the hottest
    remaining glass transitions first. One partial row closes the budget.
    """
    order = np.argsort(-tg)
    mass = weights[order] / weights.sum()
    delta = tg[order] - bound
    balance = np.cumsum(mass * delta)
    if balance[-1] >= 0:
        return 1.0
    j = int(np.flatnonzero(balance < 0)[0])
    if not j:
        return 0.0
    return mass[:j].sum() - balance[j - 1] / delta[j]


def viscosity(tg, fragility, temperature=298.0):
    """Dry Vogel-Fulcher-Tammann proxy, DeRieux et al. (2018)."""
    t0 = 39.17 * tg / (39.17 + fragility)
    return 1e-5 * np.exp(fragility * t0 / (temperature - t0))


def proxy(temperature=298.0, radius=0.35e-9):
    """Stokes-Einstein product in Pa s × m²/s."""
    return Boltzmann * temperature / (6 * np.pi * radius)


def threshold(d, fragility, radius=0.35e-9):
    """Tg (K) required for a target scalar diffusivity at 298 K."""
    value = np.log(proxy(radius=radius) / d / 1e-5)
    return 298 * value / (fragility + value) * (39.17 + fragility) / 39.17


def test_mobility(inputs):
    """Extreme combinations are stresses, not a probability distribution."""
    rows = []
    for row in (
        inputs["mixtures"]
        .join(inputs["host"], on="sample")
        .iter_rows(named=True)
    ):
        c = 10 ** row["log_c"]
        if c >= 13:
            continue
        required = match(c)
        for f in (5.0, 10.0, 20.0, 30.0):
            for weight in ("mole", "mass"):
                for shift in (-21.0, 0.0, 21.0):
                    tg = row["tg_" + weight] + shift
                    eta = viscosity(tg, f)
                    rows.append(
                        dict(
                            sample=row["sample"],
                            k=c,
                            weight=weight,
                            shift_k=shift,
                            fragility=f,
                            tg_k=tg,
                            eta_pa_s=eta,
                            d_proxy=proxy() / eta,
                            required=required,
                            eta_needed=proxy() / required,
                            tg_needed=threshold(required, f),
                            ideal_k=13 * row["mean_mw"] / 162.14,
                        )
                    )
    return pl.DataFrame(rows)
