"""Predict activation at King Sejong from growth at 90% relative humidity.

Data are adapted from Xu, Yoon and Ceburnis, "aerosol measurement KSJ
station", https://doi.org/10.5281/zenodo.22008294 (CC BY 4.0). Companion
article: Xu et al. (2026), https://doi.org/10.1029/2026GL125204.

Run from the Particula repository root. Diameters are in nm and number
concentrations in cm^-3. No droplet count enters a prediction.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

INPUTS = Path("docs/data/antarctic-ccn/inputs.npz")
SHA256 = "b780eab89377eb2482e65df56f79c92a2ac6d19e55d680a6184b58a9838111bb"
HUMIDITY = 0.90  # nominal relative humidity of the growth measurement
SMALLEST = 20.0  # nm, lower limit of the integral
# Kelvin length 4 sigma M / (R T rho) for pure water at 298.15 K, in nm.
KELVIN = 4e9 * 0.072 * 0.01801528 / (8.314462618 * 298.15 * 997.0)


def load_inputs(path=INPUTS):
    """Load the matched hours after checking that the file is unchanged."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} differs from the documented input file")
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}


def mean_kappa(data):
    """Return the growth-weighted mean kappa for each hour and dry size."""
    growth = np.maximum(data["gf"], 1.0)  # no particle shrinks below dry
    dry = data["sizes"][:, None]
    kappa = (growth**3 - 1) * (np.exp(KELVIN / (dry * growth)) / HUMIDITY - 1)
    weights = data["raw_pdf"] / data["raw_pdf"].sum(axis=2, keepdims=True)
    return (weights * kappa).sum(axis=2)


def bin_edges(centers):
    """Return log10 bin edges midway between centers, extended at the ends."""
    x = np.log10(centers)
    middle = (x[1:] + x[:-1]) / 2
    return np.r_[2 * x[0] - middle[0], middle, 2 * x[-1] - middle[-1]]


def required_kappa(dry, percent):
    """Return the smallest kappa that activates a dry size at equilibrium."""
    log_saturation = np.log1p(percent / 100)
    largest = KELVIN / (dry * log_saturation)  # wet-to-dry diameter ratio
    if largest <= 1:
        return 0.0  # the Kelvin barrier alone is already below the setting

    def negative_kappa(ratio):
        excess = KELVIN / (dry * ratio) - log_saturation
        return -(ratio**3 - 1) * np.expm1(excess)

    best = minimize_scalar(
        negative_kappa,
        bounds=(1.0, largest),
        method="bounded",
        options={"xatol": 1e-11},
    )
    return -best.fun


def active_intervals(sizes, kappa, percent, grid, needed):
    """Return every dry-diameter interval that activates in one hour.

    Kappa is linear in log diameter between the measured sizes and constant
    beyond them. All sign changes are kept, because an hour can have several.
    """

    def margin(dry):
        return np.interp(np.log(dry), np.log(sizes), kappa) - required_kappa(
            dry, percent
        )

    gap = np.interp(np.log(grid), np.log(sizes), kappa) - needed
    changes = np.flatnonzero((gap[:-1] >= 0) != (gap[1:] >= 0))
    limits = [grid[0]]
    for i in changes:
        # A gap of exactly zero counts as active and is already the limit.
        ends = grid[i], grid[i + 1]
        if gap[i] == 0 or gap[i + 1] == 0:
            limits.append(ends[0] if gap[i] == 0 else ends[1])
        else:
            limits.append(brentq(margin, *ends, xtol=1e-10))
    limits.append(grid[-1])
    # The state alternates at each limit, starting from the smallest size.
    first = 0 if gap[0] >= 0 else 1
    return list(zip(limits[first:-1:2], limits[first + 1 :: 2], strict=True))


def predict(data, kappa, percent, points=1200):
    """Return the predicted count and active intervals for every hour."""
    edges = bin_edges(data["diam"])
    top = 10 ** edges[-1]
    extra = [KELVIN / np.log1p(percent / 100), *data["sizes"]]
    grid = np.r_[np.geomspace(SMALLEST, top, points), extra]
    grid = np.unique(grid[(grid >= SMALLEST) & (grid <= top)])
    needed = np.array([required_kappa(dry, percent) for dry in grid])
    counts = np.zeros(len(kappa))
    intervals = []
    for hour, values in enumerate(kappa):
        found = active_intervals(data["sizes"], values, percent, grid, needed)
        for low, high in np.log10(found).reshape(-1, 2):
            # dN/dlog10(D) times the active part of each bin's log width.
            width = np.minimum(edges[1:], high) - np.maximum(edges[:-1], low)
            counts[hour] += data["density"][hour] @ np.maximum(width, 0)
        intervals.append(found)
    return counts, intervals


def main():
    """Print scores for all settings, or the details of one hour."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hour", help="for example 2023-08-30T21:00")
    args = parser.parse_args()
    data = load_inputs()
    growth = mean_kappa(data)
    average = growth.mean(axis=0)
    if args.hour:
        match = data["dates"] == np.datetime64(args.hour, "s")
        if not match.any():
            parser.error("that hour is not among the 373 matched hours")
        for name in ("dates", "density", "measured"):
            data[name] = data[name][match]
        growth = growth[match]
        print("mean kappa by size:", np.round(growth[0], 3))
    cases = {
        "growth": growth,
        "average": np.broadcast_to(average, growth.shape),
        "0.53": np.full_like(growth, 0.53),
        "0.30": np.full_like(growth, 0.30),
    }
    days, index = np.unique(
        data["dates"].astype("datetime64[D]"), return_inverse=True
    )
    hours = np.bincount(index)
    # Resample dates as blocks, keeping all hours from each sampled date.
    draws = np.random.default_rng(8174).integers(
        len(days), size=(10000, len(days))
    )
    # One decimal for averages: finer digits depend on the integration rule.
    digits = 2 if args.hour else 1
    print("kappa   setting predicted   counted      bias       MAE")
    growth_errors = {}
    for name, kappa in cases.items():
        for column, percent in enumerate(data["sc"]):
            counts, intervals = predict(data, kappa, percent)
            measured = data["measured"][:, column]
            error = counts - measured
            scores = counts, measured, error, np.abs(error)
            means = "".join(f"{v.mean():10.{digits}f}" for v in scores)
            print(f"{name:7} {percent:.1f}%  {means}")
            if not args.hour:
                daily = np.bincount(index, weights=np.abs(error)) / hours
                print(f"        equal-date MAE: {daily.mean():.2f}")
                if name == "growth":
                    growth_errors[column] = np.abs(error)
                else:
                    # Pair each hour with itself before resampling dates.
                    delta = growth_errors[column] - np.abs(error)
                    total = np.bincount(index, weights=delta)
                    per_hour = total[draws].sum(1) / hours[draws].sum(1)
                    per_date = (total / hours)[draws].mean(1)
                    print("        MAE difference (growth minus this case)")
                    for label, value, sample in (
                        ("hour", delta.mean(), per_hour),
                        ("date", (total / hours).mean(), per_date),
                    ):
                        low, high = np.percentile(sample, [2.5, 97.5])
                        print(
                            f"        equal weight per {label}: {value:.2f}"
                            f" (95% interval {low:.2f} to {high:.2f})"
                        )
            if args.hour:
                spans = [f"{a:.2f}-{b:.2f} nm" for a, b in intervals[0]]
                print("        active:", ", ".join(spans) or "none")


if __name__ == "__main__":
    main()
