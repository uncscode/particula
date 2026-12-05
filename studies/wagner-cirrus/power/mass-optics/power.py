# %% Independent paired campaign design for the 15-minute ice/optics signal.
"""Test a two-endpoint union null using precomputed Particula trajectories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from particula import experimental_design as ed

HERE = Path(__file__).resolve().parent
SOURCE = (
    HERE.parents[1] / "cloud-extension/monte-carlo/pulse/results/series.csv"
)
NAMES = ("compact_minus_dried_mass", "dried_minus_compact_attenuation")
UNITS = ("mg/m3", "percentage points")
ALPHA = 0.045
SAMPLES = 100_000
SEED = 202612051237
NGRID = [1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 256]
# Pair-level readout + preparation SD, then differential calibration SD.
BASE = (0.02, 0.10, 0.004, 0.020)
SCENARIOS = {
    "reference": (500 / np.cos(np.pi / 4), BASE, 0.0),
    "less_pair_noise": (
        500 / np.cos(np.pi / 4),
        (0.01, 0.05, 0.004, 0.02),
        0.0,
    ),
    "larger_drift": (500 / np.cos(np.pi / 4), (0.02, 0.10, 0.009, 0.05), 0.0),
    "no_drift": (500 / np.cos(np.pi / 4), (0.02, 0.10, 0.0, 0.0), 0.0),
    "corr_minus": (500 / np.cos(np.pi / 4), BASE, -0.6),
    "corr_plus": (500 / np.cos(np.pi / 4), BASE, 0.6),
    "physical_500m": (500.0, BASE, 0.0),
    "physical_100m": (100.0, BASE, 0.0),
    "physical_10m": (10.0, BASE, 0.0),
    "physical_1m": (1.0, BASE, 0.0),
    "high_precision_10m": (10.0, (0.02, 0.002, 0.004, 0.0004), 0.0),
    "high_precision_1m": (1.0, (0.02, 0.002, 0.004, 0.0004), 0.0),
    "bounded_base": (500 / np.cos(np.pi / 4), BASE, 0.0),
}


def expected(path_m):
    """Compute the paired 900 s response using the actual beam length."""
    x = (
        pd.read_csv(SOURCE)
        .query('scenario=="dry" and time_s==900 and dt_s==.5')
        .set_index("coating")
    )
    s = x.loc[["compact", "dried"]]
    attenuation = -100 * np.expm1(-s.tau804.to_numpy() * path_m / 500.0)
    target = np.array(
        [
            s.IWC_mg_m3.iloc[0] - s.IWC_mg_m3.iloc[1],
            attenuation[1] - attenuation[0],
        ]
    )
    signals = ed.Signals([[900.0, 900.0]], NAMES, UNITS, [target])
    return signals, dict(
        path_m=path_m,
        mass_compact=s.IWC_mg_m3.iloc[0],
        mass_dried=s.IWC_mg_m3.iloc[1],
        atten_compact_pp=attenuation[0],
        atten_dried_pp=attenuation[1],
        mass_contrast=target[0],
        atten_contrast_pp=target[1],
    )


def ci(mask):
    """Wilson interval for the number of simulated experiments declaring both signs."""
    y = mask.sum()
    n = mask.size
    p = y / n
    z = norm.ppf(0.975)
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    width = z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [int(y), float(p), max(0.0, mid - width), min(1.0, mid + width)]


def draws(rng, n, sd, drift, rho, k):
    """Draw exact paired campaign means for a Gaussian error model.

    Averaging n independent pairs divides the random covariance by n.
    One common differential offset is drawn per whole campaign.
    """
    z = rng.normal(size=(k, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho * rho) * z[:, 1]
    return z * sd / np.sqrt(n) + rng.normal(size=(k, 2)) * drift


def evaluate(sc_id, n, repetition):
    name, (path, params, rho) = list(SCENARIOS.items())[sc_id]
    rngs = [
        np.random.default_rng(
            np.random.SeedSequence(SEED, spawn_key=(repetition, sc_id, n, j))
        )
        for j in range(8)
    ]
    pred, _ = expected(path)
    signal = pred.values[0]
    sd = np.array(params[:2])
    drift = np.array(params[2:])
    bounded = name == "bounded_base"
    # With fixed, unknown offsets, calibrate at the most favorable null bias
    # and score power at the least favorable alternative bias in the box.
    null_bias = drift if bounded else np.zeros(2)
    alt_bias = -drift if bounded else np.zeros(2)
    draw_drift = np.zeros(2) if bounded else drift
    samples = [draws(r, n, sd, draw_drift, rho, SAMPLES) for r in rngs[:6]]
    cal, validation, alt = samples[:3]
    power_draws = alt + signal + alt_bias
    margins = []
    for j in range(2):
        m = ed.calibrate_test(
            cal[:, j] + null_bias[j],
            validation[:, j] + null_bias[j],
            power_draws[:, j],
            alpha=ALPHA,
        )
        margins.append(m)
    crit = np.array([m.threshold for m in margins])
    truths = {
        # As the nonnull component tends to infinity, only the null
        # component can fail the joint rule. These are the least-favorable faces.
        "mass_null_limit": (validation[:, 0] + null_bias[0]) > crit[0],
        "optical_null_limit": (validation[:, 1] + null_bias[1]) > crit[1],
        "mass_null_finite": (
            (samples[3] + [0, signal[1]] + null_bias) > crit
        ).all(axis=1),
        "optical_null_finite": (
            (samples[4] + [signal[0], 0] + null_bias) > crit
        ).all(axis=1),
        "both_zero": ((samples[5] + null_bias) > crit).all(axis=1),
        "target": (power_draws > crit).all(axis=1),
    }
    row = dict(
        scenario=name,
        n_pairs=n,
        replicate=repetition,
        path_m=path,
        samples=SAMPLES,
        rho_pair=rho,
        pair_mass_sd=sd[0],
        pair_atten_sd=sd[1],
        drift_mass=drift[0],
        drift_atten=drift[1],
        mass_threshold=crit[0],
        atten_threshold=crit[1],
        effect_mass=signal[0],
        effect_atten=signal[1],
        marginal_mass_power=margins[0].power,
        marginal_atten_power=margins[1].power,
    )
    for label, result in truths.items():
        for suffix, v in zip(
            ["count", "rate", "lower95", "upper95"], ci(result), strict=True
        ):
            row[f"{label}_{suffix}"] = v
    if rho == 0:
        se = np.sqrt(sd**2 / n + draw_drift**2)
        analytical = norm.sf((crit - signal - alt_bias) / se).prod()
        assert abs(analytical - row["target_rate"]) < 0.008
        row["conditional_analytical_joint"] = analytical
    return row


def native_check():
    """Check campaign sharing and pair-level precision with native instrument draws."""
    signals, _ = expected(500 / np.cos(np.pi / 4))
    sd = np.array(BASE[:2])
    drift = np.array(BASE[2:])
    inst = ed.InstrumentUncertainty(
        NAMES, run_cov=np.diag(sd**2), campaign_cov=np.diag(drift**2)
    )
    shared = ed.InstrumentUncertainty(NAMES, campaign_cov=np.diag(drift**2))
    one = shared.observe(signals, seed=31, campaign_id=9, run_id=0)
    two = shared.observe(signals, seed=31, campaign_id=9, run_id=77)
    np.testing.assert_array_equal(one.observed.values, two.observed.values)
    draws = np.array(
        [
            [
                inst.observe(
                    signals, seed=SEED, campaign_id=c, run_id=j
                ).observed.values[0]
                for j in range(4)
            ]
            for c in range(2048)
        ]
    )
    estimated = draws.mean(axis=1).std(axis=0, ddof=1)
    target = np.sqrt(sd**2 / 4 + drift**2)
    assert np.allclose(estimated, target, rtol=0.07)
    return pd.DataFrame(
        {
            "channel": NAMES,
            "native_sd_of_four_pair_means": estimated,
            "analytical_sd": target,
        }
    )


def collection_checks(out):
    """Bound Poisson mass-sampling variance and emulate ideal radius cutoffs."""
    groups = pd.read_csv(SOURCE.with_name("size_groups.csv")).query(
        'scenario=="dry" and time_s==900 and dt_s==.5 and grouping=="instantaneous"'
    )
    ordered = ["<10", "10–25", "25–50", "50–100", "≥100"]
    available = groups.pivot(
        index="radius_group_um", columns="coating", values="IWC_mg_m3"
    ).loc[ordered]
    cumulative = available.cumsum().reset_index(drop=True)
    cumulative.insert(0, "upper_radius_um", [10, 25, 50, 100, np.inf])
    cumulative["mass_contrast"] = cumulative.compact - cumulative.dried
    cumulative.to_csv(out / "collection-cutoffs.csv", index=False)
    numbers = groups.ice_L.to_numpy()
    weights = np.divide(
        groups.IWC_mg_m3.to_numpy() ** 2,
        numbers,
        out=np.zeros_like(numbers),
        where=numbers > 0,
    )
    # Cauchy–Schwarz: assigning each crystal its group mean mass can only
    # reduce this compound Poisson variance, expressed for 1 L per coating.
    concentration = groups.groupby("coating").ice_L.sum()
    rows = []
    for sd in [0.01, 0.02]:
        volume = weights.sum() / sd**2
        rows.append(
            dict(
                pair_mass_sd=sd,
                min_volume_L_per_coating=volume,
                expected_compact_count=volume * concentration.compact,
                expected_dried_count=volume * concentration.dried,
            )
        )
    pd.DataFrame(rows).to_csv(out / "collection-volume.csv", index=False)


def qualifies(f, level):
    return (
        (f.target_lower95 >= level)
        & (f.mass_null_limit_upper95 <= 0.05)
        & (f.optical_null_limit_upper95 <= 0.05)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [expected(i)[1] for i in sorted({s[0] for s in SCENARIOS.values()})]
    ).to_csv(out / "signals.csv", index=False)
    collection_checks(out)
    native_check().to_csv(out / "native-instrument.csv", index=False)
    rows = [evaluate(i, n, 0) for i in range(len(SCENARIOS)) for n in NGRID]
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "designs.csv", index=False)
    to_confirm = set()
    for sc in SCENARIOS:
        g = grid[grid.scenario == sc]
        for level in [0.8, 0.9]:
            subset = g[qualifies(g, level)]
            if len(subset):
                to_confirm.add((sc, int(subset.n_pairs.min())))
    confirmations = pd.DataFrame(
        [
            evaluate(list(SCENARIOS).index(key), n, 1)
            for key, n in sorted(to_confirm)
        ]
    )
    confirmations.to_csv(out / "confirmations.csv", index=False)
    print(
        confirmations[
            [
                "scenario",
                "n_pairs",
                "target_rate",
                "target_lower95",
                "target_upper95",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
