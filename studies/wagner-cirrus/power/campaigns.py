"""Calibrate and validate one-sided campaign-mean tests for the 20-minute endpoint."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from particula.experimental_design import calibrate_test

ROOT = Path(__file__).resolve().parent
B = 30000
RUNS = [1, 2, 4, 8, 16, 32, 48, 64]
SIGMAS = [0.05, 0.10, 0.20]
BIASES = [0.0, 0.02, 0.05, 0.10]
SPLITS = ["calibrate", "evaluate", "confirm", "recalibrate", "replication"]
SCANS = ["central", "dried_high", "dried_low"]
ALPHA = 0.03


def interval(trues):
    count = int(trues.sum())
    lo, hi = binomtest(count, len(trues)).proportion_ci(method="wilson")
    return [count, float(trues.mean()), lo, hi]


def draw_means(values, n, rng):
    """Independent simulated campaigns conditional on the finite calculated bank."""
    indices = rng.integers(len(values), size=(B, n))
    return values[indices].mean(axis=1)


def main():
    bank = pd.read_csv(ROOT / "campaign-bank.csv.gz")
    detail = []
    thresholds = []
    sensitivity = []
    for n in RUNS:
        means = {}
        noise = {}
        for si, split in enumerate(SPLITS):
            for ci, scan in enumerate(SCANS):
                for law in [0, 0.3]:
                    rng = np.random.default_rng(
                        np.random.SeedSequence(
                            [78214, n, si, ci, int(100 * law)]
                        )
                    )
                    physical = bank[
                        (bank.split == split)
                        & (bank.scan == scan)
                        & (bank.pool == law)
                    ].final_pp.to_numpy()
                    means[split, scan, law] = draw_means(physical, n, rng)
                    noise[split, scan, law] = rng.normal(
                        0.0, 1 / np.sqrt(n), size=B
                    )
        for sigma in SIGMAS:
            readings = {k: m + sigma * noise[k] for k, m in means.items()}
            for bias in BIASES:
                cuts = {}
                for split in ["calibrate", "recalibrate"]:
                    # Native finite-simulation order statistic, largest cutoff over the nuisance settings.
                    cuts[split] = max(
                        calibrate_test(
                            readings[split, sc, 0] + bias,
                            readings["evaluate", sc, 0] + bias,
                            readings["evaluate", sc, 0.3] - bias,
                            alpha=ALPHA,
                        ).threshold
                        for sc in SCANS
                    )
                cutoff = cuts["calibrate"]
                thresholds.append(
                    dict(
                        n=n,
                        sigma=sigma,
                        bias=bias,
                        cutoff=cutoff,
                        independent_calibration=cuts["recalibrate"],
                    )
                )
                for split in ["evaluate", "confirm", "replication"]:
                    for sc in SCANS:
                        fp = interval(readings[split, sc, 0] + bias > cutoff)
                        tp = interval(readings[split, sc, 0.3] - bias > cutoff)
                        detail.append(
                            dict(
                                n=n,
                                sigma=sigma,
                                bias=bias,
                                split=split,
                                scan=sc,
                                cutoff=cutoff,
                                experiments=B,
                                fp=fp[0],
                                false_positive=fp[1],
                                f_lo=fp[2],
                                f_hi=fp[3],
                                tp=tp[0],
                                power=tp[1],
                                p_lo=tp[2],
                                p_hi=tp[3],
                            )
                        )
                if sigma == 0.10 and bias == 0.02:
                    for sc in SCANS:
                        sensitivity.append(
                            dict(
                                n=n,
                                scan=sc,
                                fp=(
                                    readings["confirm", sc, 0] + bias
                                    > cuts["recalibrate"]
                                ).mean(),
                                power=(
                                    readings["confirm", sc, 0.3] - bias
                                    > cuts["recalibrate"]
                                ).mean(),
                            )
                        )
    results = pd.DataFrame(detail)
    results.to_csv(ROOT / "campaign-results.csv", index=False)
    thresh = pd.DataFrame(thresholds)
    thresh.to_csv(ROOT / "cutoffs.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(ROOT / "recalibration.csv", index=False)
    designs = (
        results.groupby(["split", "n", "sigma", "bias"])
        .agg(
            worst_fpr=("false_positive", "max"),
            fpr_upper=("f_hi", "max"),
            worst_power=("power", "min"),
            power_lower=("p_lo", "min"),
        )
        .reset_index()
    )
    designs.to_csv(ROOT / "design-grid.csv", index=False)
    passing = designs.query(
        "split=='evaluate' and sigma==.10 and bias==.02 and fpr_upper<.05 and power_lower>=.8"
    )
    if len(passing) == 0:
        print("No baseline design qualifies")
        return
    n = int(passing.n.min())
    cut = thresh.query("n==@n and sigma==.1 and bias==.02").cutoff.iloc[0]
    # Two further central-calibration susceptible fractions, from the original independent pulse ensemble.
    earlier = pd.read_csv(
        ROOT.parent / "cloud-extension/monte-carlo/results/kinetic.csv"
    )
    rivals = []
    for pool, items in earlier.groupby("pool"):
        rng = np.random.default_rng([299803, int(pool * 100)])
        signal = draw_means(items.final_pp.to_numpy(), n, rng)
        decision = (
            signal
            + rng.normal(0, 0.1 / np.sqrt(n), B)
            + (0.02 if pool == 0 else -0.02)
            > cut
        )
        rivals.append(
            dict(
                pool=pool,
                n=n,
                calls=int(decision.sum()),
                experiments=B,
                rate=decision.mean(),
            )
        )
    pd.DataFrame(rivals).to_csv(ROOT / "susceptibility.csv", index=False)
    print(
        designs.query("sigma==.10 and bias==.02")
        .round(4)
        .to_string(index=False)
    )
    print("Selection", n, "cutoff", cut)
    (ROOT / "selection.json").write_text(
        json.dumps(
            {
                "paired_preparations": n,
                "cutoff_pp": cut,
                "campaigns_per_truth": B,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
