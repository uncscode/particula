"""Finite-particle sampling and calibrated power for a prospective sulfur-source tag."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import warp as wp
from constraints import check
from optical import SALTS
from particula.experimental_design import calibrate_test

BASE_SEED = 311247
PARTICLES = (64, 256)
REPLICATES = (1, 3, 6, 12)
NULL = 0.52
ALPHA = (
    0.04  # Reserve headroom within the prespecified 5% false-positive budget.
)


@wp.kernel
def sample_grains(
    cdf: wp.array(dtype=wp.float64),
    sulfate: wp.array(dtype=wp.float64),
    needed: wp.array(dtype=wp.float64),
    q: float,
    dispersion: float,
    seed: int,
    sums: wp.array2d(dtype=wp.float64),
):
    sample = wp.tid()
    state = wp.rand_init(seed, sample)
    local_q = q + wp.where(wp.randf(state) < 0.5, -0.06, 0.06)
    total = wp.float64(0.0)
    tagged = wp.float64(0.0)
    lost = wp.float64(0.0)
    for i in range(256):
        idx = wp.min(
            wp.lower_bound(cdf, wp.float64(wp.randf(state))), cdf.shape[0] - 1
        )
        mass = sulfate[idx]
        label = wp.where(wp.randf(state) < local_q, 1.0, 0.0)
        share = wp.float64(local_q + dispersion * (label - local_q))
        total += mass
        tagged += mass * share
        if mass >= needed[idx] and needed[idx] > 0.0:
            if mass * (wp.float64(1.0) - share) < needed[idx]:
                lost += wp.float64(1.0)
        if i == 63 or i == 255:
            j = wp.where(i == 63, 0, 3)
            sums[sample, j] = total
            sums[sample, j + 1] = tagged
            sums[sample, j + 2] = lost


def experiments(device_data, trials, q, dispersion, seed, band_number):
    """Pool tag mass and total sulfate mass across independently prepared samples."""
    group = max(REPLICATES)
    sums = wp.empty((trials * group, 6), dtype=wp.float64, device="cuda:0")
    wp.launch(
        sample_grains,
        trials * group,
        [*device_data, q, dispersion, seed, sums],
        device="cuda:0",
    )
    records = sums.numpy().reshape(trials, group, 2, 3).cumsum(axis=1)
    scores = {}
    losses = {}
    for r in REPLICATES:
        for k, n in enumerate(PARTICLES):
            total, tagged, lost = records[:, r - 1, k, :].T
            assert np.all(total > 0) and np.all(tagged <= total * (1 + 1e-9))
            scores[r, n] = tagged / total
            losses[r, n] = band_number * lost / (n * r)
    return scores, losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--include-twelve", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    selected = json.loads((args.inputs / "optics/run.json").read_text())[
        "central"
    ]
    d, n, _, _, _, salt, need, active = check(
        "10July",
        3200,
        (selected["inner"], selected["outer"]),
        SALTS[selected["v_id"]],
    )
    mask = (d >= 75) & (d < 100) & (n > 0)
    band_n = n[mask].sum()
    assert (
        abs(n @ active - 152.80) < 0.02
        and abs(n[mask] @ active[mask] - 30.80) < 0.02
    )
    assert abs((n[mask] @ salt[mask]) / (n @ salt) - 0.0217851) < 1e-6
    weights = n[mask] / band_n
    cdf = weights.cumsum()
    cdf[-1] = 1.0
    device_data = [
        wp.array(a, dtype=wp.float64, device="cuda:0")
        for a in (cdf, salt[mask], need[mask])
    ]
    rows = []
    physical = []
    batches = 0
    for index, dispersion in enumerate([1.0] if args.confirm else [1.0, 0.5]):
        seed = args.seed + 100 * index

        def draw(q, offset):
            return experiments(
                device_data, args.trials, q, dispersion, seed + offset, band_n
            )

        cal, _ = draw(NULL, 0)
        null, _ = draw(NULL, 1)
        batches += 2
        for j, q in enumerate([0.62] if args.confirm else [0.56, 0.62, 0.70]):
            alt, losses = draw(q, 2 + j)
            batches += 1
            # Analytic expectation over the two sample states and two per-grain tags.
            expected = 0.0
            for local_q in (q - 0.06, q + 0.06):
                for label, prob in ((0.0, 1 - local_q), (1.0, local_q)):
                    tag = local_q + dispersion * (label - local_q)
                    removed = (
                        active[mask]
                        & (need[mask] > 0)
                        & (salt[mask] * (1 - tag) < need[mask])
                    )
                    expected += 0.5 * prob * (n[mask] @ removed)
            full = (12, 256)
            sim = losses[full]
            se = sim.std(ddof=1) / np.sqrt(len(sim))
            assert abs(sim.mean() - expected) < max(6 * se, 0.02)
            assert abs(alt[full].mean() - q) < max(
                0.002, 6 * alt[full].std() / np.sqrt(args.trials)
            )
            physical.append(
                dict(
                    dispersion=dispersion,
                    true_fraction=q,
                    expected_loss=expected,
                    simulated_loss=sim.mean(),
                    mc_se=se,
                    simulated_fraction=alt[full].mean(),
                )
            )
            for (r, count), samples in alt.items():
                if args.confirm and (
                    (r, count) != (6, 256)
                    and not (args.include_twelve and (r, count) == (12, 256))
                ):
                    continue
                for bias in [0.02] if args.confirm else [0.0, 0.02, 0.05]:
                    # Least favorable bias at each truth in the stated calibration class.
                    test = calibrate_test(
                        cal[r, count] + bias,
                        null[r, count] + bias,
                        samples - bias,
                        alpha=ALPHA,
                    )
                    rows.append(
                        dict(
                            samples=r,
                            particles=count,
                            dispersion=dispersion,
                            true_fraction=q,
                            bias_bound=bias,
                            trials=args.trials,
                            cutoff=test.threshold,
                            fp=test.table[0, 1],
                            tp=test.table[1, 1],
                            fpr=test.false_positive_rate,
                            fpr_lo=test.false_positive_interval[0],
                            fpr_hi=test.false_positive_interval[1],
                            power=test.power,
                            power_lo=test.power_interval[0],
                            power_hi=test.power_interval[1],
                        )
                    )
    pd.DataFrame(rows).to_csv(
        args.out / "rates.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(physical).to_csv(
        args.out / "loss.csv", index=False, float_format="%.10g"
    )
    meta = dict(
        device=str(wp.get_device("cuda:0").name),
        seed=args.seed,
        trials_per_arm=args.trials,
        batches=batches,
        simulated_campaigns=batches * args.trials,
        individual_particle_draws=batches * args.trials * 12 * 256,
        number_band_cm3=band_n,
        calibration_alpha=ALPHA,
        wall_seconds=time.monotonic() - start,
    )
    (args.out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
