# %%
"""Compare two estimators of ice-cloud extinction on matched flight dates."""

import csv
import hashlib
from pathlib import Path

import numpy as np
from particula.experimental_design import calibrate_test
from scipy.stats import binom, binomtest

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "../../cloud-extension/observations/paired.csv"
SHA = "15bb50efbc8a41cbd7fba93811d82b660cb99e1ca64a53c7c24f9a3e425abdde"
SEED = 580319
ALPHA = 0.05
DRAWS = 100000
DENSITY = 917


def save_csv(name, rows):
    """Export named results with their stable column order."""
    with (HERE / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def models(a):
    """Return equal-sphere and area-based extinction in inverse kilometres."""
    rho = DENSITY
    mass = a["pms_iwc_g_m3"] * 1e-3
    number = a["pms_n_cm3"] * 1e6
    size = a["pms_deff_um"] * 1e-6
    area = 1000 * 3 * mass / (rho * size)
    mono_size = (6 * mass / (np.pi * rho * number)) ** (1 / 3)
    mono = 1000 * np.pi / 2 * number * mono_size**2
    return mono, area


def date_results(a, gain):
    """Retain matched times while estimating one effect per date."""
    dates = np.unique(a[["hemisphere_north", "date_ddmmyy"]])
    output = []
    for hemisphere, date in dates.tolist():
        mask = (a["hemisphere_north"] == hemisphere) & (
            a["date_ddmmyy"] == date
        )
        data = a[mask]
        mono, area = models(data)
        observed = gain * data["np_ext_km_inv"]
        if np.any((area <= 0) | (observed <= 0) | (mono <= 0)):
            raise ValueError("A logarithmic loss requires positive extinction")
        m = np.abs(np.log(mono / observed))
        ar = np.abs(np.log(area / observed))
        delta = m - ar
        output.append(
            dict(
                hemisphere="N" if hemisphere else "S",
                date=f"{int(date):06d}",
                seconds=len(data),
                gain=gain,
                median_improvement=np.median(delta),
                median_mono_logloss=np.median(m),
                median_area_logloss=np.median(ar),
                abs_error_reduction_km1=np.median(
                    abs(mono - observed) - abs(area - observed)
                ),
                median_mono_abs_error_km1=np.median(abs(mono - observed)),
                median_area_abs_error_km1=np.median(abs(area - observed)),
                fraction_seconds_area_better=float(np.mean(delta > 0)),
            )
        )
    return output


def inference(rows, rng, group):
    """Test date signs and resample whole-date effects."""
    d = np.array([x["median_improvement"] for x in rows])
    positive = int(np.sum(d > 0))
    n_sign = int(np.sum(d != 0))
    test = binomtest(positive, n_sign, 0.5, alternative="two-sided")
    ci = test.proportion_ci(0.95, method="exact")
    med = np.median(d)
    interval = np.quantile(
        np.median(rng.choice(d, (DRAWS, len(d)), replace=True), axis=1),
        [0.025, 0.975],
    )
    return dict(
        group=group,
        gain=rows[0]["gain"],
        dates=len(rows),
        seconds=sum(x["seconds"] for x in rows),
        wins=positive,
        ties=len(d) - n_sign,
        win_fraction_low=ci.low,
        win_fraction_high=ci.high,
        sign_p=test.pvalue,
        median_improvement=med,
        boot_p025=interval[0],
        boot_p975=interval[1],
        median_error_factor_ratio=np.exp(med),
        factor25_wins=int(np.sum(d >= np.log(1.25))),
        median_abs_error_reduction_km1=np.median(
            [x["abs_error_reduction_km1"] for x in rows]
        ),
        median_day_mono_abs_error_km1=np.median(
            [x["median_mono_abs_error_km1"] for x in rows]
        ),
        median_day_area_abs_error_km1=np.median(
            [x["median_area_abs_error_km1"] for x in rows]
        ),
    )


def power(seed):
    """Compare exact and simulated rejection probabilities by design."""

    def rejected(n):
        return np.array(
            [j for j in range(n + 1) if binomtest(j, n).pvalue <= ALPHA]
        )

    by_design = []
    sample_sizes = {6, 9, 15, 30}
    for q in [0.75, 0.9]:
        n = next(
            n
            for n in range(2, 140)
            if binom.pmf(rejected(n), n, q).sum() >= 0.8
        )
        sample_sizes.add(n)
    for n, design_seed in zip(
        sorted(sample_sizes), seed.spawn(len(sample_sizes)), strict=True
    ):
        draws = [np.random.default_rng(v) for v in design_seed.spawn(4)]

        def score(r, p, units=n):
            return abs(r.binomial(units, p, DRAWS) - units / 2)

        cal, null = score(draws[0], 0.5), score(draws[1], 0.5)
        reject = rejected(n)
        for q, rng in zip([0.75, 0.9], draws[2:], strict=True):
            fitted = calibrate_test(cal, null, score(rng, q), alpha=ALPHA)
            by_design.append(
                dict(
                    dates=n,
                    true_date_win_prob=q,
                    reject_low=int(max(reject[reject < n / 2])),
                    reject_high=int(min(reject[reject > n / 2])),
                    null_exact=float(binom.pmf(reject, n, 0.5).sum()),
                    power_exact=float(binom.pmf(reject, n, q).sum()),
                    particula_strict_threshold=fitted.threshold,
                    MC_reps=DRAWS,
                    false_positive=int(fitted.table[0, 1]),
                    false_positive_low=fitted.false_positive_interval[0],
                    false_positive_high=fitted.false_positive_interval[1],
                    true_positive=int(fitted.table[1, 1]),
                    power_low=fitted.power_interval[0],
                    power_high=fitted.power_interval[1],
                )
            )
    return by_design


def main():
    """Verify the source selection, then generate all analysis tables."""
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected source digest")
    a = np.genfromtxt(SOURCE, delimiter=",", names=True)
    stamps = a[["hemisphere_north", "time_hhmmss", "date_ddmmyy"]]
    if len(a) != 6054 or len(np.unique(stamps)) != 6054:
        raise ValueError("Unexpected count of unique flight observations")
    seeds = np.random.SeedSequence(SEED).spawn(2)
    rng = np.random.default_rng(seeds[0])
    all_days = []
    summaries = []
    for gain in [1.0, 0.75, 1.25]:
        days = date_results(a, gain)
        all_days.extend(days)
        summaries.append(inference(days, rng, "all dates"))
        if gain == 1.0:
            for name, keep in [
                ("North", lambda r: r["hemisphere"] == "N"),
                ("South", lambda r: r["hemisphere"] == "S"),
                ("at least 60 seconds", lambda r: r["seconds"] >= 60),
            ]:
                summaries.append(
                    inference([r for r in days if keep(r)], rng, name)
                )
    save_csv("dates.csv", all_days)
    save_csv("inference.csv", summaries)
    save_csv("design.csv", power(seeds[1]))


if __name__ == "__main__":
    main()
