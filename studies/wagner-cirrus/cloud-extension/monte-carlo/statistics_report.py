# %% Sampling error, physical spread, numerical stability and practical effect sizes.
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, t
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def reversal(d):
    return d.initial_pp * d.final_pp < 0


def summarize(x):
    valid = x[x.valid]
    event = reversal(valid)
    n = len(valid)
    k = int(event.sum())
    lo, hi = binomtest(k, n).proportion_ci(method="wilson")
    return dict(
        n=len(x),
        eligible=n,
        excluded=len(x) - n,
        entry_dried_blocks=int((valid.initial_pp < 0).sum()),
        rev=k,
        proportion=k / n,
        wilson_low=lo,
        wilson_high=hi,
        both_clear=int(valid.both_clear.sum()),
        q025=valid.final_pp.quantile(0.025),
        median=valid.final_pp.median(),
        q975=valid.final_pp.quantile(0.975),
        mean=valid.final_pp.mean(),
        initial_median=valid.initial_pp.median(),
        positive_big=(valid.final_pp > 0.1).mean(),
        negative_big=(valid.final_pp < -0.1).mean(),
        sublimation=(valid.sublimed_d > valid.sublimed_c).mean(),
        fallout=(valid.settled_c > valid.settled_d).mean(),
        mechanism=(
            (valid.sublimed_d > valid.sublimed_c)
            & (valid.settled_c > valid.settled_d)
        ).mean(),
        small_absolute=(valid.final_pp.abs() <= 0.005).mean(),
        dried_tail=valid.above_tail_d.mean(),
        sub_d=valid.sublimed_d.median(),
        sub_c=valid.sublimed_c.median(),
        fall_d=valid.settled_d.median(),
        fall_c=valid.settled_c.median(),
    )


def main():
    d = pd.read_csv(OUT / "production.csv.gz")
    arms = pd.DataFrame(
        [dict(arm=arm, **summarize(v)) for arm, v in d.groupby("arm")]
    )
    seeds = pd.DataFrame(
        [
            dict(arm=a, seed=s, **summarize(v))
            for (a, s), v in d.groupby(["arm", "seed"])
        ]
    )
    arms.to_csv(OUT / "arm-summary.csv", index=False)
    seeds.to_csv(OUT / "seed-summary.csv", index=False)
    held = pd.read_csv(OUT / "confirmation.csv.gz")
    held_kinetic = pd.read_csv(OUT / "kinetic-confirm.csv")
    assert set(d.seed).isdisjoint(held.seed) and set(held.seed) == set(
        held_kinetic.seed
    )
    confirmed = []
    for label, group in [("threshold GPU", held)] + [
        (str(law), v) for law, v in held_kinetic.groupby("pool")
    ]:
        v = group[group.valid]
        events = int(reversal(v).sum())
        ci = binomtest(events, len(v)).proportion_ci(method="wilson")
        confirmed.append(
            dict(
                law=label,
                n=len(group),
                eligible=len(v),
                reversals=events,
                probability=events / len(v),
                wilson_lo=ci.low,
                wilson_hi=ci.high,
                median=v.final_pp.median(),
                positive_big=(v.final_pp > 0.1).sum(),
                negative_big=(v.final_pp < -0.1).sum(),
            )
        )
    pd.DataFrame(confirmed).to_csv(
        OUT / "independent-confirmation.csv", index=False
    )
    k = pd.read_csv(OUT / "kinetic.csv")
    kinetic = []
    for pool, v in k.groupby("pool"):
        event = reversal(v)
        ci = binomtest(int(event.sum()), len(v)).proportion_ci(method="wilson")
        kinetic.append(
            dict(
                pool=pool,
                n=len(v),
                entry_dried_blocks=(v.initial_pp < 0).sum(),
                rev=event.sum(),
                proportion=event.mean(),
                wilson_low=ci.low,
                wilson_high=ci.high,
                median=v.final_pp.median(),
                low=v.final_pp.quantile(0.025),
                high=v.final_pp.quantile(0.975),
                positive_big=(v.final_pp > 0.1).mean(),
                negative_big=(v.final_pp < -0.1).mean(),
            )
        )
    pd.DataFrame(kinetic).to_csv(OUT / "kinetic-summary.csv", index=False)
    kj = pd.read_csv(OUT / "kinetic-joint.csv")
    rows = []
    for pool, group in kj.groupby("pool"):
        vj = group[group.valid]
        event = reversal(vj)
        corrected = vj.merge(
            kj[kj.pool.eq(0)][["seed", "draw", "final_pp"]],
            on=["seed", "draw"],
            suffixes=("", "_threshold"),
        )
        delta = corrected.final_pp - corrected.final_pp_threshold
        ci = binomtest(int(event.sum()), len(vj)).proportion_ci(method="wilson")
        rows.append(
            dict(
                pool=pool,
                eligible=len(vj),
                excluded=len(group) - len(vj),
                reversals=int(event.sum()),
                ties=(vj.final_pp == 0).sum(),
                positive_big=(vj.final_pp > 0.1).sum(),
                negative_big=(vj.final_pp < -0.1).sum(),
                median=vj.final_pp.median(),
                lower=vj.final_pp.quantile(0.025),
                upper=vj.final_pp.quantile(0.975),
                wilson_low=ci.low,
                wilson_high=ci.high,
                median_change_relative_to_threshold=delta.median(),
                larger_than_threshold=(delta > 0).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "kinetic-joint-summary.csv", index=False)
    v = d.query("arm=='joint' and valid")
    factors = []
    for col in ["water", "replace", "rh", "h_d", "h_c", "scale_d", "scale_c"]:
        rho = spearmanr(v[col], v.final_pp).statistic
        groups = pd.qcut(v[col], 4, labels=False)
        for group, subset in v.groupby(groups):
            factors.append(
                dict(
                    input=col,
                    quartile=int(group) + 1,
                    n=len(subset),
                    mean_input=subset[col].mean(),
                    spearman=rho,
                    median_pp=subset.final_pp.median(),
                    freq=reversal(subset).mean(),
                )
            )
    pd.DataFrame(factors).to_csv(OUT / "drivers.csv", index=False)
    fine = pd.read_csv(OUT / "refined.csv.gz")
    f = fine.merge(
        d,
        on=["arm", "seed", "draw"],
        suffixes=("_fine", "_base"),
        validate="one_to_one",
    )
    assert len(f) == len(fine)
    kf = pd.read_csv(OUT / "kinetic-refine.csv").merge(
        k,
        on=["seed", "draw", "pool"],
        suffixes=("_fine", "_base"),
        validate="one_to_one",
    )
    repeat = pd.read_csv(OUT / "repeat.csv.gz")
    baseline = d[
        d.seed.eq(repeat.seed.iloc[0]) & d.arm.isin(repeat.arm.unique())
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(repeat, baseline, check_exact=True)
    checks = []

    def compare(table, groups):
        for variant, g in table.groupby(groups):
            delta = abs(g.final_pp_fine - g.final_pp_base)
            checks.append(
                dict(
                    variant=str(variant),
                    n=len(g),
                    end_diff_median_pp=delta.median(),
                    end_diff_95th_pp=delta.quantile(0.95),
                    end_diff_max_pp=delta.max(),
                    sign_swaps=(
                        (g.final_pp_fine > 0) != (g.final_pp_base > 0)
                    ).sum(),
                    positive_threshold_swaps=(
                        (g.final_pp_fine > 0.1) != (g.final_pp_base > 0.1)
                    ).sum(),
                    negative_threshold_swaps=(
                        (g.final_pp_fine < -0.1) != (g.final_pp_base < -0.1)
                    ).sum(),
                    fine_reversal=(
                        (g.final_pp_fine * g.initial_pp_fine) < 0
                    ).mean(),
                    coarse_reversal=(
                        (g.final_pp_base * g.initial_pp_base) < 0
                    ).mean(),
                )
            )

    compare(f, "arm")
    compare(kf, "pool")
    jf = pd.read_csv(OUT / "kinetic-joint-refine.csv").merge(
        kj,
        on=["seed", "draw", "pool"],
        suffixes=("_fine", "_base"),
        validate="one_to_one",
    )
    assert np.array_equal(jf.valid_fine, jf.valid_base)
    jf = jf[jf.valid_base].copy()
    jf["law"] = jf.pool.map(lambda x: "joint " + str(x))
    compare(jf, "law")
    pd.DataFrame(checks).to_csv(OUT / "refinement.csv", index=False)
    seedmeans = seeds[seeds.arm == "joint"]["mean"]
    hw = t.ppf(0.975, len(seedmeans) - 1) * seedmeans.sem()
    meta = {
        "pairs": len(d),
        "unique_seed_draws": d[["seed", "draw"]].drop_duplicates().shape[0],
        "fixed_seed_exact_pairs": len(repeat),
        "max_budget_error": float(d.budget_error.max()),
        "joint_mean_pp": v.final_pp.mean(),
        "mean_mc_95": (seedmeans.mean() - hw, seedmeans.mean() + hw),
        "joint_seed_fraction_range": list(
            seeds.query("arm=='joint'").proportion.agg(["min", "max"])
        ),
        "maximum_reversed_pp": v.loc[reversal(v), "final_pp"].max(),
    }
    (OUT / "verification.json").write_text(json.dumps(meta, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for frame, label, color in [
        (v, "Threshold, both uncertainties", "#24617b"),
        (k.query("pool==0"), "Threshold, pulse uncertainty", "#687a83"),
        (
            kj.query("pool==.3 and valid"),
            "Time-dependent, both uncertainties (30% susceptible)",
            "#ad592c",
        ),
    ]:
        vals = np.sort(frame.final_pp)
        ax.plot(
            vals,
            np.arange(1, len(vals) + 1) / len(vals),
            label=label,
            color=color,
            lw=2,
        )
    ax.axvline(0, color="0.3", linewidth=1)
    ax.axvline(0.1, ls=":", color="0.5")
    ax.set(
        xlabel="Freeze-dried minus re-compacted transmission (percentage points)",
        ylabel="Fraction of pairs at or below value",
        ylim=(0, 1.02),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "transmission.png", dpi=170)
    print(
        arms[
            [
                "arm",
                "eligible",
                "proportion",
                "q025",
                "median",
                "q975",
                "positive_big",
                "negative_big",
                "mechanism",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(meta)


if __name__ == "__main__":
    main()
