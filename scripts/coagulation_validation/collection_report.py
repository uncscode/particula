"""Recompute uncertainty, classifications and figures from seed rows."""

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np
from scripts.coagulation_validation.collection import OUTPUT, SETTINGS

DOCS = Path("docs/studies/validation/coagulation/native-sampling")
MARGINS = dict(
    number=1,
    variance=2,
    one=0.75,
    two=0.75,
    four=0.75,
    eight=0.75,
    tail=0.08,
    cdf1=0.12,
    cdf2=0.12,
)


def estimate(rows, metric):
    """Return estimate and standard error across independent histories."""
    values = np.array(
        [
            float(row["number" if metric == "variance" else metric])
            for row in rows
        ]
    )
    if metric == "variance":
        # Plug-in fourth moment for the sampling variance of sample variance.
        n = len(values)
        variance = values.var(ddof=1)
        fourth = np.mean((values - values.mean()) ** 4)
        return variance, np.sqrt((fourth - (n - 3) / (n - 1) * variance**2) / n)
    return values.mean(), values.std(ddof=1) / np.sqrt(values.size)


def score(delta, width, margin):
    """Distinguish equivalence, clear bias and inconclusive evidence."""
    if abs(delta) + width <= margin:
        return "pass"
    if abs(delta) - width > margin:
        return "fail"
    return "unresolved"


def summarize():
    """Reject partial files and compare each cell with its own law's control."""
    groups = defaultdict(list)
    with gzip.open(OUTPUT / "runs.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            groups[row["law"], row["arm"]].append(row)
    arms = (
        ["reference"]
        + [f"sd-{n}-{s}" for n, s in SETTINGS]
        + [f"cap-{c}" for c in (8, 4, 2, 1)]
    )
    keys = [(law, arm) for law in ("constant", "settling") for arm in arms]
    if list(groups) != keys:
        raise ValueError("unexpected ensemble arms")
    for index, ((law, arm), rows) in enumerate(groups.items()):
        start = 28540000 + 10000 * index
        if [int(row["seed"]) for row in rows] != list(
            range(start, start + (2048 if arm == "reference" else 256))
        ):
            raise ValueError("incomplete or duplicated seeds")
        for metric in [*MARGINS, "mergers", "seconds", "jumps"]:
            if metric == "jumps" and arm.startswith("sd"):
                continue
            value, se = estimate(rows, metric)
            result = dict(
                law=law, arm=arm, metric=metric, estimate=value, se=se
            )
            if metric in MARGINS and arm != "reference":
                ref, ref_se = estimate(groups[law, "reference"], metric)
                delta = value - ref
                width = 1.96 * np.hypot(se, ref_se)
                result.update(
                    bias=delta,
                    low=delta - width,
                    high=delta + width,
                    margin=MARGINS[metric],
                    decision=score(delta, width, MARGINS[metric]),
                )
            yield result


def plot(rows, law):
    """Show signed differences and pointwise uncertainty in natural units."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 4, figsize=(10, 5), sharey=True, layout="constrained"
    )
    for ax, metric, title in zip(
        axes,
        ("number", "variance", "tail", "cdf2"),
        (
            "Number (drops)",
            "Variance (drops²)",
            "Tail mass fraction",
            "Onset by 1 s",
        ),
        strict=True,
    ):
        cells = [
            r
            for r in rows
            if r["law"] == law and r["metric"] == metric and "bias" in r
        ]
        margin = MARGINS[metric]
        ax.axvspan(-margin, margin, color="#e1f1ed")
        ax.axvline(0, color="#516469", lw=0.8)
        for i, row in enumerate(cells):
            ax.errorbar(
                row["bias"],
                i,
                xerr=row["high"] - row["bias"],
                fmt="o",
                ms=4,
                color="#184d77" if i < 9 else "#ae490a",
            )
        for edge in (2.5, 5.5, 8.5):
            ax.axhline(edge, color=".85", lw=0.8)
        ax.set_title(title, fontsize=11)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.set_yticks(
            range(13),
            [f"{6 if n == 2 else n + 8} slots · {s} steps" for n, s in SETTINGS]
            + [f"Cap {c}" for c in (8, 4, 2, 1)],
        )
    axes[0].invert_yaxis()
    fig.supxlabel(
        "Bias vs. resolved drops   •   95% intervals   •   shaded tolerance",
        fontsize=10,
    )
    fig.savefig(DOCS / f"collection-{law}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    results = list(summarize())
    with (OUTPUT / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "law",
                "arm",
                "metric",
                "estimate",
                "se",
                "bias",
                "low",
                "high",
                "margin",
                "decision",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(results)
    for name in ("constant", "settling"):
        plot(results, name)
