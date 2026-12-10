# %%
"""Compare a flight-specific microscopy classification with campaign estimates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from constraints import pop
from study import CLASS, ERROR, MODES


def shares(d, n, volatile):
    near = (d >= 80) & (d <= 84)
    all_ccn = d >= 82
    # These two definitions bracket counting fine refractory inclusions in
    # volatile-dominated grains. The paper does not supply a conversion.
    return [
        n[band & (volatile >= cutoff)].sum() / n[band].sum()
        for cutoff in [1.0, 0.70]
        for band in [near, all_ccn]
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    table = pd.read_csv(args.root / "uncertainty/uncertainty.csv").set_index("draw")
    rng = np.random.default_rng(202612091)
    rows = []
    for k in table.index:
        m = MODES["10July"] + rng.uniform(-1, 1, (3, 3)) * ERROR
        cl = np.array([rng.dirichlet(x * nn + 0.5) for x, nn in zip(CLASS, [55, 172])])
        vclass = [
            rng.uniform(0, 0.10),
            rng.uniform(0.10, 0.70),
            rng.uniform(0.70, 1.0),
            1.0,
        ]
        sh = (rng.uniform(-4, 4), rng.uniform(0, 40))
        size = rng.uniform(0.9, 1.1)
        coarse = rng.uniform(0.02, 0.08)
        rng.uniform(0.01, 0.05)
        rng.uniform(0.53, 0.67)
        rng.uniform(0.02, 0.20)
        purity = rng.uniform(0.80, 1.0)
        temp = rng.uniform(309, 315)
        rng.uniform(0.0019, 0.0021)
        rec = table.loc[k]
        assert abs(rec.purity - purity) < 1e-9 and abs(rec.temp - temp) < 1e-6
        if rec.all_counts:
            d, n, vol, _ = pop(
                "10July", 1600, sh, vclass, coarse, modes=m, classes=cl, scale=size
            )
            rows.append([k, *shares(d, n, vol)])
    q = pd.DataFrame(
        rows, columns=["draw", "pure_near", "pure_all", "rich_near", "rich_all"]
    )
    q = q.set_index("draw").join(table, how="left")
    sub = q[q.rich_near.between(0.79, 0.85) & q.rich_all.between(0.55, 0.65)]
    metrics = [
        "rich_near",
        "rich_all",
        "cap",
        "f12",
        "stage0.62",
        "uniform0.62",
        "smooth2.0_0.62",
        "smooth-2.0_0.62",
    ]
    result = dict(
        definition="volatile volume fraction at least 0.70 by inclusion classification; 80-84 nm near cutoff; all common-cutoff CCN above 82 nm",
        central_example=dict(
            zip(
                ["pure_near", "pure_all", "rich_near", "rich_all"],
                shares(*pop("10July", 1600, (0, 32), [0, 0.25, 0.85, 1.0])[:3]),
            )
        ),
        candidates=len(q),
        both_campaign_ranges=len(sub),
        subset_min=sub[metrics].min().to_dict(),
        subset_max=sub[metrics].max().to_dict(),
    )
    (args.root / "campaign.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
