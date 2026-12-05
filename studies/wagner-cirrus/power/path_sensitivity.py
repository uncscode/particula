"""Repeat the law comparison at chamber path lengths and quantify a constant-shift MDE."""

import numpy as np
import pandas as pd
from campaigns import (
    ROOT,
    B,
    SCANS,
    ALPHA,
    calibrate_test,
    interval,
    draw_means,
)


def main():
    bank = pd.read_csv(ROOT / "campaign-bank.csv.gz")
    rows = []
    for n in [12, 24, 48]:
        for channel, sd, bias in [
            ("final_pp", 0.10, 0.02),
            ("ten_m_pp", 0.10, 0.02),
            ("ten_m_pp", 0.002, 0.0004),
            ("ten_m_pp", 0.0014, 0.00028),
        ]:
            scores = {}
            for j, split in enumerate(["calibrate", "replication"]):
                for k, scan in enumerate(SCANS):
                    for pool in [0.0, 0.3]:
                        v = bank[
                            (bank.split == split)
                            & (bank.scan == scan)
                            & (bank.pool == pool)
                        ][channel].to_numpy()
                        rng = np.random.default_rng(
                            [511011, n, j, k, int(pool * 100)]
                        )
                        scores[split, scan, pool] = draw_means(
                            v, n, rng
                        ) + rng.normal(0, sd / np.sqrt(n), B)
            cutoff = max(
                calibrate_test(
                    scores["calibrate", scan, 0] + bias,
                    scores["replication", scan, 0] + bias,
                    scores["replication", scan, 0.3] - bias,
                    alpha=ALPHA,
                ).threshold
                for scan in SCANS
            )
            for scan in SCANS:
                null = scores["replication", scan, 0]
                alt = scores["replication", scan, 0.3]
                fp = interval(null + bias > cutoff)
                tp = interval(alt - bias > cutoff)
                mde = cutoff - np.quantile(null - bias, 0.20)
                rows.append(
                    dict(
                        n=n,
                        path_m=10.0
                        if channel == "ten_m_pp"
                        else 500 / np.cos(np.pi / 4),
                        scan=scan,
                        sd=sd,
                        bias=bias,
                        cutoff_pp=cutoff,
                        false_positive=fp[1],
                        power=tp[1],
                        fpr_upper=fp[3],
                        power_lower=tp[2],
                        fp=fp[0],
                        tp=tp[0],
                        campaigns=B,
                        constant_shift_for_80pct=mde,
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "path-sensitivity.csv", index=False)
    print(
        d.groupby(["n", "path_m", "sd"])
        .agg(
            {
                "false_positive": "max",
                "power": "min",
                "constant_shift_for_80pct": "max",
            }
        )
        .round(5)
    )


if __name__ == "__main__":
    main()
