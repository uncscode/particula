# %%
"""Sharp feasible CCN bounds for increasingly resolved sulfur measurements."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, linprog

from constraints import check
from optical import activation, SALTS


def fractional(kn, raw_cost, quota):
    """Maximize a number given a constrained volume, splitting one size class."""
    order = np.argsort(raw_cost)
    n = kn[order]
    cost = raw_cost[order]
    cum = np.cumsum(cost * n)
    ix = np.searchsorted(cum, quota, side="right")
    return np.sum(n[:ix]) + (
        min(
            n[ix],
            max(0.0, (quota - (cum[ix - 1] if ix else 0.0)) / max(cost[ix], 1e-300)),
        )
        if ix < len(cum)
        else 0.0
    )


def interval(n, s, req, core, f, guard, check_lp=False):
    # Core-only activators and particles below threshold are immutable.
    affected = (req > 0) & (s >= req) & (n > 0)
    pre = n @ activation(core, s, req)
    count = n[affected]
    base = np.sum(count)
    protected = np.minimum(s[affected], (1 + guard) * req[affected])
    deactivate = np.maximum(0.0, s[affected] - (1 - guard) * req[affected])
    # Nonzero guard certifies explicit margins; zero gives the limiting
    # maximum since at equality the last particle still activates.
    budget = n @ s
    lo = base - fractional(count, protected, (1 - f) * budget)
    hi = fractional(count, deactivate, f * budget)
    if check_lp and len(count):
        for costs, quota, opt in [
            (protected, (1 - f) * budget, base - lo),
            (deactivate, f * budget, hi),
        ]:
            # Optimize represented numbers. Normalize the volume so HiGHS
            # primal tolerances are well scaled as nm³ spans many orders.
            scale = max(np.max(costs), 1.0)
            res = linprog(
                -np.ones_like(count),
                A_ub=np.atleast_2d(costs / scale),
                b_ub=[quota / scale],
                bounds=np.column_stack([np.zeros_like(count), count]),
                method="highs",
            )
            assert res.success and np.isclose(-res.fun, opt, atol=2e-7, rtol=1e-8)
    return max(0.0, lo), hi, pre, 1 - (count @ protected) / budget if budget else np.nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    chosen = json.loads((args.optics / "run.json").read_text())["central"]
    screen = pd.read_csv(args.optics / "screen.csv")
    keep = screen.query("count_ok and vf_misses==0 and size_misses==0").drop_duplicates(
        ["v_id", "inner", "outer"]
    )
    models = [("central", chosen, 3200), ("coarse", chosen, 800)] + [
        (f"alt{k}", r, 500) for k, r in keep.iterrows()
    ]
    rows = []
    local = []
    points = 0
    for tag, r, grid in models:
        d, n, v, stage, core, s, need, active = check(
            "10July", grid, (r["inner"], r["outer"]), SALTS[int(r["v_id"])]
        )
        points += len(n)
        # Group assignments never move sulfate between individual particles.
        groups = {
            "bulk": np.zeros_like(stage),
            "stage": stage,
            "quarter_octave": np.floor(4 * np.log2(d / 50)),
            "size": np.repeat(np.arange(len(d) // 4), 4),
            "size_class": np.arange(len(d)),
        }
        for guard in [0.0, 0.001, 0.10] if tag in ("central", "coarse") else [0.0]:
            for name, g in groups.items():
                ids = np.argsort(g, kind="stable")
                blocks = np.split(ids, np.where(np.diff(g[ids]))[0] + 1)
                for f in [0.49, 0.62, 0.75] if tag == "central" else [0.62]:
                    lo = hi = 0.0
                    for ix in blocks:
                        a, b, _, _ = interval(
                            n[ix],
                            s[ix],
                            need[ix],
                            core[ix],
                            f,
                            guard,
                            check_lp=(tag == "coarse" and name in ["bulk", "stage"]),
                        )
                        lo += a
                        hi += b
                    rows.append(
                        dict(
                            model=tag,
                            grid=grid,
                            group=name,
                            f=f,
                            margin=guard,
                            initial=n @ active,
                            minimum_loss=lo,
                            maximum_loss=hi,
                        )
                    )
        for low, high in [(50, 150), (75, 100), (75, 125), (100, 150), (150, 500)]:
            b = (d >= low) & (d < high)

            def ranges(f):
                return interval(n[b], s[b], need[b], core[b], f, 0.0)

            cap = ranges(0.62)[3]
            limiting = (
                brentq(lambda x: ranges(x)[0] - 12.3, cap, 1.0)
                if ranges(1.0)[0] >= 12.3
                else np.nan
            )
            quota = n[b] @ s[b] / (n @ s)
            # At the fixed overall reduction, the residual source fraction
            # outside this stage must remain in [0,1] for a proposed local fraction.
            local.append(
                dict(
                    model=tag,
                    grid=grid,
                    lo=low,
                    hi=high,
                    initial=ranges(0.62)[2],
                    salt_share=quota,
                    max_no_loss=cap,
                    hard_loss_at62=ranges(0.62)[0],
                    f_for_12=limiting,
                    outside_f_at_limit=(0.62 - quota * limiting) / (1 - quota),
                )
            )
    pd.DataFrame(rows).to_csv(
        args.out / "bounds.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(local).to_csv(
        args.out / "local.csv", index=False, float_format="%.10g"
    )
    (args.out / "run.json").write_text(
        json.dumps(
            dict(
                models=len(models),
                bounds=len(rows),
                local=len(local),
                cuda_threshold_points=points,
                wall_s=time.monotonic() - start,
                lp="HiGHS on bulk and each stage at 800 bins per decade",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
