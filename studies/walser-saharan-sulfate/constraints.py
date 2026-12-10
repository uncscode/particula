# %%
"""Challenge pre-removal composition with the nearby denuded spectrum.

All particle-source assignments are fixed before heating; heating removes all
modeled volatile salt. The source-profile scenarios never fit sulfur labels.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
import warp as wp

from study import (
    CLASS,
    MODES,
    stage_grid,
    integral,
    curvature,
    thresholds,
    reserve,
)

CENTERS = np.array([315.0, 376.0, 443.0, 498.0, 563.0, 646.0])
OBS_TD = np.array([0.331, 0.141, 0.145, -0.015, -0.009, 0.061])
LOW = np.array([0.050, -0.034, 0.024, -np.inf, -0.135, -0.084])
HIGH = np.array([0.575, 0.285, 0.250, 0.148, 0.101, 0.174])


def balanced(n, d, fracs, v, start, slope):
    # Keep microscopy counts in each class exactly fixed, while varying the
    # within-stage log odds of a salt-rich vs refractory particle with size.
    bias = np.exp(np.clip(-slope * np.log(d[:, None] / start) * v, -40, 40))
    factors = fracs.copy()
    for _ in range(200):
        w = bias * factors
        w /= w.sum(axis=1)[:, None]
        marginal = n @ w / n.sum()
        if np.max(abs(marginal - fracs)) < 1e-11:
            break
        factors *= fracs / marginal
    assert np.max(abs(marginal - fracs)) < 1e-8
    return n[:, None] * w


def pop(flight, grid, slopes, v, coarse=0.044, *, modes=None, classes=CLASS, scale=1.0):
    bounds = np.array([10.0, 50 * scale, 150 * scale, 500 * scale, 1000.0, 3000.0])
    edges = stage_grid(grid, bounds)
    d = np.sqrt(edges[:-1] * edges[1:])
    n = integral(edges, MODES[flight] if modes is None else modes)
    stage = np.searchsorted(bounds[1:-1], d)
    w = np.zeros((len(d), 4))
    v_grid = np.broadcast_to(v, w.shape).copy()
    for ix in range(5):
        b = stage == ix
        if ix < 3:
            j = int(ix == 2)
            w[b] = balanced(
                n[b], d[b], classes[j], v, 100 if j == 0 else 300, slopes[j]
            )
        else:
            f = coarse if ix == 3 else 0.0
            w[b, 0] = n[b] * (1 - f)
            w[b, -1] = n[b] * f
            v_grid[b] = [0, 0, 0, 1]
    return [
        x.flatten()
        for x in (
            np.broadcast_to(d[:, None], w.shape),
            w,
            v_grid,
            np.broadcast_to(stage[:, None], w.shape),
        )
    ]


def heat(d, n, v, width, scale=1.0):
    # Sliding common log-diameter response for ambient and heated spectra.
    # Relative responses suffice because each channel is normalized.
    def instrument(diam):
        return np.exp(
            -0.5
            * (np.log(np.maximum(diam, 1e-8)[:, None] / (scale * CENTERS)) / width) ** 2
        )

    return 1 - n @ instrument(d * np.cbrt(1 - v)) / (n @ instrument(d))


def check(flight, grid, slopes, v, ks=0.61, kr=0.02):
    d, n, v, stage = pop(flight, grid, slopes, v)
    core = (1 - v) * d**3
    salt = v * d**3
    req = thresholds(core, kr, ks, curvature(312.0), 0.002, "cuda:0")
    active = (salt >= req) & (core + salt > 0)
    return d, n, v, stage, core, salt, req, active


def source_thresholds(n, salt, need, active, fine, margin=1.0):
    # Exact most activations per remaining unit salt at the requested margin.
    # Each individual requires its own reserve, capped by its original salt.
    b = fine
    target = np.where(active, np.minimum(salt, margin * need), 0.0)
    cap = 1 - n[b] @ target[b] / (n[b] @ salt[b])

    def loss(f):
        share, s1, s2 = reserve(
            n[b], salt[b], need[b], active[b], np.zeros(sum(b)), f, margin
        )
        # Zero reserve means original active core stays active; restrict to
        # initially active grains to exclude any empty population.
        return n[b] @ (
            active[b]
            * (
                (share * (s1 < need[b] * (1 - 1e-11)))
                + ((1 - share) * (s2 < need[b] * (1 - 1e-11)))
            )
        )

    return cap, brentq(lambda f: loss(f) - 12.3, cap, 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pilot", "full"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    wp.init()
    start = time.monotonic()
    vsets = [[0.05, 0.45, 0.85, 1.0], [0.02, 0.2, 0.72, 1.0], [0.09, 0.64, 0.97, 1.0]]
    widths = [0.055, 0.085, 0.12]
    rows = []
    record = []
    total_points = 0
    grid = 240 if args.mode == "pilot" else 600
    slopes = (
        [0, 4, 8, 16]
        if args.mode == "pilot"
        else [-4, 0, 2, 4, 6, 8, 10, 12, 16, 20, 24]
    )
    for v_id, v in enumerate(vsets):
        for slope in slopes:
            for inner in [0] if args.mode == "pilot" else [-2, 0, 2, 4]:
                params = (inner, slope)
                d, n, _, _, c, s, req, act = check("10July", grid, params, v)
                base = n @ act
                d, n, vol, _, _, _, _, act = check("next", grid, params, v)
                neighbor = n @ act
                total_points += 2 * len(d)
                for width in widths:
                    net = heat(d, n, vol, width)
                    missed = np.maximum.reduce(
                        [LOW - net, net - HIGH, np.zeros_like(net)]
                    )
                    rows.append(
                        dict(
                            v=v_id,
                            inner=inner,
                            outer=slope,
                            width=width,
                            initial=base,
                            next=neighbor,
                            count_ok=(
                                abs(base - 160.1) <= 12.3
                                and abs(neighbor - 149.9) <= 11.3
                            ),
                            outside=sum(missed > 0.0025),
                            max_excess=max(missed),
                            rms=(np.mean((net - OBS_TD) ** 2)) ** 0.5,
                            **dict(zip([f"vf{int(x)}" for x in CENTERS], net)),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(out / "heat_screen.csv", index=False, float_format="%.10g")
    # The nominal width is set in advance. Calibration uses the neighbor TD.
    # Order models only by measured constraints, without source-removal output.
    ranked = df.query("width==.085 and count_ok").sort_values(
        ["outside", "max_excess", "rms", "v", "inner", "outer"]
    )
    best = ranked.iloc[0]
    selection = dict(v=int(best.v), inner=float(best.inner), outer=float(best.outer))
    print("selected", best.to_dict(), flush=True)
    shape = (selection["inner"], selection["outer"])
    v = vsets[selection["v"]]
    scope = [("chosen", shape, v)]
    if args.mode == "full":
        # Challenge source conclusions across every model compatible at the
        # central width, including non-optimal allocations of coarse sulfate.
        for ix, row in ranked[ranked.outside == 0].iterrows():
            scope.append((str(ix), (row.inner, row.outer), vsets[int(row.v)]))
    for tag, params, vv in scope:
        grids = (
            [400, 800, 1600, 3200]
            if tag == "chosen" and args.mode == "full"
            else [grid]
        )
        for resolution in grids:
            for flight in MODES if tag == "chosen" else ["10July"]:
                d, n, v, stage, core, salt, need, active = check(
                    flight, resolution, params, vv
                )
                total_points += len(d)
                base = n @ active
                volume = n @ salt * np.pi / 6 * 1e-9
                for margin in [1.0, 1.1] if tag == "chosen" else [1.0]:
                    cap, cap12 = source_thresholds(
                        n, salt, need, active, stage == 1, margin
                    )
                    for fossil in [0.49, 0.62, 0.75] if tag == "chosen" else [0.62]:

                        def smooth(beta):
                            # Odds of fossil sulfate multiply by 2**beta
                            # per diameter doubling. Solve the inventory exactly.
                            x = np.log(d / 100)
                            intercept = brentq(
                                lambda a: (n * salt) @ expit(a + beta * x) / (n @ salt)
                                - fossil,
                                -64,
                                64,
                            )
                            return expit(intercept + beta * x)

                        policies = [
                            "uniform",
                            "whole_salt",
                            "global",
                            "stage",
                            "size",
                        ] + ["smooth" + str(b) for b in [-2, 1, 2, 3, 4, 6]]
                        for policy in policies:
                            if policy.startswith("smooth") or policy == "uniform":
                                fos = smooth(
                                    float(policy[6:])
                                    if policy.startswith("smooth")
                                    else 0.0
                                )
                                share = np.ones(len(n))
                                s1 = salt * (1 - fos)
                                s2 = np.zeros_like(n)
                            elif policy == "whole_salt":
                                share = np.full(len(n), 1 - fossil)
                                s1 = salt
                                s2 = np.zeros_like(n)
                            else:
                                groups = (
                                    np.zeros_like(stage)
                                    if policy == "global"
                                    else stage
                                    if policy == "stage"
                                    else np.repeat(np.arange(len(d) // 4), 4)
                                )
                                share, s1, s2 = reserve(
                                    n, salt, need, active, groups, fossil, margin
                                )

                            def after(req):
                                return share * (
                                    (s1 >= req * (1 - 1e-11)) & (core + s1 > 0)
                                ) + (1 - share) * (
                                    (s2 >= req * (1 - 1e-11)) & (core + s2 > 0)
                                )

                            result = n @ after(need)
                            remain = share * s1 + (1 - share) * s2
                            assert np.isclose(
                                n @ remain / (n @ salt), 1 - fossil, atol=1e-10, rtol=0
                            )

                            def source(b):
                                return 1 - (n[b] @ remain[b]) / (n[b] @ salt[b])

                            data = dict(
                                model=tag,
                                flight=flight,
                                grid=resolution,
                                margin=margin,
                                f=fossil,
                                policy=policy,
                                initial=base,
                                retained=result,
                                loss=base - result,
                                volume=volume,
                                small_max_no_loss=cap,
                                small_limit_12=cap12,
                                source_50_150=source(stage == 1),
                                source_75_100=source((d >= 75) & (d < 100)),
                                source_150_500=source(stage == 2),
                            )
                            if (
                                tag == "chosen"
                                and resolution == max(grids)
                                and margin == 1.1
                                and fossil == 0.62
                            ):
                                for ss in [
                                    0.001,
                                    0.0015,
                                    0.0019,
                                    0.0021,
                                    0.0025,
                                    0.003,
                                    0.004,
                                ]:
                                    th = thresholds(
                                        core, 0.02, 0.61, curvature(312.0), ss, "cuda:0"
                                    )
                                    total_points += len(th)
                                    data["initial_" + str(ss)] = n @ (
                                        (salt >= th) & (core + salt > 0)
                                    )
                                    data["retained_" + str(ss)] = n @ after(th)
                            record.append(data)
    rr = pd.DataFrame(record)
    rr.to_csv(out / "removal.csv", index=False, float_format="%.10g")
    (out / "run.json").write_text(
        json.dumps(
            dict(
                chosen=selection,
                heat_tests=len(df),
                source_cases=len(record),
                threshold_points=total_points,
                wall_s=time.monotonic() - start,
                source_device="cuda:0",
                kernel="per-class exact sulfate reserve",
                allocation="CPU",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        rr.query('model=="chosen" and flight=="10July" and f==.62 and margin==1.1')
        .tail(11)
        .iloc[:, :16]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
