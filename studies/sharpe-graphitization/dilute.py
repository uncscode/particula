"""Can low loading bound vapor uptake without a separator?"""

from dataclasses import replace

import numpy as np
import polars as pl
from cooled import SPLIT, evaluate
from heating import T_ROOM
from oracle import finite
from parcel import exchange
from scipy.constants import R


def allowance(cool, hot, load, tv=0.01, error=0.02):
    """Ballistic upper bound on vapor return, load in µg/m³."""
    v = np.sqrt(8 * R * T_ROOM / (np.pi * 0.100))
    kappa = (
        3
        * load
        * 1e-9
        * v
        / (4 * 1000 * 190e-9)
        * (7.7 + 7.3 * np.sqrt(T_ROOM / 568.15))
    )
    g = np.expm1(kappa) * (1 - hot + error)
    # Reuse just the clocks and threshold. Neither gas inequality
    # nor a separator is required here. g is a mass allowance, not
    # an assumed difference in chemical composition.
    params = replace(SPLIT, tv=tv + g, gain=0.0, error=error)
    stats = evaluate(cool, hot, params)
    floor = hot - error - tv - g
    eligible = (
        (floor >= 0.01)
        & (floor >= 3 * (tv + g))
        & (stats["required_hot"] < params.hot)
    )
    return dict(
        kappa=kappa,
        allowance=g,
        floor=floor,
        required_hot=stats["required_hot"],
        eligible=eligible,
        difference=hot - cool,
        threshold=tv + g + 2 * error,
        reject=eligible & (hot - cool > tv + g + 2 * error),
    )


def compare(number, composition):
    """Repeat the 400 nm temperature comparison at lower loadings."""
    recipe = number.filter(pl.col("path") == "conversion").row(0, named=True)
    alternative = composition.row(0, named=True)
    rows = []
    load = np.tile([1.0, 3.0, 5.0, 7.0, 10.0], 3)
    wall = np.repeat([0.0, 0.2, 2.0], 5)
    for name, f, alpha, rate in [
        ("conversion", recipe["inert"], recipe["alpha"], recipe["rate"]),
        ("two_feeds", alternative["large_inert"], alternative["alpha"], 0.0),
    ]:
        mass = []
        error = []
        for temp in [508.15, 573.15]:
            run = exchange(
                f,
                400.0,
                alpha,
                rate,
                load,
                wall=wall,
                diameter=400.0,
                small_nm=400.0,
                stretch=1.0,
                load_ratio=1.0,
                profile=[
                    (T_ROOM, temp, 1.88),
                    (temp, temp, 7.52),
                    (temp, T_ROOM, 4.7),
                ],
                activation=recipe["activation"],
            )
            m, prod = finite(
                (np.full_like(load, f), 400.0, alpha, rate),
                np.full_like(load, 400.0),
                load,
                wall,
                np.zeros_like(load),
                np.full_like(load, 9.4 / 0.9),
                spans=(0.18, 0.72, 0.45),
                activation=recipe["activation"],
                peak=temp,
            )
            mass.append(run["mass"][:, 0])
            error.append(
                np.maximum(abs(m - mass[-1]), abs(prod - run["product"][:, 0]))
            )
        if np.max(error) > 1e-7:
            raise ValueError(np.max(error))
        for i, loading in enumerate(load):
            a, b = mass[0][i], mass[1][i]
            rows.append(
                dict(
                    case=name,
                    loading=loading,
                    wall=wall[i],
                    cooler=a,
                    hotter=b,
                    ode_error=max(e[i] for e in error),
                    **allowance(a, b, loading),
                )
            )
    return pl.DataFrame(rows)


def challenge(n=512):
    """Force unlike gas losses in the two runs without controlling either."""
    from challenge import samples, trajectory

    data = samples(n)
    data.saturation[::2] *= 10
    alt = replace(
        data,
        amounts=data.amounts * (1 - 0.01 / (1 - data.seed)),
        seed=data.seed + 0.01,
        accommodation=data.accommodation / 1.05,
    )
    rows = []
    for load in (1.0, 3.0, 5.0):
        cases = []
        for steps in (240, 480):
            cool = trajectory(
                data,
                380.0,
                load,
                steps,
                [
                    (T_ROOM, 513.15, 1.88),
                    (513.15, 513.15, 7.52),
                    (513.15, T_ROOM, 4.7),
                ],
                gas_loss=5.0,
            )
            hot = trajectory(
                alt,
                420.0,
                load,
                steps,
                [
                    (T_ROOM, 578.15, 0.02),
                    (578.15, 568.15, 7.3),
                    (568.15, T_ROOM, 4.7),
                ],
            )
            cases.append(np.vstack([cool, hot]))
        stats = allowance(cool - 0.02, hot + 0.02, load)
        if np.any(stats["reject"]):
            raise ValueError("Evaporation-only counterexample")
        ok = stats["eligible"]
        rows.append(
            dict(
                loading=load,
                n=n,
                eligible=int(ok.sum()),
                max_margin=(stats["difference"] - stats["threshold"])[ok].max(),
                refinement=np.max(abs(cases[0] - cases[1])),
            )
        )
    return pl.DataFrame(rows)
