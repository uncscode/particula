"""Reconstruct the chamber inventory and bounds on loss before reaction."""

from functools import lru_cache
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import particula as par
import polars as pl
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/cloud8-sulfur"
OUT = ROOT / ".artifacts/cloud8-sulfur"
V = 132.14 / 1.77  # dry volume in cm³/mol


def stages():
    """Convert the two pixel axes and the gas stock to µm³/cm³."""
    with (
        ZipFile(DATA / "source-data.zip") as archive,
        archive.open("stages.csv") as stream,
    ):
        df = pl.read_csv(stream, schema_overrides={"stage": pl.String})
    if not (
        df["stage"].n_unique() == df.height == 4
        and not sum(df.null_count().row(0))
    ):
        raise ValueError("Expected four distinct complete chamber rows")
    c = pl.col
    df = df.with_columns(
        obs=10 ** ((290 - c("yobs")) / 183.25),
        model=10 ** ((284 - c("ymod")) / 183.75),
        air=c("gasNH3") / c("nh3ppt") * 1e12,
        seedS=c("seedNH4") / c("neutral") * 1e12,
    )
    df = df.with_columns(
        cap=c("air") * c("so2") * 1e3 * V,
        seed=c("seedS") * V,
        implied_Pa=c("air") * 1e6 * 8.314462618 * c("Ti"),
        ratio_check=c("obs") / c("model"),
    )
    df = df.with_columns(
        late_error=c("cap") - c("obs"),
        early_r=c("cap") / c("obs"),
        sorted_r=(c("cap") + c("seed")) / (c("obs") + c("seed")),
        required_ppb=c("so2") * c("obs") / c("cap"),
        SO4ug=c("cap") / V * 96.06,
    )
    for col, x0, span in [("xobs", 151.5, 717), ("xmod", 151.5, 718.5)]:
        if not (
            np.max(
                np.abs(
                    2 * (df[col].to_numpy() - x0) / span
                    - df["neutral"].to_numpy()
                )
            )
            < 0.008
        ):
            raise ValueError("Composition axis does not match Table 4")

    np.testing.assert_allclose(df["ratio_check"], df["ratio"], rtol=0.05)
    return df


ref = stages().to_dicts()


def sphere(d):
    """Convert diameter in nm to volume in µm³."""
    return np.pi / 6 * (d * 1e-3) ** 3  # nm -> um3


@lru_cache(None)
def dry(i, nb=96):
    """Fit truncated lognormal counts to number, median and volume."""
    s = ref[i]
    edge = np.geomspace(17, 415, nb + 1)
    d = np.sqrt(edge[1:] * edge[:-1])

    def seed(sig):
        a, b, m = np.log([17, 415, s["dry"]])
        mu = brentq(
            lambda x: 2 * ndtr((m - x) / sig)
            - ndtr((a - x) / sig)
            - ndtr((b - x) / sig),
            a - 2 * sig,
            b + 2 * sig,
        )
        c = ndtr((np.log(edge) - mu) / sig)
        return s["N"] * np.diff(c) / (c[-1] - c[0])

    width = brentq(lambda sig: seed(sig) @ sphere(d) - s["seed"], 0.12, 1.5)
    n = seed(width)
    if not (
        abs(n @ sphere(d) - s["seed"]) < 1e-7 and abs(n.sum() - s["N"]) < 1e-6
    ):
        raise ValueError("Seed fit violates the volume or number constraint")
    return d, n, width


HEIGHT = 26.1 / (np.pi * 1.5**2)


def survival(s, spread, shape, seconds, steps=120, bins=48):
    """Compare complete mixing with an initially uniform still column."""
    temperature = s["Tmin"]
    pressure = 0.8 * s["implied_Pa"] * temperature / s["Ti"]
    n = s["N"] * 0.8e6 * s["act"]
    widths = np.exp(ndtri((np.arange(bins) + 0.5) / bins) * spread)
    peak = np.cbrt(6 * s["water"] * 1e-6 / (np.pi * n * np.mean(widths**3)))
    time = (np.arange(steps) + 0.5) / steps
    radius = (
        peak
        * widths[None, :]
        * np.sin(np.pi * time[:, None]) ** (shape / 3)
        / 2
    )
    speed = par.particles.get_particle_settling_velocity_via_system_state(
        radius, 1000.0, temperature, pressure
    )
    fall = speed.mean(axis=0) * seconds / HEIGHT

    def retain(values):
        return 1 - s["act"] + s["act"] * np.mean(values)

    return retain(np.exp(-fall)), retain(np.maximum(1 - fall, 0))


def bounds(i):
    """Stack deliberately favorable errors and credit all loss before uptake."""
    s = ref[i]
    d, n, _ = dry(i, 1536)
    pre = s["seed"] + n @ (sphere(d) * np.where(d < 50, 0.22, 0.14))
    post = (s["seed"] + 0.95 * s["obs"]) * 0.86 - 0.08 * s["N"] * sphere(50)
    extra = s["seed"] * (2 - s["neutral"]) * 17.031 / 132.14
    gas = s["cap"] * (1 + 0.05 / s["so2"])
    maximum = (pre + extra + gas) * (1 + 0.61 * 0.03 / 0.97)
    for seconds in [240, 300, 360, 400, 500, 600]:
        mixed, still = survival(s, 0.13, 1, seconds)
        trials = [
            survival(s, w, h, seconds)[1]
            for w, h in product([0, 0.13, 0.25, 0.4], [0, 1, 2])
        ]
        yield dict(
            stage=s["stage"],
            seconds=seconds,
            mixed=mixed,
            still=still,
            minimum=min(trials),
            post=post,
            maximum=maximum,
            required=maximum / post,
            gap=post - maximum / min(trials),
        )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stages().select(
        "stage",
        "obs",
        "model",
        "cap",
        "seed",
        "ratio_check",
        "early_r",
        "sorted_r",
        "required_ppb",
    ).write_csv(OUT / "budget.csv")
    checks = pl.DataFrame([r for i in (0, 1) for r in bounds(i)])
    checks.write_csv(OUT / "loss.csv")
    print(checks)
