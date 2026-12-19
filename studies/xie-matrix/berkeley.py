"""Liang et al. SV-TAG median comparison with moment bounds."""

import numpy as np
import polars as pl
from sheridan import cases, scale

# Table 1. Means, SD across samples, and SI Fig. S12 y coordinates.
# pdftoppm -f 21 -l 21 -scale-to 1460 -png -singlefile <supplement> s12
OBS = pl.DataFrame(
    {
        "level": ["Low", "Light", "Medium", "High", "Extreme"],
        "pm1_ug_m3": [4.7, 12.0, 24.9, 36.1, 56.3],
        "pm1_sd": [2.4, 4.6, 9.0, 18.3, 21.0],
        "temp_C": [17.5, 15.8, 16.0, 16.3, 14.8],
        "temp_sd": [3.8, 2.9, 1.5, 2.2, 1.5],
        "rh_pct": [49, 44, 45, 36, 45],
        "y_median": [303, 310, 265, 250, 257],
        "y_q1": [357, 316, 315, 266, 267],
        "y_q3": [259, 262, 219, 228, 248],
    }
).with_columns(
    *[
        ((450.5 - pl.col("y_" + k)) * 1.5 / (450.5 - 192)).alias(k)
        for k in ["median", "q1", "q3"]
    ]
)


def ceiling(row, c, h, coverage=1.0, mass_factor=1.0):
    """Upper bound on median equilibrium fraction with unknown pairing.

    At least a fraction p of all samples must lie at or above the observed
    median. Their mean M is at most M_bar + sd_M sqrt((1-p)/p), and
    similarly T is bounded below. K(T) is increasing convex on this domain.
    """
    p = 0.5 * coverage
    b = np.sqrt((1 - p) / p)
    m = (
        min(row["pm1_ug_m3"] / p, row["pm1_ug_m3"] + b * row["pm1_sd"])
        * mass_factor
    )
    t = row["temp_C"] + 273.15 - b * row["temp_sd"]
    return m / (m + c * scale(t, h))


def urban(x, observations):
    output = []
    for row in observations.iter_rows(named=True):
        for rule, name, c, h in cases(x):
            typical = 0.9 * row["pm1_ug_m3"]
            temp = row["temp_C"] + 273.15
            output.append(
                dict(
                    level=row["level"],
                    rule=rule,
                    sample=name,
                    at_means=typical / (typical + c * scale(temp, h)),
                    full_ceiling=ceiling(row, c, h),
                    half_ceiling=ceiling(row, c, h, 0.5),
                    stress_ceiling=ceiling(row, c, h, 0.5, 1.26),
                )
            )
    return pl.DataFrame(output)
