"""A single activated release step can mimic a heated apparent pressure."""

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.special import expn
from sheridan import R


def control_pixels(path):
    """Xie et al. Analytical Chemistry (2024), SI Fig S2a, C9H10O3."""
    from PIL import Image

    rgb = np.array(Image.open(path).convert("RGB"), int)
    assert rgb.shape == (472, 1169, 3)
    rows = []
    for rate, color in [
        (50, [106, 209, 255]),
        (70, [0, 160, 255]),
        (100, [0, 107, 177]),
    ]:
        y, x = np.where(np.max(abs(rgb - color), axis=2) < 12)
        keep = (x > 320) & (x < 550) & (y > 24) & (y < 380)
        x, y = x[keep], y[keep]
        for band in (2, 6, 20, 40):
            near = x[y <= y.min() + band]
            rows.append(
                dict(
                    rate=rate,
                    band=band,
                    peak_y=y.min(),
                    x_min=near.min(),
                    x_max=near.max(),
                    cold=300 + (near.min() - 130) * 0.5,
                    hot=300 + (near.max() - 130) * 0.5,
                )
            )
    return pl.DataFrame(rows)


def calibrate(peak, h, left, right):
    """Match the 70 K/min maximum and a synthetic rising-limb slope."""

    def log_a(energy):
        u = energy * 1000 / R
        return np.log((70 / 60) * u / peak**2) + u / peak

    def parameters(energy, beta, t0, step=1.0):
        u = energy * 1000 / R
        a = log_a(energy)
        t = np.arange(t0 - left, t0 - right + 0.5 * step, step)
        # Integral exp(−u/T) dT = T E2(u/T). A common additive
        # constant from the initial hold cannot affect this slope.
        log_signal = a - u / t - np.exp(a) / (beta / 60) * t * expn(2, u / t)
        return -R / 1000 * np.polyfit(1 / t, log_signal, 1)[0]

    e = brentq(lambda e: parameters(e, 70.0, peak) - h, h * 0.9, h + 150.0)
    assert abs(parameters(e, 70.0, peak, 0.25) - h) < 0.1
    for rate in (30.0, 50.0, 70.0, 100.0, 150.0):
        t = brentq(
            lambda z: log_a(e)
            - 1000 * e / R / z
            - np.log((rate / 60) * 1000 * e / R / z**2),
            298.0,
            623.0,
        )
        slope = parameters(e, rate, t)
        yield dict(
            start_below=left,
            end_below=right,
            activation=e,
            prefactor=np.exp(log_a(e)),
            rate=rate,
            peak=t,
            shift=t - peak,
            apparent_h=slope,
        )


def target(source):
    """Check the apparent thermal contrast without assigning a molecule."""
    temp = []
    records = []
    labels = []
    m = source["matched_formulas"]
    for name in ("W1c", "F11"):
        row = m.filter(
            (pl.col("formula") == "C7H6O4") & (pl.col("sample") == name)
        ).row(0, named=True)
        h = row["h"]
        peak = 1 / (
            1 / 298 + R / 1000 * np.log(10) * (row["log_p"] - row["ref"]) / h
        )
        temp.append(peak)
        labels.append(h)
        for left, right in [(100.0, 50.0), (130.0, 70.0), (70.0, 30.0)]:
            for fit in calibrate(peak, h, left, right):
                records.append(dict(sample=name, h=h, **fit))
    w, f = temp
    a, b = labels
    enthalpy = (
        (a - b) * 1000 / R / np.log(10) * (1 / 298 - 0.5 * (1 / w + 1 / f))
    )
    separation = (a + b) * 500 / R / np.log(10) * (1 / f - 1 / w)
    assert abs(enthalpy + separation - 2.88467135583) < 1e-7
    gain = np.exp((a - b) * 1000 / R * (1 / 450 - 1 / 490))
    return {
        "ramp": pl.DataFrame(records),
        "decomposition": pl.DataFrame(
            dict(
                enthalpy_part=[enthalpy],
                peak_part=[separation],
                relative_gain=[gain],
            )
        ),
    }
