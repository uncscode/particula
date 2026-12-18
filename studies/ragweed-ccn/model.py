"""Initial inventories for the ragweed parcel and equilibrium counter."""

from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from particula.dynamics.parcel import RD, RV, _saturation_pressure
from particula.particles import get_kappa_kohler_critical_dry_diameter
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parents[2]
T, P, RH = 288.15, 100000.0, 0.99
PS = _saturation_pressure(T)
VAPOR = RD / RV * RH * PS / (P - RH * PS)
VOLUME = (RD + RV * VAPOR) * T / P
HISTORY = {
    "steady": (1, 1, 1),
    "early": (2, 0.5, 0.5),
    "late": (0.5, 0.5, 2),
    "pause": (1.5, 0, 1.5),
    "dip": (2, -1, 2),
}


@lru_cache(None)
def table(name, archive="source"):
    """Use the checked-in study data or the unmodified local ZIP."""
    path = Path(f"{archive}-data.zip")
    if not path.is_file():
        path = ROOT / "website/public/study-data/ragweed-ccn" / path
    with ZipFile(path) as z, z.open(name + ".csv") as stream:
        return pl.read_csv(stream)


def moment(d, order=0):
    """Partial raw moment of each number mode truncated at 10 and 200 nm."""
    m = np.log(table("modes")["center"].to_numpy())
    s = np.log(1.15)
    x = np.log(np.clip(np.asarray(d), 10, 200))[..., None]
    span = ndtr((x - m - order * s * s) / s) - ndtr(
        (np.log(10) - m - order * s * s) / s
    )
    norm = ndtr((np.log(200) - m) / s) - ndtr((np.log(10) - m) / s)
    return np.exp(order * m + 0.5 * (order * s) ** 2) * span / norm


def weights(label):
    """Rows correspond to the less and more hygroscopic fine material."""
    return table("modes").select(label + "_low", label + "_high").to_numpy().T


def inventory(y):
    """Fill one parent volume while matching y particles in the counter."""
    d = 1000 * table("microscopy")["d_um"].to_numpy()
    observed = np.count_nonzero((d >= 10) & (d <= 1000))
    w = (17700.0**3 - y * 100.0**3) / (sum(d**3) - observed * 100.0**3)
    extra = y - w * observed
    if not (min(w, extra) > 0):
        raise ValueError("Incompatible yield and parent volume")
    return d, np.full_like(d, w), extra


def counter(label, pct):
    """Ideal equilibrium count in the 10–1000 nm channel per parent."""

    def cutoff(k):
        return (
            get_kappa_kohler_critical_dry_diameter(k, 1 + pct / 100, 2.1e-9)
            * 1e9
        )

    d, n, extra = inventory(170000)
    coarse = n @ ((d >= cutoff(0.16)) & (d <= 1000))
    return coarse + extra * sum(
        row @ (1 - moment(cutoff(k)))
        for k, row in zip((0.08, 0.24), weights(label), strict=True)
    )


@lru_cache(None)
def projection(intervals):
    """Split each interval over adjacent diameters conserving volume."""
    d = np.geomspace(10, 200, intervals + 1)
    p = np.diff(moment(d), axis=0)
    v = np.diff(moment(d, 3), axis=0)
    upper = (v - (d[:-1] ** 3)[:, None] * p) / np.diff(d**3)[:, None]
    h = np.zeros((len(d), p.shape[1]))
    h[1:] += upper
    h[:-1] += p - upper
    if not (h.min() > -1e-10):
        raise ValueError("Negative projected number")
    return d, h.clip(min=0.0)


@lru_cache(None)
def particles(label, y, intervals):
    """Return nm, number per grain and kappa. A numeric label gives GSD."""
    d, n, extra = inventory(y)
    if label in ("A", "B"):
        sizes, h = projection(intervals)
        numbers = (weights(label) @ h.T).ravel()
        fine = np.tile(sizes, 2)
        k = np.repeat([0.08, 0.24], len(sizes))
    else:
        fine = label ** ndtri((np.arange(384) + 0.5) / 384)
        fine *= 100 / np.cbrt(np.mean(fine**3))
        numbers = np.full(384, 1.0 / 384)
        k = np.full(384, 0.16)
    diameter = np.r_[d, fine]
    counts = np.r_[n, extra * numbers]
    kappa = np.r_[np.full_like(d, 0.16), k]
    if not (abs(counts @ ((diameter >= 10) & (diameter <= 1000)) - y) < 0.001):
        raise ValueError("Counter inventory changed")
    if not (abs(counts @ diameter**3 / 17700**3 - 1) < 1e-08):
        raise ValueError("Parent dry volume changed")
    if not (abs(counts * diameter**3 @ kappa / 17700**3 - 0.16) < 1e-08):
        raise ValueError("Bulk kappa changed")
    return diameter, counts, kappa


def seed(air, label, y=170000, amount=100.0, intervals=192):
    """Pair control and supplied states, in m, particles/kg dry air, κ, m."""
    db, nb, kb = table(air).to_numpy().T
    df, nf, kf = particles(label, y, intervals)
    r = np.r_[db, df] * 5e-10
    k = np.r_[kb, kf]
    count = np.r_[nb * 1e6, nf * amount] * VOLUME
    lo, hi = np.ones_like(r), np.cbrt(1 + k * RH / (1 - RH))
    for _ in range(49):
        g = (lo + hi) / 2
        water = g**3 - 1
        sat = water / (water + k) * np.exp(0.144 / (1000 * RV * T * r * g))
        lo, hi = np.where(sat < RH, g, lo), np.where(sat < RH, hi, g)
    if not (np.max(abs(sat - RH)) < 2e-11):
        raise ValueError("Initial humidity is inconsistent")
    pair = np.column_stack([r, count, k, r * g])
    control = pair.copy()
    control[len(db) :, 1] = 0
    return control, pair, len(db)
