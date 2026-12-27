"""Fit wave-pool collector and filter measurements and advect the fitted salt."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/wave-pool"
GRADIENTS = ("0", "-.75", ".75")
RADII = np.geomspace(0.1, 100, 31) * 1e-6
HEIGHTS = (0.05, 0.1, 0.15, 0.25, 0.5, 1.2)


def read(name, archive="source-data"):
    """Read one archived table without extracting the remaining members."""
    with (
        ZipFile(DATA / f"{archive}.zip") as z,
        z.open(f"{name}.csv") as stream,
    ):
        return pl.read_csv(stream)


def targets():
    """Return observed TDS loads, Mg fractions and their error scales."""
    plates = read("collectors").filter(pl.col("position") == "right")
    air = read("filter")
    tds, ratio, spread, error = [], [], [], []
    for height in (0.47, 1.537, 2.604):
        group = plates.filter(pl.col("height_cm") == round(height * 100, 1))
        assert group["replicate"].n_unique() == group.height == 3
        salt = group["tds_mg_m2_day"].to_numpy()
        share = group["mg_mg_m2_day"].to_numpy() / salt
        tds.append(salt.mean())
        ratio.append(share.mean())
        spread.append(salt.std(ddof=1) / np.sqrt(3))
        error.append(share.std(ddof=1) / np.sqrt(3))
    tds.append(air["tds_ug_m3"].item())
    ratio.append(air["mg_ug_m3"].item() / tds[-1])
    spread.append(1.89)
    error.append(0.1 * 0.67 / 18.9)
    return tuple(map(np.array, (tds, ratio, spread, error)))


TDS, SHARE, SD, SE = targets()


def reference():
    """Check the right tower and filter-normalized daily settling fluxes."""
    import particula as par

    plates = read("collectors").filter(
        (pl.col("height_cm") == 153.7) & (pl.col("position") == "right")
    )
    flux = plates.select("tds_mg_m2_day", "mg_mg_m2_day").mean().to_numpy()[0]
    speed = flux / (
        0.864 * read("filter").select("tds_ug_m3", "mg_ug_m3").to_numpy()[0]
    )
    print("Speed (cm/s), ratio", speed, speed[1] / speed[0])
    mu = par.gas.get_dynamic_viscosity(296.55)
    path = par.gas.get_molecule_mean_free_path(0.0289652, 296.55, 101325.0, mu)
    for day in (
        read("optical")
        .sort("excel_day", "r80_um")
        .partition_by("excel_day", maintain_order=True)
    ):
        r = day["r80_um"].to_numpy() * 1e-6
        slip = par.particles.get_cunningham_slip_correction(
            par.particles.get_knudsen_number(path, r)
        )
        v = par.particles.get_particle_settling_velocity(r, 1150.0, slip, mu)
        w = np.maximum(0, (day["mean"] - day["low_mean"]).to_numpy()) * r**3
        print("Settling (mg/m²/day)", 86.4 * TDS[-1] * (w @ v) / w.sum())


def laws():
    """Yield composition by radius and an additive collector term."""
    for base in (0.0345, 0.0352):
        for offset in (0.045, 0.055, 0.065, 0.075):
            yield "residual", np.full(31, base), offset
    cuts = [1, 3, 5, 8, 12, 20, 35, 50, 70]
    for j, low in enumerate(cuts):
        for high in cuts[j + 1 :] + [200]:
            for factor in (1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 5.0):
                band = (RADII > low * 1e-6) & (RADII <= high * 1e-6)
                yield (
                    "interval" if high < 200 else "tail",
                    np.where(band, 0.0351 * factor, 0.0351),
                    0.0,
                )


def design(air, flux, bands, splash):
    """One column per radius plus an optional splash-only contribution."""
    x = np.vstack([flux.T * 86.4, air[:, 1], air[:, 0]])
    optical = (
        [
            (3, 0, 1, 0.71367),
            (3, 1, 2, 1.86801),
            (3, 2, 3.5, 1.94421),
            (3, 3.5, 5, 2.77362),
        ]
        if bands
        else [(3, 0, 4.95, 8.5), (4, 0, 4.95, 18.8)]
    )
    e = np.array(
        [
            x[i]
            * ((RADII >= lo * 1e-6) & (RADII < hi * 1e-6))
            / (0.3 * target)
            for i, lo, hi, target in optical
        ]
    )
    if splash:
        x = np.c_[x, [1, 0, 0, 0, 0]]
        e = np.c_[e, np.zeros(len(e))]
    mass = np.vstack((x[:4] / SD[:, None], e))
    return mass, x[:4], np.linalg.norm(mass, axis=0)


def score(system, composition, offset, splash, relative=0.10, weights=None):
    """Fit nonnegative source weights or score a frozen source."""
    mass, x, norm = system
    fraction = np.r_[composition, splash] if splash else composition
    contrast = x * (fraction - SHARE[:, None]) / (SE * TDS)[:, None]
    matrix = np.vstack((mass, contrast))
    target = np.r_[
        TDS / SD,
        np.full(len(mass) - 4, 1 / 0.3),
        -offset / (SE[:3] * TDS[:3]),
        0.0,
    ]
    if weights is None:
        keep = norm > 0
        scaled = matrix[:, keep] / norm[keep]
        scaled[-1] *= 0.10 / relative
        solution, residual = nnls(scaled, target, maxiter=5000)
        weights = np.zeros(len(norm))
        weights[keep] = solution / norm[keep]
        return residual**2, weights
    matrix[-1] *= 0.10 / relative
    return np.sum((matrix @ weights - target) ** 2), weights


def transport(air, flux, weights, fraction, depth):
    """Remove the same fraction of salt and Mg in each size bin."""
    speed = np.divide(flux, air, out=np.zeros_like(air), where=air > 0)
    initial = air * weights[:31]
    final = initial * np.exp(-speed * 2000 / depth)
    assert np.all((final >= 0) & (final <= initial))
    start = initial @ fraction
    end = final @ fraction
    return 100 * (
        (end / final.sum()) / (start / initial.sum()) - 1
    ), start - end


if __name__ == "__main__":
    reference()
