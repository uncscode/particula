"""Idealized deposition and sampling control, not an STXM retrieval."""

from functools import lru_cache

import numpy as np
import polars as pl
from scipy.ndimage import gaussian_filter


@lru_cache(maxsize=32)
def geometry(diameter, height):
    """Match enclosed volumes of concentric cylinders before/after flattening."""
    a = np.sqrt((diameter**3 / height - height**2) / 3)
    if a < height:
        raise ValueError("only shallow caps are resolved")
    rc = (a * a + height * height) / (2 * height)
    s = np.linspace(0.0, a, 4097)
    z = np.sqrt(rc * rc - s * s)
    thick = z - (rc - height)
    cumulative = (
        12 * ((rc**3 - z**3) / 3 - (rc - height) * s * s / 2) / diameter**3
    )
    assert abs(cumulative[-1] - 1) < 1e-10
    # A sphere's fractional volume interior to cylindrical radius b/R
    # equals 1 - (1 - (b/R)^2)^(3/2).
    original = np.sqrt(1 - np.clip(1 - cumulative, 0, 1) ** (2 / 3))
    return s, original, thick


def observe(
    diameter,
    q,
    shift,
    phi,
    phase,
    contrast,
    blur,
    sub=4,
    height=100.0,
    pixel=35.0,
):
    """Return apparent distance and EC volume recovery for one synthetic map.

    shift is a transverse core displacement in units of the original radius.
    This can represent either projected displacement or differential slip.
    The vertical compression is the same for all material in a column.
    """
    s, r, t = geometry(diameter, height)
    half = int(np.ceil(s[-1] / pixel)) + 4
    centers = np.arange(-half, half + 1)
    fine = (np.arange(sub) + 0.5) / sub - 0.5
    axis = (centers[:, None] + fine).ravel()
    x = (axis[None, :] - phase[0]) * pixel
    y = (axis[:, None] - phase[1]) * pixel
    rho = np.hypot(x, y)
    b = np.interp(rho, s, r)
    z = np.interp(rho, s, t, right=0.0)
    cosine = (x * np.cos(phi) + y * np.sin(phi)) / np.maximum(rho, 1e-12)
    distance = b * b + shift**2 - 2 * shift * b * cosine
    ec = z * np.sqrt(
        np.maximum(q * q - distance, 0) / np.maximum(1 - b * b, 1e-14)
    )

    def sample(field):
        grid = field.reshape(len(centers), sub, len(centers), sub).mean(
            axis=(1, 3)
        )
        return gaussian_filter(grid, blur / 2.355) if blur else grid

    total, signal = sample(z), sample(ec)
    support = total > 0.05 * total.max()
    # Proxy for thresholding the carbon resonance relative to total carbon.
    peak = contrast * signal
    detected = support & (peak > 0.35 * (peak + total - signal))
    if not detected.any():
        return np.nan, 0.0
    xy = np.stack(np.nonzero(support), axis=1)
    delta = xy - xy.mean(axis=0)
    weights = (signal * detected)[support]
    rel = (
        np.linalg.norm(np.average(delta, axis=0, weights=weights))
        / np.linalg.norm(delta, axis=1).max()
    )
    represented = (
        signal[detected].sum() * pixel**2 / (np.pi / 6 * (diameter * q) ** 3)
    )
    return rel, represented


def test_maps(pop, draws=32, sub=4):
    """Repeat common subpixel phases across all paired controls."""
    rng = np.random.default_rng(127)
    phase = rng.uniform(-0.5, 0.5, (draws, 2))
    angle = rng.uniform(0, 2 * np.pi, draws)
    # Quantiles of the projected distance for a uniform core center.
    random = np.sqrt(1 - ((np.arange(draws) + 0.5) / draws) ** (2 / 3))
    rows = []
    for mode in ("center", "one_pixel", "slip", "random"):
        for contrast, blur in [(7.0, 1.0), (3.0, 0.0), (12.0, 2.0)]:
            vals = []
            for d, weight in zip(pop.diameter, pop.weights, strict=True):
                if weight == 0:
                    continue
                q = 0.30
                radius = geometry(d, 100.0)[0][-1]
                one_pixel = np.interp(35.0, *geometry(d, 100.0)[:2])
                shifts = dict(
                    center=np.zeros(draws),
                    one_pixel=np.full(draws, one_pixel),
                    slip=np.full(draws, 0.35),
                    random=(1 - q) * random,
                )[mode]
                for j, shift in enumerate(shifts):
                    assert 0 <= shift <= 1 - q and radius > 35
                    r, frac = observe(
                        d, q, shift, angle[j], phase[j], contrast, blur, sub
                    )
                    vals.append((weight / draws, shift, r, frac))
            weights, truth, measured, vol = np.asarray(vals).T
            ok = np.isfinite(measured)
            hist = np.histogram(
                measured[ok], bins=np.linspace(0, 1, 11), weights=weights[ok]
            )[0]
            rows.append(
                dict(
                    case=mode,
                    contrast=contrast,
                    fwhm_pixels=blur,
                    draws=draws,
                    sub=sub,
                    detection=weights[ok].sum(),
                    mean_input=weights @ truth,
                    mean_measured=np.average(measured[ok], weights=weights[ok]),
                    p_above_03=hist[3:].sum() / hist.sum(),
                    detected_volume=weights @ vol,
                    cdf_gap=np.max(
                        abs(np.cumsum(hist / hist.sum() - pop.projected))
                    ),
                )
            )
    return pl.DataFrame(rows)


def response(pop, grid, draws=32, sub=3, contrast=7.0, blur=1.0):
    """Numerical response for isotropic placement and random pixel phases."""
    from scipy.stats import qmc

    angles = qmc.Sobol(4, seed=127).random_base2(int(np.log2(draws)))
    assert draws == len(angles)
    mu = angles[:, 0]
    phi = angles[:, 1] * np.pi / 2
    phase = angles[:, 2:] - 0.5
    rows = []
    for i, dc, u in zip(*grid, strict=True):
        d = pop.diameter[i]
        if pop.weights[i] == 0:
            rows.append((i, dc, u, 0, *([0] * 10)))
            continue
        shifts = u * np.sqrt(1 - mu**2)
        mapped = [
            observe(d, dc / d, z, a, p, contrast, blur, sub)[0]
            for z, a, p in zip(shifts, phi, phase, strict=True)
        ]
        radius = np.array(mapped)
        good = np.isfinite(radius)
        hist = np.histogram(radius[good], bins=np.linspace(0, 1, 11))[0]
        rows.append((i, dc, u, good.sum(), *hist))
    return np.asarray(rows)


def challenge():
    """Break the prospective count rule with projected synthetic deposits."""
    from experiment import N, decision, design
    from scipy.stats import binom, qmc

    t, p0, p1 = decision(0.5, 0.025)
    k = design(p0, p1)["k"]
    draws = qmc.Sobol(5, seed=731).random_base2(10)
    mu, radial, phi = draws[:, :3].T
    orient = np.sqrt(1 - mu * mu)
    phase = draws[:, 3:] - 0.5
    rows = []
    for d, q, pixel, blur, sub in [
        (400, 0.5, 35, 1.0, 3),
        (400, 0.5, 35, 1.0, 5),
        (250, 0.5, 35, 1.0, 3),
        (600, 0.5, 35, 1.0, 3),
        (400, 0.3, 35, 1.0, 3),
        (400, 0.7, 35, 1.0, 3),
        (400, 0.5, 17.5, 1.0, 3),
        (400, 0.5, 17.5, 2.0, 3),
    ]:
        s, r, _ = geometry(d, 100.0)
        table = []
        for z in (orient * np.cbrt(radial), orient):
            obs = np.array(
                [
                    observe(
                        d,
                        q,
                        u * (1 - q),
                        angle * np.pi / 2,
                        p,
                        7.0,
                        blur,
                        sub,
                        pixel=pixel,
                    )[0]
                    for u, angle, p in zip(z, phi, phase, strict=True)
                ]
            )
            for corrected, location in enumerate(
                (obs, np.interp(obs * s[-1], s, r))
            ):
                measured = location / (1 - q)
                table.append((corrected, z, measured))
        for corrected in (0, 1):
            for count in (256, 1024):
                _, v, signal = table[corrected]
                _, sph, edge = table[2 + corrected]
                a, b = signal[:count], edge[:count]
                miss = np.r_[np.isnan(a), np.isnan(b)]
                delta = abs(np.r_[a - v[:count], b - sph[:count]])
                # Missing particles have a lower and upper effect on counts.
                pvol = np.mean(a >= t)
                psurf = np.mean(b >= t)
                worst_null = pvol + np.mean(np.isnan(a))
                rows.append(
                    dict(
                        d_nm=d,
                        q=q,
                        step_nm=pixel,
                        fwhm_px=blur,
                        sub=sub,
                        inverted=bool(corrected),
                        n_per_law=count,
                        missing=miss.mean(),
                        within=np.mean(delta <= 0.025),
                        median_error=np.nanmedian(delta),
                        high_error=np.nanquantile(delta, 0.95),
                        p_volume=pvol,
                        p_rim=psurf,
                        alpha_high=binom.sf(k - 1, N, worst_null),
                        power_low=binom.sf(k - 1, N, (pvol + psurf) / 2),
                    )
                )
    return pl.DataFrame(rows)


def calibrated(maps):
    """Hold the pass threshold fixed. Calibrate k on the separate pilot grid."""
    from experiment import N, decision
    from scipy.stats import binom, qmc

    t, _, _ = decision(0.5, 0.025)
    pilot = maps.filter(
        (pl.col("step_nm") == 35)
        & (pl.col("fwhm_px") == 1)
        & (pl.col("n_per_law") == 1024)
        & (pl.col("sub") == 3)
        & pl.col("inverted")
    )
    assert pilot.height == 5 and pilot["missing"].max() == 0
    bound = pilot["p_volume"].max() + 0.01
    k = int(binom.isf(0.05, N, bound)) + 1
    rows = []
    for d in (300, 500):
        for q in (0.4, 0.6):
            s, r, _ = geometry(d, 100.0)
            for contrast, blur, height in [
                (7.0, 1.0, 100.0),
                (3.0, 0.5, 100.0),
                (12.0, 2.0, 100.0),
                (7.0, 1.0, 80.0),
                (7.0, 1.0, 120.0),
            ]:
                draws = qmc.Sobol(5, seed=68211).random_base2(10)
                mu, radial, phi = draws[:, :3].T
                orient = np.sqrt(1 - mu * mu)
                phase = draws[:, 3:] - 0.5
                levels = []
                for z in (orient * np.cbrt(radial), orient):
                    obs = np.array(
                        [
                            observe(
                                d,
                                q,
                                u * (1 - q),
                                angle * np.pi / 2,
                                p,
                                contrast,
                                blur,
                                3,
                                height=height,
                                pixel=35.0,
                            )[0]
                            for u, angle, p in zip(z, phi, phase, strict=True)
                        ]
                    )
                    measured = np.interp(obs * s[-1], s, r) / (1 - q)
                    levels.append(measured)
                vol, surf = levels
                for draws in (512, 1024):
                    pv = np.mean(vol[:draws] >= t)
                    ps = np.mean(surf[:draws] >= t)
                    missed = np.mean(np.isnan(vol[:draws]))
                    rows.append(
                        dict(
                            d_nm=d,
                            q=q,
                            height_nm=height,
                            contrast=contrast,
                            blur=blur,
                            n=draws,
                            k=k,
                            pilot_bound=bound,
                            p_volume=pv,
                            p_rim=ps,
                            missed_volume=missed,
                            missed_rim=np.mean(np.isnan(surf[:draws])),
                            alpha_high=binom.sf(k - 1, N, pv + missed),
                            power_low=binom.sf(k - 1, N, (pv + ps) / 2),
                        )
                    )
    return pl.DataFrame(rows)
