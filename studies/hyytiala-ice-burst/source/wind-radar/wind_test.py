# %% Wind-registered horizontal precipitation and fixed-column ice echo
"""Test a prescribed wind translation against persistence and wrong directions."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from geographiclib.geodesic import Geodesic
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
SITE = (61.844, 24.287)
GEO = Geodesic.WGS84
FIELDS = ("DBZH", "ZDR", "RHOHV")
CONTROLS = ("upwind", "stationary", "downwind", "cross_east", "cross_west")
TARGET = 408.84942626953125


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def agreement(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    a, b = x[ok], y[ok]
    rho = (
        spearmanr(a, b).statistic
        if len(a) > 2 and min(np.ptp(a), np.ptp(b)) > 0
        else np.nan
    )
    return len(a), np.mean(np.abs(a - b)), rho


def wind_at(height):
    data = np.genfromtxt(
        HERE.parent / "sounding-low-level.csv", delimiter=",", names=True
    )
    return np.array(
        [
            np.interp(height, data["height_m_AGL"], data[key])
            for key in ("wind_U_m_s", "wind_V_m_s")
        ]
    )


def make_sampler(archive):
    lat, lon, _ = archive["radar"]
    ranges = archive["range_m"]
    angles = [archive[f"az{i}"] for i in range(len(archive["time"]))]
    fields = [archive[f"value{i}"] for i in range(len(angles))]

    @lru_cache(maxsize=None)
    def polar(east, north):
        endpoint = GEO.Direct(
            *SITE, np.degrees(np.arctan2(east, north)), np.hypot(east, north)
        )
        p = GEO.Inverse(lat, lon, endpoint["lat2"], endpoint["lon2"])
        r = 6371000 * 4 / 3
        slant = r * np.sin(p["s12"] / r) / np.cos(p["s12"] / r + np.radians(0.3))
        return p["azi1"], slant

    def sample(i, east, north):
        # Round sub-metre displacements only to share geodesic calculations.
        az, dist = polar(round(east, 1), round(north, 1))
        a = np.argmin(np.abs(angles[i] - az))
        g = np.argmin(np.abs(ranges - dist))
        if a == 0 or a == len(angles[i]) - 1 or g == 0 or g == len(ranges) - 1:
            raise ValueError("Point outside retained radar sector")
        vals = fields[i][:, a - 1 : a + 2, g - 1 : g + 2].reshape(3, 9)
        return np.nanmedian(vals, axis=1)

    return sample


def run(out):
    data = np.load(HERE / "cband.npz")
    times = data["time"]
    sample = make_sampler(data)
    w = wind_at(TARGET)
    with (HERE / "winds" / "three-beam-profiles.csv").open() as stream:
        direct = [
            r
            for r in csv.DictReader(stream)
            if abs(float(r["height_agl_m"]) - TARGET) < 1 and r["pass_002"] == "True"
        ]
    assert len(direct) == 1
    direct_wind = np.array([float(direct[0][k]) for k in ("u", "v")])
    sites = [(e, n) for e in (-6000, 0, 6000) for n in (-6000, 0, 6000)]
    radar = np.load(HERE.parent / "spectra" / "slow-echo-fields.npz")
    gate = np.argmin(abs(radar["height_m"] - TARGET))
    mt = radar["minute"] + 0.5
    column = []
    for t in times:
        k = (mt >= t - 2.5) & (mt < t + 2.5)
        column.append(
            [
                np.mean(radar[f][k, gate]) if k.sum() == 5 else np.nan
                for f in ("excess_h", "excess_h_fraction", "detected")
            ]
        )
    column = np.array(column)
    rows = []
    scores = []
    associations = []
    contrasts = []
    for lag in (1, 2, 3):
        valid = np.arange(lag, len(times))
        center = np.array([sample(i, 0, 0) for i in valid])
        truth = np.array([[sample(i, e, n) for e, n in sites] for i in valid])
        # Site forecast for each repeated, aligned pair; the same valid times apply to controls.
        forecasts = {}
        for kind in (
            *CONTROLS,
            "slower",
            "faster",
            "turn_left",
            "turn_right",
            "wind_255m",
            "wind_613m",
            "early_lidar",
        ):
            vector = {
                "upwind": w,
                "stationary": 0 * w,
                "downwind": -w,
                "cross_east": np.array([-w[1], w[0]]),
                "cross_west": np.array([w[1], -w[0]]),
                "slower": w * 0.75,
                "faster": w * 1.25,
                "early_lidar": direct_wind,
                "wind_255m": wind_at(255),
                "wind_613m": wind_at(613),
            }.get(kind)
            if vector is None:
                theta = np.radians(20 if kind == "turn_left" else -20)
                vector = (
                    np.array(
                        [
                            [np.cos(theta), -np.sin(theta)],
                            [np.sin(theta), np.cos(theta)],
                        ]
                    )
                    @ w
                )
            pred = []
            for i in valid:
                delta = vector * 60 * (times[i] - times[i - lag])
                pred.append(
                    [sample(i - lag, e - delta[0], n - delta[1]) for e, n in sites]
                )
            pred = np.array(pred)
            p = pred[:, 4, :]
            forecasts[kind] = p
            for idx, i in enumerate(valid):
                rows.append(
                    dict(
                        lead_min=lag * 5,
                        control=kind,
                        utc_min=times[i],
                        **{f"actual_{f}": center[idx, j] for j, f in enumerate(FIELDS)},
                        **{f"pred_{f}": p[idx, j] for j, f in enumerate(FIELDS)},
                        echo_power=column[i, 0],
                        echo_fraction=column[i, 1],
                        detection=column[i, 2],
                    )
                )
            for j, field in enumerate(FIELDS):
                for label, mask in (
                    ("full", valid >= 0),
                    ("burst", (times[valid] >= 910) & (times[valid] < 995)),
                ):
                    for site, xx, yy in [
                        ("center", p[:, j], center[:, j]),
                        ("nine_points", pred[:, :, j], truth[:, :, j]),
                    ]:
                        n, mae, rho = agreement(xx[mask].flatten(), yy[mask].flatten())
                        _, d_mae, d_rho = agreement(
                            np.diff(xx[mask], axis=0).flatten(),
                            np.diff(yy[mask], axis=0).flatten(),
                        )
                        scores.append(
                            dict(
                                lead_min=lag * 5,
                                control=kind,
                                field=field,
                                sample=site,
                                window=label,
                                n=n,
                                mae=mae,
                                rho=rho,
                                difference_mae=d_mae,
                                difference_rho=d_rho,
                            )
                        )
                for key, sig in zip(
                    ("power", "fraction", "occurrence"), column[valid].T, strict=True
                ):
                    ok = (
                        np.isfinite(sig)
                        & np.isfinite(p[:, j])
                        & (times[valid] >= 890)
                        & (times[valid] < 1020)
                    )
                    _, _, rho = agreement(p[ok, j], sig[ok])
                    _, _, drho = agreement(np.diff(p[ok, j]), np.diff(sig[ok]))
                    associations.append(
                        dict(
                            lead_min=lag * 5,
                            control=kind,
                            field=field,
                            signal=key,
                            pairs=int(ok.sum()),
                            rho=rho,
                            difference_rho=drho,
                        )
                    )
        # Pair absolute errors before resampling contiguous blocks (3 five-minute scans).
        rng = np.random.default_rng(409)
        nd = len(valid)
        starts = rng.integers(0, nd, size=(2000, (nd + 2) // 3))
        ids = ((starts[:, :, None] + np.arange(3)) % nd).reshape(2000, -1)[:, :nd]
        for j, field in enumerate(FIELDS):
            improvement = abs(forecasts["stationary"][:, j] - center[:, j]) - abs(
                forecasts["upwind"][:, j] - center[:, j]
            )
            lo, hi = np.nanpercentile(np.nanmean(improvement[ids], axis=1), [10, 90])
            contrasts.append(
                dict(
                    lead_min=lag * 5,
                    field=field,
                    mae_gain=np.nanmean(improvement),
                    p10=lo,
                    p90=hi,
                )
            )
    write(out / "forecasts.csv", rows)
    write(out / "scores.csv", scores)
    write(out / "echo-associations.csv", associations)
    write(out / "paired-errors.csv", contrasts)
    # Verify geolocation, units, decoding and beam selection against the earlier independent extraction.
    with (HERE.parent / "fmi-source-cells.csv").open() as f:
        ref = [r for r in csv.DictReader(f) if r["location"] == "site"]
    assert len(ref) == len(times) == 31
    for i, obs in enumerate(ref):
        np.testing.assert_allclose(
            sample(i, 0, 0), [float(obs[k + "_median9"]) for k in FIELDS], atol=1e-5
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    run(parser.parse_args().out)
