"""Sounding and reanalysis profiles. SI, down positive."""

from zipfile import ZipFile

import numpy as np
import polars as pl
from sources import SOURCE


def ew(t):
    """Return saturation pressure over liquid water in Pa for temperature in K."""
    return 611.2 * np.exp(17.62 * (t - 273.15) / (t - 30.03))


def ei(t):
    """Return saturation pressure over ice in Pa for temperature in K."""
    return 611.2 * np.exp(22.46 * (t - 273.15) / (t - 0.60))


def sonde(z, may):
    """Interpolate one IGRA sounding at heights z in metres."""
    with ZipFile(SOURCE) as archive:
        data = (
            archive.read("igra.txt").decode().split("#")[1 + may].splitlines()
        )
    assert len(data) - 1 == int(data[0].split()[6])
    a = np.array(
        [
            [
                int(row[i : i + n])
                for i, n in [
                    (9, 6),
                    (16, 5),
                    (22, 5),
                    (34, 5),
                    (40, 5),
                    (46, 5),
                ]
            ]
            for row in data[1:]
        ]
    )
    a = a[a[:, 0] > 0]
    assert np.all(np.diff(a[:, 0]) < 0)
    p, h, t, d, wd, ws = a.T
    ok = h > -9000
    heights = np.interp(-np.log(p), -np.log(p[ok]), h[ok])

    def at(x, mask):
        assert heights[mask].min() <= min(z) <= max(z) <= heights[mask].max()
        return np.interp(z, heights[mask], x[mask])

    T = 273.15 + at(t, t > -9000) / 10
    P = np.exp(at(np.log(p), ok))
    e = ew(T - at(d, d > -9000) / 10)
    good = (wd >= 0) & (ws >= 0)
    u = at(-np.sin(np.radians(wd)) * ws / 10, good)
    v = at(-np.cos(np.radians(wd)) * ws / 10, good)
    return np.array([P, T, e / ei(T), np.zeros_like(P), u, v])


def profiles():
    """Build one-metre forcing arrays ordered from release to cloud top."""
    with ZipFile(SOURCE) as archive, archive.open("era.csv") as member:
        f = pl.read_csv(member)
    assert (
        f.height == 1080
        and not f.select("utc", "lat", "lon", "hPa", "var")
        .is_duplicated()
        .any()
    )
    E = f.pivot(
        on="var", index=["utc", "lat", "lon", "hPa"], values="value"
    ).sort("hPa", descending=True)
    out = {}
    for may, day in enumerate(["June", "May"]):
        z = np.arange([7800, 7500][may], [6300, 6900][may] - 1, -1)
        out[day + "_IGRA"] = sonde(z, may)
        for (lat, lon), a in E.filter(
            pl.col("utc").str.starts_with(["2019", "2020"][may])
        ).group_by(["lat", "lon"]):
            both = []
            for tm in sorted(a["utc"].unique()):
                b = a.filter(pl.col("utc") == tm)
                h = b["geopotential"].to_numpy() / 9.80665
                assert np.all(np.diff(h) > 0) and min(h) < min(z) < max(
                    z
                ) < max(h)

                def interp(name, z=z, h=h, b=b):
                    return np.interp(z, h, b[name].to_numpy())

                p = np.exp(np.interp(z, h, np.log(b["hPa"].to_numpy() * 100.0)))
                t = interp("temperature")
                q = interp("specific_humidity")
                both.append(
                    np.array(
                        [
                            p,
                            t,
                            p * q / (0.622 + 0.378 * q) / ei(t),
                            interp("vertical_velocity")
                            * 287.05
                            * t
                            / p
                            / 9.80665,
                            interp("u_component_of_wind"),
                            interp("v_component_of_wind"),
                        ]
                    )
                )
            w = [25 / 60, 8 / 60][may]
            out[f"{day}_{lat}_{lon}"] = (1 - w) * both[0] + w * both[1]
    return dict(sorted(out.items()))


if __name__ == "__main__":
    rows = []
    for k, a in profiles().items():
        h = 7500 if k.startswith("May") else 7800
        assert np.all(np.isfinite(a))
        for i, (p, t, r, d, u, v) in enumerate(a.T[::10]):
            rows.append(
                dict(
                    profile=k,
                    z_m=h - i * 10,
                    p_Pa=p,
                    T_K=t,
                    RHi=r,
                    RHw=r * ei(t) / ew(t),
                    down_ms=d,
                    east_ms=u,
                    north_ms=v,
                )
            )
        print(
            k,
            np.round(
                [
                    a[2].min(),
                    a[2].mean(),
                    a[2].max(),
                    a[3, 0],
                    a[3].mean(),
                    a[4].mean(),
                ],
                3,
            ),
        )
    pl.DataFrame(rows).write_csv("profiles.csv")
