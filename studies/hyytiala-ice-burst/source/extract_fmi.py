"""Extract near-surface C-band returns at two conditional source locations."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fsspec
import h5py
import numpy as np
from geographiclib.geodesic import Geodesic

BUCKET = "https://fmi-opendata-radar-volume-hdf5.s3.eu-west-1.amazonaws.com"
SITE = (61.8440, 24.2870)  # Hyytiälä Cloudnet station WGS84
GEO = Geodesic.WGS84


def points(footprint):
    points = {"site": SITE}
    with footprint.open() as f:
        for row in csv.DictReader(f):
            if (
                row["interface_case"] != "central_m"
                or float(row["ground_flux_speed_quantile"]) != 0.5
            ):
                continue
            east, north = [
                float(row[key]) for key in ("source_east_km", "source_north_km")
            ]
            direction = np.degrees(np.arctan2(east, north))
            endpoint = GEO.Direct(*SITE, direction, np.hypot(east, north) * 1000)
            points[row["population"]] = (endpoint["lat2"], endpoint["lon2"])
    return points


def gate(radar, point):
    ra = radar["where"].attrs
    g = radar["dataset1/where"].attrs
    how = radar["dataset1/how"].attrs
    geod = GEO.Inverse(float(ra["lat"]), float(ra["lon"]), *point)
    theta = np.radians(float(g["elangle"]))
    earth = 6371000 * 4 / 3
    angle = geod["s12"] / earth
    slant = earth * np.sin(angle) / np.cos(angle + theta)
    ray_start = how["startazA"]
    width = (how["stopazA"] - ray_start) % 360
    centers = (ray_start + width / 2) % 360
    az_idx = np.argmin(np.abs((centers - geod["azi1"] + 180) % 360 - 180))
    idx = int(np.floor((slant - float(g["rstart"]) * 1000) / float(g["rscale"])))
    slant_gate = (idx + 0.5) * float(g["rscale"]) + float(g["rstart"]) * 1000

    def asl(elev_deg):
        return (
            float(ra["height"])
            + np.hypot(
                earth + slant_gate * np.sin(np.radians(elev_deg)),
                slant_gate * np.cos(np.radians(elev_deg)),
            )
            - earth
        )

    halfbeam = radar["how"].attrs["beamwV"] / 2
    el = g["elangle"]
    return (
        int(az_idx),
        idx,
        dict(
            lat=point[0],
            lon=point[1],
            range_km=slant_gate / 1000,
            az_deg=centers[az_idx],
            el_deg=el,
            beam_low_m_asl=asl(el - halfbeam),
            beam_center_m_asl=asl(el),
            beam_high_m_asl=asl(el + halfbeam),
            gate_range_m=g["rscale"],
            ray_width_deg=width[az_idx],
            beam_width_deg=2 * halfbeam,
        ),
    )


def extract(scan_time, coords, local):
    stamp = scan_time.strftime("%Y%m%d%H%M")
    url = f"{BUCKET}/2024/02/16/fikan/{stamp}_fikan_PVOL.h5"
    if local:
        stream = (local / f"{stamp}_fikan_PVOL.h5").open("rb")
    else:
        stream = fsspec.open(
            url, mode="rb", block_size=256 * 1024, cache_type="blockcache"
        ).open()
    with stream, h5py.File(stream, "r") as radar:
        scan = radar["dataset1"]
        assert float(scan["where"].attrs["elangle"]) < 0.5
        start = scan["what"].attrs["starttime"].decode()
        end = scan["what"].attrs["endtime"].decode()
        rows = []
        for name, point in coords.items():
            ray, idx, data = gate(radar, point)
            data.update(
                time_utc=scan_time.isoformat(),
                scan_start_utc=start,
                scan_end_utc=end,
                location=name,
                ray_index=ray,
                gate_index=idx,
            )
            for num, quantity in [(2, "DBZH"), (5, "ZDR"), (7, "RHOHV")]:
                group = scan[f"data{num}"]
                attrs = group["what"].attrs
                assert attrs["quantity"].decode() == quantity
                raw = group["data"][ray - 1 : ray + 2, idx - 1 : idx + 2]
                ok = (raw != attrs["nodata"]) & (raw != attrs["undetect"])
                values = np.where(
                    ok, raw.astype(float) * attrs["gain"] + attrs["offset"], np.nan
                )
                data[quantity] = values[1, 1]
                data[quantity + "_median9"] = (
                    np.nanmedian(values) if np.any(ok) else np.nan
                )
                data[quantity + "_valid9"] = np.count_nonzero(ok)
            rows.append(data)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("footprint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--local", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--start", default="14:30")
    p.add_argument("--end", default="17:00")
    args = p.parse_args()
    coords = points(args.footprint)
    start = datetime.fromisoformat("2024-02-16T" + args.start).replace(
        tzinfo=timezone.utc
    )
    end = datetime.fromisoformat("2024-02-16T" + args.end).replace(tzinfo=timezone.utc)
    times = [
        start + timedelta(minutes=5 * i)
        for i in range(int((end - start).total_seconds() // 300 + 1))
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = [
            r
            for part in pool.map(lambda t: extract(t, coords, args.local), times)
            for r in part
        ]
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
