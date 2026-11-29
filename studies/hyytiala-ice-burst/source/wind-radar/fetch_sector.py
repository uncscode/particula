# %% Lowest C-band sweep around Hyytiälä, 16 February 2024.
"""Keep the subset of original gates needed to evaluate alternative wind paths."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fsspec
import h5py
import numpy as np

BUCKET = "https://fmi-opendata-radar-volume-hdf5.s3.eu-west-1.amazonaws.com"
BASE = datetime(2024, 2, 16, 14, 30, tzinfo=timezone.utc)
CHANNELS = ("DBZH", "ZDR", "RHOHV")


def read(i, local):
    stamp = (BASE + timedelta(minutes=5 * i)).strftime("%Y%m%d%H%M")
    name = f"{stamp}_fikan_PVOL.h5"
    stream = (
        (local / name).open("rb")
        if local
        else fsspec.open(
            f"{BUCKET}/2024/02/16/fikan/{name}",
            mode="rb",
            block_size=256 * 1024,
            cache_type="blockcache",
        ).open()
    )
    with stream, h5py.File(stream) as radar:
        scan = radar["dataset1"]
        g = scan["where"].attrs
        assert g["elangle"] == 0.3 and g["rscale"] == 500 and g["rstart"] == 0
        how = scan["how"].attrs
        start = how["startazA"]
        centers = (start + (how["stopazA"] - start) % 360 / 2) % 360
        # Preserve original indices across changes of scan starting azimuth.
        rays = np.flatnonzero((centers >= 55) & (centers <= 119))
        assert len(np.unique(rays)) == len(rays) and len(rays) >= 60
        sector = []
        for number, field in zip((2, 5, 7), CHANNELS, strict=True):
            group = scan[f"data{number}"]
            attr = group["what"].attrs
            assert attr["quantity"].decode() == field
            raw = group["data"][rays, 108:270]
            valid = (raw != attr["undetect"]) & (raw != attr["nodata"])
            sector.append(
                np.where(
                    valid, raw.astype(float) * attr["gain"] + attr["offset"], np.nan
                ).astype("float32")
            )
        order = centers[rays].argsort()
        fields = np.stack(sector)[:, order, :]
        mid = []
        for key in ("starttime", "endtime"):
            h, m, s = [int(scan["what"].attrs[key][i : i + 2]) for i in (0, 2, 4)]
            mid.append(h * 60 + m + s / 60)
        loc = radar["where"].attrs
        return (
            centers[rays][order],
            fields,
            np.mean(mid),
            [loc["lat"], loc["lon"], loc["height"]],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--local", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    scans = [18] if args.pilot else list(range(31))
    with ThreadPoolExecutor(max_workers=5) as pool:
        data = list(pool.map(lambda i: read(i, args.local), scans))
    # Variable number of rays per scan, so use one array per timestamp.
    out = dict(
        time=np.array([r[2] for r in data]),
        radar=data[0][3],
        field=CHANNELS,
        range_m=np.arange(108, 270) * 500 + 250,
    )
    for j, (az, field, _, loc) in enumerate(data):
        np.testing.assert_allclose(loc, out["radar"])
        out[f"az{j}"] = az
        out[f"value{j}"] = field
    np.savez_compressed(args.output, **out)


if __name__ == "__main__":
    main()
