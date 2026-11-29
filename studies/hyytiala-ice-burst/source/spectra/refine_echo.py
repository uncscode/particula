"""Repeat the one-hour active comparison at 30 s and 0.084 m/s resolution."""

import csv
import struct
import tempfile
from argparse import ArgumentParser
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from extract_spectra import sample_groups
from rpgpy import read_rpg
from slow_echo import compute


def extract(files, out):
    rows = []
    epoch = datetime(2001, 1, 1)
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "minute.LV0"
        for path in files:
            for hd, m, g in sample_groups(path):
                t = epoch + timedelta(minutes=m)
                minute = t.hour * 60 + t.minute
                if not 930 <= minute < 990:
                    continue
                dst.write_bytes(hd + struct.pack("<i", len(g)) + b"".join(g))
                header, data = read_rpg(dst)
                sec = (data["Time"] % 60) + data["MSec"] * 0.001
                z = header["RAlts"][:36]
                for nb, secs in [(4, 30), (4, 60), (8, 30), (8, 60)]:
                    w = (
                        -np.asarray(header["velocity_vectors"][0, :])
                        .reshape(-1, nb)
                        .mean(axis=1)
                    )
                    for block in range(0, 60, secs):
                        good = (sec >= block) & (sec < block + secs)
                        sm = {"downspeed_m_s": w}
                        for k, a in [("vv", "VSpec"), ("hh", "HSpec")]:
                            sm[k] = (
                                data[a][good, :36, :]
                                .mean(axis=0, dtype="f8")
                                .reshape(1, 36, -1, nb)
                                .sum(axis=-1)
                            )
                        for k, a in [
                            ("noise_v", "VNoisePow"),
                            ("noise_h", "HNoisePow"),
                        ]:
                            sm[k] = (
                                data[a][good, :36].mean(axis=0, dtype="f8")[None, :]
                                * nb
                                / 1024
                            )
                        ok, v, _ = compute(sm, -22, 2, 3, min_bins=16 // nb)
                        for gate in [102, 204, 409, 511, 613, 690]:
                            j = np.argmin(abs(z - gate))
                            rows.append(
                                (nb, secs, minute + block / 60, z[j], ok[0, j], v[0, j])
                            )
    with (out / "refined-echo.csv").open("w") as f:
        cw = csv.writer(f)
        cw.writerow(
            [
                "native_bins_per_output",
                "seconds",
                "minute_utc",
                "height_m",
                "detected",
                "speed_m_s",
            ]
        )
        cw.writerows(rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("lv0", type=Path, nargs="+")
    a = p.parse_args()
    extract(a.lv0, a.output)
