"""Check that summed archive co-polar power reproduces the released equivalent reflectivity."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def field(source, key):
    with tempfile.NamedTemporaryFile() as tmp:
        subprocess.run(
            ["h5dump", "-d", key, "-b", "LE", "-o", tmp.name, str(source)],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        return np.fromfile(tmp.name, "<f4").astype(float)


def check(compact, radar, out):
    with np.load(compact) as d:
        minutes = d["minute"]
        heights = d["height_m"]
        total = d["vv"].sum(axis=-1, dtype=float)
    raw_t = 60 * field(radar, "time")
    gates = field(radar, "range")
    np.testing.assert_allclose(heights, gates[: len(heights)], atol=0.01)
    raw_z = field(radar, "Zh").reshape(len(raw_t), len(gates))[:, : len(heights)]
    raw_z = np.where(abs(raw_z) < 300, raw_z, np.nan)
    z = np.array(
        [
            np.nanmean(10 ** (raw_z[(raw_t >= t) & (raw_t < t + 1)] / 10), axis=0)
            for t in minutes
        ]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        diff = 10 * np.log10(total / z)
    finite = np.isfinite(diff)
    metrics = {
        "finite_gate_minutes": int(finite.sum()),
        "median_error_db": float(np.nanmedian(diff[finite])),
        "p95_abs_error_db": float(np.nanpercentile(abs(diff[finite]), 95)),
        "max_abs_error_db": float(np.max(abs(diff[finite]))),
    }
    out.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compact", type=Path)
    p.add_argument("radar", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    check(a.compact, a.radar, a.output)
