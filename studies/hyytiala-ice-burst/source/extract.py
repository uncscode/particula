# %% Extract Pfeifer et al. camera products without modifying original NetCDFs.
import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def field(path, name, dtype, shape):
    with tempfile.NamedTemporaryFile() as tmp:
        subprocess.run(
            ["h5dump", "-d", name, "-b", "LE", "-o", tmp.name, str(path)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return np.fromfile(tmp.name, dtype=dtype).reshape(shape)


def extract(source, dest):
    out = {}
    for name in ("droplet", "hemisphere", "sip"):
        f = source / (name + ".nc")
        vf = source / (name + "_vels.nc")
        t = field(f, "time", "<i8", -1)
        vt = field(vf, "time", "<i8", -1)
        np.testing.assert_array_equal(t, vt)
        if "time" in out:
            np.testing.assert_array_equal(t, out["time"])
        out["time"] = t
        nt = len(t)
        for side in ("left", "right"):
            bounds = field(f, "D_bins_" + side, "<f4", (nt, 300))
            np.testing.assert_array_equal(
                bounds, np.broadcast_to(bounds[0], bounds.shape)
            )
            if side in out:
                np.testing.assert_array_equal(out[side], bounds[0])
            out[side] = bounds[0]
        out[name] = field(f, "PSD", "<f4", (nt, 5, 2, 300))[:, 0, 0, :]
        out[name + "_v"] = field(vf, "velocity_dist", "<f4", (nt, 4, 2, 4, 300))[
            :, 0, 0, 2, :
        ]
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "camera.npz", **out)
    files = sorted(source.glob("*.nc"))
    (dest / "raw.sha256").write_text(
        "".join(
            hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n"
            for f in files
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    extract(args.source, args.dest)
