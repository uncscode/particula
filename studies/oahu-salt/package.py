"""Bundle the unmodified source tables and one record per simulated cloud."""

import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = {
    "plt4_data.csv": "c0a3f74b83944fa20bc005284ceb4b9e",
    "plt10_cst_data.csv": "4c1b5ce1aade1b9f99e12162052c52af",
}
CREDIT = """Sea Salt Aerosol Datasets, version 1.0 (2023)
Katherine Ackerman and Alison Nugent
https://doi.org/10.5281/zenodo.10052135
https://creativecommons.org/licenses/by/4.0/
plt4_data.csv and plt10_cst_data.csv are unchanged CC BY 4.0 files.
arrivals.csv and clouds.csv are derived Particula study results.
See the Oʻahu study methods for assumptions, units and field definitions.
"""


def treatment(cfg):
    """Map one design row to its published comparison group."""
    if cfg.get("cut"):
        return "exit" + str(cfg["cut"])
    for key in ("native", "common"):
        if cfg.get(key):
            return key
    if cfg.get("conc"):
        return "N" + str(cfg["conc"])
    if cfg.get("salt_scale"):
        return "diluted"
    if cfg.get("eff", 1) < 1:
        return "half"
    if "k" in cfg:
        return "both" if "step" in cfg else "spatial"
    if "step" in cfg:
        return "temporal"
    return cfg["mode"]


def arrivals():
    """Yield weighted first crossings per initial cubic metre."""
    for wind in (22, 40):
        with np.load(f"results/entry{wind}.npz") as z:
            # Keep the same integer multiplicities as the cloud integrator.
            members = np.rint(z["n"] * 12000)
            np.testing.assert_allclose(
                z["n"] * 12000, members, rtol=0, atol=1e-8
            )
            weights = members / 12000
            for level, radii in zip(z["levels"], z["r"], strict=True):
                yield {
                    "wind": wind,
                    "level": level,
                    "cores": (radii > 0).mean(0) @ weights,
                    "wet40": (radii >= 40).mean(0) @ weights,
                    "wet50": (radii >= 50).mean(0) @ weights,
                }


def endpoints():
    """Check all budgets and retain each cloud at 900 seconds."""
    trials = json.loads((HERE / "cases.json").read_text())
    fields = (
        "wind seed level onset onset_mass total_mg "
        "suspended_mg bottom_mg collector_mg"
    ).split()
    seen = set()
    for folder, cases in trials.items():
        for j, cfg in enumerate(cases):
            with Path(f"results/{folder}/{j:04d}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            levels = cfg.get("levels", [0, 850, 1021, -1])
            np.testing.assert_(len(rows) == 16 * len(levels))
            for row in rows:
                np.testing.assert_(float(row["water_err"]) < 1e-10)
                np.testing.assert_(float(row["salt_err"]) < 1e-10)
                np.testing.assert_(0 <= float(row["pmax"]) <= 1)
                if float(row["seconds"]) != 900:
                    continue
                mode = treatment(cfg)
                key = (
                    int(row["wind"]),
                    mode,
                    int(row["seed"]),
                    int(row["level"]),
                )
                np.testing.assert_(key not in seen and key[3] in levels)
                np.testing.assert_(
                    (key[0], key[2]) == (cfg["wind"], cfg["seq"])
                )
                seen.add(key)
                yield {
                    "mode": mode,
                    **{k: "" if row[k] == "nan" else row[k] for k in fields},
                }
    np.testing.assert_(len(seen) == 2160)


def table(records):
    """Serialize compact records with a stable header and line endings."""
    rows = list(records)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


if __name__ == "__main__":
    files = {"README.txt": CREDIT.encode()}
    for name, checksum in SOURCE.items():
        blob = (Path("inputs") / name).read_bytes()
        np.testing.assert_(
            hashlib.md5(blob, usedforsecurity=False).hexdigest() == checksum
        )
        files[name] = blob
    files["arrivals.csv"] = table(arrivals())
    files["clouds.csv"] = table(endpoints())
    with ZipFile("source-data.zip", "w") as archive:
        for name, blob in files.items():
            archive.writestr(ZipInfo(name), blob, compress_type=ZIP_DEFLATED)
