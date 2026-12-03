"""Study configuration and auditable workbook-derived observable mapping."""

import csv
import os
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import numpy as np

from io import TextIOWrapper
from zipfile import ZipFile

ARCHIVE = Path(__file__).resolve().parents[1] / "inputs.zip"
# Logical member names are distinguished from generated output paths.
INPUTS = Path("@input")
HERE = Path(os.environ.get("XIONG_OUTPUT", ".artifacts/xiong-coated-salt")).resolve()
HERE.mkdir(parents=True, exist_ok=True)
from inputs import T, K_SALT, RHO, prepare, log_aw, equilibrium

M_WATER = 0.01801528
R_WATER = 997.0
A = 4 * 0.072 * M_WATER / (8.314462618 * T * R_WATER) * 1e9
AVOGADRO = 6.02214076e23
HOST_MW = {"AS": 0.1321395, "NaCl": 0.0584428}
K_ORGANIC = {2: 0.37, 7: 0.18, 8: 0.15}
SEED = 20261202


def read(path):
    path = Path(path)
    if path.parent == INPUTS:
        with ZipFile(ARCHIVE) as archive, archive.open(path.name) as stream:
            return list(csv.DictReader(TextIOWrapper(stream)))
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    rows = list(rows)
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def timed(label):
    start = time.time()
    try:
        yield
    finally:
        path = os.environ.get("XIONG_TIME_LOG")
        if path:
            with open(path, "a") as f:
                f.write(f"{label},{start:.6f},{time.time():.6f}\n")


@lru_cache
def model(host, chain):
    return prepare(host, chain)


def masses_from_molality(host, chain, organic, salt):
    m = model(host, chain)
    t, s = np.broadcast_arrays(organic, salt)
    return np.stack([np.ones_like(t), t * m.salt_mw[0], s * m.salt_mw[1]], axis=-1)


def observations():
    rows = read(INPUTS / "mixtures.csv")
    assert len(rows) == 18
    return [
        dict(
            host=r["salt"],
            chain=int(r["chain"][1:]),
            v=float(r["ovf"]),
            sizes=np.fromstring(r["sizes_nm"], sep=","),
            obs=float(r["observed"]),
            sd=float(r["sd"]),
        )
        for r in rows
    ]


ROWS = observations()


def fitted():
    path = HERE / "static_fits.csv"
    rows = read(path if path.exists() else INPUTS / "static_fits.csv")
    return [
        row
        for row in rows
        if row["family"] == "salt"
        and row["fold"] == "all"
        and row["org_fixed"] == "False"
    ]


def buffer_points(chain):
    return [row for row in read(INPUTS / "buffer.csv") if int(row["chain"]) == chain]
