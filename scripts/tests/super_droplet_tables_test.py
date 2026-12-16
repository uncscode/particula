"""Check the published analytical intervals without a simulation or refit."""

import csv
import hashlib
import math
from pathlib import Path

import pytest
from scripts.super_droplet_study import refinement as study
from scripts.super_droplet_study.refinement_table import ENDPOINTS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/data/coagulation"
MANIFEST = ROOT / "scripts/super_droplet_study/refinement.sha256"


def test_preregistration():
    """Pin the historical study files independently of later package changes."""
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == (
        "cfd876d58f59cf3dbb58675aa23106683fb0249b18c99a9c030c0d29558475d2"
    )
    for line in MANIFEST.read_text().splitlines():
        digest, path = line.split("  ")
        if path.startswith("particula/"):
            # Replay compares the package to its pinned Git revision.
            continue
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest


def _read(name):
    with (DATA / f"super-droplet-{name}.csv").open() as source:
        return list(csv.DictReader(source))


def _key(row):
    assert float(row["ceiling"]) == 0.25
    return row["law"], int(row["slots"]), int(row["steps"])


def test_published_bands():
    """Reconcile every mean, interval and worst bound on the full grid."""
    grid = _read("refinement")
    bands = _read("intervals")
    assert len(grid) == 12 and len(bands) == 360
    indexed = {(_key(r), r["comparison"], r["endpoint"]): r for r in bands}
    assert len(indexed) == 360
    assert len({r["multiplier"] for r in bands}) == 1
    for design, row in zip(study.designs(), grid, strict=True):
        key = _key(row)
        assert key == (design["law"], design["slots"], design["steps"])
        assert float(row["h_s"]) == design["h"]
        assert int(row["passes"]) == design["steps"] * 512
        assert int(row["rejections"]) == 0
        assert 0 < float(row["max_bound"]) <= 0.25
        assert 0 <= float(row["drift"]) <= 2e-12
        assert 0 < float(row["omitted"]) < 1
        contrasts = ["absolute"]
        if key[1] == 2048 and key[2] < 256:
            contrasts.append("time")
        else:
            assert row["time_band"] == ""
        for comparison in contrasts:
            worst = 0.0
            for name in ENDPOINTS:
                band = indexed[key, comparison, name]
                mean = float(band["mean"])
                se = float(band["se"])
                width = se * float(band["multiplier"])
                assert se > 0 and 0 < width < math.inf
                assert float(band["lower"]) == pytest.approx(mean - width)
                assert float(band["upper"]) == pytest.approx(mean + width)
                worst = max(worst, abs(mean) + width)
                if comparison == "time":
                    finest = key[0], 2048, 256
                    coarse = float(indexed[key, "absolute", name]["mean"])
                    fine = float(indexed[finest, "absolute", name]["mean"])
                    assert mean == pytest.approx(coarse - fine, abs=2e-14)
            assert float(row[comparison + "_band"]) == worst
            if key[1] == 2048:
                assert worst <= 1
