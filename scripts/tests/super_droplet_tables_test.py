"""Check the published analytical intervals without a simulation or refit."""

import csv
import hashlib
import math
from pathlib import Path

import pytest
from scripts.super_droplet_study import refinement as study
from scripts.super_droplet_study import refinement_table as exporter
from scripts.super_droplet_study.refinement_table import ENDPOINTS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/data/coagulation"
MANIFEST = ROOT / "scripts/super_droplet_study/refinement.sha256"


@pytest.fixture
def verified(monkeypatch, tmp_path):
    """Supply one synthetic cohort without trajectories or random draws."""
    cell = dict(
        **next(study.designs()),
        failures={},
        absolute=dict(mean=[0.0] * 20, se=[0.1] * 20, worst=0.2),
    )

    def verify(archive):
        assert archive == tmp_path / "data"
        return dict(cells=[cell], critical=2.0)

    monkeypatch.setattr(exporter, "verify", verify)
    return tmp_path


def test_missing_archive_creates_nothing(tmp_path):
    """A missing results file must leave both destination names available."""
    with pytest.raises(FileNotFoundError, match="results.json"):
        exporter.publish_refinement_tables(tmp_path)
    assert not list(tmp_path.iterdir())


def test_export_conflict_retry_and_overwrite(verified):
    """A conflict on the second file preserves it and releases the first."""
    grid = verified / "grid.csv"
    intervals = verified / "intervals.csv"
    intervals.write_bytes(b"prior intervals")
    with pytest.raises(FileExistsError):
        exporter.publish_refinement_tables(verified)
    assert not grid.exists()
    assert intervals.read_bytes() == b"prior intervals"

    intervals.rename(verified / "prior.csv")
    exporter.publish_refinement_tables(verified)
    assert grid.read_text().splitlines()[1].startswith("constant,2048,0.25,32,")
    assert len(intervals.read_text().splitlines()) == 21
    before = grid.read_bytes(), intervals.read_bytes()
    with pytest.raises(FileExistsError):
        exporter.publish_refinement_tables(verified)
    assert (grid.read_bytes(), intervals.read_bytes()) == before


@pytest.mark.parametrize("failed", ["grid.csv", "intervals.csv"])
@pytest.mark.parametrize("short", [False, True])
def test_partial_write_releases_both_names(
    verified, monkeypatch, failed, short
):
    """Simulate a storage error after writing a prefix of either table."""
    original = Path.open

    def open_output(path, *args, **kwargs):
        output = original(path, *args, **kwargs)
        if path == verified / failed:
            write = output.write

            def partial(text):
                written = write(text[:5])
                if short:
                    return written
                raise OSError("partial write")

            output.write = partial
        return output

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_output)
        with pytest.raises(
            OSError, match="short write" if short else "partial write"
        ):
            exporter.publish_refinement_tables(verified)
    assert not list(verified.iterdir())
    exporter.publish_refinement_tables(verified)
    assert (verified / "grid.csv").stat().st_size > 5
    assert (verified / "intervals.csv").stat().st_size > 5


def test_cleanup_preserves_replacement(tmp_path):
    """Do not unlink a different file now occupying the same name."""
    grid = tmp_path / "grid.csv"
    grid.write_bytes(b"new")
    created = grid.stat()
    prior = tmp_path / "prior.csv"
    prior.write_bytes(b"prior")
    prior.replace(grid)
    exporter._remove_created(grid, created)
    assert grid.read_bytes() == b"prior"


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
