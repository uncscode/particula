"""Deterministic controls only. No study trajectories or bootstrap stream."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scripts.super_droplet_study import development as dev
from scripts.super_droplet_study import reference as ref
from scripts.super_droplet_study import refinement as study


def test_grid():
    """Account for every planned pass and endpoint before simulation."""
    grid = list(study.designs())
    assert study.SEEDS == range(122100, 122612)
    assert sum(d["steps"] for d in grid) * len(study.SEEDS) == 1015808
    assert len(grid) * len(study.SEEDS) == 6144
    for law, target in (("constant", 1), ("golovin", 0.1)):
        rows = [d for d in grid if d["law"] == law]
        assert [(d["slots"], d["steps"]) for d in rows] == [
            (2048, 32),
            (2048, 64),
            (2048, 128),
            (2048, 256),
            (512, 256),
            (4096, 256),
        ]
        for d in rows:
            assert d["ceiling"] == 0.25
            assert d["steps"] * d["h"] * ref.CLOCK == pytest.approx(target)


def test_controls(monkeypatch):
    """Require both actual admission and rejection for a known pair."""
    assert study.controls() == {"positive_loss": 3, "rejected": 0.28}
    monkeypatch.setattr(study, "GUARD", 1)
    with pytest.raises(ValueError, match="guard admitted"):
        study.controls()


@pytest.fixture
def rows(monkeypatch):
    """Perturb exact spectra smoothly across eight synthetic paired inputs."""
    monkeypatch.setattr(study, "SEEDS", range(8))
    rows = []
    for design in study.designs():
        law, slots = design["law"], design["slots"]
        exact = ref.series(law, ref.TARGETS[law])
        for seed in study.SEEDS:
            delta = (seed - 3.5) * design["steps"] * 1e-8
            bins = exact.copy()
            bins[:, 0] += delta
            bins[2, -1] -= delta
            rows.append(
                dict(
                    **design,
                    seed=seed,
                    done=design["steps"],
                    peak_drift=0.0,
                    max_bound=0.1,
                    active=slots,
                    effective=slots,
                    maximum=ref.N0 // slots,
                    omitted=1 / slots,
                    bins=bins.tolist(),
                )
            )
    return rows


def _maxima(residual):
    assert residual.shape == (8, 360)
    np.testing.assert_allclose(residual.std(axis=0, ddof=1), np.sqrt(8))
    return np.arange(4096) / 1024


def test_positive_and_contrasts(rows):
    """Test paired SE and reject a contrast between two passing means."""
    report = study.decision(rows, _maxima)
    assert report["passed"] and report["critical"] == 3891 / 1024
    cells = report["cells"]
    assert [i for i, c in enumerate(cells) if "time" in c] == [0, 1, 2, 6, 7, 8]
    delta = np.arange(8) * (32 - 256) * 1e-8 / (2 / 3) * 100
    assert cells[0]["time"]["se"][0] == pytest.approx(
        delta.std(ddof=1) / np.sqrt(8)
    )
    for row in rows[:8]:
        row["bins"][0] = (np.array(row["bins"][0]) * 1.0075).tolist()
    for row in rows[24:32]:
        row["bins"][0] = (np.array(row["bins"][0]) * 0.9925).tolist()
    report = study.decision(rows, _maxima)
    assert all(c["absolute"]["worst"] < 1 for c in report["cells"])
    assert report["cells"][0]["time"]["worst"] > 1
    assert not report["passed"]


@pytest.mark.parametrize("index", [0, 3, 5, 6, 9, 10])
def test_absolute_bands(rows, index):
    """Require absolute agreement at both ends only on the main grids."""
    for row in rows[8 * index : 8 * (index + 1)]:
        row["bins"][1] = (np.array(row["bins"][1]) * 1.02).tolist()
    report = study.decision(rows, _maxima)
    assert report["cells"][index]["absolute"]["worst"] > 1
    assert report["passed"] == (index in (5, 10))


@pytest.mark.parametrize("index", [0, 31, -1])
def test_rejection(rows, index):
    """Reject even a diagnostic or a conservation failure on the last pass."""
    failed = rows[index]
    failed.pop("bins")
    failed.update(failure="inventory or deficit", peak_drift=1e-10)
    report = study.decision(rows, pytest.fail)
    assert not report["passed"] and report["stop"] == "rejected cohort"
    assert "mean_bins" not in report["cells"][index // 8]
    assert not any("absolute" in c for c in report["cells"])


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "extra",
        "seed",
        "design",
        "h",
        "done",
        "bound",
        "peak",
        "mass",
    ],
)
def test_invalid_evidence(rows, fault):
    """Reject partial, stale and malformed raw inputs before resampling."""
    row = rows[0]
    if fault == "missing":
        rows.pop()
    elif fault == "extra":
        rows.append(row)
    elif fault == "seed":
        rows[1] = row
    elif fault == "design":
        rows[8:16] = rows[:8]
    elif fault == "h":
        row["h"] *= 2
    elif fault == "done":
        row["done"] -= 1
    elif fault == "bound":
        row["max_bound"] = 0.251
    elif fault == "peak":
        row["peak_drift"] = np.nextafter(2e-12, np.inf)
    elif fault == "mass":
        row["bins"][2][0] += 1e-10
    with pytest.raises(ValueError):
        study.decision(rows, pytest.fail)


@pytest.mark.parametrize("paired", [True, False])
def test_unresolved_columns(rows, paired, monkeypatch):
    """No stochastic endpoint earns zero width, even at exact equality."""
    if paired:
        for i in range(8):
            rows[i]["bins"] = rows[24 + i]["bins"]
    else:
        monkeypatch.setattr(ref, "errors", lambda *_: np.full(20, 0.1))
    report = study.decision(rows, pytest.fail)
    assert not report["passed"] and report["stop"] == "zero spread"
    assert report["columns"][0] == (240 if paired else 0)


def test_audit(rows, tmp_path):
    """Check a stale interval, then swap outcomes at fixed marginal means."""
    raw = tmp_path / study.RAW
    results = tmp_path / "results.json"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = study._archive(raw, _maxima)
    results.write_text(json.dumps(report))
    assert study.verify(tmp_path)["passed"]
    original = report["cells"][0].pop("time")
    results.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="archive"):
        study.verify(tmp_path)
    rows[0]["bins"], rows[1]["bins"] = rows[1]["bins"], rows[0]["bins"]
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    changed = study._archive(raw, _maxima)
    assert changed["cells"][0]["time"]["se"] != original["se"]
    report["cells"][0]["time"] = original
    report["sha256"] = changed["sha256"]
    results.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="archive"):
        study.verify(tmp_path)


def test_matched_resampling(monkeypatch):
    """Use exact, hand-selected block counts in place of the random stream."""

    def counts(n, probabilities, size):
        assert (n, size) == (2, 4096)
        np.testing.assert_array_equal(probabilities, [0.5, 0.5])
        return np.array([[2, 0], [1, 1], [0, 2]])

    monkeypatch.setattr(np.random, "PCG64", lambda seed: seed)

    def generator(seed):
        assert seed == 122700
        return SimpleNamespace(multinomial=counts)

    monkeypatch.setattr(np.random, "Generator", generator)
    np.testing.assert_array_equal(
        study.bootstrap(np.array([[1, -3], [-1, 3]])), [3, 0, 3]
    )


def test_failed_control_blocks_selection(rows, monkeypatch):
    """An apparently clean grid cannot override a broken native control."""
    diagnostics = SimpleNamespace(
        max_probability=0.07, represented_loss=2, deficit=0
    )
    monkeypatch.setattr(
        dev, "propose", lambda *_: SimpleNamespace(diagnostics=diagnostics)
    )
    with pytest.raises(AssertionError):
        study.decision(rows, _maxima)
