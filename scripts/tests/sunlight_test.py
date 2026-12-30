"""Check the frozen sunlight specification without running a physical day."""

import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

STUDY = Path(__file__).resolve().parents[2] / "studies/sunlight"
CASE = json.loads((STUDY / "case-v1.json").read_text(encoding="utf-8"))


def test_frozen_admission_and_clock():
    """Keep the ledger tied to this synthetic version and both midnights."""
    digest = sha256(
        (STUDY / "case-v1.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    assert digest in (STUDY / "sources.md").read_text(encoding="utf-8")
    assert CASE["schema"] == "particula.sunlight/1"
    assert CASE["admission"] == "synthetic-only"
    assert CASE["holdout_ids"] == []
    assert CASE["timezone"] == "America/Denver"
    assert CASE["utc"] == ["2025-07-01T06:00:00Z", "2025-07-02T06:00:00Z"]
    start, end = map(datetime.fromisoformat, CASE["utc"])
    assert CASE["elapsed_s"] == [0, (end - start).total_seconds()] == [0, 86400]
    local = ZoneInfo(CASE["timezone"])
    assert [t.astimezone(local).isoformat() for t in (start, end)] == [
        "2025-07-01T00:00:00-06:00",
        "2025-07-02T00:00:00-06:00",
    ]


def test_reference_box():
    """Pin the comparison site, ideal gas state and three initial mixtures."""
    assert CASE["station"] == "KLAM"
    assert CASE["latitude_deg_north"] == 35.88
    assert CASE["longitude_deg_east"] == -106.27
    assert CASE["ground_m_asl"] == 2000
    assert CASE["sensor_m_agl"] == 0
    assert CASE["station_sensitivity_ft_asl"] == 7171
    assert CASE["volume_m3"] == 0.25
    assert CASE["temperature_K"] == 275.154
    assert CASE["pressure_Pa"] == 79397.239
    assert CASE["water_mol_mol"] == 0
    assert CASE["oxygen_mol_mol"] == 0.2095
    assert CASE["wet_ppb_NO_NO2_O3"] == {
        "clean": [0, 20, 0],
        "background": [0, 20, 40],
        "dark": [5, 20, 40],
    }


def test_closed_cycle():
    """Verify the two event vectors against independent inventories."""
    assert CASE["species"] == ["NO", "NO2", "O3", "O2"]
    assert CASE["nitrogen_atoms"] == [1, 1, 0, 0]
    assert CASE["oxygen_atoms"] == [1, 2, 3, 2]
    assert CASE["kg_per_mol"] == [0.030006, 0.046005, 0.047997, 0.031998]
    assert CASE["light_net"] == [1, -1, 1, -1]
    assert CASE["titration_net"] == [-1, 1, -1, 1]
    net = np.array([CASE["light_net"], CASE["titration_net"]])
    np.testing.assert_array_equal(net[0], -net[1])
    assert CASE["light_orders"] == [0, 1, 0, 0]
    assert CASE["titration_orders"] == [1, 0, 1, 0]
    for weights in (
        CASE["nitrogen_atoms"],
        CASE["oxygen_atoms"],
        [1, 1, 1, 1],
        [0, 1, 1, 0],
    ):
        np.testing.assert_array_equal(net @ weights, [0, 0])
    np.testing.assert_allclose(net @ CASE["kg_per_mol"], 0, atol=2e-17)
    for gases in CASE["wet_ppb_NO_NO2_O3"].values():
        assert min(gases) >= 0
        assert sum(gases) * 1e-9 + CASE["oxygen_mol_mol"] < 1
        assert CASE["oxygen_mol_mol"] - gases[1] * 1e-9 > 0


def test_synthetic_cells():
    """Require uneven cells with an illuminated zero-yield control."""
    fixture = CASE["fixture"]
    assert fixture["source"] == "original-synthetic"
    assert fixture["titration_m3_per_mol_s"] == 8000
    assert fixture["vacuum_edges_nm"] == [350, 352, 355, 356]
    assert fixture["scalar_energy_W_m2_m"] == [1e8, 1e8, 1e8]
    assert fixture["absorption_cm2_per_molecule"] == [2e-19, 4e-19, 1e-19]
    widths = np.diff(fixture["vacuum_edges_nm"])
    np.testing.assert_array_equal(widths, [2, 3, 1])
    for key in ("scalar_energy_W_m2_m", "absorption_cm2_per_molecule"):
        values = np.asarray(fixture[key])
        assert values.shape == widths.shape
        assert np.all(np.isfinite(values) & (values > 0))
    assert fixture["branch_fraction"] == [1, 0.25, 0]
