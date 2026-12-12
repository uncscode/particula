"""Scientific boundaries for study tables in a clean Polars environment."""

from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from scripts.sea2cloud_events.cruise_series import archive_series
from scripts.sea2cloud_events.level_zero import EPOCH, pair_channels, read_cpc
from scripts.shear_drop_spectrum.study import summarize


def test_counter_ties_and_missing_brackets():
    """Choose the earlier minute at 30 seconds and never fill across gaps."""
    steps = pl.DataFrame(
        {
            "utc": [EPOCH + timedelta(seconds=t) for t in (0, 30, 60, 150.5)],
            "nominal_nm": [3, 1, 3, 1],
            "psm_cm3": [2.0, 3.0, 6.0, 4.0],
            "inlet_evidence": ["control"] * 4,
        }
    )
    counters = pl.DataFrame(
        {
            "cpc_utc": [EPOCH, EPOCH + timedelta(minutes=1)],
            "cpc_cm3": [5.0, 7.0],
            "flag": ["0x0", "0x40"],
        }
    )
    pairs = pair_channels(steps, counters)
    assert pairs["cpc_utc"].to_list() == [EPOCH, None]
    assert pairs["difference_cm3"].to_list() == [-2.0, None]
    assert pairs["step_difference_cm3"].to_list() == [-1.0, None]
    assert pairs["same_tracer_triplet"].to_list() == [True, False]
    assert pairs["flag_late"].to_list() == ["0x40", None]


def test_ambiguous_clock(tmp_path):
    """Duplicate CPC minutes cannot be matched unambiguously."""
    path = tmp_path / "cpc.csv"
    path.write_text("2020,3,19,0,0,0,5,0x0\n" * 2)
    with pytest.raises(ValueError, match="Ambiguous CPC"):
        read_cpc(path)


@pytest.mark.parametrize("first", ["5", ""])
def test_missing_cpc_concentration(tmp_path, first):
    """Reject both a missing reading and a wholly empty concentration column."""
    path = tmp_path / "cpc.csv"
    path.write_text(f"2020,3,19,0,0,0,{first},0x0\n2020,3,19,0,1,0,,0x0\n")
    with pytest.raises(ValueError, match="Invalid CPC concentration"):
        read_cpc(path)


def test_replay_cruise_archive():
    """Keep both UTC clocks and all plateaus, including unmatched counts."""
    half, daily = archive_series()
    assert half.height == 1464
    assert daily.height == 18
    assert half["period_utc"].dt.minute().unique().sort().to_list() == [0, 30]
    assert half["period_utc"].dtype.time_zone == "UTC"
    assert daily.group_by("anchor").agg(pl.col("plateaus").sum())[
        "plateaus"
    ].to_list() == [5934, 5934]


def test_drop_bootstrap_preserves_group_and_box_order():
    """Use the same seeded whole-box draws for a non-sorted experiment."""
    data = pl.DataFrame(
        {
            "case": ["b", "a", "a", "a"],
            "K": [0, 2, 1, 1],
            "slots": [10] * 4,
            "total": [4, 5, 8, 6],
            "n8": [1, 0, 0, 2],
            "ge8": [1, 0, 0, 2],
        }
    )
    rows = summarize(data.head(3), data.tail(1), np.random.default_rng(7))
    assert [(r["case"], r["K"]) for r in rows] == [("a", 1), ("a", 2), ("b", 0)]
    assert rows[0]["with8"] == 1
    draws = np.random.default_rng(7).integers(2, size=(4000, 2))
    total, rare = np.array([[0.8, 0], [0.6, 0.2]])[draws].mean(axis=1).T
    ratio = rare / (total**2 * (1 - total) ** 7)
    np.testing.assert_allclose(
        [rows[0]["ratio_low"], rows[0]["ratio_high"]],
        np.quantile(ratio, [0.025, 0.975]),
    )


@pytest.mark.parametrize(
    "expression",
    [
        "import pandas as pd",
        "from pandas.api import types",
        "importlib.import_module('pandas')",
        "__import__('pandas.io')",
        "pl.from_pandas(values)",
        "table.to_pandas()",
    ],
)
def test_study_dependency_check(expression):
    """Detect imports and conversions without matching prose."""
    from scripts.check_study_dependencies import dependencies

    assert list(dependencies(expression.encode()))
    assert not list(dependencies(b"# pandas was used for the original run"))


def test_pendant_property_backend():
    """Recover the 60 Reynolds number anchor using the optional property data."""
    pytest.importorskip("thermo")
    from scripts.pendant_evaporation.study import CONFIGS, T0, properties

    state = properties(T0, CONFIGS[0])
    assert np.isfinite(state).all() and (state > 0).all()
    assert state[0] == pytest.approx(60.0)
    assert state[-1] == T0
