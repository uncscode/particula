"""Check the orange FT5 spectrum against the published study tables."""

import csv
from io import TextIOWrapper
from math import fsum, log10
from pathlib import Path
from zipfile import ZipFile

import pytest

ARCHIVE = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/braun-contrail-water/study.zip"
)


def _rows(archive, name, **filters):
    with TextIOWrapper(archive.open(name), encoding="utf-8") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if all(row[key] == value for key, value in filters.items())
        ]


def test_orange_channel_fractions_are_independent_of_height_scale():
    """Reconstruct all flight targets, keeping the reported index separate."""
    with ZipFile(ARCHIVE) as archive:
        bins = _rows(archive, "spectra/bins.csv", utc="20:34:53")
        (passage,) = _rows(
            archive,
            "tracer/matched-windows.csv",
            spectrum="orange",
            window="passage",
        )

    assert len(bins) == 20
    assert (passage["start"], passage["end"]) == ("861", "917")
    assert float(passage["ice_cm3"]) == pytest.approx(89.51219, abs=1e-5)
    assert {float(row["aei_per_kg"]) for row in bins} == {2.5e15}
    expected = [float(row["number_fraction"]) for row in bins]
    for scale in (1.0, 1e-6, 37.0):
        areas = [
            scale
            * float(row["density_per_log10_cm3"] or 0)
            * log10(float(row["upper_um"]) / float(row["lower_um"]))
            for row in bins
        ]
        total = fsum(areas)
        assert total == pytest.approx(scale * 13_360_101.65, rel=1e-9)
        # The archive rounds heights and edges to 12 significant digits.
        fractions = [area / total for area in areas]
        assert fractions == pytest.approx(expected, rel=3e-11, abs=0)


@pytest.mark.parametrize("case", ["low", "high"])
def test_refined_flight_targets(case):
    """Both inventories use the orange fractions and its reported index."""
    selection = {"criterion": "equal native channels", "extremum": case}
    with ZipFile(ARCHIVE) as archive:
        bins = _rows(archive, "spectra/bins.csv", utc="20:34:53")
        channels = _rows(
            archive, "pulse/optics/refined-channels.csv", **selection
        )
        (profile,) = _rows(
            archive, "pulse/optics/refined-profiles.csv", **selection
        )
    for channel, row in zip(channels, bins, strict=True):
        assert float(channel["lower_um"]) == float(row["lower_um"])
        assert float(channel["target_empirical"]) == float(
            row["number_fraction"]
        )
        assert float(profile["apparent_index"]) == float(row["aei_per_kg"])
