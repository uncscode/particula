"""Native CPU histories for dry-air-normalized warm-cloud moments."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from particula import Aerosol
from particula.execution.analysis_io import AnalysisWriter, save_analysis
from particula.execution.recording import OBSERVABLES, Recorder
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_singleton_fixture,
)
from particula.tests.bulk_cpu_batch_test import _state

_CLOUD = "values.mass.cloud"
_RAIN = "values.mass.rain"
_NUMBER = "values.number.cloud"
_DROPS = "values.number.rain"


@pytest.mark.parametrize("profile", ["kessler1969", "sb2001"])
def test_ordered_moments_and_detached_history(profile):
    """Selection order cannot permute fields or turn missing counts into zero."""
    state = _state(profile)
    particles = state.particles
    fields = [_RAIN, _CLOUD]
    keys = [["mass", "cloud"], ["mass", "rain"]]
    particles.values["mass", "rain"][0] = 0
    if profile == "sb2001":
        particles.values["number", "rain"][0] = 0
        fields.extend([_DROPS, _NUMBER])
        keys.extend([["number", "cloud"], ["number", "rain"]])
    history = Recorder([*fields, "temperature", "pressure"])
    history.record(0, state)
    moved = particles.values["mass", "cloud"] / 4
    particles.values["mass", "cloud"][:] -= moved
    particles.values["mass", "rain"][:] += moved
    if profile == "sb2001":
        particles.values["number", "rain"][0] = 1
    history.record(1, state)
    arrays = history.arrays()
    assert_array_equal(arrays["time"], [0, 1])
    assert_array_equal(arrays[_CLOUD], [[0.125, 0.5], [0.09375, 0.375]])
    assert_array_equal(arrays[_RAIN], [[0, 0.125], [0.03125, 0.25]])
    assert_array_equal(arrays["temperature"], [[280, 300]] * 2)
    assert_array_equal(arrays["pressure"], [[101325, 90000]] * 2)
    metadata = history.metadata
    assert metadata["distribution_type"] == "bulk_moment"
    assert metadata["population_storage"] == "per_kg_dry_air"
    assert metadata["bulk_layout"] == {
        "profile_id": profile,
        "schema_version": 1,
        "field_keys": keys,
    }
    assert metadata["dimensions"] == {"box": 2, "gas": 2}
    assert "material_density_kg_m3" not in metadata
    assert "radius_grid_m" not in metadata
    assert set(metadata["observables"]) == set(arrays) - {"time"}
    for name in fields:
        assert arrays[name].dtype == np.float64
        assert metadata["observables"][name] == {
            "unit": "kg/kg" if name in (_CLOUD, _RAIN) else "#/kg",
            "axes": ["time", "box"],
        }
    if profile == "sb2001":
        assert_array_equal(arrays[_DROPS], [[0, 2], [1, 2]])
        assert_array_equal(arrays[_NUMBER], [[8, 16]] * 2)
    else:
        assert _NUMBER not in arrays and _DROPS not in arrays
    particles.values["mass", "cloud"][:] = 9
    arrays[_CLOUD][:] = 10
    metadata["bulk_layout"]["field_keys"].clear()
    assert history.metadata["bulk_layout"]["field_keys"] == keys
    assert_array_equal(history.arrays()[_CLOUD][1], [0.09375, 0.375])


def test_gas_only_includes_changing_geometry_and_deduplicates_resume():
    """Keep both sample measures and inert gas lanes at every accepted time."""
    state = _state()
    history = Recorder(["gas_concentration"])
    history.record(0, state)
    state.particles.volume[:] = [1, 4]
    state.particles.dry_air_mass[:] = [0.5, 6]
    state.gas.concentration[1, 1] = 0.03
    history.record(0, state)
    history.record(2, state)
    with pytest.raises(ValueError, match="backwards"):
        history.record(1, state)
    arrays = history.arrays()
    assert set(arrays) == {
        "time",
        "volume",
        "dry_air_mass",
        "gas_concentration",
    }
    assert_array_equal(arrays["time"], [0, 2])
    assert_array_equal(arrays["volume"], [[0.5, 2], [1, 4]])
    assert_array_equal(arrays["dry_air_mass"], [[0.25, 3], [0.5, 6]])
    assert_array_equal(
        arrays["gas_concentration"],
        [[[1, 0.01], [2, 0.02]], [[1, 0.01], [2, 0.03]]],
    )
    metadata = history.metadata
    assert metadata["gas_names"] == ["inert", "water"]
    assert metadata["gas_molar_mass_kg_mol"] == [0.028, 0.018]
    assert metadata["gas_partitioning"] == [False, True]
    assert metadata["observables"] == {
        "volume": {"unit": "m^3", "axes": ["time", "box"]},
        "dry_air_mass": {"unit": "kg", "axes": ["time", "box"]},
        "gas_concentration": {
            "unit": "kg m^-3",
            "axes": ["time", "box", "gas"],
        },
    }


def test_incompatible_or_invalid_sample_is_atomic():
    """Check full layout and gas identity even when recording only geometry."""
    history = Recorder(["dry_air_mass", "volume"], max_records=2)
    state = _state()
    history.record(0, state)
    metadata, arrays = history.metadata, history.arrays()
    with pytest.raises(ValueError, match="provenance"):
        history.record(1, _state("sb2001"))
    changed = _state()
    changed.gas.name.reverse()
    with pytest.raises(ValueError, match="gas order"):
        history.record(1, changed)
    reordered = Aerosol(
        particles=changed.particles,
        gas=changed.gas,
        environment=changed.environment,
    )
    with pytest.raises(ValueError, match="provenance"):
        history.record(1, reordered)
    for attribute, value in [("molar_mass", 0.04), ("partitioning", True)]:
        changed = _state()
        getattr(changed.gas, attribute)[0] = value
        with pytest.raises(ValueError, match="provenance"):
            history.record(1, changed)
    changed = _state()
    changed.particles.values["mass", "rain"][1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        history.record(1, changed)
    assert history.metadata == metadata
    assert history.last_time == 0
    for name, expected in arrays.items():
        assert_array_equal(history.arrays()[name], expected)
    history.record(1, state)
    assert_array_equal(history.arrays()["time"], [0, 1])


def test_bulk_names_are_local_and_layout_checked():
    """Unsupported names fail before binding or appending a partial row."""
    assert {_CLOUD, _RAIN, _NUMBER, _DROPS, "dry_air_mass"}.isdisjoint(
        OBSERVABLES
    )
    for key in ("values.mass.ice", "particles.values.mass.rain", "unknown"):
        with pytest.raises(ValueError, match="unknown observation"):
            Recorder([key])
    with pytest.raises(ValueError, match="unique"):
        Recorder([_RAIN, _RAIN])
    for key in (
        "particle_population",
        "particle_mass_density",
        "number_density",
    ):
        with pytest.raises(NotImplementedError, match="bulk_moment"):
            Recorder([_CLOUD, key]).record(0, _state())
    history = Recorder([_RAIN, _DROPS])
    with pytest.raises(ValueError, match="kessler1969"):
        history.record(0, _state())
    assert history.metadata is history.last_time is None
    history.record(0, _state("sb2001"))
    assert_array_equal(history.arrays()[_DROPS], [[1, 2]])


@pytest.mark.parametrize("statistical", [False, True])
def test_particle_defaults_remain_separate(statistical):
    """Dry-air moments must never reach the ordinary or statistical reader."""
    particles = _make_singleton_fixture()
    if statistical:
        particles = _fit_test_population(particles)
    state = _build_test_aerosol(particles)
    for name in (_RAIN, "dry_air_mass"):
        with pytest.raises(ValueError, match="bulk_moment"):
            Recorder([name]).record(0, state)
    history = Recorder()
    with pytest.raises(NotImplementedError, match="bulk_moment"):
        history.record(0, _state())
    history.record(0, state)
    assert set(history.arrays()) == {
        "time",
        "volume",
        "gas_concentration",
        "number_density",
        "particle_mass_density",
    }
    assert history.metadata["population_storage"] == "extensive"
    shared = Recorder(["volume"])
    shared.record(0, state)
    with pytest.raises(ValueError, match="provenance"):
        shared.record(1, _state())
    assert shared.last_time == 0


@pytest.mark.parametrize("limits", [{"max_bytes": 72}, {"max_records": 1}])
def test_storage_bounds_include_time_and_measures(limits):
    """A gas-only row uses nine doubles across two boxes and two species."""
    state = _state()
    history = Recorder(["gas_concentration"], **limits)
    history.record(0, state)
    history.record(0, state)
    with pytest.raises(ValueError, match="storage limit"):
        history.record(1, state)
    assert_array_equal(history.arrays()["time"], [0])
    assert all(array.shape[0] == 1 for array in history.arrays().values())


def test_first_row_failure_does_not_bind_bulk_measures():
    """A rejected sample must not add a variable or reserve any storage."""
    history = Recorder(["gas_concentration"], max_bytes=71)
    with pytest.raises(ValueError, match="storage limit"):
        history.record(0, _state())
    assert history.metadata is history.last_time is None
    assert history.variables == ("gas_concentration", "volume")
    with pytest.raises(ValueError, match="no observations"):
        history.arrays()
    history.record(0, _build_test_aerosol(_make_singleton_fixture()))
    assert "dry_air_mass" not in history.arrays()


def test_analysis_export_rejects_intensive_history(tmp_path):
    """The extensive analysis schema must never replace a file with bulk data."""
    path = tmp_path / "history.pca"
    options: dict[str, dict] = {
        "configuration": {},
        "numerical_settings": {},
        "source_identity": {},
    }
    history = Recorder(["gas_concentration"])
    history.record(0, _state())
    with pytest.raises(ValueError, match="analysis population storage"):
        save_analysis(history, path, **options)
    assert not path.exists()
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="analysis population storage"):
        AnalysisWriter(history, path, **options).flush()
    assert path.read_bytes() == b"previous"
