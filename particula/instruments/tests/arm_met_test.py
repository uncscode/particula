"""Check UTC selection, QC, missing values and species mapping."""

from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest
from particula.instruments import (
    arm_environment_from_fields,
    read_arm_environment,
)
from scipy.io import netcdf_file

_WHEN = datetime(2019, 1, 1, 0, 1, tzinfo=UTC)
_UNITS = {"temp_mean": "degC", "atmos_pressure": "kPa", "rh_mean": "%"}
_TIMES = np.array(
    ["2019-01-01T00:00", "2019-01-01T00:01"], dtype="datetime64[m]"
)


@pytest.fixture
def fields():
    """Mimic two decoded rows of ARM data, including independent flags."""
    return {
        "temp_mean": [0, 0.657],
        "atmos_pressure": [99, 97.9],
        "rh_mean": [50, 86.4],
        **{"qc_" + n: [0, 0] for n in _UNITS},
    }


def test_file_and_fields_agree(fields, tmp_path):
    """Exact times expressed in another zone select the same one-box state."""
    file = tmp_path / "met.cdf"
    with netcdf_file(file, "w") as f:
        f.createDimension("time", 2)
        t = f.createVariable("time", "d", ("time",))
        t.units = "seconds since 2019-01-01 00:00:00 0:00"
        t.scale_factor = 30.0
        t.add_offset = 30.0
        t[:] = [-1, 1]
        for key, values in fields.items():
            var = f.createVariable(key, "d", ("time",))
            var[:] = values
            var.units = _UNITS.get(key, "unitless")
    when = _WHEN.astimezone(timezone(timedelta(hours=-7)))
    kwargs = {"other_saturation_ratios": (0.35, 0.02), "water_index": 1}
    for state in (
        read_arm_environment(file, when, **kwargs),
        arm_environment_from_fields(_TIMES, fields, _UNITS, when, **kwargs),
    ):
        np.testing.assert_allclose(state.temperature, [273.807])
        np.testing.assert_allclose(state.pressure, [97900.0])
        np.testing.assert_allclose(
            state.saturation_ratio, [[0.35, 0.864, 0.02]]
        )
    with netcdf_file(file, "a") as f:
        f.variables["rh_mean"].missing_value = -9999.0
        f.variables["rh_mean"][1] = -9999.0
    with pytest.raises(ValueError, match="Missing"):
        read_arm_environment(file, when)


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("qc_temp_mean", [0, 2], "quality flag"),
        ("temp_mean", [0, -9999], "Missing"),
        ("rh_mean", [50, np.nan], "Missing"),
        ("atmos_pressure", np.ma.masked_all(2), "Missing"),
        ("qc_rh_mean", [0], "per timestamp"),
    ],
)
def test_reject_unusable_row(fields, key, value, error):
    """Each variable and QC flag must describe a valid value at the selected row."""
    fields[key] = value
    with pytest.raises(ValueError, match=error):
        arm_environment_from_fields(
            _TIMES, fields, _UNITS, _WHEN, missing_values={"temp_mean": [-9999]}
        )


def test_time_units_and_species(fields):
    """Ambiguous time, unrecognized units and implicit water placement fail."""
    for times, when in [
        (_TIMES[::-1][:1], _WHEN + timedelta(days=1)),
        (_TIMES[[1, 1]], _WHEN),
        (np.ma.array(_TIMES, mask=[False, True]), _WHEN),
        (_TIMES, _WHEN.replace(tzinfo=None)),
    ]:
        with pytest.raises(ValueError):
            arm_environment_from_fields(times, fields, _UNITS, when)
    with pytest.raises(ValueError, match="units"):
        arm_environment_from_fields(
            _TIMES, fields, dict(_UNITS, temp_mean="K"), _WHEN
        )
    with pytest.raises(ValueError, match="water_index"):
        arm_environment_from_fields(
            _TIMES, fields, _UNITS, _WHEN, other_saturation_ratios=[0.5]
        )


def test_archive_import_compatibility():
    """Existing archive imports resolve to the instrument implementations."""
    from particula.data import sources
    from particula.data.sources import arm_met

    assert sources.read_arm_environment is read_arm_environment
    assert arm_met.arm_environment_from_fields is arm_environment_from_fields
