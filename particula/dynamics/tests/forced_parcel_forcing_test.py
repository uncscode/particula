"""Check the source-free history independently of any growth or integration."""

from dataclasses import replace

import numpy as np
import pytest
from particula import _cpu_batch
from particula.aerosol import Aerosol
from particula.dynamics._forced_parcel import _WaterParcel
from particula.dynamics._parcel_forcing import (
    IntervalControls,
    IntervalForcing,
    ParcelBatch,
    StageCheck,
    background,
    validate,
)
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData


def _pressure(temp, q, density):
    return temp * (287.0 * density + 461.505 * density * q)


@pytest.fixture
def interval():
    """Start dry, pulse two unequal cells, and check coincident audit stages."""
    process = _WaterParcel(0.4, 1500.0, 0, 1, ("water",), 0, 287.0, 461.505)
    counts = np.array([[2.0, 0.0, 4.0], [0.0, 0.0, 0.0]])
    particles = ParticleData(
        masses=np.full((2, 3, 2), 1e-18),
        population=counts,
        charge=np.zeros_like(counts),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([4.0, 0.25]),
        distribution_type="discrete",
    )
    temp = np.array([[287.0, 291.0], [283.0, 299.0], [287.0, 291.0]])
    q = np.array([[0.0, 0.0], [0.008, 0.004], [0.0, 0.0]])
    density = np.tile([0.25, 1.0], (3, 1))
    pressure = _pressure(temp, q, density)
    state = Aerosol(
        particles=particles,
        gas=GasData(
            name=["water"],
            molar_mass=np.array([0.01801528]),
            concentration=np.zeros((2, 1)),
            partitioning=np.array([True]),
        ),
        environment=EnvironmentData(temp[0], pressure[0], np.zeros((2, 1))),
    )
    batch = ParcelBatch(
        state,
        1,
        2.0,
        np.array([7, 4]),
        counts > 0,
        np.array([[3, 3, 1], [1, 1, 1]]),
    )
    audit_t, audit_q = np.array([285.0, 295.0]), np.array([0.004, 0.002])
    stage = StageCheck(
        11,
        2.5,
        0,
        audit_t,
        audit_q,
        density[0],
        _pressure(audit_t, audit_q, density[0]),
    )
    forcing = IntervalForcing(
        1,
        batch.cell_id.copy(),
        particles.volume.copy(),
        np.array([1.0, 0.25]),
        np.array([2.0, 3.0, 5.0]),
        temp,
        q,
        density,
        pressure,
        (stage, replace(stage, stage_id=12)),
    )
    controls = IntervalControls(
        end_s=5.0,
        max_step_s=1.0,
        output_s=(2.0, 2.25, 5.0),
        stage_manifest=((11, 2.5, 0), (12, 2.5, 0)),
    )
    return batch, forcing, process, controls


def test_original_segments(interval):
    """An audit-only sample never replaces the underlying knot data."""
    batch, forcing, process, controls = interval
    stage = forcing.stages[0]
    stage.temperature[0] = np.nextafter(285.0, np.inf)
    for values in _cpu_batch.arrays(batch.state).values():
        values.flags.writeable = False
    validate(batch, forcing, process, controls)
    np.testing.assert_array_equal(background(forcing, 0, 2.5)[0], [285, 295])
    for segment in (0, 1):
        temp, q = background(forcing, segment, 3.0)
        np.testing.assert_array_equal(temp, [283, 299])
        np.testing.assert_array_equal(q, [0.008, 0.004])
    temp, q = background(forcing, 1, 4.5)
    np.testing.assert_array_equal(temp, [286, 293])
    np.testing.assert_array_equal(q, [0.002, 0.001])
    with pytest.raises(ValueError, match="segment"):
        background(forcing, 0, np.nextafter(3.0, np.inf))


@pytest.mark.parametrize(
    "change",
    [
        {"phase_exchange": 1},
        {"method": "adaptive"},
        {"max_trials": True},
        {"max_records": 1.5},
        {"max_step_s": 0},
        {"min_step_s": 1.1},
        {"rtol": np.nan},
        {"atol_water": np.inf},
        {"atol_temperature": np.float32(1e-8)},
        {"atol_q": -1},
        {"output_s": (1.5,)},
        {"output_s": (np.nan,)},
        {"output_s": (4, 3)},
        {"output_s": (3, 3)},
        {"output_s": (5.5,)},
        {"end_s": np.nextafter(5.0, np.inf)},
        {"stage_manifest": ()},
        {"stage_manifest": ((11, 2.5, 0), (12, 2.5, False))},
    ],
)
def test_controls(interval, change):
    """Reject invalid clocks and configuration even for a fixed step."""
    batch, forcing, process, controls = interval
    with pytest.raises(ValueError):
        validate(batch, forcing, process, replace(controls, **change))


@pytest.mark.parametrize(
    "change",
    [
        {"epoch": True},
        {"event_state": ()},
        {"cell_id": np.array([7, 7])},
        {"cell_id": np.array([7.0, 4.0])},
        {"class_id": np.ones((2, 3), dtype=np.int64)},
        {"class_id": np.zeros((2, 3), dtype=np.int32)},
        {"occupied": np.array([[1, 0, 1], [0, 0, 0]])},
        {"occupied": np.ones((2, 3), dtype=bool)},
        {"time_s": np.nextafter(2.0, 0)},
    ],
)
def test_batch_layout(interval, change):
    """Enforce stable integer IDs and identities only for occupied classes."""
    batch, forcing, process, controls = interval
    with pytest.raises(ValueError):
        validate(replace(batch, **change), forcing, process, controls)


@pytest.mark.parametrize(
    "fault",
    [
        "epoch",
        "order",
        "mask",
        "dtype",
        "knots",
        "shape",
        "volume",
        "mass",
        "initial_vapor",
        "density",
        "pressure",
        "temperature",
        "negative",
        "overflow",
        "nonfinite",
        "oversized",
        "humidity",
    ],
)
def test_history(interval, fault):
    """Even the last empty cell must be valid before any box can advance."""
    batch, forcing, process, controls = interval
    if fault == "epoch":
        forcing = replace(forcing, epoch=0)
    elif fault == "order":
        forcing = replace(forcing, cell_id=forcing.cell_id[::-1])
    elif fault == "mask":
        forcing = replace(forcing, q=np.ma.array(forcing.q, mask=False))
    elif fault == "dtype":
        forcing = replace(forcing, density=forcing.density.astype(np.float32))
    elif fault == "knots":
        forcing.time_s[1] = forcing.time_s[0]
    elif fault == "shape":
        forcing = replace(forcing, pressure=forcing.pressure[:, :1])
    elif fault == "initial_vapor":
        forcing.q[0, 1] = 1e-30
    else:
        array, index, value = {
            "volume": (forcing.volume, 0, 1),
            "mass": (forcing.dry_mass, 1, 2),
            "density": (forcing.density, (-1, 1), np.nextafter(1.0, 2.0)),
            "pressure": (forcing.pressure, (-1, 1), 90000.0),
            "temperature": (forcing.temperature, (-1, 1), 260.0),
            "negative": (forcing.q, (-1, 1), -1e-25),
            "overflow": (forcing.q, (-1, 1), 1e308),
            "nonfinite": (forcing.q, (-1, 1), np.inf),
            "oversized": (batch.state.particles.masses, (0, 2, 1), 1e-6),
            "humidity": (batch.state.environment.saturation_ratio, (1, 0), 0.1),
        }[fault]
        array[index] = value
    native = tuple(_cpu_batch.arrays(batch.state).values())
    before = [array.tobytes() for array in native]
    with pytest.raises(ValueError):
        validate(batch, forcing, process, controls)
    assert [array.tobytes() for array in native] == before


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "stale",
        "wrong_segment",
        "conflict",
        "missing",
        "pressure",
        "vapor",
        "density",
        "temperature",
        "masked",
        "shape",
    ],
)
def test_audit_stages(interval, fault):
    """Reject a second audit record that conflicts with the original history."""
    batch, forcing, process, controls = interval
    first, second = forcing.stages
    if fault == "missing":
        forcing = replace(forcing, stages=(first,))
    else:
        if fault == "duplicate":
            second = first
            controls = replace(controls, stage_manifest=((11, 2.5, 0),) * 2)
        elif fault == "wrong_segment":
            second = replace(second, segment=1)
            controls = replace(
                controls, stage_manifest=((11, 2.5, 0), (12, 2.5, 1))
            )
        elif fault == "conflict":
            second = replace(second, q=np.nextafter(first.q, 0.0))
        elif fault == "stale":
            second = replace(second, time_s=np.nextafter(2.5, 3.0))
        elif fault == "pressure":
            # Linear pressure interpolation violates the EOS even when both
            # T and q are exactly halfway between their bounding knots.
            second = replace(second, pressure=forcing.pressure[:2].mean(axis=0))
        elif fault == "masked":
            second = replace(second, q=np.ma.array(second.q, mask=True))
        elif fault == "shape":
            second = replace(second, temperature=second.temperature[:1])
        else:
            second = replace(
                second,
                **{
                    "temperature": {"temperature": second.temperature + 0.01},
                    "density": {"density": second.density * 2},
                    "vapor": {"q": second.q * 0.9},
                }[fault],
            )
            second = replace(
                second,
                pressure=_pressure(
                    second.temperature, second.q, second.density
                ),
            )
        forcing = replace(forcing, stages=(first, second))
    with pytest.raises(ValueError):
        validate(batch, forcing, process, controls)
