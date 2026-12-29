"""Check reversible material storage and its composition with dilution."""

from decimal import DefaultContext, Inexact, localcontext
from math import exp, ulp
from sys import float_info

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.dynamics import get_material_vapor_exchange_step
from particula.dynamics.dilution import get_dilution_step
from scipy.linalg import expm

ROOM = {
    "concentration": 1e-9,
    "material_mass": 1200e-9,
    "volume": 100.0,
    "area": 10.0,
    "uptake_velocity": 10.0 / 3600,
    "return_coefficient": 0.25 / 3600,
    "time_step": 3600.0,
}


def _step(**changes):
    """Override selected SI inputs for the one-hour room calculation."""
    return get_material_vapor_exchange_step(**(ROOM | changes))


def _ventilated_room(steps, release=0.25, initial_store=12.0):
    """Measure exhaust directly during each clean-air replacement."""
    dt = 3600.0 / steps
    concentration, mass, exhaust = 1e-9, initial_store * 100e-9, 0.0
    initial_mass = 100 * concentration + mass
    for _ in range(steps):
        for half in range(2):
            concentration, mass = _step(
                concentration=concentration,
                material_mass=mass,
                return_coefficient=release / 3600,
                time_step=dt / 2,
            )
            assert concentration >= 0 and mass >= 0
            if half == 0:
                before = concentration
                concentration = get_dilution_step(0.5 / 3600, before, dt)
                assert 0 <= concentration <= before
                exhaust += 100 * (before - concentration)
        assert_allclose(
            100 * concentration + mass + exhaust,
            initial_mass,
            rtol=1e-12,
            atol=0,
        )
    return np.array([concentration, mass / 100, exhaust / 100]) * 1e9


def test_ventilation_converges_to_simultaneous_exchange_and_exhaust():
    """Integrate the three coupled balances independently in hours and µg/m³."""
    generator = np.array([[-1.5, 0.25, 0], [1, -0.25, 0], [0.5, 0, 0]])
    expected = expm(generator) @ [1, 12, 0]
    assert_allclose(expected[:2], [1.656864, 10.626001], rtol=0, atol=5e-7)
    errors = [
        abs(_ventilated_room(steps) - expected) for steps in (90, 180, 360)
    ]
    # Symmetric splitting gives second-order convergence in all three states.
    assert_allclose(np.array(errors[:-1]) / errors[1:], 4, rtol=1e-4, atol=0)
    assert np.all(errors[-1] < 5e-7)


@pytest.mark.parametrize(("release", "initial_store"), [(0, 12), (0.25, 0)])
def test_ventilated_room_without_return_or_initial_storage(
    release, initial_store
):
    """Check the air, material and exhaust separately under continued flushing."""
    generator = [[-1.5, release, 0], [1, -release, 0], [0.5, 0, 0]]
    expected = expm(generator) @ [1, initial_store, 0]
    actual = _ventilated_room(360, release, initial_store)
    assert_allclose(actual, expected, rtol=0, atol=2e-7)


@pytest.mark.parametrize("disabled", ["area", "uptake_velocity"])
def test_ventilation_cannot_remove_isolated_storage(disabled):
    """Only the vapor follows clean-air decay when both fluxes vanish."""
    gas, stored = _step(**{disabled: 0}, return_coefficient=0)
    assert (gas, stored) == (1e-9, 1200e-9)
    gas = get_dilution_step(0.5 / 3600, gas, 3600)
    assert_allclose(gas, 1e-9 * exp(-0.5), rtol=1e-15, atol=0)
    assert stored == 1200e-9


@pytest.mark.parametrize(
    ("gas", "mass", "uptake", "release"),
    [
        (1e-9, 1200e-9, 1.0, 0.25),  # closed room
        (1e-9, 1200e-9, 1.0, 0.0),  # irreversible uptake
        (1e-9, 0.0, 1.0, 0.25),  # empty material
        (0.0, 1200e-9, 0.0, 0.25),  # release after complete flush
        (3e-9, 1200e-9, 1.0, 0.25),  # balanced flux
    ],
)
def test_closed_box(gas, mass, uptake, release):
    """Compare individual masses with the closed two-compartment system."""
    actual, stored = _step(
        concentration=gas,
        material_mass=mass,
        uptake_velocity=uptake * 10 / 3600,
        return_coefficient=release / 3600,
    )
    expected = expm([[-uptake, release], [uptake, -release]]) @ [
        100 * gas,
        mass,
    ]
    assert_allclose([100 * actual, stored], expected, rtol=2e-15, atol=0)
    assert_allclose(100 * actual + stored, 100 * gas + mass, rtol=1e-15, atol=0)


def test_extreme_durations_preserve_small_components():
    """Resolve tiny uptake, near depletion and the long-time equilibrium."""
    assert _step(time_step=0) == (1e-9, 1200e-9)
    _, mass = _step(material_mass=0, time_step=3.6e-15)
    assert_allclose(mass, 1e-25, rtol=1e-15, atol=0)
    # Set k to exactly 1 s⁻¹. Rounding 10/3600 in the velocity input
    # would change the exponent itself over hundreds of decay times.
    decay = dict(area=100, uptake_velocity=1, return_coefficient=0)
    gas, _ = _step(**decay, time_step=40)
    assert_allclose(gas, 1e-9 * exp(-40), rtol=1e-15, atol=0)
    gas, _ = _step(**decay, concentration=1e200, time_step=800)
    assert_allclose(gas, (1e100 * exp(-400)) ** 2, rtol=1e-15, atol=0)
    assert_allclose(
        _step(time_step=1e100), [2.6e-9, 1040e-9], rtol=1e-15, atol=0
    )


def test_volume_scaling_preserves_representable_transfers():
    """Intermediate area products and mass fractions can underflow."""
    gas, stored = _step(
        concentration=1.0,
        material_mass=0.0,
        volume=1e-200,
        area=1e-200,
        uptake_velocity=1e-150,
        return_coefficient=0,
        time_step=1e150,
    )
    assert_allclose(
        [gas, stored], [exp(-1), (1 - exp(-1)) * 1e-200], rtol=1e-15, atol=0
    )
    _, stored = _step(
        concentration=1e-200,
        material_mass=0,
        volume=1e200,
        area=1,
        uptake_velocity=1,
        return_coefficient=0,
        time_step=1,
    )
    assert_allclose(stored, 1e-200, rtol=1e-15, atol=0)
    gas, _ = _step(
        concentration=0,
        material_mass=1e-200,
        volume=1e-200,
        area=0,
        return_coefficient=1e-200,
        time_step=1,
    )
    assert_allclose(gas, 1e-200, rtol=1e-15, atol=0)


def test_subnormal_rate_preserves_normal_mass_transfer():
    """For a tiny rate the mass captured is v A C dt to float precision."""
    with localcontext() as context:
        context.prec = 3
        gas, mass = _step(
            material_mass=0,
            volume=1e200,
            area=3e-24,
            uptake_velocity=1e-100,
            return_coefficient=0,
            time_step=1,
        )
        assert context.prec == 3
    assert gas == 1e-9
    assert_allclose(mass, 3e-133, rtol=1e-15, atol=0)


def test_zero_flux_at_float_limits():
    """Preserve finite inventories at both endpoints of the float range."""
    assert _step(
        concentration=float_info.max,
        material_mass=0,
        volume=1,
        area=0,
        uptake_velocity=0,
        return_coefficient=1.2e308,
        time_step=1,
    ) == (float_info.max, 0)
    smallest = ulp(0.0)
    assert _step(
        concentration=smallest,
        material_mass=smallest,
        volume=1,
        area=1,
        uptake_velocity=1,
        return_coefficient=1,
        time_step=1000,
    ) == (smallest, smallest)


def test_decimal_defaults_do_not_control_exchange(monkeypatch):
    """Process-wide precision, exponents and traps belong to the caller."""
    expected = _step(time_step=5)
    monkeypatch.setattr(DefaultContext, "Emin", -2)
    monkeypatch.setattr(DefaultContext, "Emax", 2)
    monkeypatch.setitem(DefaultContext.traps, Inexact, True)
    assert _step(time_step=5) == expected


def test_reject_mass_creation_or_loss_at_float_resolution():
    """A split of one subnormal unit cannot resolve both half inventories."""
    with pytest.raises(ValueError, match="mass balance"):
        _step(
            concentration=ulp(0.0),
            material_mass=0,
            volume=1,
            area=1,
            uptake_velocity=1,
            return_coefficient=1,
            time_step=50,
        )
    with pytest.raises(ValueError, match="mass balance"):
        _step(
            concentration=1e-200,
            material_mass=0,
            volume=1e-200,
            area=1e-200,
            uptake_velocity=1,
            return_coefficient=0,
            time_step=1000,
        )


@pytest.mark.parametrize("name", ROOM)
@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_invalid_physical_inputs(name, value):
    """Validate every physical input, including on no-op paths."""
    with pytest.raises(ValueError, match=name):
        _step(**({"time_step": 0} | {name: value}))


@pytest.mark.parametrize(
    "value",
    [
        True,
        np.bool_(False),
        1j,
        "1",
        [1],
        np.array([1]),
        np.timedelta64(1, "s"),
    ],
)
def test_reject_non_real_scalars(value):
    """Do not silently convert booleans, complex values or arrays."""
    with pytest.raises(TypeError, match="material_mass"):
        _step(material_mass=value)


@pytest.mark.parametrize(
    "changes",
    [
        {"volume": 0, "time_step": 0},
        {"volume": 10**400},
        {"area": 1e308, "uptake_velocity": 1e308},
        {"area": 1e-300, "uptake_velocity": 1e-300},
        {"area": 100, "uptake_velocity": 1e308, "return_coefficient": 1e308},
        {
            "concentration": 1e308,
            "material_mass": 1e308,
            "volume": 1.0,
            "area": 0,
            "return_coefficient": 1,
        },
        {"concentration": 1e308},
        {"material_mass": 1e308, "volume": 0.01, "area": 0},
    ],
)
def test_invalid_volume_or_unrepresentable_values(changes):
    """Refuse undefined geometry and nonfinite calculations."""
    with pytest.raises(ValueError):
        _step(**changes)
