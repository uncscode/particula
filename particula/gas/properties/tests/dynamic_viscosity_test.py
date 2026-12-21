"""Test dynamic viscosity property functions."""

import pytest
from particula.gas import get_dynamic_viscosity


def test_dynamic_viscosity_normal_conditions():
    """Test dynamic viscosity under normal conditions."""
    assert (
        pytest.approx(get_dynamic_viscosity(300), 1e-5) == 1.8459162511975804e-5
    ), "Failed under normal conditions"


def test_dynamic_viscosity_high_temperature():
    """Test dynamic viscosity at high temperature."""
    assert (
        pytest.approx(get_dynamic_viscosity(1000), 1e-5)
        == 4.1520063611410934e-05
    ), "Failed at high temperature"


def test_dynamic_viscosity_low_temperature():
    """Test dynamic viscosity at low temperature."""
    assert pytest.approx(get_dynamic_viscosity(250), 1e-5) == 1.599052394e-5, (
        "Failed at low temperature"
    )


def test_dynamic_viscosity_reference_values():
    """Test dynamic viscosity with reference values."""
    assert (
        pytest.approx(get_dynamic_viscosity(300, 1.85e-5, 300), 1e-5) == 1.85e-5
    ), "Failed with reference values"


def test_dynamic_viscosity_zero_temperature():
    """Test for error handling with zero temperature."""
    with pytest.raises(ValueError):
        get_dynamic_viscosity(0)


def test_dynamic_viscosity_negative_temperature():
    """Test for error handling with negative temperature."""
    with pytest.raises(ValueError):
        get_dynamic_viscosity(-10)


@pytest.mark.parametrize(
    ("overrides", "defaults"),
    [
        ({}, {"reference_viscosity", "reference_temperature"}),
        ({"reference_viscosity": 2e-5}, {"reference_temperature"}),
        ({"reference_temperature": 300.0}, {"reference_viscosity"}),
        ({"reference_viscosity": 2e-5, "reference_temperature": 300.0}, set()),
    ],
)
def test_air_viscosity_uses(overrides, defaults):
    """Normalize Sutherland's original proportionality at the reference point."""
    from math import sqrt

    from particula import citations

    def scale(t):
        return sqrt(t) / (1 + 110.4 / t)

    mu = overrides.get("reference_viscosity", 1.716e-5)
    t0 = overrides.get("reference_temperature", 273.15)
    with citations.collect() as run:
        actual = get_dynamic_viscosity(320.0, **overrides)
    assert actual == pytest.approx(
        mu * scale(320) / scale(t0), rel=2e-15, abs=0
    )
    (snapshot,) = run.cite().snapshots()
    assert set(snapshot.data()["observed"]) == {
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.air_constant",
        *(f"gas.viscosity.{key}" for key in defaults),
    }


def test_supplied_or_rejected_viscosity_has_no_calculation_credit():
    """Only computing the viscosity earns credit for its air parameters."""
    from math import pi, sqrt

    from particula import citations, gas

    viscosity = get_dynamic_viscosity(298.15)
    with citations.collect() as computed:
        path = gas.get_molecule_mean_free_path()
    # At 298.15 K the dry-air default is 28.9644 kg/kmol.
    expected = (
        viscosity
        / 101325
        * sqrt(pi * 8.31446261815324 * 298.15 / (2 * 0.0289644))
    )
    assert path == pytest.approx(expected, rel=2e-15, abs=0)
    (snapshot,) = computed.cite().snapshots()
    assert set(snapshot.data()["observed"]) == {
        "gas.mean_free_path.numpy",
        "gas.mean_free_path.air_molar_mass",
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
    }

    with citations.collect() as supplied:
        assert (
            gas.get_molecule_mean_free_path(dynamic_viscosity=viscosity) == path
        )
        with pytest.raises(ValueError, match="positive"):
            get_dynamic_viscosity(temperature=-1.0)
    (snapshot,) = supplied.cite().snapshots()
    assert set(snapshot.data()["observed"]) == {
        "gas.mean_free_path.numpy",
        "gas.mean_free_path.air_molar_mass",
    }
