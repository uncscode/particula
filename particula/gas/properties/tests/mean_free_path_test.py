"""testing the mean free path calculation."""

import numpy as np
import pytest
from particula import citations
from particula.gas import get_molecule_mean_free_path


def test_molecule_mean_free_path():
    """Testing the mean free path of a molecule compare with mfp."""
    a_mfp = 6.52805868e-08  # m at 298 K and 1 atm
    b_molecule_mfp = get_molecule_mean_free_path(
        temperature=298, pressure=101325, molar_mass=0.03
    )
    assert pytest.approx(a_mfp, rel=1e-6, abs=0) == b_molecule_mfp


def test_dynamic_viscosity_provided():
    """Test when dynamic viscosity is explicitly provided."""
    dynamic_viscosity = 5 * 1.78e-5  # 5x Value for air at stp
    with citations.collect() as run:
        result = get_molecule_mean_free_path(
            molar_mass=0.03,
            temperature=298,
            pressure=101325,
            dynamic_viscosity=dynamic_viscosity,
        )
    # Kinetic theory: mean path = (viscosity / pressure) * thermal speed factor.
    expected = (
        dynamic_viscosity
        / 101325
        * np.sqrt(np.pi * 8.314462618 * 298 / (2 * 0.03))
    )
    assert result == pytest.approx(expected, rel=1e-9, abs=0)
    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == ["gas.mean_free_path.numpy"]


def test_unusable_path_discards_implicit_viscosity():
    """A nonfinite path cannot establish use of the nested calculation."""
    with citations.collect() as run:
        assert np.isnan(get_molecule_mean_free_path(pressure=np.nan))
    assert run.cite().snapshots() == ()


def test_array_input():
    """At fixed temperature and pressure, the path scales as M**(-1/2)."""
    molar_masses = np.array([0.028, 0.044])
    with citations.collect() as run:
        results = get_molecule_mean_free_path(molar_mass=molar_masses)
    (snapshot,) = run.cite().snapshots()
    assert set(snapshot.data()["observed"]) == {
        "gas.mean_free_path.numpy",
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
    }
    assert results.shape == molar_masses.shape
    assert np.all(results > 0)
    assert results[0] / results[1] == pytest.approx(np.sqrt(44 / 28), rel=1e-14)


@pytest.mark.parametrize("temperature", [None, -1, "a"])
def test_invalid_temperature(temperature):
    """Test when invalid temperature values are provided to the function."""
    with pytest.raises((TypeError, ValueError)):
        get_molecule_mean_free_path(temperature=temperature)


@pytest.mark.parametrize("pressure", [None, -1, "a"])
def test_invalid_pressure(pressure):
    """Test when invalid pressure values are provided to the function."""
    with pytest.raises((TypeError, ValueError)):
        get_molecule_mean_free_path(pressure=pressure)


@pytest.mark.parametrize(
    "molar_mass", [None, -1, "a", np.array([0.028, -0.044])]
)
def test_invalid_molar_mass(molar_mass):
    """Test when invalid molar mass values are provided to the function."""
    with pytest.raises((TypeError, ValueError)):
        get_molecule_mean_free_path(molar_mass=molar_mass)
