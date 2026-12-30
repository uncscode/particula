"""Tests for the diffusion coefficient property."""

import numpy as np
import pytest
from particula import citations
from particula.particles.properties.diffusion_coefficient import (
    get_diffusion_coefficient,
    get_diffusion_coefficient_via_system_state,
)
from scipy.constants import Boltzmann


def test_einstein_diffusion_uses_each_temperature_and_mobility() -> None:
    """A calibrated mobility in s/kg sets diffusion in m²/s."""
    temperature = np.array([280.0, 300.0, 320.0])
    mobility = np.array([1.0e11, 3.0e11, 0.0])
    expected = Boltzmann * np.array([2.8e13, 9.0e13, 0.0])
    np.testing.assert_allclose(
        get_diffusion_coefficient(temperature, mobility),
        expected,
        rtol=2e-15,
        atol=0,
    )
    assert get_diffusion_coefficient(300.0, 1e11) == pytest.approx(
        Boltzmann * 3.0e13, rel=2e-15, abs=0
    )


def test_system_state_diffusion_scales_with_inverse_pressure_in_rarefied_air() -> (
    None
):
    """In the high-slip limit, diffusion scales as 1/(pressure × radius²)."""
    radius = np.array([50e-9, 100e-9])
    with citations.collect() as run:
        at_20_pa = get_diffusion_coefficient_via_system_state(
            radius, 295.0, 20.0
        )
    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == [
        "gas.mean_free_path.air_molar_mass",
        "gas.mean_free_path.numpy",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
        "gas.viscosity.sutherland.numpy",
        "particle.transport.diffusion",
        "particle.transport.knudsen.numpy",
        "particle.transport.mobility.numpy",
        "particle.transport.slip.numpy",
    ]
    at_10_pa = get_diffusion_coefficient_via_system_state(radius, 295.0, 10.0)
    assert isinstance(at_20_pa, np.ndarray) and at_20_pa.shape == radius.shape
    assert isinstance(at_10_pa, np.ndarray) and at_10_pa.shape == radius.shape
    # Kn exceeds 3000 at both pressures, so the neglected terms are of
    # relative order 1/Kn. Doubling the radius at fixed pressure gives D/4.
    np.testing.assert_allclose(
        at_10_pa / at_20_pa, [2.0, 2.0], rtol=5e-4, atol=0
    )
    np.testing.assert_allclose(
        at_20_pa[0] / at_20_pa[1], 4.0, rtol=5e-4, atol=0
    )


def test_particle_diffusion_coefficient_invalid():
    """Test the diffusion coefficient for invalid input."""
    temperature = "invalid"
    particle_aerodynamic_mobility = 1e-9
    with pytest.raises(TypeError):
        get_diffusion_coefficient(
            temperature,
            particle_aerodynamic_mobility,  # type: ignore
        )
