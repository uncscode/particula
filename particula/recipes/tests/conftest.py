"""Small exact inputs for archive and canonical identity tests."""

import numpy as np
import pytest

import particula as par
from particula.recipes import save_aerosol


@pytest.fixture
def state():
    """Keep two gases to detect accidental alignment with material width."""
    return par.Aerosol(
        particles=par.particles.ParticleData(
            masses=np.array([[[1e-20], [2e-20], [4e-20], [8e-20]]]),
            population=np.array([[1.0, 2.0, 3.0, 4.0]]),
            volume=np.array([0.25]),
            charge=np.array([[0.0, -1.0, 1.0, 0.0]]),
            distribution_type="discrete",
            density=np.array([1000.0]),
        ),
        gas=par.gas.GasData(
            name=["vapor", "air"],
            molar_mass=np.array([0.1, 0.029]),
            concentration=np.array([[1e-8, 0.0]]),
            partitioning=np.array([True, False]),
        ),
        environment=par.gas.EnvironmentData([298.15], [101325.0], [[0.5, 0.0]]),
    )


@pytest.fixture
def binding(tmp_path, state):
    """Bind the named aerosol to a separate file."""
    path = tmp_path / "input.aerosol"
    save_aerosol(state, path)
    return path
