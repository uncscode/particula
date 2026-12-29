"""Buck reference surfaces in condensation and exact continuation."""

import numpy as np
import pytest
from particula.aerosol import Aerosol
from particula.dynamics import CondensationIsothermal, MassCondensation
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.execution.cpu_configuration import condensation_identity
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.prepared_condensation import _vapor_plan
from particula.gas import EnvironmentData, GasData, WaterBuckStrategy
from particula.particles import (
    ActivityIdealMass,
    SurfaceStrategyVolume,
    create_particle_data_from_radii,
)
from particula.util.constants import GAS_CONSTANT


def _drop(phase):
    """One 10 µm drop in air between ice and liquid saturation at −15 °C."""
    temperature, molar_mass = 258.15, 0.01801528
    particles = create_particle_data_from_radii(
        radii=[10e-6],
        population=[1.0],
        distribution_type="discrete",
        density=1000.0,
    )
    gas = GasData(
        name=["water"],
        molar_mass=np.array([molar_mass]),
        concentration=np.array(
            [[178.0 * molar_mass / (GAS_CONSTANT * temperature)]]
        ),
        partitioning=np.array([True]),
    )
    environment = EnvironmentData(
        temperature=np.array([temperature]),
        pressure=np.array([65000.0]),
        saturation_ratio=np.zeros((1, 1)),
    )
    growth = CondensationIsothermal(
        molar_mass=molar_mass,
        diffusion_coefficient=2.95e-5,
        activity_strategy=ActivityIdealMass(),
        surface_strategy=SurfaceStrategyVolume(
            surface_tension=0.076, density=1000.0
        ),
        vapor_pressure_strategy=WaterBuckStrategy(phase=phase),
        species_map=CondensationSpeciesMap(("water",), ((0, 0),)),
    )
    return Aerosol(
        particles=particles, gas=gas, environment=environment
    ), MassCondensation(growth)


def test_default_buck_keeps_original_checkpoint_keys():
    """Legacy CPU strategies were stateless and Warp used mode 1."""
    for law in (WaterBuckStrategy(), WaterBuckStrategy(phase="auto")):
        assert condensation_identity(law) == (
            "particula.gas.vapor_pressure_strategies",
            "WaterBuckStrategy",
            (),
        )
        assert _vapor_plan(law, 1) == ((1, 0.0),)


def test_buck_plan_keeps_each_surface_in_gas_order():
    """Equal instantaneous pressures must not collapse distinct laws."""
    laws = [WaterBuckStrategy(phase=p) for p in ("ice", "auto", "liquid")]
    assert _vapor_plan(laws, 3) == ((3, 0.0), (1, 0.0), (2, 0.0))


@pytest.mark.parametrize(
    "phase,sign", [("auto", 1), ("ice", 1), ("liquid", -1)]
)
def test_buck_transfer_direction_and_cpu_restart(phase, sign):
    """A supercooled drop evaporates at 178 Pa while the ice reference gives growth."""
    state, process = _drop(phase)
    rate = process.condensation_strategy.mass_transfer_rate(
        state.particles, state.gas, 258.15, 65000.0
    )
    assert sign * rate.item() > 0
    owner = CPUSimulation(state, process, time_step=1e-4)
    saved = owner.checkpoint()
    restored = CPUSimulation.resume(saved, process)
    restored.step(1e-4)
    change = restored.snapshot().particles.masses - state.particles.masses
    assert sign * change.item() > 0
    for other in {"auto", "ice", "liquid"} - {phase}:
        with pytest.raises(ValueError, match="configuration"):
            CPUSimulation.resume(saved, _drop(other)[1])


@pytest.mark.warp
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize(
    "phase,sign", [("auto", 1), ("ice", 1), ("liquid", -1)]
)
def test_prepared_buck_transfer_and_restart(device, phase, sign):
    """Resume the selected surface and reject even currently coincident laws."""
    wp = pytest.importorskip("warp")
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    state, process = _drop(phase)
    with process.prepare(state, device=device, time_step=1e-4) as owner:
        saved = owner.checkpoint()
        owner.step()
        expected = owner.snapshot().particles.masses
        assert sign * (expected - state.particles.masses).item() > 0
    with process.resume(saved) as restored:
        restored.step()
        np.testing.assert_array_equal(
            restored.snapshot().particles.masses, expected
        )
        # Cross freezing twice after restore. Derive the saturation pressure
        # from the observed ratio rather than inspecting the mode buffer.
        for temperature, liquid, ice in (
            (278.15, 872.4400336372915, 915.5043833943804),
            (273.15, 611.21, 611.15),
            (253.15, 125.5840895151181, 103.2859444852003),
        ):
            restored.update_environment(temperature=temperature)
            restored.step()
            diag = restored.diagnostics()
            partial = (
                diag.gas_concentration[0, 0]
                * GAS_CONSTANT
                * temperature
                / state.gas.molar_mass[0]
            )
            use_ice = phase == "ice" or (
                phase == "auto" and temperature < 273.15
            )
            np.testing.assert_allclose(
                partial / diag.saturation_ratio[0, 0],
                ice if use_ice else liquid,
                rtol=2e-13,
                atol=0,
            )
    for other in {"auto", "ice", "liquid"} - {phase}:
        with pytest.raises(ValueError, match="configuration"):
            _drop(other)[1].resume(saved)
