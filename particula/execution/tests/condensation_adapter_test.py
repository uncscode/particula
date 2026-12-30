"""Tests for concrete, non-executing condensation state carriers."""

import builtins
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from particula.aerosol import Aerosol
from particula.execution import (
    CONDENSATION_PROCESS,
    Backend,
    CapabilityDeclaration,
    CapabilityMatrix,
    CondensationActivityMode,
    CondensationConfiguration,
    CondensationExecutionMode,
    CondensationSurfaceMode,
    Device,
    ExecutionAdapter,
    ExecutionContext,
    ExecutionRequest,
    MutationScope,
    get_condensation_requirements,
)
from particula.execution.adapters.condensation import (
    CondensationExecutionConfig,
    CPUCondensationExecutionAdapter,
    CPUCondensationExecutionState,
    CPUCondensationState,
    WarpCondensationExecutionAdapter,
    WarpCondensationExecutionState,
    WarpCondensationState,
    _memory_range,
    _overlaps,
    _validate_array,
    _validate_output_ownership,
)


def _configuration(
    *,
    latent_heat: bool = False,
    execution_mode: CondensationExecutionMode = CondensationExecutionMode.EQUAL_STEP,
    activity_mode: CondensationActivityMode = CondensationActivityMode.IDEAL,
    surface_mode: CondensationSurfaceMode = CondensationSurfaceMode.STATIC,
) -> CondensationConfiguration:
    """Create valid semantic configuration metadata."""
    return CondensationConfiguration(
        execution_mode,
        latent_heat,
        activity_mode,
        surface_mode,
    )


def _aerosol() -> Aerosol:
    """Create a deliberately unbuilt aerosol for ownership-only inventory
    finalization checks.
    """
    return object.__new__(Aerosol)


def test_cpu_carriers_retain_resources_by_identity_and_freeze() -> None:
    """Test CPU carriers retain caller resources without inspecting them."""
    configuration = _configuration()
    config = CondensationExecutionConfig(configuration)
    aerosol = _aerosol()
    state = CPUCondensationState(config, aerosol)

    assert config.configuration is configuration
    assert state.config is config
    assert state.aerosol is aerosol
    assert state.backend_payload is aerosol
    assert config != CondensationExecutionConfig(configuration)
    assert state != CPUCondensationState(config, aerosol)
    with pytest.raises(FrozenInstanceError):
        state.aerosol = aerosol  # type: ignore[misc]


@pytest.mark.parametrize("value", [None, object()])
def test_config_rejects_nonexact_configuration(value: object) -> None:
    """Test config rejects missing or unrelated configuration values."""
    with pytest.raises(
        TypeError,
        match="^configuration must be an exact CondensationConfiguration.$",
    ):
        CondensationExecutionConfig(value)  # type: ignore[arg-type]


def test_config_rejects_configuration_subclass() -> None:
    """Test the inventory finalization config boundary requires the exact
    configuration class.
    """

    class DerivedConfiguration(CondensationConfiguration):
        """Unsupported configuration subtype."""

    source = _configuration()
    derived = DerivedConfiguration(
        source.execution_mode,
        source.latent_heat,
        source.activity_mode,
        source.surface_mode,
    )
    with pytest.raises(
        TypeError,
        match="^configuration must be an exact CondensationConfiguration.$",
    ):
        CondensationExecutionConfig(derived)


@pytest.mark.parametrize("aerosol", [None, object()])
def test_cpu_state_rejects_non_aerosol_after_config(aerosol: object) -> None:
    """Test CPU state validates aerosol after its exact config carrier."""
    with pytest.raises(TypeError, match="^aerosol must be an Aerosol.$"):
        CPUCondensationState(
            CondensationExecutionConfig(_configuration()),
            cast(Aerosol, aerosol),
        )


def test_cpu_state_config_validation_precedes_aerosol_validation() -> None:
    """Test both-invalid input reports the configuration defect first."""
    with pytest.raises(
        TypeError,
        match="^config must be an exact CondensationExecutionConfig.$",
    ):
        CPUCondensationState(object(), object())  # type: ignore[arg-type]


def test_cpu_adapter_import_and_construction_do_not_load_optional_backend() -> (
    None
):
    """Test the concrete CPU carrier remains available without Warp imports."""
    root = Path(__file__).parents[3]
    environment = os.environ | {
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(root), os.environ.get("PYTHONPATH")))
        )
    }
    script = """
import builtins
import sys

original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "warp" or name.startswith("warp.") or name == "particula.gpu" or name.startswith("particula.gpu."):
        raise AssertionError(f"Unexpected optional backend import: {name}")
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
from particula.aerosol import Aerosol
from particula.execution import (
    CondensationActivityMode, CondensationConfiguration,
    CondensationExecutionMode, CondensationSurfaceMode,
)
from particula.execution.adapters.condensation import (
    CPUCondensationState, CondensationExecutionConfig,
)

configuration = CondensationConfiguration(
    CondensationExecutionMode.EQUAL_STEP, False,
    CondensationActivityMode.IDEAL, CondensationSurfaceMode.STATIC,
)
aerosol = object.__new__(Aerosol)
state = CPUCondensationState(CondensationExecutionConfig(configuration), aerosol)
assert state.backend_payload is aerosol
assert not any(
    name == "warp" or name.startswith("warp.")
    or name == "particula.gpu" or name.startswith("particula.gpu.")
    for name in sys.modules
)
"""
    completed = subprocess.run(  # noqa: S603 -- fixed interpreter and script
        [sys.executable, "-c", script],
        cwd=root,
        capture_output=True,
        check=False,
        env=environment,
        text=True,
    )

    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )


class _Array:
    """Minimal metadata-only Warp-array stand-in for helper tests."""

    def __init__(
        self,
        ptr: int,
        shape: tuple[int, ...],
        strides: tuple[int, ...] | None,
        dtype: object = "float64",
        device: object = "cpu",
        capacity: int | None = None,
    ) -> None:
        self.ptr = ptr
        self.shape = shape
        self.strides = strides
        self.dtype = dtype
        self.device = device
        self.capacity = (
            capacity
            if capacity is not None
            else int(np.prod(shape, dtype=int)) * 8
        )


def test_metadata_helpers_validate_schema_ranges_and_output_ownership() -> None:
    """Test private metadata helpers reject invalid and aliased writable data."""
    valid = _Array(104, (2, 1), (8, 8))
    _validate_array("value", valid, "float64", (2, 1), "cpu")
    assert _memory_range("value", valid, 8) == (104, 120)
    assert _memory_range("empty", _Array(0, (0,), (8,)), 8) is None
    assert _overlaps((104, 120), (112, 128))
    assert not _overlaps((104, 120), None)

    with pytest.raises(ValueError, match="^value must use dtype float64.$"):
        _validate_array(
            "value", _Array(0, (2, 1), (8, 8), "float32"), "float64", (2, 1)
        )
    with pytest.raises(ValueError, match=r"^value must have shape \(1, 2\)\.$"):
        _validate_array("value", valid, "float64", (1, 2))
    with pytest.raises(
        ValueError, match="^value device must match particles.masses device.$"
    ):
        _validate_array("value", valid, "float64", (2, 1), "cuda")
    with pytest.raises(ValueError, match="^value must be a Warp array.$"):
        _validate_array("value", object(), "float64", (2, 1))
    with pytest.raises(
        ValueError,
        match="^mass_transfer must be contiguous for ownership checks.$",
    ):
        _memory_range("mass_transfer", _Array(0, (2,), (16,)), 8)
    with pytest.raises(
        ValueError, match="^mass_transfer must have a nonzero storage pointer.$"
    ):
        _memory_range("mass_transfer", _Array(0, (2,), (8,)), 8)
    with pytest.raises(
        ValueError,
        match="^mass_transfer storage pointer must be 8-byte aligned.$",
    ):
        _memory_range("mass_transfer", _Array(4, (2,), (8,)), 8)
    with pytest.raises(
        ValueError, match="^mass_transfer storage capacity is insufficient.$"
    ):
        _memory_range("mass_transfer", _Array(8, (2,), (8,), capacity=8), 8)
    with pytest.raises(
        ValueError, match="^mass_transfer must not overlap primary state.$"
    ):
        _validate_output_ownership(valid, None, (valid,))
    with pytest.raises(
        ValueError, match="^mass_transfer must not overlap energy_transfer.$"
    ):
        _validate_output_ownership(
            _Array(200, (1,), (8,)), _Array(200, (1,), (8,)), ()
        )


def _warp_state_inputs() -> tuple[Any, Any, Any]:
    """Create a metadata-valid one-box resident Warp state lazily."""
    wp = pytest.importorskip("warp")
    from particula.gpu.warp_types import (
        WarpEnvironmentData,
        WarpGasData,
        WarpParticleData,
    )

    particles = WarpParticleData()
    particles.distribution_kind = wp.int32(1)
    particles.masses = wp.ones((1, 2, 1), dtype=wp.float64, device="cpu")
    particles.population = wp.ones((1, 2), dtype=wp.float64, device="cpu")
    particles.charge = wp.zeros((1, 2), dtype=wp.float64, device="cpu")
    particles.density = wp.ones(1, dtype=wp.float64, device="cpu")
    particles.volume = wp.ones(1, dtype=wp.float64, device="cpu")
    gas = WarpGasData()
    gas.molar_mass = wp.ones(1, dtype=wp.float64, device="cpu")
    gas.concentration = wp.ones((1, 1), dtype=wp.float64, device="cpu")
    gas.vapor_pressure = wp.ones((1, 1), dtype=wp.float64, device="cpu")
    gas.partitioning = wp.ones((1, 1), dtype=wp.int32, device="cpu")
    environment = WarpEnvironmentData()
    environment.temperature = wp.ones(1, dtype=wp.float64, device="cpu")
    environment.pressure = wp.ones(1, dtype=wp.float64, device="cpu")
    environment.saturation_ratio = wp.ones(
        (1, 1), dtype=wp.float64, device="cpu"
    )
    return particles, gas, environment


def _one_species_binding(particles: Any, gas: Any) -> Any:
    """Prepare the explicit one-lane configuration owned by this test fixture."""
    from particula.dynamics.condensation.species_mapping import (
        CondensationSpeciesMap,
    )
    from particula.gpu.species_mapping import prepare_condensation_species_map

    return prepare_condensation_species_map(
        particles,
        gas,
        gas_names=("species_0",),
        species_map=CondensationSpeciesMap(("species_0",), ((0, 0),)),
    )


def _snapshot_warp_resources(*resources: Any) -> list[tuple[int, np.ndarray]]:
    """Snapshot caller-owned Warp arrays while retaining their identities."""
    return [
        (id(resource), np.array(resource.numpy(), copy=True))
        for resource in resources
    ]


def _assert_warp_resources_unchanged(
    snapshot: list[tuple[int, np.ndarray]], *resources: Any
) -> None:
    """Assert caller-owned Warp arrays retain identity and values."""
    assert [id(resource) for resource in resources] == [
        identity for identity, _ in snapshot
    ]
    for (_, expected), resource in zip(snapshot, resources, strict=True):
        np.testing.assert_array_equal(resource.numpy(), expected)


def _primary_warp_resources(
    particles: Any, gas: Any, environment: Any
) -> tuple[Any, ...]:
    """Return all mutable primary arrays from a inventory finalization Warp
    state.
    """
    return (
        particles.masses,
        particles.population,
        particles.charge,
        particles.density,
        particles.volume,
        gas.molar_mass,
        gas.concentration,
        gas.vapor_pressure,
        gas.partitioning,
        environment.temperature,
        environment.pressure,
        environment.saturation_ratio,
    )


def _thermodynamics_config_for_warp_state(gas: Any, wp: Any) -> Any:
    """Create a valid constant-mode thermodynamics sidecar for one species."""
    from particula.gpu.kernels.thermodynamics import ThermodynamicsConfig

    return ThermodynamicsConfig(
        modes=wp.zeros(1, dtype=wp.int32, device="cpu"),
        parameters=wp.array(
            [[800.0, 0.0, 0.0, 0.0]], dtype=wp.float64, device="cpu"
        ),
        molar_mass_reference=wp.array(
            gas.molar_mass.numpy(), dtype=wp.float64, device="cpu"
        ),
    )


def _real_warp_condensation_state(
    *,
    heat_transition_factor: Any | None = None,
    latent_heat: Any | None = None,
    energy_transfer: Any | None = None,
    thermal_work: Any | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Build a production-converted two-particle, two-species Warp state."""
    wp = pytest.importorskip("warp")
    from particula.dynamics.condensation.species_mapping import (
        CondensationSpeciesMap,
    )
    from particula.gas import EnvironmentData
    from particula.gas.gas_data import GasData
    from particula.gpu.conversion import (
        to_warp_environment_data,
        to_warp_gas_data,
        to_warp_particle_data,
    )
    from particula.gpu.kernels.thermodynamics import ThermodynamicsConfig
    from particula.gpu.species_mapping import prepare_condensation_species_map
    from particula.particles.particle_data import ParticleData

    cpu_particles = ParticleData(
        masses=np.array([[[1.0e-18, 2.0e-18], [2.0e-18, 1.0e-18]]]),
        population=np.array([[1.0e6, 2.0e6]]),
        charge=np.zeros((1, 2)),
        density=np.array([1000.0, 1200.0]),
        volume=np.array([1.0]),
        distribution_type="discrete",
    )
    cpu_gas = GasData(
        name=["species_0", "species_1"],
        molar_mass=np.array([0.018, 0.098]),
        concentration=np.array([[1.0e-6, 5.0e-7]]),
        partitioning=np.array([True, True]),
    )
    cpu_environment = EnvironmentData(
        temperature=np.array([298.15]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.ones((1, 2)),
    )
    particles = to_warp_particle_data(cpu_particles, device="cpu")
    gas = to_warp_gas_data(
        cpu_gas,
        device="cpu",
        vapor_pressure=np.zeros((1, 2)),
    )
    environment = to_warp_environment_data(cpu_environment, device="cpu")
    thermodynamics = ThermodynamicsConfig(
        modes=wp.zeros(2, dtype=wp.int32, device="cpu"),
        parameters=wp.array(
            [[800.0, 0.0, 0.0, 0.0], [800.0, 0.0, 0.0, 0.0]],
            dtype=wp.float64,
            device="cpu",
        ),
        molar_mass_reference=wp.array(
            cpu_gas.molar_mass,
            dtype=wp.float64,
            device="cpu",
        ),
    )
    mass_transfer = wp.zeros((1, 2, 2), dtype=wp.float64, device="cpu")
    state = WarpCondensationExecutionState(
        WarpCondensationState(
            CondensationExecutionConfig(
                _configuration(latent_heat=latent_heat is not None)
            ),
            particles,
            gas,
            environment,
            thermodynamics,
            mass_transfer=mass_transfer,
            heat_transition_factor=heat_transition_factor,
            latent_heat=latent_heat,
            energy_transfer=energy_transfer,
            thermal_work=thermal_work,
            species_binding=prepare_condensation_species_map(
                particles,
                gas,
                gas_names=cpu_gas.name,
                species_map=CondensationSpeciesMap(
                    tuple(cpu_gas.name), ((0, 0), (1, 1))
                ),
            ),
        ),
        0.1,
    )
    return state, mass_transfer, particles, gas


@pytest.mark.warp
def test_warp_state_retains_primary_and_opaque_resources_by_identity() -> None:
    """Test valid Warp metadata construction has no ownership conversion."""
    from particula.execution.adapters.condensation import WarpCondensationState

    particles, gas, environment = _warp_state_inputs()
    thermodynamics = object()
    activity = object()
    scratch = object()
    latent_heat = object()
    thermal_work = object()
    state = WarpCondensationState(
        CondensationExecutionConfig(_configuration()),
        particles,
        gas,
        environment,
        thermodynamics,
        activity,
        scratch,
        None,
        latent_heat,
        None,
        thermal_work,
        species_binding=_one_species_binding(particles, gas),
    )

    payload = state.backend_payload
    assert payload[0] is particles
    assert payload[1] is gas
    assert payload[2] is environment
    assert state.thermodynamics is thermodynamics
    assert state.activity_surface is activity
    assert state.scratch_buffers is scratch
    assert state.latent_heat is latent_heat
    assert state.thermal_work is thermal_work


@pytest.mark.warp
def test_warp_state_does_not_launch_transfer_or_synchronize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test metadata construction never invokes Warp execution operations."""
    wp = pytest.importorskip("warp")
    from particula.execution.adapters.condensation import WarpCondensationState

    particles, gas, environment = _warp_state_inputs()

    binding = _one_species_binding(particles, gas)

    def fail(*args: object, **kwargs: object) -> None:
        """Fail if construction attempts a Warp operation."""
        del args, kwargs
        raise AssertionError("Carrier construction must not execute Warp.")

    monkeypatch.setattr(wp, "synchronize", fail)
    monkeypatch.setattr(wp, "copy", fail)
    for name in ("zeros", "full", "launch"):
        monkeypatch.setattr(wp, name, fail)

    state = WarpCondensationState(
        CondensationExecutionConfig(_configuration()),
        particles,
        gas,
        environment,
        object(),
        species_binding=binding,
    )

    assert state.backend_payload == (particles, gas, environment)


@pytest.mark.warp
def test_warp_state_requires_thermodynamics_before_output_metadata() -> None:
    """Test opaque required thermodynamics precedes writable output checks."""
    from particula.execution.adapters.condensation import WarpCondensationState

    particles, gas, environment = _warp_state_inputs()
    with pytest.raises(ValueError, match="^thermodynamics must not be None.$"):
        WarpCondensationState(
            CondensationExecutionConfig(_configuration()),
            particles,
            gas,
            environment,
            None,
            mass_transfer=object(),
        )


@pytest.mark.warp
def test_warp_state_validates_config_and_primary_types_before_metadata() -> (
    None
):
    """Test Warp preflight reports earlier carrier and container defects first."""
    from particula.execution.adapters.condensation import WarpCondensationState

    with pytest.raises(
        TypeError,
        match="^config must be an exact CondensationExecutionConfig.$",
    ):
        WarpCondensationState(object(), object(), object(), object(), object())  # type: ignore[arg-type]

    with pytest.raises(
        TypeError, match="^particles must be a WarpParticleData.$"
    ):
        WarpCondensationState(
            CondensationExecutionConfig(_configuration()),
            object(),
            object(),
            object(),
            object(),
        )


@pytest.mark.warp
def test_warp_state_rejects_missing_mass_metadata_before_shape_access() -> None:
    """Test malformed mass metadata reports the documented preflight error."""
    from particula.execution.adapters.condensation import WarpCondensationState
    from particula.gpu.warp_types import WarpParticleData

    _, gas, environment = _warp_state_inputs()
    with pytest.raises(
        ValueError, match="^particles.masses must be a Warp array.$"
    ):
        WarpCondensationState(
            CondensationExecutionConfig(_configuration()),
            WarpParticleData(),
            gas,
            environment,
            object(),
        )


def test_warp_state_reports_only_missing_top_level_warp_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test internal Warp-type import failures propagate without relabeling."""
    from particula.execution.adapters.condensation import WarpCondensationState

    original_import = cast(Any, builtins.__import__)

    def missing_warp(name: str, *args: object, **kwargs: object) -> object:
        """Simulate an absent optional top-level Warp package."""
        if name == "warp":
            raise ModuleNotFoundError("No module named 'warp'", name="warp")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_warp)
    with pytest.raises(
        RuntimeError,
        match="^WarpCondensationState requires the optional Warp runtime.$",
    ):
        WarpCondensationState(
            CondensationExecutionConfig(_configuration()),
            object(),
            object(),
            object(),
            object(),
        )

    def broken_warp_types(name: str, *args: object, **kwargs: object) -> object:
        """Simulate a dependency failure internal to the Warp type module."""
        if name == "particula.gpu.warp_types":
            raise ImportError("broken Warp type dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_warp_types)
    with pytest.raises(ImportError, match="^broken Warp type dependency$"):
        WarpCondensationState(
            CondensationExecutionConfig(_configuration()),
            object(),
            object(),
            object(),
            object(),
        )


@pytest.mark.warp
def test_warp_state_validates_writable_outputs_and_ownership() -> None:
    """Test output schema and aliases reject before any future adapter launch."""
    wp = pytest.importorskip("warp")
    from particula.execution.adapters.condensation import WarpCondensationState

    particles, gas, environment = _warp_state_inputs()
    config = CondensationExecutionConfig(_configuration())
    mass_transfer = wp.zeros((1, 2, 1), dtype=wp.float64, device="cpu")
    energy_transfer = wp.zeros((1, 1), dtype=wp.float64, device="cpu")
    state = WarpCondensationState(
        config,
        particles,
        gas,
        environment,
        object(),
        mass_transfer=mass_transfer,
        energy_transfer=energy_transfer,
        species_binding=_one_species_binding(particles, gas),
    )
    assert state.mass_transfer is mass_transfer
    assert state.energy_transfer is energy_transfer

    with pytest.raises(
        ValueError,
        match=r"^mass_transfer must have shape \(1, 2, 1\).$",
    ):
        WarpCondensationState(
            config,
            particles,
            gas,
            environment,
            object(),
            mass_transfer=wp.zeros((1, 1, 1), dtype=wp.float64, device="cpu"),
            species_binding=_one_species_binding(particles, gas),
        )
    with pytest.raises(
        ValueError,
        match="^mass_transfer must not overlap primary state.$",
    ):
        WarpCondensationState(
            config,
            particles,
            gas,
            environment,
            object(),
            mass_transfer=particles.masses,
            species_binding=_one_species_binding(particles, gas),
        )
    with pytest.raises(
        ValueError,
        match="^energy_transfer must not overlap primary state.$",
    ):
        WarpCondensationState(
            config,
            particles,
            gas,
            environment,
            object(),
            energy_transfer=gas.concentration,
            species_binding=_one_species_binding(particles, gas),
        )


@pytest.mark.warp
def test_warp_state_accepts_output_adjacent_to_int32_partitioning() -> None:
    """Test an output beside int32 primary storage is not an ownership alias."""
    wp = pytest.importorskip("warp")
    from particula.execution.adapters.condensation import WarpCondensationState

    particles, gas, environment = _warp_state_inputs()
    backing = wp.zeros(3, dtype=wp.float64, device="cpu")
    gas.partitioning = wp.array(
        ptr=backing.ptr,
        capacity=backing.capacity,
        dtype=wp.int32,
        shape=(1, 1),
        strides=(4, 4),
        device="cpu",
        copy=False,
    )
    mass_transfer = wp.array(
        ptr=backing.ptr + 8,
        capacity=backing.capacity - 8,
        dtype=wp.float64,
        shape=(1, 2, 1),
        strides=(16, 8, 8),
        device="cpu",
        copy=False,
    )

    state = WarpCondensationState(
        CondensationExecutionConfig(_configuration()),
        particles,
        gas,
        environment,
        object(),
        mass_transfer=mass_transfer,
        species_binding=_one_species_binding(particles, gas),
    )

    assert cast(Any, state.gas).partitioning is gas.partitioning
    assert state.mass_transfer is mass_transfer


def test_cpu_execution_state_and_adapter_dispatch_once_by_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test selected CPU dispatch forwards uncoerced controls exactly once."""
    from particula.dynamics import MassCondensation

    aerosol = _aerosol()
    p2_state = CPUCondensationState(
        CondensationExecutionConfig(_configuration()), aerosol
    )
    runnable = object.__new__(MassCondensation)
    time_step = np.float64(2.0)
    sub_steps = np.int64(3)
    state = CPUCondensationExecutionState(
        p2_state, time_step, sub_steps, runnable
    )
    calls: list[tuple[object, object, object]] = []

    def execute(
        self: MassCondensation,
        received_aerosol: Aerosol,
        received_time_step: object,
        received_sub_steps: object,
    ) -> Aerosol:
        """Record the exact forwarded request and return its aerosol."""
        assert self is runnable
        calls.append((received_aerosol, received_time_step, received_sub_steps))
        return received_aerosol

    monkeypatch.setattr(MassCondensation, "execute", execute)
    result = CPUCondensationExecutionAdapter().execute(state)

    assert state.backend_payload is aerosol
    assert calls == [(aerosol, time_step, sub_steps)]
    assert result.state is state
    assert result.backend_result is not None
    assert result.backend_result.value is aerosol
    assert result.metadata == ()
    assert result.mutation.scopes == frozenset({MutationScope.STATE})


@pytest.mark.parametrize("sub_steps", [True, 0, -1, 1.5, object()])
def test_cpu_execution_adapter_rejects_invalid_sub_steps_before_delegate(
    sub_steps: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test invalid sub-step controls cannot invoke the selected runnable."""
    from particula.dynamics import MassCondensation

    runnable = object.__new__(MassCondensation)
    calls = 0

    def execute(*args: object, **kwargs: object) -> Aerosol:
        """Fail if invalid controls reach the delegated runnable."""
        nonlocal calls
        del args, kwargs
        calls += 1
        raise AssertionError("invalid controls must not reach the runnable")

    monkeypatch.setattr(MassCondensation, "execute", execute)
    state = CPUCondensationExecutionState(
        CPUCondensationState(
            CondensationExecutionConfig(_configuration()), _aerosol()
        ),
        1.0,
        sub_steps,
        runnable,
    )

    with pytest.raises(
        ValueError, match="^sub_steps must be a positive integer.$"
    ):
        CPUCondensationExecutionAdapter().execute(state)

    assert calls == 0


def test_cpu_execution_adapter_rejects_semantic_latent_heat_before_delegate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test the isothermal boundary rejects latent heat before delegation."""
    from particula.dynamics import MassCondensation

    runnable = object.__new__(MassCondensation)
    calls = 0

    def execute(*args: object, **kwargs: object) -> Aerosol:
        """Fail if rejected semantic state reaches the runnable."""
        nonlocal calls
        del args, kwargs
        calls += 1
        raise AssertionError("latent heat must be rejected before delegation")

    monkeypatch.setattr(MassCondensation, "execute", execute)
    configuration = CondensationConfiguration(
        CondensationExecutionMode.EQUAL_STEP,
        True,
        CondensationActivityMode.IDEAL,
        CondensationSurfaceMode.STATIC,
    )
    state = CPUCondensationExecutionState(
        CPUCondensationState(
            CondensationExecutionConfig(configuration), _aerosol()
        ),
        1.0,
        1,
        runnable,
    )

    with pytest.raises(
        ValueError,
        match="^isothermal condensation execution requires latent_heat=False.$",
    ):
        CPUCondensationExecutionAdapter().execute(state)

    assert calls == 0


def test_cpu_execution_adapter_propagates_delegate_errors_by_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a runnable error escapes after exactly one selected invocation."""
    from particula.dynamics import MassCondensation

    runnable = object.__new__(MassCondensation)
    error = RuntimeError("delegate failure")
    calls = 0

    def execute(*args: object, **kwargs: object) -> Aerosol:
        """Raise the prepared error after recording the native call."""
        nonlocal calls
        del args, kwargs
        calls += 1
        raise error

    monkeypatch.setattr(MassCondensation, "execute", execute)
    state = CPUCondensationExecutionState(
        CPUCondensationState(
            CondensationExecutionConfig(_configuration()), _aerosol()
        ),
        1.0,
        1,
        runnable,
    )

    with pytest.raises(RuntimeError) as caught:
        CPUCondensationExecutionAdapter().execute(state)

    assert caught.value is error
    assert calls == 1


def test_execution_states_retain_p2_carriers_and_require_exact_types() -> None:
    """Test thermal correction carriers are frozen identity carriers with exact
    boundaries.
    """
    from particula.dynamics import MassCondensation

    p2_state = CPUCondensationState(
        CondensationExecutionConfig(_configuration()), _aerosol()
    )
    state = CPUCondensationExecutionState(
        p2_state, 1.0, 1, object.__new__(MassCondensation)
    )

    assert state.state is p2_state
    assert state != CPUCondensationExecutionState(
        p2_state, 1.0, 1, object.__new__(MassCondensation)
    )
    with pytest.raises(FrozenInstanceError):
        state.time_step = 2.0  # type: ignore[misc]
    with pytest.raises(
        TypeError, match="^state must be an exact CPUCondensationState.$"
    ):
        CPUCondensationExecutionState(
            cast(CPUCondensationState, object()),
            1.0,
            1,
            object.__new__(MassCondensation),
        )
    with pytest.raises(
        TypeError, match="^runnable must be an exact MassCondensation.$"
    ):
        CPUCondensationExecutionState(p2_state, 1.0, 1, object())  # type: ignore[arg-type]


def test_execution_states_reject_p2_and_runnable_subclasses() -> None:
    """Test thermal correction construction excludes inventory finalization and
    runnable subclasses.
    """
    from particula.dynamics import MassCondensation

    class DerivedState(CPUCondensationState):
        """Unsupported inventory finalization CPU state subtype."""

    class DerivedRunnable(MassCondensation):
        """Unsupported runnable subtype."""

    config = CondensationExecutionConfig(_configuration())
    derived_state = DerivedState(config, _aerosol())
    with pytest.raises(
        TypeError, match="^state must be an exact CPUCondensationState.$"
    ):
        CPUCondensationExecutionState(
            derived_state, 1.0, 1, object.__new__(MassCondensation)
        )
    with pytest.raises(
        TypeError, match="^runnable must be an exact MassCondensation.$"
    ):
        CPUCondensationExecutionState(
            CPUCondensationState(config, _aerosol()),
            1.0,
            1,
            object.__new__(DerivedRunnable),
        )


def test_cpu_execution_adapter_rejects_replacement_aerosol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a replacement result is rejected after the sole delegate call."""
    from particula.dynamics import MassCondensation

    runnable = object.__new__(MassCondensation)
    calls = 0

    def execute(*args: object, **kwargs: object) -> Aerosol:
        """Return a replacement aerosol after recording the native call."""
        nonlocal calls
        del args, kwargs
        calls += 1
        return _aerosol()

    monkeypatch.setattr(MassCondensation, "execute", execute)
    state = CPUCondensationExecutionState(
        CPUCondensationState(
            CondensationExecutionConfig(_configuration()), _aerosol()
        ),
        1.0,
        1,
        runnable,
    )

    with pytest.raises(
        ValueError, match="^CPU runnable must return the original aerosol.$"
    ):
        CPUCondensationExecutionAdapter().execute(state)

    assert calls == 1


def test_cpu_execution_adapter_and_state_do_not_import_optional_backend() -> (
    None
):
    """Test concrete CPU dispatch remains independent of optional Warp imports."""
    root = Path(__file__).parents[3]
    environment = os.environ | {
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(root), os.environ.get("PYTHONPATH")))
        )
    }
    script = """
import builtins
import sys

original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "warp" or name.startswith("warp.") or name == "particula.gpu" or name.startswith("particula.gpu."):
        raise AssertionError(f"Unexpected optional backend import: {name}")
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
from particula.aerosol import Aerosol
from particula.dynamics import MassCondensation
from particula.execution import (
    CondensationActivityMode, CondensationConfiguration,
    CondensationExecutionMode, CondensationSurfaceMode,
)
from particula.execution.adapters.condensation import (
    CPUCondensationExecutionAdapter, CPUCondensationExecutionState,
    CPUCondensationState, CondensationExecutionConfig,
)

configuration = CondensationConfiguration(
    CondensationExecutionMode.EQUAL_STEP, False,
    CondensationActivityMode.IDEAL, CondensationSurfaceMode.STATIC,
)
aerosol = object.__new__(Aerosol)
runnable = object.__new__(MassCondensation)
MassCondensation.execute = lambda self, source, time_step, sub_steps: source
state = CPUCondensationExecutionState(
    CPUCondensationState(CondensationExecutionConfig(configuration), aerosol),
    1.0, 1, runnable,
)
assert CPUCondensationExecutionAdapter().execute(state).backend_result.value is aerosol
assert not any(
    name == "warp" or name.startswith("warp.")
    or name == "particula.gpu" or name.startswith("particula.gpu.")
    for name in sys.modules
)
"""
    completed = subprocess.run(  # noqa: S603 -- fixed interpreter and script
        [sys.executable, "-c", script],
        cwd=root,
        capture_output=True,
        check=False,
        env=environment,
        text=True,
    )

    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )


def test_condensation_adapters_register_and_resolve_context_locally() -> None:
    """Test selected concrete adapters remain context-local registration values."""
    configuration = _configuration()
    requirements = get_condensation_requirements(configuration)
    cpu_device = Device(Backend.CPU, "cpu")
    warp_device = Device(Backend.WARP, "cpu")
    context = ExecutionContext(
        CapabilityMatrix(
            frozenset(
                {
                    CapabilityDeclaration(
                        cpu_device, CONDENSATION_PROCESS, requirements
                    ),
                    CapabilityDeclaration(
                        warp_device, CONDENSATION_PROCESS, requirements
                    ),
                }
            )
        )
    )
    cpu_adapter = cast(ExecutionAdapter, CPUCondensationExecutionAdapter())
    warp_adapter = cast(ExecutionAdapter, WarpCondensationExecutionAdapter())
    context.register_adapter(CONDENSATION_PROCESS, Backend.CPU, cpu_adapter)
    context.register_adapter(CONDENSATION_PROCESS, Backend.WARP, warp_adapter)

    assert (
        context.resolve(
            ExecutionRequest(
                Backend.CPU,
                cpu_device,
                CONDENSATION_PROCESS,
                requirements,
            )
        )
        is cpu_adapter
    )
    assert (
        context.resolve(
            ExecutionRequest(
                Backend.WARP,
                warp_device,
                CONDENSATION_PROCESS,
                requirements,
            )
        )
        is warp_adapter
    )


@pytest.mark.parametrize(
    "time_step", [True, -1.0, float("inf"), float("nan"), object()]
)
def test_cpu_execution_adapter_rejects_controls_before_delegate(
    time_step: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test invalid CPU time controls cannot reach the selected runnable."""
    from particula.dynamics import MassCondensation

    calls = 0

    def execute(*args: object, **kwargs: object) -> Aerosol:
        """Record any unexpected rejected preflight delegation."""
        nonlocal calls
        del args, kwargs
        calls += 1
        raise AssertionError("invalid controls must not reach the runnable")

    monkeypatch.setattr(MassCondensation, "execute", execute)
    state = CPUCondensationExecutionState(
        CPUCondensationState(
            CondensationExecutionConfig(_configuration()), _aerosol()
        ),
        time_step,
        1,
        object.__new__(MassCondensation),
    )

    with pytest.raises((TypeError, ValueError)):
        CPUCondensationExecutionAdapter().execute(state)

    assert calls == 0


def test_cpu_execution_adapter_rejects_unrelated_state() -> None:
    """Test CPU dispatch rejects an unselected execution-state carrier."""
    with pytest.raises(
        TypeError, match="^state must be a CPUCondensationExecutionState.$"
    ):
        CPUCondensationExecutionAdapter().execute(cast(Any, object()))


@pytest.mark.warp
def test_warp_execution_adapter_lazily_dispatches_native_tuple_by_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test selected Warp dispatch neither converts nor reconstructs results."""
    import particula.execution.adapters.condensation as condensation

    particles, gas, environment = _warp_state_inputs()
    wp = pytest.importorskip("warp")
    transfer = wp.zeros((1, 2, 1), dtype=wp.float64, device="cpu")
    latent_heat = wp.ones(1, dtype=wp.float64, device="cpu")
    energy_transfer = wp.zeros((1, 1), dtype=wp.float64, device="cpu")
    thermal_work = wp.ones(1, dtype=wp.float64, device="cpu")
    p2_state = condensation.WarpCondensationState(
        CondensationExecutionConfig(_configuration(latent_heat=True)),
        particles,
        gas,
        environment,
        object(),
        mass_transfer=transfer,
        latent_heat=latent_heat,
        energy_transfer=energy_transfer,
        thermal_work=thermal_work,
        species_binding=_one_species_binding(particles, gas),
    )
    state = WarpCondensationExecutionState(p2_state, 1.0)
    expected = (particles, transfer)
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def kernel(*args: object, **kwargs: object) -> tuple[object, object]:
        """Record the direct native call without launching Warp work."""
        calls.append((args, kwargs))
        return expected

    monkeypatch.setattr(
        condensation, "_get_condensation_step_gpu", lambda: kernel
    )
    from particula.gpu import conversion

    def fail_boundary_work(*args: object, **kwargs: object) -> None:
        """Fail if dispatch crosses the explicit caller-owned boundary."""
        del args, kwargs
        raise AssertionError("Warp dispatch must not transfer or synchronize.")

    monkeypatch.setattr(wp, "synchronize", fail_boundary_work)
    monkeypatch.setattr(wp, "copy", fail_boundary_work)
    for name in (
        "to_warp_particle_data",
        "to_warp_gas_data",
        "to_warp_environment_data",
        "from_warp_particle_data",
        "from_warp_gas_data",
        "from_warp_environment_data",
    ):
        monkeypatch.setattr(conversion, name, fail_boundary_work)
    result = WarpCondensationExecutionAdapter().execute(state)

    assert len(calls) == 1
    assert calls[0][0] == (particles, gas, None, None, 1.0)
    assert calls[0][1]["mass_transfer"] is transfer
    assert calls[0][1]["environment"] is environment
    assert calls[0][1]["thermodynamics"] is p2_state.thermodynamics
    assert calls[0][1]["species_binding"] is p2_state.species_binding
    assert calls[0][1]["activity_surface"] is p2_state.activity_surface
    assert calls[0][1]["scratch_buffers"] is p2_state.scratch_buffers
    assert calls[0][1]["thermal_work"] is p2_state.thermal_work
    assert calls[0][1]["latent_heat"] is latent_heat
    assert calls[0][1]["energy_transfer"] is energy_transfer
    assert result.state is state
    assert result.backend_result is not None
    assert result.backend_result.value is expected
    assert result.metadata == ()
    assert result.mutation.scopes == frozenset({MutationScope.STATE})


@pytest.mark.warp
@pytest.mark.parametrize(
    ("activity_mode", "surface_mode", "expected_activity", "expected_surface"),
    (
        (CondensationActivityMode.KAPPA, CondensationSurfaceMode.STATIC, 1, 0),
        (
            CondensationActivityMode.IDEAL,
            CondensationSurfaceMode.COMPOSITION_WEIGHTED,
            0,
            1,
        ),
    ),
)
def test_warp_execution_dispatches_supported_profile_sidecars(
    activity_mode: CondensationActivityMode,
    surface_mode: CondensationSurfaceMode,
    expected_activity: int,
    expected_surface: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test selected activity and surface profiles require matching sidecars."""
    import particula.execution.adapters.condensation as condensation

    wp = pytest.importorskip("warp")
    particles, gas, environment = _warp_state_inputs()

    class Sidecar:
        """Minimal profile-compatible activity/surface sidecar."""

        activity_mode: int
        surface_tension_mode: int
        kappas: Any
        molar_mass_reference: Any

    sidecar = Sidecar()
    sidecar.activity_mode = expected_activity
    sidecar.surface_tension_mode = expected_surface
    sidecar.kappas = wp.zeros(1, dtype=wp.float64, device="cpu")
    sidecar.molar_mass_reference = wp.ones(1, dtype=wp.float64, device="cpu")

    state = WarpCondensationExecutionState(
        condensation.WarpCondensationState(
            CondensationExecutionConfig(
                _configuration(
                    activity_mode=activity_mode,
                    surface_mode=surface_mode,
                )
            ),
            particles,
            gas,
            environment,
            object(),
            activity_surface=sidecar,
            species_binding=_one_species_binding(particles, gas),
        ),
        1.0,
    )
    calls = 0

    def kernel(*args: object, **kwargs: object) -> tuple[object, object]:
        """Record selected-profile dispatch without launching native work."""
        nonlocal calls
        del args, kwargs
        calls += 1
        return particles, object()

    monkeypatch.setattr(
        condensation, "_get_condensation_step_gpu", lambda: kernel
    )
    WarpCondensationExecutionAdapter().execute(state)

    assert calls == 1


@pytest.mark.warp
def test_warp_execution_rejects_required_profile_sidecar_before_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test required profile sidecars reject before native resolution."""
    import particula.execution.adapters.condensation as condensation

    particles, gas, environment = _warp_state_inputs()
    state = WarpCondensationExecutionState(
        condensation.WarpCondensationState(
            CondensationExecutionConfig(
                _configuration(activity_mode=CondensationActivityMode.KAPPA)
            ),
            particles,
            gas,
            environment,
            object(),
            species_binding=_one_species_binding(particles, gas),
        ),
        1.0,
    )
    resolutions = 0

    def resolve() -> object:
        """Record unexpected native resolution."""
        nonlocal resolutions
        resolutions += 1
        return object()

    monkeypatch.setattr(condensation, "_get_condensation_step_gpu", resolve)
    with pytest.raises(
        ValueError,
        match="^activity_surface is required by the selected profile.$",
    ):
        WarpCondensationExecutionAdapter().execute(state)

    assert resolutions == 0


@pytest.mark.warp
def test_warp_execution_state_is_frozen_identity_carrier() -> None:
    """Test the thermal correction Warp state retains the inventory finalization
    carrier without rebinding.
    """
    import particula.execution.adapters.condensation as condensation

    particles, gas, environment = _warp_state_inputs()
    p2_state = condensation.WarpCondensationState(
        CondensationExecutionConfig(_configuration()),
        particles,
        gas,
        environment,
        object(),
        species_binding=_one_species_binding(particles, gas),
    )
    state = WarpCondensationExecutionState(p2_state, 1.0)

    assert state.state is p2_state
    assert state.backend_payload == (particles, gas, environment)
    assert state != WarpCondensationExecutionState(p2_state, 1.0)
    with pytest.raises(FrozenInstanceError):
        state.time_step = 2.0  # type: ignore[misc]
    with pytest.raises(
        TypeError, match="^state must be an exact WarpCondensationState.$"
    ):
        WarpCondensationExecutionState(object(), 1.0)  # type: ignore[arg-type]


@pytest.mark.warp
def test_warp_execution_propagates_direct_energy_error_without_latent_heat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test missing latent heat reaches the direct kernel unchanged."""
    import particula.execution.adapters.condensation as condensation
    from particula.gpu.kernels import condensation_step_gpu

    wp = pytest.importorskip("warp")
    energy_transfer = wp.zeros((1, 2), dtype=wp.float64, device="cpu")
    thermal_work = wp.ones(1, dtype=wp.float64, device="cpu")
    state, mass_transfer, particles, gas = _real_warp_condensation_state(
        energy_transfer=energy_transfer,
        thermal_work=thermal_work,
    )
    resources = (
        *_primary_warp_resources(particles, gas, state.state.environment),
        mass_transfer,
        energy_transfer,
        thermal_work,
    )
    snapshot = _snapshot_warp_resources(*resources)
    resolutions = 0

    def resolve() -> Any:
        """Count lazy resolution while preserving the native entry point."""
        nonlocal resolutions
        resolutions += 1
        return condensation_step_gpu

    monkeypatch.setattr(condensation, "_get_condensation_step_gpu", resolve)
    with pytest.raises(ValueError, match="latent_heat"):
        WarpCondensationExecutionAdapter().execute(state)

    assert resolutions == 1
    _assert_warp_resources_unchanged(snapshot, *resources)


@pytest.mark.warp
@pytest.mark.parametrize("field", ["latent_heat", "heat_transition_factor"])
def test_warp_execution_rejects_invalid_heat_sidecar_before_resolution(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    """Test profile-required latent heat validates before kernel resolution."""
    import particula.execution.adapters.condensation as condensation

    wp = pytest.importorskip("warp")
    particles, gas, environment = _warp_state_inputs()
    latent_heat = wp.ones(
        2 if field == "latent_heat" else 1, dtype=wp.float64, device="cpu"
    )
    energy_transfer = wp.zeros((1, 1), dtype=wp.float64, device="cpu")
    p2_state = condensation.WarpCondensationState(
        CondensationExecutionConfig(_configuration(latent_heat=True)),
        particles,
        gas,
        environment,
        _thermodynamics_config_for_warp_state(gas, wp),
        latent_heat=latent_heat,
        heat_transition_factor=wp.ones(2, dtype=wp.float64, device="cpu")
        if field == "heat_transition_factor"
        else None,
        energy_transfer=energy_transfer,
        species_binding=_one_species_binding(particles, gas),
    )
    resources = (
        *_primary_warp_resources(particles, gas, environment),
        latent_heat,
        energy_transfer,
    )
    snapshot = _snapshot_warp_resources(*resources)
    resolutions = 0

    def resolve() -> Any:
        """Record an unexpected native resolution."""
        nonlocal resolutions
        resolutions += 1
        return object()

    monkeypatch.setattr(condensation, "_get_condensation_step_gpu", resolve)
    with pytest.raises(ValueError, match=field):
        WarpCondensationExecutionAdapter().execute(
            WarpCondensationExecutionState(p2_state, 1.0)
        )

    assert resolutions == 0
    _assert_warp_resources_unchanged(snapshot, *resources)


@pytest.mark.warp
def test_warp_execution_reaches_direct_deferred_work_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test malformed deferred work reaches the real direct-kernel validator."""
    import particula.execution.adapters.condensation as condensation
    from particula.dynamics.condensation.species_mapping import (
        CondensationSpeciesMap,
    )
    from particula.gpu.kernels import condensation_step_gpu
    from particula.gpu.species_mapping import prepare_condensation_species_map

    wp = pytest.importorskip("warp")
    particles, gas, environment = _warp_state_inputs()
    particles.distribution_kind = wp.int32(1)
    binding = prepare_condensation_species_map(
        particles,
        gas,
        gas_names=("species_0",),
        species_map=CondensationSpeciesMap(("species_0",), ((0, 0),)),
    )
    latent_heat = wp.ones(1, dtype=wp.float64, device="cpu")
    energy_transfer = wp.zeros((1, 1), dtype=wp.float64, device="cpu")
    thermal_work = wp.ones(2, dtype=wp.float64, device="cpu")
    p2_state = condensation.WarpCondensationState(
        CondensationExecutionConfig(_configuration(latent_heat=True)),
        particles,
        gas,
        environment,
        _thermodynamics_config_for_warp_state(gas, wp),
        latent_heat=latent_heat,
        energy_transfer=energy_transfer,
        thermal_work=thermal_work,
        species_binding=binding,
    )
    resources = (
        *_primary_warp_resources(particles, gas, environment),
        latent_heat,
        energy_transfer,
        thermal_work,
    )
    snapshot = _snapshot_warp_resources(*resources)
    resolutions = 0

    def resolve() -> Any:
        """Count resolution while preserving the real direct entry point."""
        nonlocal resolutions
        resolutions += 1
        return condensation_step_gpu

    monkeypatch.setattr(condensation, "_get_condensation_step_gpu", resolve)
    with pytest.raises(ValueError, match="thermal_work"):
        WarpCondensationExecutionAdapter().execute(
            WarpCondensationExecutionState(p2_state, 1.0)
        )

    assert resolutions == 1
    _assert_warp_resources_unchanged(snapshot, *resources)


@pytest.mark.warp
@pytest.mark.parametrize("independent", [False, True])
def test_warp_execution_omitted_and_zero_latent_heat_are_isothermal(
    independent,
) -> None:
    """Test omitted and all-zero latent heat retain the isothermal result."""
    wp = pytest.importorskip("warp")
    omitted_state, omitted_transfer, omitted_particles, omitted_gas = (
        _real_warp_condensation_state(
            heat_transition_factor=wp.full(
                2, 0.4, dtype=wp.float64, device="cpu"
            )
            if independent
            else None
        )
    )
    zero_heat = wp.zeros(2, dtype=wp.float64, device="cpu")
    zero_state, zero_transfer, zero_particles, zero_gas = (
        _real_warp_condensation_state(latent_heat=zero_heat)
    )

    WarpCondensationExecutionAdapter().execute(omitted_state)
    WarpCondensationExecutionAdapter().execute(zero_state)
    wp.synchronize()

    np.testing.assert_allclose(
        zero_particles.masses.numpy(),
        omitted_particles.masses.numpy(),
        rtol=1.0e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        zero_gas.concentration.numpy(),
        omitted_gas.concentration.numpy(),
        rtol=1.0e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        zero_transfer.numpy(),
        omitted_transfer.numpy(),
        rtol=1.0e-12,
        atol=0.0,
    )


@pytest.mark.warp
def test_warp_execution_records_energy_without_mutating_thermal_work() -> None:
    """Test native energy accounting retains caller-owned deferred work."""
    wp = pytest.importorskip("warp")
    latent_heat = wp.array([2.0e5, 3.0e5], dtype=wp.float64, device="cpu")
    energy_transfer = wp.zeros((1, 2), dtype=wp.float64, device="cpu")
    thermal_work = wp.array([7.0, 11.0], dtype=wp.float64, device="cpu")
    initial_thermal_work = np.array(thermal_work.numpy(), copy=True)
    state, mass_transfer, particles, _ = _real_warp_condensation_state(
        latent_heat=latent_heat,
        energy_transfer=energy_transfer,
        thermal_work=thermal_work,
    )

    result = WarpCondensationExecutionAdapter().execute(state)
    wp.synchronize()

    assert result.backend_result is not None
    native_value = cast(tuple[Any, Any], result.backend_result.value)
    assert len(native_value) == 2
    assert native_value[0] is particles
    assert native_value[1] is mass_transfer
    assert energy_transfer is state.state.energy_transfer
    assert thermal_work is state.state.thermal_work
    np.testing.assert_array_equal(thermal_work.numpy(), initial_thermal_work)
    assert np.any(mass_transfer.numpy() != 0.0)
    np.testing.assert_allclose(
        energy_transfer.numpy(),
        np.sum(
            mass_transfer.numpy() * particles.population.numpy()[:, :, None],
            axis=1,
        )
        * particles.volume.numpy()[:, None]
        * latent_heat.numpy()[None, :],
        rtol=1.0e-12,
        atol=1.0e-30,
    )


@pytest.mark.warp
def test_warp_execution_propagates_native_exception_without_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a direct-kernel error escapes by identity after its one call."""
    import particula.execution.adapters.condensation as condensation

    particles, gas, environment = _warp_state_inputs()
    p2_state = condensation.WarpCondensationState(
        CondensationExecutionConfig(_configuration()),
        particles,
        gas,
        environment,
        object(),
        species_binding=_one_species_binding(particles, gas),
    )
    error = RuntimeError("native failure")
    calls = 0

    def fail(*args: object, **kwargs: object) -> object:
        """Raise the prepared native error after recording the call."""
        nonlocal calls
        del args, kwargs
        calls += 1
        raise error

    monkeypatch.setattr(
        condensation, "_get_condensation_step_gpu", lambda: fail
    )
    with pytest.raises(RuntimeError) as caught:
        WarpCondensationExecutionAdapter().execute(
            WarpCondensationExecutionState(p2_state, 1.0)
        )

    assert caught.value is error
    assert calls == 1


@pytest.mark.warp
@pytest.mark.parametrize(
    "time_step", [True, -1.0, float("inf"), float("nan"), object()]
)
def test_warp_execution_rejects_invalid_controls_before_kernel_resolution(
    time_step: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test invalid Warp controls do not resolve or call the direct kernel."""
    import particula.execution.adapters.condensation as condensation

    particles, gas, environment = _warp_state_inputs()
    p2_state = condensation.WarpCondensationState(
        CondensationExecutionConfig(_configuration()),
        particles,
        gas,
        environment,
        object(),
        species_binding=_one_species_binding(particles, gas),
    )
    resources = _primary_warp_resources(particles, gas, environment)
    snapshot = _snapshot_warp_resources(*resources)
    resolutions = 0

    def resolve() -> object:
        """Record an unexpected lazy-kernel resolution."""
        nonlocal resolutions
        resolutions += 1
        return object()

    monkeypatch.setattr(condensation, "_get_condensation_step_gpu", resolve)

    with pytest.raises((TypeError, ValueError)):
        WarpCondensationExecutionAdapter().execute(
            WarpCondensationExecutionState(p2_state, time_step)
        )

    assert resolutions == 0
    _assert_warp_resources_unchanged(snapshot, *resources)


@pytest.mark.warp
def test_warp_execution_rejects_unselected_state_and_profile_before_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test state and profile preflight precede the optional kernel import."""
    import particula.execution.adapters.condensation as condensation

    resolutions = 0

    def resolve() -> object:
        """Record an unexpected lazy-kernel resolution."""
        nonlocal resolutions
        resolutions += 1
        return object()

    monkeypatch.setattr(condensation, "_get_condensation_step_gpu", resolve)
    with pytest.raises(
        TypeError, match="^state must be a WarpCondensationExecutionState.$"
    ):
        WarpCondensationExecutionAdapter().execute(cast(Any, object()))

    particles, gas, environment = _warp_state_inputs()
    resources = _primary_warp_resources(particles, gas, environment)
    snapshot = _snapshot_warp_resources(*resources)
    unsupported = CondensationConfiguration(
        CondensationExecutionMode.EQUAL_STEP,
        False,
        CondensationActivityMode.NONREPRESENTABLE,
        CondensationSurfaceMode.STATIC,
    )
    state = WarpCondensationExecutionState(
        condensation.WarpCondensationState(
            CondensationExecutionConfig(unsupported),
            particles,
            gas,
            environment,
            object(),
            species_binding=_one_species_binding(particles, gas),
        ),
        1.0,
    )
    with pytest.raises(
        ValueError, match="^Unsupported capability declaration:"
    ):
        WarpCondensationExecutionAdapter().execute(state)

    assert resolutions == 0
    _assert_warp_resources_unchanged(snapshot, *resources)


@pytest.mark.warp
@pytest.mark.parametrize(
    ("execution_mode", "activity_mode", "surface_mode", "latent_enabled"),
    (
        (
            CondensationExecutionMode.STAGGERED,
            CondensationActivityMode.IDEAL,
            CondensationSurfaceMode.STATIC,
            True,
        ),
        (
            CondensationExecutionMode.EQUAL_STEP,
            CondensationActivityMode.NONREPRESENTABLE,
            CondensationSurfaceMode.STATIC,
            False,
        ),
        (
            CondensationExecutionMode.EQUAL_STEP,
            CondensationActivityMode.IDEAL,
            CondensationSurfaceMode.NONREPRESENTABLE,
            False,
        ),
        (
            CondensationExecutionMode.EQUAL_STEP,
            CondensationActivityMode.NONREPRESENTABLE,
            CondensationSurfaceMode.NONREPRESENTABLE,
            False,
        ),
    ),
)
def test_warp_execution_rejects_unsupported_profiles_before_resolution(
    execution_mode: CondensationExecutionMode,
    activity_mode: CondensationActivityMode,
    surface_mode: CondensationSurfaceMode,
    latent_enabled: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test unsupported semantic profiles preserve all caller resources."""
    import particula.execution.adapters.condensation as condensation

    wp = pytest.importorskip("warp")
    particles, gas, environment = _warp_state_inputs()
    mass_transfer = wp.zeros((1, 2, 1), dtype=wp.float64, device="cpu")
    energy_transfer = wp.zeros((1, 1), dtype=wp.float64, device="cpu")
    latent_heat = wp.ones(1, dtype=wp.float64, device="cpu")
    thermal_work = wp.ones(1, dtype=wp.float64, device="cpu")
    state = WarpCondensationExecutionState(
        condensation.WarpCondensationState(
            CondensationExecutionConfig(
                _configuration(
                    latent_heat=latent_enabled,
                    execution_mode=execution_mode,
                    activity_mode=activity_mode,
                    surface_mode=surface_mode,
                )
            ),
            particles,
            gas,
            environment,
            object(),
            mass_transfer=mass_transfer,
            latent_heat=latent_heat,
            energy_transfer=energy_transfer,
            thermal_work=thermal_work,
            species_binding=_one_species_binding(particles, gas),
        ),
        1.0,
    )
    resources = (
        *_primary_warp_resources(particles, gas, environment),
        mass_transfer,
        energy_transfer,
        latent_heat,
        thermal_work,
    )
    snapshot = _snapshot_warp_resources(*resources)
    resolutions = 0

    def resolve() -> object:
        """Record an unexpected direct-kernel resolution."""
        nonlocal resolutions
        resolutions += 1
        raise AssertionError("unsupported profiles must not resolve kernels")

    monkeypatch.setattr(condensation, "_get_condensation_step_gpu", resolve)
    with pytest.raises(
        ValueError, match="^Unsupported capability declaration:"
    ):
        WarpCondensationExecutionAdapter().execute(state)

    assert resolutions == 0
    _assert_warp_resources_unchanged(snapshot, *resources)


@pytest.mark.warp
def test_get_condensation_step_gpu_prepares_then_enqueues_direct_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test the lazy resolver composes prepared direct-kernel phases."""
    import particula.gpu.kernels.condensation as kernel_module
    from particula.execution.adapters.condensation import (
        _get_condensation_step_gpu,
    )

    prepared = object()
    expected = (object(), object())
    calls: list[tuple[str, tuple[object, ...], dict[str, object] | None]] = []

    def prepare(*args: object, **kwargs: object) -> object:
        """Record preparation and return its opaque prepared call."""
        calls.append(("prepare", args, kwargs))
        return prepared

    def enqueue(value: object) -> tuple[object, object]:
        """Record enqueue of the exact prepared call."""
        calls.append(("enqueue", (value,), None))
        return expected

    monkeypatch.setattr(
        kernel_module, "_prepare_condensation_step_gpu", prepare
    )
    monkeypatch.setattr(
        kernel_module, "_enqueue_prepared_condensation_call", enqueue
    )

    resolved = _get_condensation_step_gpu()
    assert resolved("particles", time_step=1.0) is expected
    assert calls == [
        ("prepare", ("particles",), {"time_step": 1.0}),
        ("enqueue", (prepared,), None),
    ]


@pytest.mark.warp
@pytest.mark.parametrize(
    "kind, message",
    [(0, "explicit population metadata"), (1, "requires species_binding")],
)
def test_warp_condensation_requires_explicit_population_and_binding(
    kind, message, monkeypatch
):
    """Unsupported admission performs no device work or caller mutation."""
    wp = pytest.importorskip("warp")
    particles, gas, environment = _warp_state_inputs()
    particles.distribution_kind = kind
    resources = _primary_warp_resources(particles, gas, environment)
    snapshot = _snapshot_warp_resources(*resources)

    def forbidden(*args, **kwargs):
        raise AssertionError("device work during rejected carrier construction")

    with monkeypatch.context() as patch:
        for name in ("zeros", "full", "copy", "launch", "synchronize"):
            patch.setattr(wp, name, forbidden)
        with pytest.raises(ValueError, match=message):
            WarpCondensationState(
                CondensationExecutionConfig(_configuration()),
                particles,
                gas,
                environment,
                object(),
            )
    _assert_warp_resources_unchanged(snapshot, *resources)
