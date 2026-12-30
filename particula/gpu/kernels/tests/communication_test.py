"""Tests for the concrete direct-Warp volume-evolution primitive."""

from __future__ import annotations

import inspect
import sys
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import numpy.testing as npt
import pytest

pytestmark = [pytest.mark.warp, pytest.mark.gpu_parity]


def _warp():
    """Import Warp at runtime so collection remains optional."""
    return pytest.importorskip("warp")


class _ResolvedParticleState(SimpleNamespace):
    """Explicit counts with array-only instance fields for snapshot checks."""

    distribution_kind = 3


def _containers(
    volumes: np.ndarray,
    particle_concentration: np.ndarray,
    gas_concentration: np.ndarray,
    device: str = "cpu",
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build explicit count and gas-density fixtures with nonaliasing storage."""
    wp = _warp()
    boxes, particles_count = particle_concentration.shape
    species = 2
    gas_species = gas_concentration.shape[1]
    particles = _ResolvedParticleState(
        masses=wp.array(
            np.full((boxes, particles_count, species), 2.0, dtype=np.float64),
            dtype=wp.float64,
            device=device,
        ),
        population=wp.array(
            particle_concentration, dtype=wp.float64, device=device
        ),
        charge=wp.array(
            np.arange(boxes * particles_count, dtype=np.float64).reshape(
                boxes, particles_count
            ),
            dtype=wp.float64,
            device=device,
        ),
        density=wp.full(species, 1000.0, dtype=wp.float64, device=device),
        volume=wp.array(volumes, dtype=wp.float64, device=device),
    )
    gas = SimpleNamespace(
        molar_mass=wp.full(gas_species, 0.1, dtype=wp.float64, device=device),
        concentration=wp.array(
            gas_concentration, dtype=wp.float64, device=device
        ),
        vapor_pressure=wp.full(
            (boxes, gas_species), 10.0, dtype=wp.float64, device=device
        ),
        partitioning=wp.ones(
            (boxes, gas_species), dtype=wp.int32, device=device
        ),
    )
    return particles, gas


@pytest.mark.parametrize(
    ("old_volumes", "final_volumes"),
    [
        (np.array([1.0]), np.array([2.0])),
        (np.array([2.0, 4.0]), np.array([1.0, 8.0])),
    ],
)
def test_volume_evolution_matches_independent_oracle(
    old_volumes: np.ndarray, final_volumes: np.ndarray
) -> None:
    """Preserve counts and scale gas density by the NumPy volume ratio."""
    wp = _warp()
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particle = np.array([[0.0, 3.0], [5.0, 7.0]], dtype=np.float64)[
        : len(old_volumes)
    ]
    gas_values = np.array(
        [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]], dtype=np.float64
    )[: len(old_volumes)]
    particles, gas = _containers(old_volumes, particle, gas_values)
    final = wp.array(final_volumes, dtype=wp.float64, device="cpu")
    protected = (
        particles.masses,
        particles.population,
        particles.charge,
        particles.density,
        particles.volume,
        gas.molar_mass,
        gas.concentration,
        gas.vapor_pressure,
        gas.partitioning,
    )
    initial_masses = particles.masses.numpy().copy()
    initial_charge = particles.charge.numpy().copy()
    initial_particle = particle.copy()
    initial_gas = gas_values.copy()

    returned_particles, returned_gas = volume_evolution_step_gpu(
        particles, gas, final
    )

    factor = old_volumes / final_volumes
    assert returned_particles is particles
    assert returned_gas is gas
    assert particles.population is not None and gas.concentration is not None
    npt.assert_allclose(
        particles.population.numpy(),
        initial_particle,
        rtol=1e-12,
        atol=0.0,
    )
    npt.assert_allclose(
        gas.concentration.numpy(),
        initial_gas * factor[:, None],
        rtol=1e-12,
        atol=0.0,
    )
    npt.assert_allclose(
        particles.volume.numpy(), final_volumes, rtol=0.0, atol=0.0
    )
    npt.assert_allclose(
        particles.population.numpy(),
        initial_particle,
        rtol=1e-12,
        atol=1e-30,
    )
    npt.assert_allclose(
        gas.concentration.numpy() * particles.volume.numpy()[:, None],
        initial_gas * old_volumes[:, None],
        rtol=1e-12,
        atol=1e-30,
    )
    npt.assert_allclose(
        (particles.population.numpy()[..., None] * initial_masses),
        initial_particle[..., None] * initial_masses,
        rtol=1e-12,
        atol=1e-30,
    )
    npt.assert_allclose(
        particles.population.numpy() * initial_charge,
        initial_particle * initial_charge,
        rtol=1e-12,
        atol=1e-30,
    )
    for before, after in zip(
        protected,
        (
            particles.masses,
            particles.population,
            particles.charge,
            particles.density,
            particles.volume,
            gas.molar_mass,
            gas.concentration,
            gas.vapor_pressure,
            gas.partitioning,
        ),
        strict=True,
    ):
        assert after is before
    npt.assert_array_equal(final.numpy(), final_volumes)


def test_zero_boxes_are_a_write_free_no_op() -> None:
    """Accept canonical empty box schemas without launching an apply writer."""
    wp = _warp()
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particles, gas = _containers(
        np.empty(0, dtype=np.float64),
        np.empty((0, 0), dtype=np.float64),
        np.empty((0, 0), dtype=np.float64),
    )
    final = wp.empty(0, dtype=wp.float64, device="cpu")
    fields = tuple(vars(particles).values()) + tuple(vars(gas).values())

    returned_particles, returned_gas = volume_evolution_step_gpu(
        particles, gas, final
    )

    assert returned_particles is particles
    assert returned_gas is gas
    assert tuple(vars(particles).values()) + tuple(vars(gas).values()) == fields
    assert final.shape == (0,)


def test_prepared_resident_equal_volumes_preserve_fields_and_statuses() -> None:
    """The private resident volume seam leaves equal-volume barriers untouched."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        _enqueue_prepared_resident_volume_evolution,
    )

    particles, gas = _containers(
        np.array([2.0]),
        np.array([[3.0, 5.0]]),
        np.array([[7.0, 11.0]], dtype=np.float64),
    )
    final = wp.array([2.0], dtype=wp.float64, device="cpu")
    invalid = wp.array([1], dtype=wp.int32, device="cpu")
    changed = wp.array([1], dtype=wp.int32, device="cpu")
    before = (
        particles.volume.numpy().copy(),
        particles.population.numpy().copy(),
        gas.concentration.numpy().copy(),
        invalid.numpy().copy(),
        changed.numpy().copy(),
    )

    _enqueue_prepared_resident_volume_evolution(
        particles.volume,
        particles.population,
        gas.concentration,
        1,
        final,
        invalid,
        changed,
        particles.volume.device,
    )

    for actual, expected in zip(
        (
            particles.volume.numpy(),
            particles.population.numpy(),
            gas.concentration.numpy(),
            invalid.numpy(),
            changed.numpy(),
        ),
        before,
        strict=True,
    ):
        npt.assert_array_equal(actual, expected)


def test_prepared_resident_changed_volumes_preserve_inventory() -> None:
    """The resident volume seam preserves counts and scales gas density."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        _enqueue_prepared_resident_volume_evolution,
    )

    particles, gas = _containers(
        np.array([2.0]),
        np.array([[3.0, 5.0]]),
        np.array([[7.0, 11.0]], dtype=np.float64),
    )
    final = wp.array([4.0], dtype=wp.float64, device="cpu")
    invalid = wp.array([1], dtype=wp.int32, device="cpu")
    changed = wp.array([0], dtype=wp.int32, device="cpu")

    _enqueue_prepared_resident_volume_evolution(
        particles.volume,
        particles.population,
        gas.concentration,
        1,
        final,
        invalid,
        changed,
        particles.volume.device,
    )

    npt.assert_allclose(particles.volume.numpy(), [4.0], rtol=0.0, atol=0.0)
    npt.assert_allclose(
        particles.population.numpy(), [[3.0, 5.0]], rtol=1e-12, atol=0.0
    )
    npt.assert_allclose(
        gas.concentration.numpy(), [[3.5, 5.5]], rtol=1e-12, atol=0.0
    )
    npt.assert_array_equal(invalid.numpy(), [0])
    npt.assert_array_equal(changed.numpy(), [1])


def test_unchanged_volumes_are_write_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep equal-volume calls write-free while preserving state."""
    wp = _warp()
    from particula.gpu.kernels import communication

    particles, gas = _containers(
        np.array([2.0]), np.array([[3.0, 0.0]]), np.array([[4.0]])
    )
    final = wp.array([2.0], dtype=wp.float64, device="cpu")
    launches = []
    original_launch = communication.wp.launch

    def record_launch(kernel, *args, **kwargs):
        launches.append(kernel)
        return original_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(communication.wp, "launch", record_launch)
    before = (
        particles.volume.numpy().copy(),
        particles.population.numpy().copy(),
        gas.concentration.numpy().copy(),
    )
    communication.volume_evolution_step_gpu(particles, gas, final)
    npt.assert_array_equal(particles.volume.numpy(), before[0])
    npt.assert_array_equal(particles.population.numpy(), before[1])
    npt.assert_array_equal(gas.concentration.numpy(), before[2])


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_invalid_final_volumes_gate_writers_without_mutation(
    bad: float,
) -> None:
    """Invalid device domains suppress writers without a host status readback."""
    wp = _warp()
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.array([[2.0, 3.0]]), np.array([[4.0]])
    )
    final = wp.array([bad], dtype=wp.float64, device="cpu")
    before = (
        particles.volume.numpy().copy(),
        particles.population.numpy().copy(),
        gas.concentration.numpy().copy(),
    )
    volume_evolution_step_gpu(particles, gas, final)
    npt.assert_array_equal(particles.volume.numpy(), before[0])
    npt.assert_array_equal(particles.population.numpy(), before[1])
    npt.assert_array_equal(gas.concentration.numpy(), before[2])


def test_final_volume_alias_rejects_before_mutation() -> None:
    """Reject final-volume storage that aliases a mutable primary field."""
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.array([[2.0, 3.0]]), np.array([[4.0]])
    )
    with pytest.raises(ValueError, match="alias"):
        volume_evolution_step_gpu(particles, gas, particles.volume)


@pytest.mark.parametrize(
    ("old_volume", "final_volume", "concentration"),
    [
        (0.0, 1.0, 2.0),
        (1.0, 1.0, -2.0),
        (1.0, 1.0, np.nan),
        (
            np.nextafter(0.0, 1.0),
            np.finfo(np.float64).max,
            2.0,
        ),
        (1.0, np.finfo(np.float64).max, np.nextafter(0.0, 1.0)),
        (2.0, 1.0, np.finfo(np.float64).max),
    ],
)
def test_invalid_preflight_preserves_all_mutable_state(
    old_volume: float,
    final_volume: float,
    concentration: float,
) -> None:
    """Invalid device values leave mutable containers unchanged."""
    wp = _warp()
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particles, gas = _containers(
        np.array([old_volume]),
        np.array([[concentration, 3.0]]),
        np.array([[concentration]]),
    )
    final = wp.array([final_volume], dtype=wp.float64, device="cpu")
    before = (
        particles.volume.numpy().copy(),
        particles.population.numpy().copy(),
        gas.concentration.numpy().copy(),
    )

    volume_evolution_step_gpu(particles, gas, final)

    npt.assert_array_equal(particles.volume.numpy(), before[0])
    npt.assert_array_equal(particles.population.numpy(), before[1])
    npt.assert_array_equal(gas.concentration.numpy(), before[2])


def test_factor_first_scaling_accepts_representable_result() -> None:
    """Avoid an overflowing concentration-times-volume intermediate."""
    wp = _warp()
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    largest = np.finfo(np.float64).max
    particles, gas = _containers(
        np.array([largest]), np.array([[2.0, 3.0]]), np.array([[4.0]])
    )
    final = wp.array([largest], dtype=wp.float64, device="cpu")

    volume_evolution_step_gpu(particles, gas, final)

    npt.assert_array_equal(particles.population.numpy(), [[2.0, 3.0]])
    npt.assert_array_equal(gas.concentration.numpy(), [[4.0]])


def test_direct_path_has_no_host_status_readback_or_synchronization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep validation and writer gating resident on the active device."""
    wp = _warp()
    from particula.gpu.kernels import communication

    particles, gas = _containers(
        np.array([1.0]), np.array([[2.0, 3.0]]), np.array([[4.0]])
    )
    final = wp.array([2.0], dtype=wp.float64, device="cpu")

    def reject_synchronization(*_args, **_kwargs):
        raise AssertionError("direct path must not synchronize")

    monkeypatch.setattr(communication.wp, "synchronize", reject_synchronization)
    communication.volume_evolution_step_gpu(particles, gas, final)

    source = inspect.getsource(communication.volume_evolution_step_gpu)
    helpers = inspect.getsource(communication._scan_1d) + inspect.getsource(
        communication._scan_2d
    )
    assert ".numpy(" not in source + helpers
    assert "synchronize(" not in source + helpers


def test_schema_and_missing_field_fail_before_mutation() -> None:
    """Reject malformed final input and incomplete containers deterministically."""
    wp = _warp()
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.array([[2.0, 3.0]]), np.array([[4.0]])
    )
    with pytest.raises(ValueError, match="rank"):
        volume_evolution_step_gpu(
            particles,
            gas,
            wp.array([[1.0]], dtype=wp.float64, device="cpu"),
        )
    with pytest.raises(ValueError, match="dtype"):
        volume_evolution_step_gpu(
            particles,
            gas,
            wp.array([1.0], dtype=wp.float32, device="cpu"),
        )
    with pytest.raises(ValueError, match="shape"):
        volume_evolution_step_gpu(
            particles,
            gas,
            wp.array([1.0, 2.0], dtype=wp.float64, device="cpu"),
        )
    with pytest.raises(ValueError, match="particles.masses"):
        volume_evolution_step_gpu(
            SimpleNamespace(distribution_kind=3),
            gas,
            wp.array([1.0], dtype=wp.float64, device="cpu"),
        )


def test_zero_width_particle_and_gas_concentrations_update_volume() -> None:
    """Update volume safely when both mutable concentration dimensions are zero."""
    wp = _warp()
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particles, gas = _containers(
        np.array([2.0]),
        np.empty((1, 0), dtype=np.float64),
        np.empty((1, 0), dtype=np.float64),
    )
    final = wp.array([4.0], dtype=wp.float64, device="cpu")

    returned_particles, returned_gas = volume_evolution_step_gpu(
        particles, gas, final
    )

    assert returned_particles is particles
    assert returned_gas is gas
    assert particles.population.shape == (1, 0)
    assert gas.concentration.shape == (1, 0)
    npt.assert_array_equal(particles.volume.numpy(), np.array([4.0]))


def test_primary_alias_rejects_before_mutation() -> None:
    """Reject primary fields that share storage even when their shapes agree."""
    wp = _warp()
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.array([[2.0, 3.0]]), np.array([[4.0, 5.0]])
    )
    gas.concentration = particles.population
    final = wp.array([2.0], dtype=wp.float64, device="cpu")
    before = particles.population.numpy().copy()

    with pytest.raises(ValueError, match="alias"):
        volume_evolution_step_gpu(particles, gas, final)

    npt.assert_array_equal(particles.population.numpy(), before)


@pytest.mark.cuda
def test_cuda_volume_evolution_when_available() -> None:
    """Exercise the same direct mutation contract on optional CUDA hardware."""
    wp = _warp()
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particles, gas = _containers(
        np.array([2.0]),
        np.array([[3.0, 0.0]]),
        np.array([[4.0, 8.0]]),
        device="cuda:0",
    )
    final = wp.array([4.0], dtype=wp.float64, device="cuda:0")

    volume_evolution_step_gpu(particles, gas, final)

    npt.assert_allclose(
        particles.population.numpy(), np.array([[3.0, 0.0]]), rtol=1e-12
    )
    npt.assert_allclose(
        gas.concentration.numpy(), np.array([[2.0, 4.0]]), rtol=1e-12
    )


def test_private_schema_helpers_reject_non_warp_and_invalid_storage() -> None:
    """Validate private schema helpers' malformed-array and backing branches."""
    wp = _warp()
    from particula.gpu.kernels import communication

    with pytest.raises(ValueError, match="Warp array"):
        communication._validate_array(object(), "value", wp.float64, 1)

    malformed = SimpleNamespace(
        dtype=wp.float64,
        shape=(1,),
        strides=(4,),
        ptr=1,
        capacity=8,
    )
    with pytest.raises(ValueError, match="contiguous"):
        communication._array_range(malformed, "value")

    malformed.strides = (8,)
    malformed.ptr = 0
    with pytest.raises(ValueError, match="valid pointer"):
        communication._array_range(malformed, "value")

    for pointer in (True, False, 1):
        malformed.ptr = pointer
        with pytest.raises(ValueError, match="valid pointer"):
            communication._array_range(malformed, "value")

    malformed.ptr = 8
    malformed.capacity = 0
    with pytest.raises(ValueError, match="capacity"):
        communication._array_range(malformed, "value")

    malformed.capacity = 8
    assert communication._array_range(malformed, "value") == (8, 16)

    malformed.shape = (sys.maxsize, 2)
    malformed.strides = (16, 8)
    malformed.capacity = sys.maxsize
    with pytest.raises(ValueError, match="safe address range"):
        communication._array_range(malformed, "value")


def test_private_schema_helpers_cover_shape_device_and_empty_scan_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject schema mismatches and skip launches for empty one-dimensional data."""
    wp = _warp()
    from particula.gpu.kernels import communication

    values = wp.array([1.0], dtype=wp.float64, device="cpu")
    with pytest.raises(ValueError, match="shape"):
        communication._validate_array(
            values, "value", wp.float64, 1, shape=(2,)
        )
    with pytest.raises(ValueError, match="device"):
        communication._validate_array(
            values, "value", wp.float64, 1, device="different-device"
        )

    launches = []
    monkeypatch.setattr(
        communication.wp,
        "launch",
        lambda *args, **kwargs: launches.append((args, kwargs)),
    )
    communication._scan_1d(
        wp.empty(0, dtype=wp.float64, device="cpu"),
        communication._scan_positive_finite,
        wp.zeros(1, dtype=wp.int32, device="cpu"),
    )
    assert launches == []


def test_gas_box_count_mismatch_rejects_before_mutation() -> None:
    """Reject gas concentration storage with a different number of boxes."""
    wp = _warp()
    from particula.gpu.kernels.communication import volume_evolution_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.array([[2.0, 3.0]]), np.array([[4.0]])
    )
    gas.concentration = wp.array([[4.0], [5.0]], dtype=wp.float64, device="cpu")
    final = wp.array([2.0], dtype=wp.float64, device="cpu")

    with pytest.raises(ValueError, match="shape"):
        volume_evolution_step_gpu(particles, gas, final)


def _gas_configuration(
    source: np.ndarray,
    destination: np.ndarray,
    rates: np.ndarray,
    enabled: np.ndarray | None = None,
):
    """Build the exact map validation declaration used by direct gas-transport
    tests.
    """
    wp = _warp()
    from particula.execution.communication import (
        CommunicationConfiguration,
        CommunicationMap,
        CommunicationMapForm,
        CommunicationTransportMode,
        PrescribedVolumeUpdate,
    )

    return CommunicationConfiguration(
        communication_map=CommunicationMap(
            form=CommunicationMapForm.ARBITRARY_PAIRS,
            transport_mode=CommunicationTransportMode.GAS,
            edge_capacity=len(source),
            source_boxes=wp.array(source, dtype=wp.int32, device="cpu"),
            destination_boxes=wp.array(
                destination, dtype=wp.int32, device="cpu"
            ),
            enabled=wp.array(
                np.ones(len(source), dtype=np.int32)
                if enabled is None
                else enabled,
                dtype=wp.int32,
                device="cpu",
            ),
            rates=wp.array(rates, dtype=wp.float64, device="cpu"),
        ),
        prescribed_volume=PrescribedVolumeUpdate(None),
        resource_shapes=(),
    )


def test_gas_communication_uses_immutable_synchronous_amount_ledger() -> None:
    """Chain transport reads every proposal from pre-step extensive amounts."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([2.0, 4.0, 1.0]),
        np.ones((3, 1), dtype=np.float64),
        np.array([[10.0, 2.0], [3.0, 4.0], [1.0, 8.0]]),
    )
    configuration = _gas_configuration(
        np.array([0, 1], dtype=np.int32),
        np.array([1, 2], dtype=np.int32),
        np.array([0.25, 0.5]),
    )
    amounts = wp.empty((3, 2), dtype=wp.float64, device="cpu")
    deltas = wp.empty((3, 2), dtype=wp.float64, device="cpu")
    outbound = wp.empty((3, 2), dtype=wp.float64, device="cpu")
    before = gas.concentration.numpy().copy()
    volume = particles.volume.numpy().copy()
    expected_amounts = before * volume[:, None]
    expected_deltas = np.array(
        [
            -0.25 * expected_amounts[0],
            0.25 * expected_amounts[0] - 0.5 * expected_amounts[1],
            0.5 * expected_amounts[1],
        ]
    )

    returned = gas_communication_step_gpu(
        particles, gas, configuration, 1.0, amounts, deltas, outbound
    )

    assert returned == (particles, gas)
    npt.assert_allclose(amounts.numpy(), expected_amounts, rtol=1e-12)
    npt.assert_allclose(deltas.numpy(), expected_deltas, rtol=1e-12)
    npt.assert_allclose(
        outbound.numpy(),
        np.array(
            [0.25 * expected_amounts[0], 0.5 * expected_amounts[1], [0.0, 0.0]]
        ),
        rtol=1e-12,
    )
    npt.assert_allclose(
        gas.concentration.numpy(),
        (expected_amounts + expected_deltas) / volume[:, None],
        rtol=1e-12,
    )
    npt.assert_allclose(
        (gas.concentration.numpy() * volume[:, None]).sum(axis=0),
        expected_amounts.sum(axis=0),
        rtol=1e-12,
        atol=1e-30,
    )


@pytest.mark.parametrize(
    "order",
    [np.array([0, 1, 2]), np.array([2, 0, 1])],
)
def test_gas_communication_fan_in_is_edge_order_independent(
    order: np.ndarray,
) -> None:
    """Aggregate reciprocal and fan-in transfers from the initial ledger."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    source = np.array([0, 1, 2], dtype=np.int32)[order]
    destination = np.array([2, 2, 0], dtype=np.int32)[order]
    rates = np.array([0.1, 0.2, 0.25], dtype=np.float64)[order]
    particles, gas = _containers(
        np.array([2.0, 1.0, 4.0]),
        np.ones((3, 1), dtype=np.float64),
        np.array([[3.0, 2.0], [5.0, 1.0], [2.0, 4.0]]),
    )
    work = tuple(
        wp.empty((3, 2), dtype=wp.float64, device="cpu") for _ in range(3)
    )
    initial_amounts = (
        gas.concentration.numpy() * particles.volume.numpy()[:, None]
    )
    expected_deltas = np.zeros_like(initial_amounts)
    expected_outbound = np.zeros_like(initial_amounts)
    for left, right, rate in zip(source, destination, rates, strict=True):
        transfer = initial_amounts[left] * rate
        expected_deltas[left] -= transfer
        expected_deltas[right] += transfer
        expected_outbound[left] += transfer

    gas_communication_step_gpu(
        particles,
        gas,
        _gas_configuration(source, destination, rates),
        1.0,
        *work,
    )

    npt.assert_allclose(work[0].numpy(), initial_amounts, rtol=1e-12)
    npt.assert_allclose(work[1].numpy(), expected_deltas, rtol=1e-12)
    npt.assert_allclose(work[2].numpy(), expected_outbound, rtol=1e-12)
    npt.assert_allclose(
        gas.concentration.numpy(),
        (initial_amounts + expected_deltas) / particles.volume.numpy()[:, None],
        rtol=1e-12,
    )


def test_gas_communication_accounts_for_open_boundary_ledgers() -> None:
    """Record positive source and sink amounts without changing particle state."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        GasCommunicationBuffers,
        gas_communication_step_gpu,
    )

    particles, gas = _containers(
        np.array([2.0, 1.0]), np.ones((2, 1)), np.array([[4.0], [3.0]])
    )
    configuration = _gas_configuration(
        np.array([-1, 0], dtype=np.int32),
        np.array([1, -1], dtype=np.int32),
        np.array([0.5, 0.25]),
    )
    buffers = GasCommunicationBuffers(
        *(wp.empty((2, 1), dtype=wp.float64, device="cpu") for _ in range(5))
    )
    particle_before = particles.population.numpy().copy()
    initial_total = np.sum(
        gas.concentration.numpy() * particles.volume.numpy()[:, None], axis=0
    )

    gas_communication_step_gpu(particles, gas, configuration, 1.0, buffers)

    source_amounts = buffers.source_amounts
    sink_amounts = buffers.sink_amounts
    assert source_amounts is not None
    assert sink_amounts is not None
    npt.assert_allclose(source_amounts.numpy(), np.array([[0.0], [1.5]]))
    npt.assert_allclose(sink_amounts.numpy(), np.array([[2.0], [0.0]]))
    npt.assert_allclose(gas.concentration.numpy(), [[3.0], [4.5]])
    npt.assert_array_equal(particles.population.numpy(), particle_before)
    final_total = np.sum(
        gas.concentration.numpy() * particles.volume.numpy()[:, None], axis=0
    )
    npt.assert_allclose(
        final_total - initial_total,
        source_amounts.numpy().sum(axis=0) - sink_amounts.numpy().sum(axis=0),
        rtol=1e-12,
        atol=1e-30,
    )


def test_gas_communication_zero_time_preserves_all_work_storage() -> None:
    """Keep zero-time gas communication write-free, including ledgers."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([2.0, 1.0]), np.ones((2, 1)), np.array([[4.0], [3.0]])
    )
    configuration = _gas_configuration(
        np.array([-1, 0], dtype=np.int32),
        np.array([1, -1], dtype=np.int32),
        np.array([0.5, 0.25]),
    )
    work = tuple(
        wp.array(np.full((2, 1), value), dtype=wp.float64, device="cpu")
        for value in range(1, 6)
    )
    before = tuple(values.numpy().copy() for values in work)
    gas_before = gas.concentration.numpy().copy()

    returned = gas_communication_step_gpu(
        particles, gas, configuration, 0.0, *work[:3], *work[3:]
    )

    assert returned == (particles, gas)
    npt.assert_array_equal(gas.concentration.numpy(), gas_before)
    for values, expected in zip(work, before, strict=True):
        npt.assert_array_equal(values.numpy(), expected)


def test_gas_communication_all_disabled_map_preserves_work_storage() -> None:
    """Treat a padded all-disabled map as an exact write-free no-op."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([1.0, 2.0]), np.ones((2, 1)), np.array([[4.0], [3.0]])
    )
    configuration = _gas_configuration(
        np.array([0, 1], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
        np.array([0.5, 0.25]),
        enabled=np.array([0, 0], dtype=np.int32),
    )
    work = tuple(
        wp.array(np.full((2, 1), index), dtype=wp.float64, device="cpu")
        for index in range(1, 4)
    )
    before_work = tuple(values.numpy().copy() for values in work)
    before_gas = gas.concentration.numpy().copy()

    returned = gas_communication_step_gpu(
        particles, gas, configuration, 1.0, *work
    )

    assert returned[0] is particles
    assert returned[1] is gas
    npt.assert_array_equal(gas.concentration.numpy(), before_gas)
    for values, expected in zip(work, before_work, strict=True):
        npt.assert_array_equal(values.numpy(), expected)


def test_gas_communication_invalid_open_map_gates_primary_commit() -> None:
    """Reject an open sink without its required accounting ledger on device."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.ones((1, 1)), np.array([[4.0]])
    )
    configuration = _gas_configuration(
        np.array([0], dtype=np.int32),
        np.array([-1], dtype=np.int32),
        np.array([0.5]),
    )
    work = tuple(
        wp.empty((1, 1), dtype=wp.float64, device="cpu") for _ in range(3)
    )
    gas_before = gas.concentration.numpy().copy()

    gas_communication_step_gpu(particles, gas, configuration, 1.0, *work)

    npt.assert_array_equal(gas.concentration.numpy(), gas_before)


def test_gas_communication_aggregate_overdraw_gates_primary_commit() -> None:
    """Reject duplicate edges and overdraw on an otherwise valid map."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([2.0, 1.0]), np.ones((2, 1)), np.array([[4.0], [1.0]])
    )
    configuration = _gas_configuration(
        np.array([0, 0], dtype=np.int32),
        np.array([1, 1], dtype=np.int32),
        np.array([0.75, 0.75]),
    )
    work = tuple(
        wp.empty((2, 1), dtype=wp.float64, device="cpu") for _ in range(3)
    )
    gas_before = gas.concentration.numpy().copy()

    gas_communication_step_gpu(particles, gas, configuration, 1.0, *work)

    npt.assert_array_equal(gas.concentration.numpy(), gas_before)

    # A valid return edge masks the negative net amount. The outbound
    # ledger must still veto spending more than box 0 initially holds.
    particles, gas = _containers(
        np.array([2.0, 1.0, 0.25]),
        np.ones((3, 1)),
        np.array([[4.0], [8.0], [1.0]]),
    )
    configuration = _gas_configuration(
        np.array([0, 0, 1]), np.array([1, 2, 0]), np.array([0.75, 0.75, 0.5])
    )
    work = tuple(
        wp.full((3, 1), -1.0, dtype=wp.float64, device="cpu") for _ in range(3)
    )
    gas_before = gas.concentration.numpy().copy()
    gas_communication_step_gpu(particles, gas, configuration, 1.0, *work)
    npt.assert_array_equal(work[0].numpy(), [[8], [8], [0.25]])
    npt.assert_array_equal(work[1].numpy(), [[-8], [2], [6]])
    npt.assert_array_equal(work[2].numpy(), [[12], [4], [0]])
    npt.assert_array_equal(gas.concentration.numpy(), gas_before)


def test_gas_communication_duplicate_in_domain_edge_gates_primary_commit() -> (
    None
):
    """Reject duplicate directed edges without mutating primary or map state."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([2.0, 1.0]), np.ones((2, 1)), np.array([[4.0], [1.0]])
    )
    configuration = _gas_configuration(
        np.array([0, 0], dtype=np.int32),
        np.array([1, 1], dtype=np.int32),
        np.array([0.25, 0.25]),
    )
    work = tuple(
        wp.empty((2, 1), dtype=wp.float64, device="cpu") for _ in range(3)
    )
    particle_before = tuple(
        field.numpy().copy() for field in vars(particles).values()
    )
    gas_before = tuple(field.numpy().copy() for field in vars(gas).values())
    map_before = tuple(
        field.numpy().copy()
        for field in vars(configuration.communication_map).values()
        if hasattr(field, "numpy")
    )

    gas_communication_step_gpu(particles, gas, configuration, 1.0, *work)
    wp.synchronize()

    for field, expected in zip(
        vars(particles).values(), particle_before, strict=True
    ):
        npt.assert_array_equal(field.numpy(), expected)
    for field, expected in zip(vars(gas).values(), gas_before, strict=True):
        npt.assert_array_equal(field.numpy(), expected)
    map_fields = (
        field
        for field in vars(configuration.communication_map).values()
        if hasattr(field, "numpy")
    )
    for field, expected in zip(map_fields, map_before, strict=True):
        npt.assert_array_equal(field.numpy(), expected)


def test_gas_communication_allows_reciprocal_in_domain_edges() -> None:
    """Accept distinct directed reciprocal edges as a valid transport map."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([2.0, 1.0]), np.ones((2, 1)), np.array([[4.0], [1.0]])
    )
    configuration = _gas_configuration(
        np.array([0, 1], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
        np.array([0.25, 0.5]),
    )
    work = tuple(
        wp.empty((2, 1), dtype=wp.float64, device="cpu") for _ in range(3)
    )

    gas_communication_step_gpu(particles, gas, configuration, 1.0, *work)

    npt.assert_allclose(gas.concentration.numpy(), [[3.25], [2.5]])


def test_gas_communication_invalid_prescribed_volume_gates_commit() -> None:
    """Validate read-only prescribed volumes before the primary writer."""
    wp = _warp()
    from particula.execution.communication import PrescribedVolumeUpdate
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.ones((1, 1)), np.array([[4.0]])
    )
    configuration = _gas_configuration(
        np.array([0], dtype=np.int32),
        np.array([-1], dtype=np.int32),
        np.array([0.5]),
    )
    configuration = type(configuration)(
        configuration.communication_map,
        PrescribedVolumeUpdate(
            wp.array([np.nan], dtype=wp.float64, device="cpu")
        ),
        configuration.resource_shapes,
    )
    work = tuple(
        wp.empty((1, 1), dtype=wp.float64, device="cpu") for _ in range(4)
    )
    gas_before = gas.concentration.numpy().copy()

    # Supply the required sink ledger so map validation cannot mask the
    # invalid prescribed volume.
    gas_communication_step_gpu(
        particles,
        gas,
        configuration,
        1.0,
        work[0],
        work[1],
        work[2],
        sink_amounts=work[3],
    )

    npt.assert_array_equal(gas.concentration.numpy(), gas_before)


def test_buffer_carrier_rejects_individual_open_ledgers() -> None:
    """Reject ambiguous carrier and individual accounting-ledger arguments."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        GasCommunicationBuffers,
        gas_communication_step_gpu,
    )

    particles, gas = _containers(
        np.array([1.0]), np.ones((1, 1)), np.array([[4.0]])
    )
    configuration = _gas_configuration(
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    buffers = GasCommunicationBuffers(
        *(wp.empty((1, 1), dtype=wp.float64, device="cpu") for _ in range(3))
    )
    source_amounts = wp.empty((1, 1), dtype=wp.float64, device="cpu")

    with pytest.raises(ValueError, match="carrier cannot be combined"):
        gas_communication_step_gpu(
            particles,
            gas,
            configuration,
            1.0,
            buffers,
            source_amounts=source_amounts,
        )


@pytest.mark.parametrize("time_step", [None, True, "1", -1.0, np.nan])
def test_gas_communication_rejects_invalid_time_before_container_access(
    time_step: object,
) -> None:
    """Validate the time scalar before reading an incomplete container."""
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    with pytest.raises((TypeError, ValueError), match="time_step"):
        gas_communication_step_gpu(
            SimpleNamespace(), SimpleNamespace(), object(), time_step, object()
        )


@pytest.mark.parametrize("no_op", ["zero_boxes", "zero_species", "empty_map"])
def test_gas_communication_schema_valid_no_ops_preserve_work_storage(
    no_op: str,
) -> None:
    """Preserve primary and work storage for each schema-valid no-op form."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    if no_op == "zero_boxes":
        volumes = np.empty(0, dtype=np.float64)
        particle = np.empty((0, 0), dtype=np.float64)
        gas_values = np.empty((0, 1), dtype=np.float64)
        source = destination = np.empty(0, dtype=np.int32)
        rates = np.empty(0, dtype=np.float64)
    elif no_op == "zero_species":
        volumes = np.array([1.0])
        particle = np.ones((1, 1), dtype=np.float64)
        gas_values = np.empty((1, 0), dtype=np.float64)
        source = destination = np.empty(0, dtype=np.int32)
        rates = np.empty(0, dtype=np.float64)
    else:
        volumes = np.array([1.0])
        particle = np.ones((1, 1), dtype=np.float64)
        gas_values = np.array([[2.0]])
        source = destination = np.empty(0, dtype=np.int32)
        rates = np.empty(0, dtype=np.float64)
    particles, gas = _containers(volumes, particle, gas_values)
    configuration = _gas_configuration(source, destination, rates)
    work = tuple(
        wp.array(
            np.full(gas_values.shape, index, dtype=np.float64),
            dtype=wp.float64,
            device="cpu",
        )
        for index in range(1, 4)
    )
    before_work = tuple(values.numpy().copy() for values in work)
    before_gas = gas.concentration.numpy().copy()

    returned = gas_communication_step_gpu(
        particles, gas, configuration, 1.0, *work
    )

    assert returned == (particles, gas)
    npt.assert_array_equal(gas.concentration.numpy(), before_gas)
    for values, expected in zip(work, before_work, strict=True):
        npt.assert_array_equal(values.numpy(), expected)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (("configuration", object()), "exact CommunicationConfiguration"),
        (("communication_map", object()), "exact CommunicationMap"),
        (("prescribed_volume", object()), "exact PrescribedVolumeUpdate"),
        (("form", object()), "map form"),
        (("transport_mode", object()), "transport_mode"),
        (("transport_mode", "particles"), "transport_mode"),
        (("edge_capacity", True), "edge_capacity"),
        (("resource_shapes", []), "resource_shapes"),
    ],
)
def test_gas_communication_rejects_mutated_declaration_metadata(
    mutation: tuple[str, object], message: str
) -> None:
    """Fail closed for exact map validation declaration metadata before primary
    mutation.
    """
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.ones((1, 1)), np.array([[2.0]])
    )
    configuration = _gas_configuration(
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    target, value = mutation
    if target == "configuration":
        configuration = value
    elif target in {
        "communication_map",
        "prescribed_volume",
        "resource_shapes",
    }:
        object.__setattr__(configuration, target, value)
    else:
        object.__setattr__(configuration.communication_map, target, value)
    work = tuple(
        wp.empty((1, 1), dtype=wp.float64, device="cpu") for _ in range(3)
    )
    before = gas.concentration.numpy().copy()

    with pytest.raises((TypeError, ValueError), match=message):
        gas_communication_step_gpu(particles, gas, configuration, 1.0, *work)

    npt.assert_array_equal(gas.concentration.numpy(), before)


def test_gas_communication_validates_resource_shapes_and_required_work() -> (
    None
):
    """Reject duplicate resource roles and omitted required work ledgers."""
    wp = _warp()
    from particula.execution.communication import (
        CommunicationResourceShape,
        CommunicationShapeKind,
    )
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.ones((1, 1)), np.array([[2.0]])
    )
    configuration = _gas_configuration(
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    shape = CommunicationResourceShape(
        "ledger", wp.float64, CommunicationShapeKind.BS
    )
    object.__setattr__(configuration, "resource_shapes", (shape, shape))
    amounts = wp.empty((1, 1), dtype=wp.float64, device="cpu")
    deltas = wp.empty((1, 1), dtype=wp.float64, device="cpu")
    outbound = wp.empty((1, 1), dtype=wp.float64, device="cpu")

    with pytest.raises(ValueError, match="roles must be unique"):
        gas_communication_step_gpu(
            particles, gas, configuration, 1.0, amounts, deltas, outbound
        )
    object.__setattr__(configuration, "resource_shapes", ())
    with pytest.raises(ValueError, match="amount_deltas"):
        gas_communication_step_gpu(particles, gas, configuration, 1.0, amounts)


def test_private_communication_schema_helpers_cover_scalar_boundaries() -> None:
    """Validate private scalar, address-range, and resource metadata branches."""
    from particula.execution.communication import (
        CommunicationResourceShape,
        CommunicationShapeKind,
    )
    from particula.gpu.kernels import communication

    # Arrange: valid scalar and resource metadata establish the accepted path.
    resource = CommunicationResourceShape(
        "ledger", object(), CommunicationShapeKind.BS
    )

    # Act and assert: scalar validation preserves NumPy real support.
    assert communication._validate_time_step(np.float64(1.25)) == 1.25
    communication._validate_resource_shapes((resource,))

    # Assert: address arithmetic rejects both multiplication and addition wrap.
    with pytest.raises(ValueError, match="safe address range"):
        communication._safe_dimension_product((sys.maxsize, 2), "value")
    with pytest.raises(ValueError, match="safe address range"):
        communication._safe_byte_range(1, sys.maxsize, 2, "value")
    with pytest.raises(ValueError, match="safe address range"):
        communication._safe_byte_range(sys.maxsize, 1, 1, "value")

    # Assert: frozen P1 carriers are still exact-checked defensively.
    object.__setattr__(resource, "role", " ")
    with pytest.raises(ValueError, match="nonempty and unpadded"):
        communication._validate_resource_shapes((resource,))
    object.__setattr__(resource, "role", "ledger")
    object.__setattr__(resource, "shape_kind", object())
    with pytest.raises(TypeError, match="shape_kind"):
        communication._validate_resource_shapes((resource,))


def test_gas_communication_rejects_valid_non_gas_transport_mode() -> None:
    """Reject a well-typed particle-only configuration before container access."""
    from particula.execution.communication import CommunicationTransportMode
    from particula.gpu.kernels import communication

    # Arrange: mutate an exact frozen carrier to a different valid enum member.
    configuration = _gas_configuration(
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    object.__setattr__(
        configuration.communication_map,
        "transport_mode",
        CommunicationTransportMode.PARTICLES,
    )

    # Act and assert: the P3 boundary accepts only gas transport declarations.
    with pytest.raises(ValueError, match="must be GAS"):
        communication._validate_gas_communication_configuration(configuration)


class _KernelWarpFacade:
    """Minimal synchronous facade for private kernel branch unit tests."""

    index: int | tuple[int, int] = 0
    float64 = float

    def tid(self) -> int | tuple[int, int]:
        """Return the test-controlled emulated Warp thread index."""
        return self.index

    @staticmethod
    def isfinite(value: float) -> bool:
        """Mirror the scalar finiteness predicate used by the kernels."""
        return bool(np.isfinite(value))

    @staticmethod
    def abs(value: int) -> int:
        """Mirror the integer absolute-value operation used by topology checks."""
        return abs(value)

    @staticmethod
    def atomic_max(values: np.ndarray, index: int, value: int) -> None:
        """Apply the status-flag max operation synchronously."""
        values[index] = max(values[index], value)

    @staticmethod
    def atomic_add(values: np.ndarray, *indices_and_value: int | float) -> None:
        """Apply one- and two-dimensional additive atomics synchronously."""
        *indices, value = indices_and_value
        values[tuple(int(index) for index in indices)] += value


def test_private_communication_kernels_cover_valid_and_invalid_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise private kernel arithmetic branches with a synchronous facade."""
    from particula.gpu.kernels import communication

    # Arrange: use NumPy buffers to unit-test branch logic separately from Warp.
    facade = _KernelWarpFacade()
    monkeypatch.setattr(communication, "wp", facade)
    invalid = np.zeros(1, dtype=np.int32)
    active = np.zeros(1, dtype=np.int32)
    volume = np.array([2.0, 1.0])
    concentration = np.array([[4.0], [3.0]])

    # Act and assert: primary/final-volume scans flag invalid physical values.
    facade.index = (0, 0)
    communication._communication_validate_primaries.func(
        volume, concentration, invalid
    )
    facade.index = (1, 0)
    communication._communication_validate_primaries.func(
        np.array([2.0, 0.0]), concentration, invalid
    )
    assert invalid[0] == 1
    invalid[0] = 0
    facade.index = 0
    communication._communication_validate_final_volumes.func(
        np.array([np.nan]), invalid
    )
    assert invalid[0] == 1

    # Assert: topology recognizes enabled activity, duplicates, and boundaries.
    invalid[0] = 0
    facade.index = 1
    communication._communication_validate_map.func(
        np.array([0, 0], dtype=np.int32),
        np.array([1, 1], dtype=np.int32),
        np.array([1, 1], dtype=np.int32),
        np.array([0.5, 0.5]),
        2,
        0,
        0,
        0,
        active,
        invalid,
    )
    assert active[0] == 1 and invalid[0] == 1

    # Arrange/act: stage then propose in-domain, source, and sink transfers.
    invalid[0] = 0
    amounts = np.empty((2, 1))
    deltas = np.empty((2, 1))
    outbound = np.empty((2, 1))
    source_ledger = np.empty((2, 1))
    sink_ledger = np.empty((2, 1))
    for index in ((0, 0), (1, 0)):
        facade.index = index
        communication._communication_clear_and_stage.func(
            concentration,
            volume,
            amounts,
            deltas,
            outbound,
            source_ledger,
            sink_ledger,
            1,
            1,
            active,
            invalid,
        )
    source = np.array([0, -1, 0], dtype=np.int32)
    destination = np.array([1, 1, -1], dtype=np.int32)
    enabled = np.ones(3, dtype=np.int32)
    rates = np.array([0.25, 0.5, 0.25])
    for edge in range(3):
        facade.index = (edge, 0)
        communication._communication_propose.func(
            source,
            destination,
            enabled,
            rates,
            1.0,
            amounts,
            deltas,
            outbound,
            source_ledger,
            sink_ledger,
            1,
            1,
            active,
            invalid,
        )
    npt.assert_allclose(amounts, [[8.0], [3.0]])
    npt.assert_allclose(deltas, [[-4.0], [3.5]])
    npt.assert_allclose(outbound, [[4.0], [0.0]])
    npt.assert_allclose(source_ledger, [[0.0], [1.5]])
    npt.assert_allclose(sink_ledger, [[2.0], [0.0]])

    # Assert: final validation gates overdraw and the commit writes valid state.
    for index in ((0, 0), (1, 0)):
        facade.index = index
        communication._communication_validate_final.func(
            amounts, deltas, outbound, volume, active, invalid
        )
        communication._communication_commit.func(
            concentration, volume, amounts, deltas, active, invalid
        )
    npt.assert_allclose(concentration, [[2.0], [6.5]])
    invalid[0] = 0
    outbound[0, 0] = 9.0
    facade.index = (0, 0)
    communication._communication_validate_final.func(
        amounts, deltas, outbound, volume, active, invalid
    )
    assert invalid[0] == 1

    # Assert: scalar scans and volume-evolution writers cover their edge paths.
    invalid[0] = 0
    facade.index = 0
    communication._scan_positive_finite.func(np.array([0.0]), invalid)
    facade.index = (0, 0)
    communication._scan_nonnegative_finite.func(np.array([[-1.0]]), invalid)
    assert invalid[0] == 1
    invalid[0] = 0
    changed = np.zeros(1, dtype=np.int32)
    facade.index = 0
    old = np.array([2.0])
    final = np.array([1.0])
    communication._validate_factors.func(old, final, invalid, changed)
    scaled = np.array([[3.0]])
    facade.index = (0, 0)
    communication._validate_scaled_concentration.func(
        scaled, old, final, invalid, changed
    )
    communication._apply_scaled_concentration.func(
        scaled, old, final, invalid, changed
    )
    facade.index = 0
    communication._apply_volume_evolution.func(old, final, invalid, changed)
    npt.assert_allclose(scaled, [[6.0]])
    npt.assert_allclose(old, [1.0])


def test_gas_communication_rejects_gas_box_mismatch_before_work_writes() -> (
    None
):
    """Reject incompatible gas box counts before modifying caller work arrays."""
    wp = _warp()
    from particula.gpu.kernels.communication import gas_communication_step_gpu

    particles, gas = _containers(
        np.array([1.0]), np.ones((1, 1)), np.array([[2.0]])
    )
    gas.concentration = wp.array([[2.0], [3.0]], dtype=wp.float64, device="cpu")
    configuration = _gas_configuration(
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    work = tuple(
        wp.array([[float(index)]], dtype=wp.float64, device="cpu")
        for index in range(1, 4)
    )
    before = tuple(values.numpy().copy() for values in work)

    with pytest.raises(ValueError, match="gas.concentration shape"):
        gas_communication_step_gpu(particles, gas, configuration, 1.0, *work)

    for values, expected in zip(work, before, strict=True):
        npt.assert_array_equal(values.numpy(), expected)


def _particle_configuration(
    source: np.ndarray,
    destination: np.ndarray,
    rates: np.ndarray,
    enabled: np.ndarray | None = None,
):
    """Build an exact map validation particle-only declaration for direct-kernel
    tests.
    """
    wp = _warp()
    from particula.execution.communication import (
        CommunicationConfiguration,
        CommunicationMap,
        CommunicationMapForm,
        CommunicationTransportMode,
        PrescribedVolumeUpdate,
    )

    return CommunicationConfiguration(
        communication_map=CommunicationMap(
            form=CommunicationMapForm.ARBITRARY_PAIRS,
            transport_mode=CommunicationTransportMode.PARTICLES,
            edge_capacity=len(source),
            source_boxes=wp.array(source, dtype=wp.int32, device="cpu"),
            destination_boxes=wp.array(
                destination, dtype=wp.int32, device="cpu"
            ),
            enabled=wp.array(
                np.ones(len(source), dtype=np.int32)
                if enabled is None
                else enabled,
                dtype=wp.int32,
                device="cpu",
            ),
            rates=wp.array(rates, dtype=wp.float64, device="cpu"),
        ),
        prescribed_volume=PrescribedVolumeUpdate(None),
        resource_shapes=(),
    )


def _particle_buffers(boxes: int, slots: int, edges: int):
    """Allocate the concrete particle communication planning carrier."""
    wp = _warp()
    from particula.gpu.kernels.communication import ParticleCommunicationBuffers

    return ParticleCommunicationBuffers(
        wp.full((boxes, slots), -3.0, dtype=wp.float64, device="cpu"),
        wp.full((boxes, slots), -4.0, dtype=wp.float64, device="cpu"),
        wp.full((edges, slots), -5, dtype=wp.int32, device="cpu"),
        wp.full((edges, slots), -6.0, dtype=wp.float64, device="cpu"),
    )


def test_particle_communication_transports_population_to_ascending_free_slot() -> (
    None
):
    """Move a complete population and retain its mass lanes and signed charge."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    particles, _ = _containers(
        np.ones(2), np.array([[4.0, 0.0], [0.0, 0.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 3.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
        dtype=wp.float64,
        device="cpu",
    )
    particles.charge = wp.array(
        [[-2.0, 0.0], [0.0, 0.0]], dtype=wp.float64, device="cpu"
    )
    configuration = _particle_configuration(
        np.array([0], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0.25]),
    )
    buffers = _particle_buffers(2, 2, 1)
    protected = (particles.density, particles.volume)

    returned = particle_communication_step_gpu(
        particles, configuration, 1.0, buffers
    )
    wp.synchronize()

    assert returned is particles
    npt.assert_allclose(particles.population.numpy(), [[3.0, 0.0], [1.0, 0.0]])
    npt.assert_allclose(particles.masses.numpy()[1, 0], [2.0, 3.0])
    npt.assert_allclose(particles.charge.numpy()[1, 0], -2.0)
    npt.assert_allclose(buffers.source_debits.numpy(), [[1.0, 0.0], [0.0, 0.0]])
    npt.assert_allclose(
        buffers.destination_credits.numpy(), [[0.0, 0.0], [1.0, 0.0]]
    )
    npt.assert_array_equal(buffers.assignments.numpy(), [[0, -1]])
    assert (particles.density, particles.volume) == protected


def test_particle_communication_valid_no_demand_preserves_buffers() -> None:
    """Keep caller planning storage untouched for a valid all-disabled map."""
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    particles, _ = _containers(
        np.ones(2), np.array([[1.0, 0.0], [0.0, 0.0]]), np.empty((2, 0))
    )
    wp = _warp()
    particles.masses = wp.array(
        [[[1.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
        dtype=wp.float64,
        device="cpu",
    )
    particles.charge = wp.zeros((2, 2), dtype=wp.float64, device="cpu")
    configuration = _particle_configuration(
        np.array([0]),
        np.array([1]),
        np.array([1.0]),
        np.array([0], dtype=np.int32),
    )
    buffers = _particle_buffers(2, 2, 1)
    before = tuple(field.numpy().copy() for field in vars(buffers).values())

    assert (
        particle_communication_step_gpu(particles, configuration, 1.0, buffers)
        is particles
    )
    for field, expected in zip(vars(buffers).values(), before, strict=True):
        npt.assert_array_equal(field.numpy(), expected)


def test_particle_communication_rejects_gas_mode_before_container_access() -> (
    None
):
    """Accept only the exact particle transport declaration mode."""
    from particula.gpu.kernels import communication

    configuration = _gas_configuration(
        np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0)
    )
    with pytest.raises(ValueError, match="must be PARTICLES"):
        communication.particle_communication_step_gpu(
            SimpleNamespace(distribution_kind=3), configuration, 1.0, object()
        )


def test_particle_communication_prefers_exact_match_and_clears_source() -> None:
    """Merge into a matching population and clear an exactly debited source."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    particles, _ = _containers(
        np.ones(2), np.array([[2.0, 0.0], [3.0, 0.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 3.0], [0.0, 0.0]], [[2.0, 3.0], [0.0, 0.0]]],
        dtype=wp.float64,
        device="cpu",
    )
    particles.charge = wp.array(
        [[-4.0, 0.0], [-4.0, 0.0]], dtype=wp.float64, device="cpu"
    )
    configuration = _particle_configuration(
        np.array([0], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([1.0]),
    )
    buffers = _particle_buffers(2, 2, 1)

    particle_communication_step_gpu(particles, configuration, 1.0, buffers)
    wp.synchronize()

    npt.assert_array_equal(
        particles.population.numpy(), [[0.0, 0.0], [5.0, 0.0]]
    )
    npt.assert_array_equal(particles.masses.numpy()[0, 0], [0.0, 0.0])
    assert particles.charge.numpy()[0, 0] == 0.0
    npt.assert_array_equal(buffers.assignments.numpy(), [[0, -1]])
    npt.assert_allclose(buffers.source_debits.numpy(), [[2.0, 0.0], [0.0, 0.0]])
    npt.assert_allclose(
        buffers.destination_credits.numpy(), [[0.0, 0.0], [2.0, 0.0]]
    )


def test_particle_communication_cycle_copies_pre_step_populations() -> None:
    """Use immutable source fields when both outgoing slots clear this step."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    particles, _ = _containers(
        np.ones(2), np.array([[2.0, 0.0], [3.0, 0.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 3.0], [0.0, 0.0]], [[5.0, 7.0], [0.0, 0.0]]],
        dtype=wp.float64,
        device="cpu",
    )
    particles.charge = wp.array(
        [[-4.0, 0.0], [6.0, 0.0]], dtype=wp.float64, device="cpu"
    )
    configuration = _particle_configuration(
        np.array([0, 1], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
        np.array([1.0, 1.0]),
    )
    buffers = _particle_buffers(2, 2, 2)

    particle_communication_step_gpu(particles, configuration, 1.0, buffers)
    wp.synchronize()

    npt.assert_array_equal(
        particles.population.numpy(), [[0.0, 3.0], [0.0, 2.0]]
    )
    npt.assert_array_equal(
        particles.masses.numpy(),
        [[[0.0, 0.0], [5.0, 7.0]], [[0.0, 0.0], [2.0, 3.0]]],
    )
    npt.assert_array_equal(particles.charge.numpy(), [[0.0, 6.0], [0.0, -4.0]])


def test_particle_communication_invalid_prescribed_volume_gates_plan() -> None:
    """Reject invalid protected prescribed-volume metadata before buffer writes."""
    wp = _warp()
    from particula.execution.communication import PrescribedVolumeUpdate
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    particles, _ = _containers(
        np.ones(2), np.array([[2.0], [0.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 3.0]], [[0.0, 0.0]]], dtype=wp.float64, device="cpu"
    )
    particles.charge = wp.array([[-1.0], [0.0]], dtype=wp.float64, device="cpu")
    configuration = _particle_configuration(
        np.array([0], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0.5]),
    )
    configuration = type(configuration)(
        configuration.communication_map,
        PrescribedVolumeUpdate(
            wp.array([1.0, np.nan], dtype=wp.float64, device="cpu")
        ),
        configuration.resource_shapes,
    )
    buffers = _particle_buffers(2, 1, 1)
    before_particles = tuple(
        field.numpy().copy() for field in vars(particles).values()
    )
    before_buffers = tuple(
        field.numpy().copy() for field in vars(buffers).values()
    )

    particle_communication_step_gpu(particles, configuration, 1.0, buffers)
    wp.synchronize()

    for field, expected in zip(
        vars(particles).values(), before_particles, strict=True
    ):
        npt.assert_array_equal(field.numpy(), expected)
    for field, expected in zip(
        vars(buffers).values(), before_buffers, strict=True
    ):
        npt.assert_array_equal(field.numpy(), expected)


def test_particle_communication_capacity_failure_gates_particle_commit() -> (
    None
):
    """Reject unlike incoming populations when no pre-step free slot exists."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    particles, _ = _containers(
        np.ones(2), np.array([[2.0], [3.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 3.0]], [[5.0, 7.0]]], dtype=wp.float64, device="cpu"
    )
    particles.charge = wp.array([[-1.0], [4.0]], dtype=wp.float64, device="cpu")
    configuration = _particle_configuration(
        np.array([0], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0.5]),
    )
    buffers = _particle_buffers(2, 1, 1)
    before = tuple(field.numpy().copy() for field in vars(particles).values())

    particle_communication_step_gpu(particles, configuration, 1.0, buffers)
    wp.synchronize()

    for field, expected in zip(vars(particles).values(), before, strict=True):
        npt.assert_array_equal(field.numpy(), expected)


def test_particle_communication_zero_time_preserves_planning_buffers() -> None:
    """Validate zero time as a write-free no-op for primaries and buffers."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    particles, _ = _containers(
        np.ones(2), np.array([[2.0], [0.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 3.0]], [[0.0, 0.0]]], dtype=wp.float64, device="cpu"
    )
    particles.charge = wp.array([[-1.0], [0.0]], dtype=wp.float64, device="cpu")
    configuration = _particle_configuration(
        np.array([0], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0.5]),
    )
    buffers = _particle_buffers(2, 1, 1)
    particle_before = tuple(
        field.numpy().copy() for field in vars(particles).values()
    )
    buffer_before = tuple(
        field.numpy().copy() for field in vars(buffers).values()
    )

    returned = particle_communication_step_gpu(
        particles, configuration, 0.0, buffers
    )

    assert returned is particles
    for field, expected in zip(
        vars(particles).values(), particle_before, strict=True
    ):
        npt.assert_array_equal(field.numpy(), expected)
    for field, expected in zip(
        vars(buffers).values(), buffer_before, strict=True
    ):
        npt.assert_array_equal(field.numpy(), expected)


def test_private_particle_planner_and_commit_follow_immutable_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unit-test the gated planner and writer with an immutable NumPy fixture."""
    from particula.gpu.kernels import communication

    facade = _KernelWarpFacade()
    monkeypatch.setattr(communication, "wp", facade)
    monkeypatch.setattr(
        communication,
        "_particle_key_equal",
        lambda left,
        left_box,
        left_slot,
        right,
        right_box,
        right_slot,
        charge,
        species: bool(
            np.array_equal(
                left[left_box, left_slot, :species],
                right[right_box, right_slot, :species],
            )
            and charge[left_box, left_slot] == charge[right_box, right_slot]
        ),
    )
    masses = np.array([[[2.0, 3.0], [0.0, 0.0]], [[2.0, 3.0], [0.0, 0.0]]])
    concentration = np.array([[2.0, 0.0], [3.0, 0.0]])
    charge = np.array([[-4.0, 0.0], [-4.0, 0.0]])
    source = np.array([0], dtype=np.int32)
    destination = np.array([1], dtype=np.int32)
    enabled = np.array([1], dtype=np.int32)
    rates = np.array([1.0])
    debits = np.full((2, 2), -1.0)
    credits = np.full((2, 2), -1.0)
    assignments = np.full((1, 2), -2, dtype=np.int32)
    requests = np.full((1, 2), -3.0)
    invalid = np.zeros(1, dtype=np.int32)
    demand = np.zeros(1, dtype=np.int32)

    communication._particle_communication_plan.func(
        masses,
        concentration,
        charge,
        np.array([1000.0, 1000.0]),
        np.array([1.0, 1.0]),
        source,
        destination,
        enabled,
        rates,
        0,
        1.0,
        debits,
        credits,
        assignments,
        requests,
        invalid,
        demand,
    )
    assert invalid[0] == 0 and demand[0] == 1
    npt.assert_array_equal(assignments, [[0, -1]])
    npt.assert_allclose(debits, [[2.0, 0.0], [0.0, 0.0]])
    npt.assert_allclose(credits, [[0.0, 0.0], [2.0, 0.0]])
    npt.assert_allclose(requests, [[2.0, 0.0]])

    facade.index = (0, 0)
    communication._particle_communication_commit.func(
        masses,
        concentration,
        charge,
        masses.copy(),
        concentration.copy(),
        charge.copy(),
        source,
        destination,
        debits,
        credits,
        assignments,
        invalid,
        demand,
    )
    facade.index = (1, 0)
    communication._particle_communication_commit.func(
        masses,
        concentration,
        charge,
        np.array([[[2.0, 3.0], [0.0, 0.0]], [[2.0, 3.0], [0.0, 0.0]]]),
        np.array([[2.0, 0.0], [3.0, 0.0]]),
        np.array([[-4.0, 0.0], [-4.0, 0.0]]),
        source,
        destination,
        debits,
        credits,
        assignments,
        invalid,
        demand,
    )
    npt.assert_array_equal(concentration, [[0.0, 0.0], [5.0, 0.0]])
    npt.assert_array_equal(masses[0, 0], [0.0, 0.0])
    assert charge[0, 0] == 0.0


@pytest.mark.parametrize(
    ("source_value", "destination_value", "rates"),
    [
        (1.0e308, 1.0e308, np.array([1.0])),
        (1.0, 0.0, np.array([0.75, 0.75])),
    ],
)
def test_particle_communication_invalid_final_concentration_gates_commit(
    source_value: float, destination_value: float, rates: np.ndarray
) -> None:
    """Reject overflow and aggregate overdraw without primary mutation."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    destinations = np.array([1], dtype=np.int32)
    concentrations = np.array([[source_value], [destination_value]])
    if len(rates) == 2:
        destinations = np.array([1, 2], dtype=np.int32)
        concentrations = np.array([[source_value], [0.0], [0.0]])
    source = np.zeros(len(rates), dtype=np.int32)
    particles, _ = _containers(
        np.ones(len(concentrations)),
        concentrations,
        np.empty((len(concentrations), 0)),
    )
    # A free destination needs zero mass to reach the overdraw check.
    particles.masses = wp.array(
        (concentrations > 0)[..., None] * [2.0, 2.0],
        dtype=wp.float64,
        device="cpu",
    )
    particles.charge = wp.zeros(
        (len(concentrations), 1), dtype=wp.float64, device="cpu"
    )
    before = tuple(field.numpy().copy() for field in vars(particles).values())

    plan = _particle_buffers(len(concentrations), 1, len(rates))
    particle_communication_step_gpu(
        particles,
        _particle_configuration(source, destinations, rates),
        1.0,
        plan,
    )
    wp.synchronize()
    npt.assert_array_equal(
        plan.source_debits.numpy()[0], [source_value * rates.sum()]
    )

    for field, expected in zip(vars(particles).values(), before, strict=True):
        npt.assert_array_equal(field.numpy(), expected)


def test_particle_communication_conserves_weighted_inventories() -> None:
    """Preserve number, mass lanes, and charge with unequal box volumes."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    particles, _ = _containers(
        np.array([2.0, 5.0]), np.array([[4.0], [0.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 3.0]], [[0.0, 0.0]]], dtype=wp.float64, device="cpu"
    )
    particles.charge = wp.array([[-4.0], [0.0]], dtype=wp.float64, device="cpu")
    old_concentration = particles.population.numpy().copy()
    old_masses = particles.masses.numpy().copy()
    old_charge = particles.charge.numpy().copy()

    particle_communication_step_gpu(
        particles,
        _particle_configuration(np.array([0]), np.array([1]), np.array([0.5])),
        1.0,
        _particle_buffers(2, 1, 1),
    )
    wp.synchronize()

    concentration = particles.population.numpy()
    npt.assert_allclose(concentration, [[2.0], [2.0]], rtol=1e-12, atol=0.0)
    for values, expected in (
        (concentration, old_concentration),
        (
            concentration * particles.charge.numpy(),
            old_concentration * old_charge,
        ),
    ):
        npt.assert_allclose(
            np.sum(values),
            np.sum(expected),
            rtol=1e-12,
            atol=0.0,
        )
    for lane in range(2):
        npt.assert_allclose(
            np.sum(concentration * particles.masses.numpy()[:, :, lane]),
            np.sum(old_concentration * old_masses[:, :, lane]),
            rtol=1e-12,
            atol=0.0,
        )


def test_particle_communication_registration_order_is_semantically_invariant() -> (
    None
):
    """Produce the same primaries and semantic request rows after edge reordering."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    def run(source: np.ndarray, destination: np.ndarray):
        particles, _ = _containers(
            np.ones(4), np.array([[4.0], [6.0], [0.0], [0.0]]), np.empty((4, 0))
        )
        particles.masses = wp.array(
            [[[2.0, 3.0]], [[5.0, 7.0]], [[0.0, 0.0]], [[0.0, 0.0]]],
            dtype=wp.float64,
            device="cpu",
        )
        particles.charge = wp.array(
            [[-2.0], [3.0], [0.0], [0.0]], dtype=wp.float64, device="cpu"
        )
        buffers = _particle_buffers(4, 1, 2)
        particle_communication_step_gpu(
            particles,
            _particle_configuration(source, destination, np.array([0.5, 0.5])),
            1.0,
            buffers,
        )
        wp.synchronize()
        semantic_rows = {
            (int(left), int(right)): (
                buffers.assignments.numpy()[index].copy(),
                buffers.request_concentrations.numpy()[index].copy(),
            )
            for index, (left, right) in enumerate(
                zip(source, destination, strict=True)
            )
        }
        return particles, semantic_rows

    first, first_rows = run(
        np.array([0, 1], dtype=np.int32), np.array([2, 3], dtype=np.int32)
    )
    second, second_rows = run(
        np.array([1, 0], dtype=np.int32), np.array([3, 2], dtype=np.int32)
    )

    for name in ("masses", "population", "charge", "density", "volume"):
        npt.assert_array_equal(
            getattr(first, name).numpy(), getattr(second, name).numpy()
        )
    assert first_rows.keys() == second_rows.keys()
    for key in first_rows:
        for actual, expected in zip(
            first_rows[key], second_rows[key], strict=True
        ):
            npt.assert_array_equal(actual, expected)


def test_particle_communication_planner_budget_rejects_before_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed before planning when the bounded-work budget is exceeded."""
    wp = _warp()
    from particula.gpu.kernels import communication

    particles, _ = _containers(
        np.ones(2), np.array([[2.0], [0.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 3.0]], [[0.0, 0.0]]], dtype=wp.float64, device="cpu"
    )
    particles.charge = wp.array([[-1.0], [0.0]], dtype=wp.float64, device="cpu")
    buffers = _particle_buffers(2, 1, 1)
    before = tuple(field.numpy().copy() for field in vars(buffers).values())
    monkeypatch.setattr(
        communication, "_PARTICLE_COMMUNICATION_MAX_PLAN_WORK", 0
    )

    with pytest.raises(ValueError, match="planner work exceeds budget"):
        communication.particle_communication_step_gpu(
            particles,
            _particle_configuration(
                np.array([0]), np.array([1]), np.array([0.5])
            ),
            1.0,
            buffers,
        )

    for field, expected in zip(vars(buffers).values(), before, strict=True):
        npt.assert_array_equal(field.numpy(), expected)


def test_particle_communication_boundary_is_concrete_only_and_frozen() -> None:
    """Keep the particle carrier concrete-only with identity-owned fields."""
    from dataclasses import FrozenInstanceError

    _warp()
    from particula.gpu import kernels
    from particula.gpu.kernels import communication

    fields = (object(), object(), object(), object())
    buffers = communication.ParticleCommunicationBuffers(*fields)

    assert tuple(vars(buffers).values()) == fields
    assert not hasattr(kernels, "ParticleCommunicationBuffers")
    assert not hasattr(kernels, "particle_communication_step_gpu")
    buffers_any = cast(Any, buffers)
    with pytest.raises(FrozenInstanceError):
        buffers_any.source_debits = object()


def test_particle_communication_matches_signed_zero_population_keys() -> None:
    """Treat signed-zero mass and charge lanes as an exact destination match."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        particle_communication_step_gpu,
    )

    particles, _ = _containers(
        np.ones(2), np.array([[2.0, 0.0], [3.0, 0.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 0.0], [0.0, 0.0]], [[2.0, -0.0], [0.0, 0.0]]],
        dtype=wp.float64,
        device="cpu",
    )
    particles.charge = wp.array(
        [[0.0, 0.0], [-0.0, 0.0]], dtype=wp.float64, device="cpu"
    )
    buffers = _particle_buffers(2, 2, 1)

    particle_communication_step_gpu(
        particles,
        _particle_configuration(np.array([0]), np.array([1]), np.array([1.0])),
        1.0,
        buffers,
    )
    wp.synchronize()

    npt.assert_array_equal(
        particles.population.numpy(), [[0.0, 0.0], [5.0, 0.0]]
    )
    npt.assert_array_equal(buffers.assignments.numpy(), [[0, -1]])


def test_prepared_resident_gas_enqueue_uses_pinned_work_and_status_arrays() -> (
    None
):
    """Prepared gas dispatch resets its pinned status and commits one transfer."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        GasCommunicationBuffers,
        _enqueue_prepared_resident_gas_communication,
    )

    particles, gas = _containers(
        np.ones(2), np.ones((2, 1)), np.array([[4.0], [1.0]])
    )
    configuration = _gas_configuration(
        np.array([0], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0.25]),
    )
    buffers = GasCommunicationBuffers(
        *(wp.empty((2, 1), dtype=wp.float64, device="cpu") for _ in range(3))
    )
    invalid = wp.array([1], dtype=wp.int32, device="cpu")
    active = wp.array([0], dtype=wp.int32, device="cpu")
    map_data = configuration.communication_map

    _enqueue_prepared_resident_gas_communication(
        particles.volume,
        gas.concentration,
        2,
        1,
        map_data.source_boxes,
        map_data.destination_boxes,
        map_data.enabled,
        map_data.rates,
        map_data.edge_capacity,
        1.0,
        gas.concentration.device,
        buffers,
        invalid,
        active,
    )
    wp.synchronize()

    npt.assert_array_equal(invalid.numpy(), [0])
    npt.assert_array_equal(active.numpy(), [1])
    npt.assert_allclose(gas.concentration.numpy(), [[3.0], [2.0]])
    npt.assert_allclose(buffers.amounts.numpy(), [[4.0], [1.0]])


def test_prepared_resident_particle_enqueue_uses_pinned_snapshots() -> None:
    """Prepared particle dispatch snapshots pre-step fields before commit."""
    wp = _warp()
    from particula.gpu.kernels.communication import (
        _enqueue_prepared_resident_particle_communication,
    )

    particles, _ = _containers(
        np.ones(2), np.array([[2.0], [0.0]]), np.empty((2, 0))
    )
    particles.masses = wp.array(
        [[[2.0, 3.0]], [[0.0, 0.0]]], dtype=wp.float64, device="cpu"
    )
    particles.charge = wp.array([[-4.0], [0.0]], dtype=wp.float64, device="cpu")
    configuration = _particle_configuration(
        np.array([0], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0.5]),
    )
    buffers = _particle_buffers(2, 1, 1)
    invalid = wp.array([1], dtype=wp.int32, device="cpu")
    demand = wp.array([0], dtype=wp.int32, device="cpu")
    initial_masses = wp.zeros((2, 1, 2), dtype=wp.float64, device="cpu")
    initial_concentration = wp.zeros((2, 1), dtype=wp.float64, device="cpu")
    initial_charge = wp.zeros((2, 1), dtype=wp.float64, device="cpu")
    map_data = configuration.communication_map

    _enqueue_prepared_resident_particle_communication(
        particles.masses,
        particles.population,
        particles.charge,
        particles.density,
        particles.volume,
        2,
        1,
        2,
        map_data.source_boxes,
        map_data.destination_boxes,
        map_data.enabled,
        map_data.rates,
        map_data.edge_capacity,
        0,
        1.0,
        particles.masses.device,
        buffers,
        invalid,
        demand,
        initial_masses,
        initial_concentration,
        initial_charge,
    )
    wp.synchronize()

    npt.assert_array_equal(invalid.numpy(), [0])
    npt.assert_array_equal(demand.numpy(), [1])
    npt.assert_allclose(particles.population.numpy(), [[1.0], [1.0]])
    npt.assert_allclose(particles.masses.numpy()[1, 0], [2.0, 3.0])
    npt.assert_allclose(particles.charge.numpy()[1, 0], -4.0)
    npt.assert_allclose(initial_concentration.numpy(), [[2.0], [0.0]])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_expansion_and_flushing_have_distinct_inventories(device):
    """A half-life and a doubled volume give equal densities at distinct counts."""
    from particula.dynamics.wall_loss.wall_loss_strategies import (
        SphericalWallLossStrategy,
    )
    from particula.gpu.conversion import from_warp_particle_data
    from particula.gpu.kernels.communication import volume_evolution_step_gpu
    from particula.gpu.kernels.dilution import dilution_step_gpu

    wp = _warp()
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    start = np.array([0.25]), np.array([[100.0]]), np.array([[4e-9]])
    flushed, flushed_gas = _containers(*start, device=device)
    expanded, expanded_gas = _containers(*start, device=device)
    dilution_step_gpu(flushed, flushed_gas, np.log(2.0), 1.0)
    volume_evolution_step_gpu(
        expanded,
        expanded_gas,
        wp.array([0.50], dtype=wp.float64, device=device),
    )
    wall = SphericalWallLossStrategy(
        1.0, 2.0, distribution_type="particle_resolved"
    )
    intensive_wall_rates = []
    for particles, gas, count, gas_mass in (
        (flushed, flushed_gas, 50.0, 0.5e-9),
        (expanded, expanded_gas, 100.0, 1e-9),
    ):
        native = from_warp_particle_data(particles)
        rate = wall.rate(native, 298.15, 101325.0)
        coefficient = wall.loss_coefficient_for_particles(
            native.radii[0], native.effective_density[0], 298.15, 101325.0
        )
        npt.assert_allclose(rate * native.volume[0], -count * coefficient)
        intensive_wall_rates.append(rate)
        for fraction in (1.0, 0.5):
            if fraction == 0.5:
                dilution_step_gpu(particles, gas, np.log(2.0), 1.0)
            vol = particles.volume.numpy()[0]
            npt.assert_allclose(
                particles.population.numpy(), [[count * fraction]]
            )
            npt.assert_allclose(
                particles.population.numpy() / vol, [[200.0 * fraction]]
            )
            npt.assert_allclose(
                gas.concentration.numpy() * vol, [[gas_mass * fraction]], atol=0
            )
            npt.assert_allclose(
                gas.concentration.numpy(), [[2e-9 * fraction]], atol=0
            )
    npt.assert_allclose(
        intensive_wall_rates[0], intensive_wall_rates[1], atol=0
    )
