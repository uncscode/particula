"""Conservation, roundoff bounds and capture for chunked condensation sums."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from particula.gpu.kernels.tests.condensation_native_test import _oracle, _state

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Keep CPU regression separate from actual CUDA execution."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def population(device, slots, kind, scenario):
    """Extend independent multicomponent fixtures across partial chunks."""
    from particula.gpu.conversion import to_warp_particle_data
    from particula.gpu.kernels.condensation import CondensationScratchBuffers
    from particula.gpu.species_mapping import prepare_condensation_species_map

    state = _state(device, kind=kind, volume=1.0, scenario=scenario)
    indices = np.arange(slots) % 3
    scale = np.geomspace(0.5, 2.0, slots)
    state.cpu_p = replace(
        state.cpu_p,
        masses=state.cpu_p.masses[:, indices] * scale[None, :, None],
        population=state.cpu_p.population[:, indices] * (3.0 / slots),
        charge=state.cpu_p.charge[:, indices].copy(),
    )
    state.p = to_warp_particle_data(state.cpu_p, device=device)
    previous = state.kwargs["species_binding"]
    state.kwargs["species_binding"] = prepare_condensation_species_map(
        state.p,
        state.g,
        gas_names=state.cpu_g.name,
        species_map=previous.species_map,
    )
    state.total = wp.zeros(
        state.p.masses.shape, dtype=wp.float64, device=device
    )
    state.kwargs["scratch_buffers"] = CondensationScratchBuffers(
        total_mass_transfer=state.total,
    )
    state.kwargs["time_step"] = 0.001
    return state


@pytest.mark.parametrize("slots", [257, 513, 4097])
@pytest.mark.parametrize("kind", ["discrete", "particle_resolved"])
@pytest.mark.parametrize("scenario", ["mixed", "uptake", "evaporation"])
def test_chunk_reduction_matches_independent_physics_and_legacy(
    device, slots, kind, scenario
):
    """Different summation grouping retains mapped mass and latent energy."""
    from particula.gpu.kernels import condensation as module

    legacy = population(device, slots, kind, scenario)
    oracle = _oracle(legacy)
    old = replace(
        module._prepare_condensation_step_gpu(
            legacy.p, legacy.g, **legacy.kwargs
        ),
        parallel_reductions=None,
    )
    module._enqueue_prepared_condensation_call(old)
    serial = (
        legacy.p.masses.numpy(),
        legacy.g.concentration.numpy(),
        legacy.energy.numpy(),
    )
    del old, legacy  # Release device scratch before allocating the next run.
    # Only the chunked kernel depends on the mode. Each run mutates its own
    # buffers and compares against the same independent and serial results.
    for mode in ("reference", "optimized"):
        _check_chunk_reduction(
            population(device, slots, kind, scenario),
            device,
            slots,
            mode,
            oracle,
            serial,
        )


def _check_chunk_reduction(
    state, device, slots, algorithm_mode, oracle, serial
):
    """Check one mode against both references and the starting inventory."""
    from particula.gpu.kernels import _condensation_parallel as parallel
    from particula.gpu.kernels import condensation as module

    prepared = module._prepare_condensation_step_gpu(
        state.p, state.g, algorithm_mode=algorithm_mode, **state.kwargs
    )
    if slots >= 4096:  # This fixture has four gas lanes.
        assert prepared.parallel_reductions is not None
    else:
        assert prepared.parallel_reductions is None
        prepared = replace(
            prepared,
            parallel_reductions=parallel.prepare(2, slots, 4, device),
        )
    module._enqueue_prepared_condensation_call(prepared)
    masses = state.p.masses.numpy()
    gas = state.g.concentration.numpy()
    energy = state.energy.numpy()
    # Check the per-species heat (J) even if both GPU paths share a defect.
    # Use the scalar oracle budget from the native four-substep test.
    np.testing.assert_allclose(
        energy, oracle[3], rtol=2e-9, atol=1e-23, err_msg=algorithm_mode
    )
    for observed, expected in (
        (masses, oracle[0]),
        (gas, oracle[1]),
        (masses, serial[0]),
        (gas, serial[1]),
        (energy, serial[2]),
    ):
        np.testing.assert_allclose(
            observed, expected, rtol=2e-12, atol=1e-30, err_msg=algorithm_mode
        )
    weights = state.cpu_p.population / state.cpu_p.volume[:, None]
    for source, material in state.pairs:
        before = np.sum(state.cpu_p.masses[..., material] * weights, axis=1)
        after = np.sum(masses[..., material] * weights, axis=1)
        np.testing.assert_allclose(
            after + gas[:, source],
            before + state.cpu_g.concentration[:, source],
            rtol=2e-12,
            atol=1e-30,
        )
    assert np.all(masses >= 0) and np.all(gas >= 0)


@pytest.mark.parametrize("kind,volume", [(1, 1.0), (3, 0.25)])
@pytest.mark.parametrize("fault", ["sub_ulp", "overdraw", "nonfinite"])
def test_reconciliation_never_spends_unrepresentable_inventory(
    device, kind, volume, fault
):
    """Large cross-chunk demand cannot bypass rounded-transfer safety."""
    from particula.gpu.kernels import _condensation_native as native
    from particula.gpu.kernels import _condensation_parallel as parallel
    from particula.gpu.kernels import condensation as module

    slots = 513

    def array(values, dtype=wp.float64):
        return wp.array(np.asarray(values), dtype=dtype, device=device)

    before = np.full((1, slots, 1), 1e-18)
    weights = np.full((1, slots), 1e12 * (volume if kind == 3 else 1.0))
    gas = array([[1e-22]])
    p = SimpleNamespace(
        candidate=array(np.full(before.shape, 1e-20)),
        particle_masses=array(before),
        particle_concentration=array(weights),
        particle_volume=array([volume]),
        particle_to_gas=array([0], wp.int32),
        gas_to_particle=array([0], wp.int32),
        gas_concentration=gas,
        demand=array([[0.0]]),
        release=array([[0.0]]),
        gas_delta=array([[0.0]]),
        distribution_kind=kind,
        finalized=array(np.zeros_like(before)),
        dimensions=before.shape,
        device=device,
        parallel_reductions=parallel.prepare(1, slots, 1, device),
    )
    parallel.candidates(p)
    scale = array([[0.0]])
    wp.launch(
        module._scale_inventory_uptake_kernel,
        dim=(1, 1),
        inputs=[gas, p.demand, p.release, scale],
        device=device,
    )
    wp.launch(
        native.finalize_transfer,
        dim=(1, slots),
        inputs=[
            p.particle_masses,
            p.candidate,
            scale,
            p.finalized,
            p.particle_to_gas,
        ],
        device=device,
    )
    if fault == "overdraw":
        p.finalized.fill_(1e-20)
    elif fault == "nonfinite":
        p.finalized.fill_(np.inf)
    parallel.finalized(p)
    np.testing.assert_array_equal(p.finalized.numpy(), 0)
    np.testing.assert_array_equal(p.gas_delta.numpy(), 0)


def test_parallel_enqueue_has_no_host_boundary(device, monkeypatch):
    """Capture-safe work allocates only during preparation and uses fixed arrays."""
    from particula.gpu.kernels import condensation as module

    state = population(device, 4097, "particle_resolved", "mixed")
    p = module._prepare_condensation_step_gpu(state.p, state.g, **state.kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("host allocation or observation inside enqueue")

    with monkeypatch.context() as patch:
        for name in (
            "zeros",
            "empty",
            "full",
            "synchronize",
            "synchronize_device",
        ):
            patch.setattr(wp, name, forbidden)
        patch.setattr(wp.array, "numpy", forbidden)
        module._enqueue_prepared_condensation_call(p)
    assert np.all(np.isfinite(state.p.masses.numpy()))


@pytest.mark.parametrize(
    "boxes,gases,cutoff", [(1, 1, 512), (8, 1, 640), (9, 1, 4096), (2, 4, 4096)]
)
def test_default_dispatch_boundary(device, boxes, gases, cutoff):
    """Check adjacent counts for characterized and legacy workload shapes."""
    from particula.gpu.kernels._condensation_parallel import default_reduction

    cutoff = 4096 if device == "cpu" else cutoff
    assert default_reduction((boxes, cutoff - 1, gases), device) == "serial"
    assert default_reduction((boxes, cutoff, gases), device) == "chunked"
    assert default_reduction((boxes, cutoff + 1, gases), device) == "chunked"


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("reduction", ["serial", "chunked"])
def test_unequal_box_volumes_preserve_heat_and_vapor(device, mode, reduction):
    """Check extensive J and residual kg/m³ independently across a chunk edge."""
    from particula.gpu.kernels.condensation import condensation_step_gpu

    state = population(device, 257, "particle_resolved", "mixed")
    state.cpu_p.volume[:] = [0.25, 4.0]
    state.p.volume.assign(state.cpu_p.volume)
    masses, vapor, transfer, heat = _oracle(state)
    assert heat[0, 1] < 0 < heat[1, 1] and np.all(heat[:, 2] > 0)
    condensation_step_gpu(
        state.p,
        state.g,
        algorithm_mode=mode,
        reduction=reduction,
        **state.kwargs,
    )
    # Mixed transport uses FP32. Its small fluxes have a larger relative
    # rounding error than the inventories they update.
    flux_rtol = 2e-6 if mode == "mixed_precision" else 2e-9
    state_rtol = 2e-11 if mode == "mixed_precision" else 2e-12
    final = state.p.masses.numpy()
    remaining = state.g.concentration.numpy()
    energy = state.energy.numpy()
    np.testing.assert_allclose(final, masses, rtol=state_rtol, atol=0)
    np.testing.assert_allclose(
        state.total.numpy(), transfer, rtol=flux_rtol, atol=1e-33
    )
    np.testing.assert_allclose(energy, heat, rtol=flux_rtol, atol=0)
    np.testing.assert_allclose(remaining, vapor, rtol=state_rtol, atol=0)
    initial = state.cpu_g.concentration
    np.testing.assert_allclose(
        initial - remaining, initial - vapor, rtol=flux_rtol, atol=0
    )
    # Inventory accounting stays FP64 in all modes. Integrate actual
    # per-particle changes against counts, then map materials to gas lanes.
    kg = np.einsum(
        "bns,bn->bs", final - state.cpu_p.masses, state.cpu_p.population
    )
    for gas, material in state.pairs:
        np.testing.assert_allclose(
            energy[:, gas],
            kg[:, material] * state.heat[gas],
            rtol=2e-12,
            atol=0,
        )
        np.testing.assert_allclose(
            remaining[:, gas] + kg[:, material] / state.cpu_p.volume,
            initial[:, gas],
            rtol=2e-14,
            atol=0,
        )
