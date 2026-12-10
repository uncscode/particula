"""CPU substep ownership and optional GPU proposal qualification."""

import numpy as np
import pytest
from particula.dynamics import MassCondensation
from particula.dynamics.condensation import statistical_condensation as engine
from particula.dynamics.condensation.tests.statistical_condensation_test import (
    _make_case,
)
from particula.particles._statistical.rate_interpolation import (
    get_rate_interpolation,
)


def test_mapping_scoped_to_call_and_last_accepted_stage(monkeypatch):
    """Keep successful steps on failure and read fresh forcing on the next call."""
    process, statistical, _ = _make_case(compressed=True)
    control, reference, _ = _make_case(compressed=True)
    native_execute = MassCondensation.execute
    native_bind = engine._get_node_aerosol
    bound = []
    stages = []

    def bind(*args):
        """Record each public call's node binding."""
        bound.append(1)
        return native_bind(*args)

    def advance(self, aerosol, *args, **kwargs):
        """Fail the third physical stage before the native transaction."""
        if aerosol.particles.distribution_type == "particle_resolved":
            stages.append(1)
            if len(stages) == 3:
                raise ValueError("injected stage failure")
        return native_execute(self, aerosol, *args, **kwargs)

    control.execute(reference, 2e-5, sub_steps=2)
    monkeypatch.setattr(engine, "_get_node_aerosol", bind)
    monkeypatch.setattr(MassCondensation, "execute", advance)
    with pytest.raises(ValueError, match="injected stage"):
        process.execute(statistical, 4e-5, sub_steps=4)
    assert len(bound) == 1
    for state in (statistical, reference):
        assert state.particles.boxes[0].clock == pytest.approx(2e-5)
    np.testing.assert_array_equal(
        statistical.gas.concentration, reference.gas.concentration
    )
    np.testing.assert_array_equal(
        statistical.particles.boxes[0].packet["node_mass"],
        reference.particles.boxes[0].packet["node_mass"],
    )
    statistical.gas.concentration *= 0.5
    reference.gas.concentration *= 0.5
    process.execute(statistical, 2e-5, sub_steps=2)
    assert len(bound) == 2
    control.execute(reference, 2e-5, sub_steps=2)
    np.testing.assert_array_equal(
        statistical.gas.concentration, reference.gas.concentration
    )


def test_interpolation_anchors_protect_volatile_lane_and_empty_boxes():
    """Keep pure volatile members exact for a permuted material registry."""
    coordinate = np.linspace(0.01, 0.04, 10)
    mass = np.column_stack((coordinate, 1 - coordinate)) * 1e-18
    mass = np.vstack((mass, [0, 1e-18]))
    plan = get_rate_interpolation(mass, np.zeros(len(mass), int), volatile=1)
    np.testing.assert_array_equal(plan.anchors, [0, 9, 10])
    assert plan.left[-1] == plan.right[-1] == 10
    np.testing.assert_allclose(
        mass[plan.left]
        + plan.weight[:, None] * (mass[plan.right] - mass[plan.left]),
        mass,
        rtol=1e-14,
    )
    assert not len(
        get_rate_interpolation(mass[:0], np.array([], int), 1).anchors
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_guarded_gpu_mode_restart_and_native_default(device):
    """Resume identical anchor geometry and reject a different proposal mode."""
    wp = pytest.importorskip("warp")
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    base, aggregate, _ = _make_case(
        compressed=True, water_index=0, pairs=((2, 1),)
    )
    process = MassCondensation(
        base.condensation_strategy,
        statistical_water_index=0,
        statistical_gpu_rate_mode="interpolated",
    )
    process.statistical_flank_intervals = 8
    with process.prepare(aggregate, device=device, time_step=1e-4) as owner:
        assert (
            owner._bindings["condensation"].prepared.statistical_proposal
            is not None
        )
        owner.step()
        saved = owner.checkpoint()
        owner.update_gas(np.array([[1e-5, 5e-4, 0.0]]))
        owner.step()
        expected = owner.snapshot()
    with process.resume(saved, device=device) as resumed:
        resumed.update_gas(np.array([[1e-5, 5e-4, 0.0]]))
        resumed.step()
        result = resumed.snapshot()
    np.testing.assert_array_equal(
        result.particles.boxes[0].packet["node_mass"],
        expected.particles.boxes[0].packet["node_mass"],
    )
    np.testing.assert_array_equal(
        result.gas.concentration, expected.gas.concentration
    )
    with pytest.raises(ValueError, match="configuration"):
        base.resume(saved, device=device)
    with base.prepare(aggregate, device=device, time_step=1e-4) as full:
        assert (
            full._bindings["condensation"].prepared.statistical_proposal is None
        )


def test_interpolated_mode_rejects_unqualified_multivapor():
    """Reject unsupported maps at preparation with a clear capability boundary."""
    pytest.importorskip("warp")
    process, aggregate, _ = _make_case()
    with pytest.raises(ValueError, match="rate_mode"):
        MassCondensation(
            process.condensation_strategy, statistical_gpu_rate_mode="unknown"
        )
    process.statistical_gpu_rate_mode = "interpolated"
    with pytest.raises(ValueError, match="one mapped vapor"):
        process.prepare(aggregate, device="cpu", time_step=1e-4)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_interpolated_interior_evaporates_at_kohler_maximum(device):
    """Both anchors grow while the center lies above the gas vapor pressure."""
    wp = pytest.importorskip("warp")
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    from particula import Aerosol
    from particula.particles import (
        StatisticalParticleBox,
        StatisticalParticleData,
    )
    from particula.particles._statistical.condensation_shape import (
        _get_shape_packet,
    )
    from particula.util.constants import GAS_CONSTANT

    process, template, _ = _make_case(pairs=((1, 1),))
    # The water equilibrium pressures are 1.00452426, 1.00452866 and
    # 1.00452454 Pa for these three points on the Köhler curve.
    template.gas.concentration[0, 1] = (
        1.00452660149 * 0.018 / (GAS_CONSTANT * 298.0)
    )
    mass = np.column_stack(
        (
            np.full(3, 1e-19),
            np.array([8.28831653, 8.93384502, 9.62964996]) * 1e-18,
        )
    )
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1400.0]),
        np.array([0]),
        np.array([0]),
        np.array([0, 0]),
        mass[[[0, 1], [2, 1]]],
        np.array([[1 / 3, 2 / 3]] * 2),
        np.array([10, 10]),
    )
    original = StatisticalParticleData(
        (StatisticalParticleBox.from_packet(packet),),
        ("organic",),
        np.ones(1),
        1,
        0,
    )
    gains = []
    for mode in ("full", "interpolated"):
        state = Aerosol(
            particles=original.copy(),
            gas=template.gas.copy(),
            environment=template.environment.copy(),
        )
        process.statistical_gpu_rate_mode = mode
        with process.prepare(state, device=device, time_step=0.0001) as owner:
            if mode == "interpolated":
                assert (
                    owner._bindings[
                        "condensation"
                    ].prepared.statistical_proposal
                    is not None
                )
            owner.step()
            result = owner.snapshot().particles.boxes[0].packet["node_mass"]
            gains.append(result[:, :, 1] - packet["node_mass"][:, :, 1])
    assert (gains[0][:, 0] > 0).all() and (gains[0][:, 1] < 0).all()
    np.testing.assert_array_equal(gains[1], gains[0])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_direct_interpolated_closes_mapped_vapor_budget(device):
    """Check aggregate gas closure with independently bound direct nodes."""
    wp = pytest.importorskip("warp")
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    from particula.gpu.species_mapping import prepare_condensation_species_map
    from particula.gpu.statistical_condensation import (
        WarpStatisticalCondensation,
    )

    process, aggregate, _ = _make_case(compressed=True, pairs=((2, 0),))
    process.statistical_gpu_rate_mode = "interpolated"
    process.statistical_flank_intervals = 8
    carrier = WarpStatisticalCondensation(
        aggregate.particles,
        device=device,
        flank_intervals=8,
        rate_mode="interpolated",
    )
    with process.prepare(aggregate, device=device, time_step=1e-5) as fixture:
        state = fixture._bindings["condensation"].state.state
        binding = prepare_condensation_species_map(
            carrier.nodes,
            state.gas,
            gas_names=aggregate.gas.name,
            species_map=process.condensation_strategy.species_map,
        )
        result, transfer = carrier.step(
            state.gas,
            None,
            None,
            1e-5,
            environment=state.environment,
            species_binding=binding,
            thermodynamics=state.thermodynamics,
            activity_surface=state.activity_surface,
            surface_tension=state.surface_tension,
            mass_accommodation=state.mass_accommodation,
            diffusion_coefficient_vapor=state.diffusion_coefficient_vapor,
        )
        assert result is carrier and np.any(transfer.numpy() != 0)
        before = aggregate.particles.species_mass_inventory[0, 0]
        delta = carrier.to_cpu().species_mass_inventory[0, 0] - before
        np.testing.assert_allclose(
            delta,
            (
                aggregate.gas.concentration[0, 2]
                - state.gas.concentration.numpy()[0, 2]
            )
            * aggregate.particles.volume[0],
            rtol=1e-8,
        )
