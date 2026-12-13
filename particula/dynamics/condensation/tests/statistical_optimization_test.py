"""CPU substep ownership and full-rate GPU statistical condensation checks."""

import numpy as np
import pytest
from particula.dynamics import MassCondensation
from particula.dynamics.condensation import statistical_condensation as engine
from particula.dynamics.condensation.tests.statistical_condensation_test import (
    _make_case,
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


def test_pruned_interpolated_gpu_rate_mode_is_not_accepted():
    """Removed statistical_gpu_rate_mode keyword raises TypeError cleanly."""
    base, _, _ = _make_case()
    with pytest.raises(TypeError, match="statistical_gpu_rate_mode"):
        MassCondensation(
            base.condensation_strategy,
            statistical_gpu_rate_mode="interpolated",  # type: ignore[call-arg]
        )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_full_gpu_rate_evaluates_kohler_maximum_direction_accurately(device):
    """Endpoints grow while the Köhler maximum center evaporates under full rates."""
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
    state = Aerosol(
        particles=original.copy(),
        gas=template.gas.copy(),
        environment=template.environment.copy(),
    )
    with process.prepare(state, device=device, time_step=0.0001) as owner:
        owner.step()
        result = owner.snapshot().particles.boxes[0].packet["node_mass"]
        gains = result[:, :, 1] - packet["node_mass"][:, :, 1]
    assert (gains[:, 0] > 0).all() and (gains[:, 1] < 0).all()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_direct_statistical_carrier_closes_mapped_vapor_budget(device):
    """Check aggregate gas closure with independently bound direct nodes."""
    wp = pytest.importorskip("warp")
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    from particula.gpu.kernels.tests.condensation_native_test import _state
    from particula.gpu.species_mapping import prepare_condensation_species_map
    from particula.gpu.statistical_condensation import (
        WarpStatisticalCondensation,
    )
    from particula.particles import StatisticalParticleData

    config = _state(device, scenario="disabled")
    particles = config.cpu_p
    particles.masses[particles.population == 0] = 0
    particles.density[-1] = 1000.0
    stat = StatisticalParticleData.from_resolved(
        particles, species=("one", "two"), water_index=2
    )
    carrier = WarpStatisticalCondensation(
        stat, device=device, flank_intervals=4
    )
    assert carrier.resident.device == device
    binding = prepare_condensation_species_map(
        carrier.nodes,
        config.g,
        gas_names=config.cpu_g.name,
        species_map=config.kwargs["species_binding"].species_map,
    )
    options = dict(config.kwargs, species_binding=binding)
    del options["scratch_buffers"]
    before_gas = config.g.concentration.numpy().copy()
    before_inv = np.column_stack(
        (stat.species_mass_inventory, stat.water_mass_inventory)
    )
    carrier.step(config.g, **options)
    restored = carrier.to_cpu()
    after_gas = config.g.concentration.numpy()
    after_inv = np.column_stack(
        (restored.species_mass_inventory, restored.water_mass_inventory)
    )
    for gas_idx, particle_idx in config.pairs:
        if config.cpu_g.partitioning[gas_idx]:
            delta_p = after_inv[:, particle_idx] - before_inv[:, particle_idx]
            delta_g = (
                after_gas[:, gas_idx] - before_gas[:, gas_idx]
            ) * stat.volume
            np.testing.assert_allclose(
                delta_p, -delta_g, rtol=1e-11, atol=1e-24
            )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_snapshot_builds_each_moment_once(device, monkeypatch):
    """Check one integration per changed box and detached, validated results."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    from particula import Aerosol
    from particula.particles._statistical import condensation_shape

    process, initial, _ = _make_case(compressed=True, pairs=((2, 0),))
    with process.prepare(initial, device=device, time_step=2e-5) as owner:
        owner.step()
        integrations = []
        integrate = condensation_shape._get_shape_packet

        def record_integration(*args, **kwargs):
            """Count moment evaluations in restore and cache validation."""
            integrations.append(1)
            return integrate(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_get_shape_packet", record_integration)
            patch.setattr(
                condensation_shape, "_get_shape_packet", record_integration
            )
            first = owner.snapshot()
        assert len(integrations) == first.particles.n_boxes
        first.particles.validate_representation()
        packet = first.particles.boxes[0].packet
        original = packet["target"].copy()
        packet["target"][:] = -1.0
        with pytest.raises(ValueError, match="inconsistent statistical shape"):
            Aerosol(
                particles=first.particles,
                gas=first.gas,
                environment=first.environment,
            )
        second = owner.snapshot()
        np.testing.assert_array_equal(
            second.particles.boxes[0].packet["target"], original
        )
        assert second.fields is not first.fields
        assert not second.fields.specs


def test_restore_checks_shared_box_metadata():
    """Reject corrupt volumes even when every individual box is valid."""
    process, initial, _ = _make_case(compressed=True)
    layout, nodes = engine._get_node_aerosol(process, initial)
    layout.template.volume[0] = 0.0
    with pytest.raises(ValueError, match="finite positive volume"):
        layout.restore(nodes.particles, 0.0)
