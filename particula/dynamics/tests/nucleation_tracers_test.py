"""Count-weighted additive fields during a one-particle nucleation pulse."""

from dataclasses import replace
from fractions import Fraction
from math import fsum

import numpy as np
import pytest
from particula import FieldSpec
from particula._cpu_batch import arrays
from particula.dynamics.tests.native_nucleation_test import fixture, runnable
from particula.util.constants import AVOGADRO_NUMBER


@pytest.fixture(
    params=[None, "cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]
)
def device(request):
    """Keep native CPU coverage independent of Warp availability."""
    if request.param is not None:
        wp = pytest.importorskip("warp")
        if request.param != "cpu" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
    return request.param


def _pulse(weights, tags=None, initial=0.0):
    """Fill all slots in size order and admit one event in one cubic metre."""
    state, config = fixture(volume=1.0, capacity=len(weights))
    state.particles.population[0] = weights
    state.particles.masses[0] = (
        np.arange(1, len(weights) + 1)[:, None] * state.particles.masses[0, 0]
    )
    state.gas.concentration[0, 2] = 8 * 0.2 / AVOGADRO_NUMBER
    process = runnable(state, config)
    process.source_config = replace(
        process.source_config,
        strategy=replace(process.source_config.strategy, coefficient=0.125),
    )
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=1.0,
        source_charge=0.0,
        radius_cubed_relative_error=1.0,
        mean_radius_relative_error=1.0,
        surface_relative_error=1.0,
        diversity_absolute_error=1.0,
    )
    if tags is None:
        return state, process
    scalar = np.array([tags], dtype=float)
    vector = np.stack([np.ones_like(scalar), scalar, scalar * 2], axis=-1)
    for name, values, axes in (
        ("lab.tag", scalar, ("box", "particle")),
        ("lab.vector", vector, ("box", "particle", "particle_species")),
    ):
        state.fields.add(
            FieldSpec(
                name,
                axes,
                "1",
                particle_policy="additive",
                initial_value=initial,
                minimum=initial,
                maximum=2.0,
            ),
            values,
        )
    return state, process


def _advance(state, process, device):
    if device is None:
        return process.execute(state, time_step=1.0)
    with process.prepare(state, device=device, time_step=1.0) as sim:
        sim.step()
        return sim.snapshot()


@pytest.mark.parametrize("large,small", [(100, 1), (1e16, 1), (1e8, 0.1)])
def test_rare_tags_survive_resampling(device, large, small):
    """Three rare donors carry all tags, even below the dominant count's ULP."""
    state, process = _pulse([large, small, small, small], [0, 1, 1, 1])
    result = _advance(state, process, device)
    counts = result.particles.population
    np.testing.assert_allclose(
        counts @ result.fields["lab.tag"].T, 3 * small, rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        counts @ result.fields["lab.vector"][0],
        [[large + 3 * small, 3 * small, 6 * small]],
        rtol=2e-14,
        atol=0,
    )
    for name in result.fields.particle_names():
        np.testing.assert_array_equal(result.fields[name][0, -1], 0)
        for ledger in result.fields.inventory_changes(name).values():
            np.testing.assert_array_equal(ledger, 0)


def test_constant_at_bounds_survives_resampling(device):
    """Counts 1, 2, 3, 1 give three 7/3 survivors and a unit birth."""
    state, process = _pulse([1, 2, 3, 1], [1] * 4, initial=1.0)
    result = _advance(state, process, device)
    np.testing.assert_allclose(
        result.particles.population, [[7 / 3] * 3 + [1]], rtol=2e-15
    )
    np.testing.assert_array_equal(result.fields["lab.tag"], 1)
    np.testing.assert_array_equal(
        result.fields["lab.vector"], [[[1, 1, 2]] * 3 + [[1, 1, 1]]]
    )
    counts = result.particles.population
    np.testing.assert_allclose(
        counts @ result.fields["lab.tag"].T, 8, rtol=2e-15
    )
    np.testing.assert_allclose(
        counts @ result.fields["lab.vector"][0], [[8, 8, 15]], rtol=2e-15
    )
    for name in result.fields.particle_names():
        ledger = result.fields.inventory_changes(name)
        np.testing.assert_array_equal(ledger["source"], 1)
        np.testing.assert_array_equal(ledger["removal"], 0)


@pytest.mark.parametrize(
    "weights,tags,vector",
    [
        ([1e16, 1, 1, 1], [0, 1e-307, 1e-307, 1e-307], True),
        ([1e16, 0.25, 0.25, 0.25], [0, 5e-324, 5e-324, 5e-324], False),
        ([1, 1, 1, 1], [2**54, 1, -(2**54), 0], False),
        ([1, 1, 1, 3], [2**54, 1, -(2**54), 0], True),
        ([1, 1, 1, 1], [1, 1e-14, -1, 0], True),
        # The first product rounds to 1, but the exact net is -2**-54.
        ([1 + 2**-27, 1, 1, 6], [1 - 2**-27, -1, 0, 0], False),
    ],
)
def test_unrepresentable_channel_rejects_before_commit(
    device, weights, tags, vector
):
    """Cancellation and underflow can hide a nonzero net on either side."""
    state, process = _pulse(weights, [1] * 4, initial=1.0)
    axes = ("box", "particle")
    values = np.array([tags], dtype=float)
    if vector:
        axes += ("particle_species",)
        values = np.stack([np.ones_like(values), values, -values], axis=-1)
    state.fields.add(
        FieldSpec("lab.net", axes, "1", particle_policy="additive"), values
    )
    exact = sum(
        Fraction(w) * Fraction(t) for w, t in zip(weights, tags, strict=True)
    )
    assert float(exact) != 0
    before = {name: value.copy() for name, value in arrays(state).items()}
    if device is None:
        with pytest.raises(ValueError, match="resampling"):
            process.execute(state, time_step=1.0)
    else:
        with process.prepare(state, device=device, time_step=1.0) as sim:
            sim.step()
            with pytest.raises(ValueError, match="resampling"):
                sim.synchronize()
            fields = sim._extension_fields
            particles = sim._session.particles
            for name, value in {
                "particles.population": particles.population,
                "particles.masses": particles.masses,
                "particles.charge": particles.charge,
                "particles.volume": particles.volume,
                "gas.concentration": sim._session.gas.concentration,
                **fields.arrays,
                **fields.ledgers,
            }.items():
                np.testing.assert_array_equal(value.numpy(), before[name])
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(value, before[name])


def test_invalid_donor_rejected_before_remap(device):
    """A real violation must not disappear into a weighted average."""
    state, process = _pulse([1, 2, 3, 1], [1] * 4, initial=1.0)
    state.fields["lab.tag"][0, 1] = np.nextafter(1.0, 0.0)
    before = {name: value.copy() for name, value in arrays(state).items()}
    with pytest.raises(ValueError, match="below its minimum"):
        if device is None:
            process.execute(state, time_step=1.0)
        else:
            process.prepare(state, device=device, time_step=1.0)
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(value, before[name])


@pytest.mark.parametrize("tags", [[1, -1, 1, 0], [1, -1, -3, 1]])
def test_signed_channels_can_balance_exactly(device, tags):
    """A signed sum of one or zero remains representable after merging."""
    weights = [1, 1, 1, 3]
    state, process = _pulse(weights, [1] * 4, initial=1.0)
    state.fields.add(
        FieldSpec(
            "lab.net", ("box", "particle"), "1", particle_policy="additive"
        ),
        np.array([tags], dtype=float),
    )
    result = _advance(state, process, device)
    actual = sum(
        Fraction(w) * Fraction(t)
        for w, t in zip(
            result.particles.population[0],
            result.fields["lab.net"][0],
            strict=True,
        )
    )
    assert actual == sum(w * t for w, t in zip(weights, tags, strict=True))
    np.testing.assert_array_equal(
        result.fields.inventory_changes("lab.tag")["source"], 1
    )
    for ledger in result.fields.inventory_changes("lab.net").values():
        np.testing.assert_array_equal(ledger, 0)


@pytest.mark.parametrize("dominant", [0, -1])
def test_long_sweep_without_tracers(device, dominant):
    """A donor spanning almost all targets preserves mass in either order."""
    _check_long_sweep(device, dominant, 1e-21, 0.0)


@pytest.mark.warp
@pytest.mark.parametrize(
    "mass,charge", [(1e-18, 0.0), (1e-21, 1.0), (1e-21, -1.0)]
)
def test_warp_long_sweep_diagnostics(mass, charge):
    """Repeated additions must not trigger false mass or charge failures."""
    pytest.importorskip("warp")
    _check_long_sweep("cpu", 0, mass, charge)


def _check_long_sweep(device, dominant, mass, charge):
    size = 65536
    counts = np.ones(size)
    counts[dominant] = 2e10
    state, process = _pulse(counts)
    state.particles.masses[:] = [mass, 0, 0]
    state.particles.charge[:] = charge
    result = _advance(state, process, device)
    # The final slot is the newborn. All original mass is in the survivors.
    weights = result.particles.population[0, :-1]
    masses = result.particles.masses[0, :-1, 0]
    expected = 2e10 + size - 1
    assert result.particles.population[0, -1] == 1
    np.testing.assert_allclose(fsum(weights), expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        fsum(weights * masses), expected * mass, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        fsum(weights * result.particles.charge[0, :-1]),
        expected * charge,
        rtol=1e-12,
        atol=0,
    )
