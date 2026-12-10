"""Independent integrals and partial-evaporation refinement oracles."""

import numpy as np
import pytest
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.particles import (
    StatisticalParticleBox,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles._statistical.condensation_shape import (
    _get_shape_packet,
)


def _one_flank():
    """Create one increasing mass flank with analytic number density 2t."""
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.array([0]),
        np.array([1]),
        np.array([0]),
        np.array([[[1.0, 0.06], [8.0, 0.12]]]) * 1e-18,
        np.array([[1 / 3, 2 / 3]]),
        np.array([43]),
    )
    box = StatisticalParticleBox.from_packet(packet)
    box.row_ids[:] = 71
    return StatisticalParticleData((box,), ("organic",), np.array([1.0]), 2, 1)


@pytest.mark.parametrize("intervals", [1, 4, 16])
def test_affine_shape_matches_dense_integral_and_balanced_draw(intervals):
    """Compare nonlinear diameter, continuous CDFs and per-seed conserved kg."""
    fit = _one_flank()
    layout, nodes = StatisticalCondensationLayout.from_particles(
        fit, flank_intervals=intervals
    )
    # Give every node an identical, exactly known per-member material addition.
    live = nodes.population > 0
    nodes.masses[live] += np.array([0.5, 0.02]) * 1e-18
    result = layout.restore(nodes, 1)
    probability = (np.arange(100000) + 0.5) / 100000
    reference = (1.5 + 7 * np.sqrt(probability)) * 1e-18
    diameter = np.cbrt(6 * reference / (np.pi * 1500))
    mean = np.average(diameter, weights=reference)
    assert result.get_mass_weighted_diameter()[0] == pytest.approx(
        mean, rel=1e-8, abs=0
    )
    grid = np.linspace(diameter.min(), diameter.max(), 21)
    curves = result.get_distributions(0, grid, [0.5, 1])
    np.testing.assert_allclose(
        curves["number"], (diameter[:, None] <= grid).mean(0), atol=6e-6, rtol=0
    )
    before = result.boxes[0].rng.copy()
    for seed in (1, 45, 77):
        draw = result.materialize(0, seed=seed)
        np.testing.assert_allclose(
            draw.species_mass_inventory[0],
            np.r_[
                result.species_mass_inventory[0], result.water_mass_inventory
            ],
            rtol=2e-14,
            atol=0,
        )
        assert draw.population.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(result.boxes[0].rng, before)


def test_partial_retirement_converges_to_continuous_survival():
    """A known evaporation front crosses a broad dry-only triangle flank."""
    fit = _one_flank()
    packet = fit.boxes[0].packet
    # Dry-only shape. Water would keep the physical particle alive.
    dry_mass = packet["node_mass"].copy()
    dry_mass[:, :, 1] = 0
    fit.boxes[0].packet = _get_shape_packet(
        packet["registry"],
        packet["rho"],
        packet["row"],
        packet["charge"],
        packet["edge_group"],
        dry_mass,
        packet["node_count"],
        packet["draws"],
    )
    threshold = 3.4
    front = (threshold - 1) / 7
    survival = 1 - front**2
    errors = []
    for intervals in (1, 8, 64):
        layout, nodes = StatisticalCondensationLayout.from_particles(
            fit, flank_intervals=intervals
        )
        nodes.masses[:, :, 0] = np.maximum(
            0.0, nodes.masses[:, :, 0] - threshold * 1e-18
        )
        lost = nodes.masses.sum(2) == 0
        nodes.population[lost] = 0
        nodes.charge[lost] = 0
        current = layout.restore(nodes, 1.0)
        count = current.population.sum()
        assert current.charge_inventory[0] == pytest.approx(count)
        assert abs(count - survival) <= 1 / intervals
        errors.append(abs(count - survival))
    assert errors[-1] < 0.01 and errors[0] > 0.1


def test_handoff_preserves_initialized_regroup_target_and_row_identity():
    """An unchanged parcel keeps its source row ID and the previous monitor value."""
    fit = _one_flank()
    fit.boxes[0].packet["controller"] = np.array(True)
    fit.boxes[0].allocation[0] = 0.75
    pair = StatisticalParticleTransport.from_populations(fit)
    new = pair.to_statistical_particles(0)
    np.testing.assert_array_equal(new.boxes[0].row_ids, [71])
    assert new.boxes[0].allocation[0] == 0.75
    assert pair.regroup(0, target=0.0, threshold=20).gap == 30.0
