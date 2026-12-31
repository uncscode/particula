"""Signed inventory regressions for native resolved coagulation."""

from math import fsum

import numpy as np
import particula as par
import pytest
from particula.dynamics.coagulation.coagulation_strategy import _native_step
from particula.extension_fields import ExtensionFields

_WEIGHT = 2.0**38
_RESIDUAL = 2.0**-53


@pytest.mark.parametrize(
    ("seed", "swap", "residual"),
    [
        (510, False, _RESIDUAL),
        (510, True, _RESIDUAL),
        (510, False, 0.125),
        (21, False, _RESIDUAL),
        (250, False, _RESIDUAL),
    ],
)
def test_signed_merger_and_subsequent_removal(seed, swap, residual):
    """Real selections retain a small net tag and fractional charge."""
    radii = np.array([16.0, 20.0, 25.0, 30.0]) * 1e-9
    masses = (4 * np.pi / 3 * 1000 * radii**3)[:, None] * np.array(
        [[0.4, 0.6], [0.5, 0.5], [0.7, 0.3], [0.2, 0.8]]
    )
    tags = np.array([0.5 + residual, 0.0, -1.5, 1.0])
    if swap:
        tags[[0, 2]] = tags[[2, 0]]
    charge = tags.copy() if seed == 250 else np.array([2.0, -2.0, 2.0, -2.0])
    particles = par.particles.create_resolved_particle_data(
        masses=masses,
        density=[1000.0, 1000.0],
        charge=charge.copy(),
        population=[_WEIGHT] * 4,
        volume=0.25,
    )
    aerosol = par.Aerosol(
        particles=particles,
        gas=par.gas.GasData(["inert"], [0.04], [[0.0]], [False]),
        environment=par.gas.EnvironmentData([298.15], [101325.0], [[0.0]]),
    )
    aerosol.fields.add(
        par.FieldSpec(
            "lab.tag", ("box", "particle"), "1", particle_policy="additive"
        ),
        tags[None, :],
    )
    strategy = par.dynamics.ChargedCoagulationStrategy(
        "particle_resolved",
        par.dynamics.CoulombGopalakrishnan2012KernelStrategy(),
    )
    strategy.use_direct_kernel = True
    strategy.random_generator = np.random.default_rng(seed)
    strategy.particle_resolved_radius = np.array([1, 18, 23, 27, 50]) * 1e-9
    par.dynamics.Coagulation(strategy).execute(
        aerosol, time_step=8.0 if seed == 250 else 2.0
    )

    counts = particles.population[0]
    expected = np.full(4, _WEIGHT)
    if seed != 21:
        expected[[0, 2]] = 0
    np.testing.assert_array_equal(counts, expected)
    for original, merged in (
        (charge, particles.charge[0]),
        (tags, aerosol.fields["lab.tag"][0]),
    ):
        result = original.copy()
        if seed != 21:
            result[[0, 2]] = 0
            result[3] = fsum(original[[0, 2, 3]])
        np.testing.assert_array_equal(merged, result)
        assert fsum(merged * counts) == fsum(original) * _WEIGHT

    par.dynamics.Dilution(par.dynamics.DilutionStrategy(np.log(2.0))).execute(
        aerosol, time_step=1.0
    )
    ledger = aerosol.fields.inventory_changes("lab.tag")
    np.testing.assert_array_equal(ledger["removal"], [residual * _WEIGHT / 2])
    np.testing.assert_array_equal(ledger["source"], [0.0])


def _grouped_case(charges):
    particle = par.particles.create_resolved_particle_data(
        masses=np.full((len(charges), 2), 1e-18),
        density=[1000.0, 1000.0],
        charge=charges.copy(),
        population=np.ones(len(charges)),
        volume=4.0,
    )
    fields = ExtensionFields(
        {"box": 1, "particle": len(charges), "particle_species": 2}
    )
    fields.add(
        par.FieldSpec(
            "lab.vector",
            ("box", "particle", "particle_species"),
            "1",
            particle_policy="additive",
        ),
        np.column_stack((-charges, np.arange(1.0, len(charges) + 1)))[None],
    )
    return particle, fields


@pytest.mark.parametrize("reverse", [False, True])
def test_interleaved_recipients_sum_each_component(reverse):
    """Interleaved groups, one simple pair and an untouched slot stay local."""
    small = 0.5 + _RESIDUAL
    charges = np.array([small, -small, 2, -1.5, 1.5, 1, -1, 4, 9.0])
    particle, fields = _grouped_case(charges)
    pairs = np.array([[0, 5], [1, 6], [2, 7], [3, 5], [4, 6]])
    if reverse:
        pairs = pairs[::-1]
    vector = fields["lab.vector"]
    before = vector.copy()
    _native_step._merge(particle, np.arange(9), pairs, fields)
    assert fields["lab.vector"] is vector
    np.testing.assert_array_equal(particle.population, [[0] * 5 + [1] * 4])
    np.testing.assert_array_equal(vector[0, :5], 0)
    for group in ([0, 3, 5], [1, 4, 6], [2, 7], [8]):
        target = group[-1]
        assert particle.charge[0, target] == fsum(charges[group])
        np.testing.assert_array_equal(
            vector[0, target], [fsum(lane) for lane in before[0, group].T]
        )


def test_partial_overflow_with_finite_recipient():
    """Two large donors can cancel the original recipient's opposite sign."""
    limit = np.finfo(float).max
    particle, fields = _grouped_case(np.array([limit, limit, -limit]))
    _native_step._merge(particle, np.arange(3), [[0, 2], [1, 2]], fields)
    np.testing.assert_array_equal(particle.charge, [[0, 0, limit]])
    np.testing.assert_array_equal(fields["lab.vector"][0, 2], [-limit, 6])


@pytest.mark.parametrize("overflow", ["charge", "field"])
def test_merger_overflow_rejects_before_publication(overflow):
    """A nonfinite result cannot retire donors or publish any field."""
    particle, fields = _grouped_case(np.ones(3))
    vector = fields["lab.vector"]
    target = particle.charge if overflow == "charge" else vector[:, :, 1]
    target[:] = np.finfo(float).max
    arrays = (particle.population, particle.masses, particle.charge, vector)
    before = [array.copy() for array in arrays]
    with pytest.raises(ValueError):
        _native_step._merge(particle, np.arange(3), [[0, 2], [1, 2]], fields)
    for array, original in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(array, original)
