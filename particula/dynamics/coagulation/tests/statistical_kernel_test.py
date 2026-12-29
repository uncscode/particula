"""Statistical wet-member material laws against independent native particles."""

import numpy as np
import pytest
from particula.dynamics import (
    BrownianCoagulationStrategy,
    ChargedCoagulationStrategy,
    CombineCoagulationStrategy,
    SedimentationCoagulationStrategy,
    TurbulentDNSCoagulationStrategy,
    TurbulentShearCoagulationStrategy,
    VanDerWaalsCoagulationStrategy,
)
from particula.dynamics.coagulation import charged_kernel_strategy as charged
from particula.dynamics.coagulation.statistical_kernel import (
    get_statistical_kernel,
)
from particula.particles import ParticleData

TEMPERATURE = 285.0
PRESSURE = 90000.0
DISSIPATION = 0.012
AIR_DENSITY = 1.17


def _wet_members():
    """Make three distinct wet radii with correlated composition and charge."""
    radius = np.array([0.45, 0.8, 1.2]) * 1e-6
    density = np.array([1450.0, 2200.0, 1000.0])
    volume_fraction = np.array(
        [[0.12, 0.08, 0.80], [0.15, 0.55, 0.30], [0.6, 0.33, 0.07]]
    )
    member_mass = (
        (4 * np.pi / 3) * radius[:, None] ** 3 * volume_fraction * density
    )
    charge = np.array([1.0, -1.0, 0.0])
    return radius, density, member_mass, charge


def _strategies():
    """Build the four native GPU mechanisms in increasing flag order."""
    kind = "particle_resolved"
    return [
        BrownianCoagulationStrategy(kind),
        ChargedCoagulationStrategy(kind, charged.HardSphereKernelStrategy()),
        SedimentationCoagulationStrategy(kind),
        TurbulentShearCoagulationStrategy(kind, DISSIPATION, AIR_DENSITY),
    ]


@pytest.mark.parametrize(
    "strategy",
    [
        *_strategies(),
        SedimentationCoagulationStrategy(
            "particle_resolved", settling_model="drag"
        ),
        CombineCoagulationStrategy(_strategies()),
        TurbulentDNSCoagulationStrategy(
            "particle_resolved", 0.01, 1.225, 23.0, 0.1
        ),
        VanDerWaalsCoagulationStrategy("particle_resolved", 7e-21, 1.0),
        ChargedCoagulationStrategy(
            "particle_resolved", charged.CoulombGatti2008KernelStrategy()
        ),
    ],
)
def test_encounters_retain_wet_size_and_signed_charge(strategy):
    """Compare diagonal and cross-member rates with a resolved wet population."""
    _, density, member_mass, charge = _wet_members()
    resolved = ParticleData(
        masses=member_mass[None],
        density=density,
        population=np.array([[12.0, 2.0, 3.5]]),
        charge=charge[None],
        volume=np.array([0.2]),
        distribution_type="particle_resolved",
    )
    expected = strategy.kernel(resolved, TEMPERATURE, PRESSURE)
    actual = get_statistical_kernel(
        strategy, member_mass, density, charge, TEMPERATURE, PRESSURE
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0.0)
    np.testing.assert_allclose(actual, actual.T, rtol=2e-12, atol=0.0)
    assert actual[0, 1] > 0.0
    if isinstance(strategy, BrownianCoagulationStrategy):
        assert np.all(np.diag(actual) > 0.0)
    elif isinstance(strategy, SedimentationCoagulationStrategy):
        np.testing.assert_array_equal(np.diag(actual), 0.0)


def test_dispersion_excludes_impossible_self_encounter():
    """A high-charge singleton can collide with a larger neutral sibling."""
    density = np.array([1400.0])
    radii = np.array([40.0, 240.0]) * 1e-9
    mass = (4.0 * np.pi / 3.0 * radii**3 * density[0])[:, None]
    charge = np.array([12.0, 0.0])
    dispersion = VanDerWaalsCoagulationStrategy("particle_resolved", 7e-21, 1.0)
    strategy = CombineCoagulationStrategy([dispersion, _strategies()[2]])
    with pytest.raises(ValueError, match="domain"):
        get_statistical_kernel(
            strategy, mass, density, charge, TEMPERATURE, PRESSURE
        )
    rates = get_statistical_kernel(
        strategy,
        mass,
        density,
        charge,
        TEMPERATURE,
        PRESSURE,
        excluded_groups=np.array([0, -1]),
    )
    assert rates[0, 0] == 0.0
    assert rates[0, 1] == rates[1, 0] > 0.0
    assert rates[1, 1] > 0.0


def test_dispersion_repeated_states_respect_distinct_singleton_lineages():
    """Equal material does not preclude a collision between physical groups."""
    _, density, member_mass, charge = _wet_members()
    mass = member_mass[[0, 0, 1]]
    strategy = VanDerWaalsCoagulationStrategy("particle_resolved", 7e-21, 1.0)
    full = get_statistical_kernel(
        strategy, mass, density, charge[[0, 0, 1]], TEMPERATURE, PRESSURE
    )
    actual = get_statistical_kernel(
        strategy,
        mass,
        density,
        charge[[0, 0, 1]],
        TEMPERATURE,
        PRESSURE,
        excluded_groups=np.array([0, 1, 0]),
    )
    full[[0, 0, 1, 2, 2], [0, 2, 1, 0, 2]] = 0.0
    np.testing.assert_array_equal(actual, full)
    assert actual[0, 1] > 0.0


@pytest.mark.parametrize("singleton", [False, True])
def test_custom_dispersion_sticking_efficiency(singleton):
    """A custom dispersion kernel can suppress sticking for all pairs."""

    class NonStickingDispersion(VanDerWaalsCoagulationStrategy):
        def kernel(self, particle, temperature, pressure):
            """Return zero sticking probability for each physical encounter."""
            return np.zeros((particle.n_particles, particle.n_particles))

    _, density, member_mass, charge = _wet_members()
    strategy = NonStickingDispersion("particle_resolved", 7e-21, 1.0)
    actual = get_statistical_kernel(
        strategy,
        member_mass,
        density,
        charge,
        TEMPERATURE,
        PRESSURE,
        excluded_groups=np.array([0 if singleton else -1, -1, -1]),
    )
    np.testing.assert_array_equal(actual, 0.0)
