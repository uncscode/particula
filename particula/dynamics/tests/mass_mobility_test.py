"""Independent transport and inventory checks for aggregate mobility."""

from math import exp, expm1, hypot, pi, sqrt

import numpy as np
import particula as par
import pytest
from scipy.integrate import quad

MASS = 2.17e-18
DIAMETER = 250e-9
LAW = par.dynamics.MassMobility(MASS, DIAMETER, exponent=2.3)
T = 298.15
P = 101325.0
RESOLVED = "particle_resolved"


def _transport(mass, diameter):
    """Calculate air slip, Stokes mobility, and Fuchs transport in SI."""
    mu = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    path = mu / P * sqrt(pi * 8.31446261815324 * T / (2 * 0.0289644))
    kn = 2 * path / diameter
    slip = 1 + kn * (1.257 + 0.4 * exp(-1.1 / kn))
    mobility = slip / (3 * pi * mu * diameter)
    kt = 1.380649e-23 * T
    diffusion = kt * mobility
    settling = mass * 9.80665 * mobility
    speed = sqrt(8 * kt / (pi * mass))
    jump = 8 * diffusion / (pi * speed)
    length = ((diameter + jump) ** 3 - hypot(diameter, jump) ** 3) / (
        3 * diameter * jump
    ) - diameter
    return diffusion, settling, speed, length


def _sphere(mass, diameter):
    """Evaluate the spherical film by adaptive scalar quadrature."""
    diffusion, settling, _, _ = _transport(mass, diameter)
    scale = sqrt(0.1 * diffusion)
    x = pi * settling / (2 * scale)
    debye = quad(lambda t: t / expm1(t), 0, x)[0] / x
    return 6 * scale / pi * debye + 0.75 * settling


def _pair(m1, d1, m2, d2):
    """Sum continuum and free-molecular resistances for unit sticking."""
    a, _, v, g = _transport(m1, d1)
    b, _, w, h = _transport(m2, d2)
    contact = (d1 + d2) / 2
    return 1 / (
        1 / (4 * pi * (a + b) * (contact + hypot(g, h)))
        + 1 / (pi * contact**2 * hypot(v, w))
    )


def _soot(density=1800.0, volume=1e-6):
    return par.particles.create_resolved_particle_data(
        masses=np.full((2, 1), MASS), density=density, volume=volume
    )


def _aerosol(particles):
    return par.Aerosol(
        particles=particles,
        gas=par.gas.GasData(
            name=["air"],
            molar_mass=[0.029],
            concentration=[[0.0]],
            partitioning=[False],
        ),
        environment=par.gas.EnvironmentData(
            temperature=[T], pressure=[P], saturation_ratio=[[0.0]]
        ),
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_measured_soot(mode):
    """Song Table 2 at 250 nm retains the 132 nm material diameter."""
    soot = _soot()
    effective = _soot(6 * MASS / (pi * DIAMETER**3))
    compact = 2 * soot.radii[0, 0]
    assert compact == pytest.approx(132.047303e-9, abs=1e-15)
    for law, diameter in [(None, compact), (LAW, DIAMETER)]:
        wall = par.dynamics.SphericalWallLossStrategy(
            0.1, 1.0, RESOLVED, mobility_diameter=law
        )
        brownian = par.dynamics.BrownianCoagulationStrategy(
            RESOLVED, mobility_diameter=law
        )
        k = wall.loss_coefficient(soot, T, P)
        kernel = brownian.kernel(soot, T, P, algorithm_mode=mode)
        np.testing.assert_allclose(
            k, _sphere(MASS, diameter), rtol=1e-13, atol=0
        )
        np.testing.assert_allclose(
            kernel, _pair(MASS, diameter, MASS, diameter), rtol=1e-13, atol=0
        )
        target = soot if law is None else effective
        np.testing.assert_allclose(
            k,
            par.dynamics.SphericalWallLossStrategy(
                0.1, 1.0, RESOLVED
            ).loss_coefficient(target, T, P),
            rtol=1e-14,
            atol=0,
        )
    np.testing.assert_array_equal(soot.masses, MASS)
    np.testing.assert_array_equal(soot.density, 1800.0)
    np.testing.assert_array_equal(2 * soot.radii, compact)


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize(
    "geometry", ["spherical", "rectangular", "cylindrical"]
)
def test_sparse_grid_and_growth(kind, geometry):
    """Use per-particle mass even off the PDF nodes and after growth."""
    opts = dict(distribution_type=kind, wall_eddy_diffusivity=0.1)
    if geometry == "rectangular":
        opts["chamber_dimensions"] = (1.0, 1.0, 1.0)
    else:
        opts["chamber_radius"] = 1.0
    if geometry == "cylindrical":
        opts["chamber_height"] = 1.0
    build = par.dynamics.WallLossFactory().get_strategy
    wall = build(geometry, dict(opts, mobility_diameter=LAW))
    plain = build(geometry, opts)
    brownian = par.dynamics.CoagulationFactory().get_strategy(
        "brownian", dict(distribution_type=kind, mobility_diameter=LAW)
    )
    particle = par.particles.ParticleData(
        masses=np.array([[[MASS, 0], [0, 0], [MASS, MASS]]]),
        population=np.array([[2.0, 0.0, 5.0]]),
        density=np.array([1800.0, 1000.0]),
        charge=np.zeros((1, 3)),
        volume=np.array([0.1]),
        distribution_type=kind,
        radius_grid=np.array([50e-9, 75e-9, 100e-9])
        if kind == "continuous_pdf"
        else None,
    )
    for extra in [1.0, 3.0]:
        particle.masses[0, 2, 1] = extra * MASS
        masses = MASS * np.array([1.0, 1.0 + extra])
        diameters = DIAMETER * (masses / MASS) ** (1 / 2.3)
        k = wall.loss_coefficient(particle, T, P)
        assert k[1] == 0
        expected = plain.loss_coefficient_for_particles(
            diameters / 2, 6 * masses / (pi * diameters**3), T, P
        )
        np.testing.assert_allclose(k[[0, 2]], expected, rtol=1e-13, atol=0)
        matrix = brownian.kernel(particle, T, P)
        np.testing.assert_array_equal(matrix[1], 0.0)
        assert matrix[0, 2] == pytest.approx(
            _pair(MASS, DIAMETER, masses[1], diameters[1]), rel=1e-13, abs=0
        )
    before = particle.population.copy()
    par.dynamics.WallLoss(wall).execute(_aerosol(particle), 1.0)
    np.testing.assert_allclose(
        particle.population, before * (1 - k), rtol=1e-15
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_resolved_merge_and_daughter(mode, monkeypatch):
    """Equal material volumes with different masses need actual pair rates."""
    from particula.dynamics.coagulation.particle_resolved_step import (
        particle_resolved_method,
    )

    particle = par.particles.create_resolved_particle_data(
        masses=[[MASS, 0], [0, 2 * MASS]], density=[900.0, 1800.0], volume=1e-15
    )
    strategy = par.dynamics.BrownianCoagulationStrategy(
        RESOLVED, mobility_diameter=LAW
    )
    process = par.dynamics.Coagulation(
        par.dynamics.CombineCoagulationStrategy([strategy]), algorithm_mode=mode
    )
    d2 = DIAMETER * 2 ** (1 / 2.3)
    expected = _pair(MASS, DIAMETER, 2 * MASS, d2)

    def select(**kwargs):
        np.testing.assert_allclose(
            kwargs["exact_pair_rates"],
            [[0, expected], [expected, 0]],
            rtol=1e-13,
            atol=0,
        )
        return np.array([[0, 1]])

    monkeypatch.setattr(
        particle_resolved_method,
        "get_particle_resolved_coagulation_step",
        select,
    )
    process.execute(_aerosol(particle), 0.01)
    np.testing.assert_array_equal(
        particle.masses[0], [[0, 0], [MASS, 2 * MASS]]
    )
    d3 = DIAMETER * 3 ** (1 / 2.3)
    expected = _pair(3 * MASS, d3, 3 * MASS, d3)
    np.testing.assert_allclose(
        strategy.kernel(particle, T, P),
        [[0, 0], [0, expected]],
        rtol=1e-13,
        atol=0,
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_statistical_encounter_time(mode, monkeypatch):
    """A fixed waiting ticket separates aggregate and compact collision times."""
    from particula.dynamics.coagulation import statistical_coagulation

    volume = 1e-15
    particles = par.particles.StatisticalParticleData.from_resolved(
        _soot(volume=volume), species=("soot",), capacity=2, buffer_capacity=4
    )
    aerosol = _aerosol(particles)
    strategy = par.dynamics.BrownianCoagulationStrategy(
        RESOLVED, mobility_diameter=LAW
    )
    process = par.dynamics.Coagulation(strategy, algorithm_mode=mode)
    wall = par.dynamics.WallLoss(
        par.dynamics.SphericalWallLossStrategy(
            0.1, 1.0, RESOLVED, mobility_diameter=LAW
        )
    )
    kernel = _pair(MASS, DIAMETER, MASS, DIAMETER)
    np.testing.assert_allclose(
        process.rate(aerosol), -kernel / volume**2, rtol=1e-13
    )
    np.testing.assert_allclose(
        wall.rate(aerosol), -2 * _sphere(MASS, DIAMETER) / volume, rtol=1e-13
    )
    unsupported = par.dynamics.Coagulation(
        strategy, statistical_sampler="size_first"
    )
    with pytest.raises(ValueError, match="full_pairs"):
        unsupported.rate(aerosol)
    with pytest.raises(ValueError, match="full_pairs"):
        unsupported.execute(aerosol, 1.0)
    monkeypatch.setattr(
        statistical_coagulation,
        "get_statistical_ticket",
        lambda *args: 1 - exp(-1),
    )
    # The compact pair collides after 0.825 s, the aggregate after 1.022 s.
    process.execute(aerosol, 0.95)
    assert particles.population.sum() == 2
    process.execute(aerosol, 1.05)
    assert particles.population.sum() == 1


@pytest.mark.parametrize("value", [0, -1, True, np.nan, np.inf, [1.0]])
@pytest.mark.parametrize(
    "key", ["reference_mass", "reference_diameter", "exponent"]
)
def test_invalid_law(key, value):
    """Reject ambiguous or nonphysical calibrations before stepping."""
    with pytest.raises(ValueError, match=key):
        par.dynamics.MassMobility(**{**vars(LAW), key: value})


def test_incompatible_controls():
    """A second drag correction and unsupported electric films fail loudly."""
    with pytest.raises(TypeError, match="MassMobility"):
        par.dynamics.BrownianCoagulationStrategy(
            RESOLVED, mobility_diameter=DIAMETER
        )
    with pytest.raises(ValueError, match="shape_factor"):
        par.dynamics.SphericalWallLossStrategy(
            0.1, 1.0, mobility_diameter=LAW, shape_factor=1.4
        )
    wall = par.dynamics.SphericalWallLossStrategy(
        0.1, 1.0, mobility_diameter=LAW
    )
    with pytest.raises(ValueError, match="shape_factor"):
        wall.shape_factor = np.array([1.0, 1.4])
    with pytest.raises(ValueError, match="mobility_diameter"):
        par.dynamics.WallLossFactory().get_strategy(
            "coupled_spherical",
            dict(
                wall_eddy_diffusivity=0.1,
                chamber_radius=1.0,
                field_axis="x",
                wall_electric_field=0.0,
                mobility_diameter=LAW,
            ),
        )


def test_invalid_mass_and_unrepresentable_radius():
    """Reject negative inputs even when the inverse exponent is even."""
    relation = par.dynamics.MassMobility(MASS, DIAMETER, 0.5)
    with pytest.raises(ValueError, match="particle mass"):
        relation.radius(np.array([-MASS]))
    with pytest.raises(ValueError, match="mobility radius"):
        relation.radius(np.array([1e200]))
    wall = par.dynamics.SphericalWallLossStrategy(
        0.1, 1.0, mobility_diameter=relation
    )
    with pytest.raises(ValueError, match="radius and density"):
        wall.loss_coefficient_for_particles(
            np.array([-1e-7]), np.array([-1800.0]), T, P
        )


@pytest.mark.parametrize("law", [None, LAW])
def test_transport_diagnostics(law):
    """Friction and neutral diffusive Knudsen use the kernel's drag and contact."""
    p = _soot()
    b = par.dynamics.BrownianCoagulationStrategy(
        RESOLVED, mobility_diameter=law
    )
    diameter = DIAMETER if law else (6 * MASS / (pi * 1800)) ** (1 / 3)
    kt = 1.380649e-23 * T
    friction = kt / _transport(MASS, diameter)[0]
    kn = sqrt(2 * kt * MASS) / (friction * diameter)
    np.testing.assert_allclose(
        b.friction_factor(p, T, P), friction, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        b.diffusive_knudsen(p, T, P), kn, rtol=1e-13, atol=0
    )
    p.charge[0] = [1, -1]
    plain = par.dynamics.BrownianCoagulationStrategy(RESOLVED)
    np.testing.assert_array_equal(
        b.coulomb_potential_ratio(p, T), plain.coulomb_potential_ratio(p, T)
    )
    if law is None:
        # The original sphere diagnostic includes electrostatic enhancement.
        assert b.diffusive_knudsen(p, T, P)[0, 1] < kn
    else:
        np.testing.assert_allclose(
            b.diffusive_knudsen(p, T, P), kn, rtol=1e-13, atol=0
        )


@pytest.mark.parametrize("method", ["friction_factor", "diffusive_knudsen"])
def test_aggregate_diagnostics_require_material_rows(method):
    """A free slot has no mobility radius for a direct diagnostic."""
    p = _soot()
    p.masses[0, 0] = 0
    p.population[0, 0] = 0
    b = par.dynamics.BrownianCoagulationStrategy(
        RESOLVED, mobility_diameter=LAW
    )
    with pytest.raises(ValueError, match="particle mass"):
        getattr(b, method)(p, T, P)


@pytest.mark.parametrize(
    "geometry", ["spherical", "rectangular", "cylindrical"]
)
def test_coupled_builder_rejects_mobility_before_any_setters(geometry):
    """An electric film must reject even an explicit null option atomically."""
    builder = par.dynamics.WallLossFactory().get_builders()[
        "coupled_" + geometry
    ]
    options = dict(
        wall_eddy_diffusivity=0.1, field_axis="x", wall_electric_field=10.0
    )
    if geometry == "rectangular":
        options["chamber_dimensions"] = (1.0, 2.0, 3.0)
    else:
        options["chamber_radius"] = 1.0
    if geometry == "cylindrical":
        options["chamber_height"] = 2.0
    builder.set_parameters(options)
    before = vars(builder).copy()
    for relation in (LAW, None, 123):
        invalid = dict(
            options,
            wall_eddy_diffusivity=0.5,
            field_axis="y",
            mobility_diameter=relation,
        )
        for method in [builder.check_keys, builder.set_parameters]:
            with pytest.raises(ValueError, match="mobility_diameter"):
                method(invalid)
            assert vars(builder) == before
        with pytest.raises(ValueError, match="mobility_diameter"):
            builder.set_mobility_diameter(relation)


@pytest.mark.parametrize("wall", [False, True])
def test_fluent_mobility_builder_reset(wall):
    """The relation is already in SI and can be cleared between builds."""
    if wall:
        builder = par.dynamics.WallLossFactory().get_builders()["spherical"]
        options = dict(wall_eddy_diffusivity=0.1, chamber_radius=1.0)
    else:
        builder = par.dynamics.CoagulationFactory().get_builders()["brownian"]
        options = dict(distribution_type=RESOLVED)
    builder.set_parameters(options)
    assert builder.set_mobility_diameter(LAW).build().mobility_diameter == LAW
    assert builder.set_mobility_diameter(None).build().mobility_diameter is None
    with pytest.raises(ValueError, match="mobility_diameter_units"):
        builder.set_parameters(dict(options, mobility_diameter_units="nm"))
