"""Trace fixed-bin drag through wall loss and sedimentation on CPU."""

import numpy as np
import particula as par
import pytest
from particula.dynamics.coagulation.sedimentation_kernel import _drag_speeds
from particula.dynamics.wall_loss.rate import (
    get_charged_wall_loss_rate,
    get_rectangle_wall_loss_rate,
    get_spherical_wall_loss_rate,
)


def _dust(kind="discrete"):
    """Leave the middle bin without material to exercise slot selection."""
    radius = np.array([2e-6, 0, 40e-6])
    return par.particles.ParticleData(
        masses=(4 / 3 * np.pi * 2650 * radius**3)[None, :, None],
        density=np.array([2650.0]),
        population=np.array([[10.0, 0, 20.0]]),
        charge=np.zeros((1, 3)),
        volume=np.array([1.0]),
        distribution_type=kind,
        radius_grid=np.array([2e-6, 4e-6, 40e-6])
        if kind == "continuous_pdf"
        else None,
    )


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize(
    "geometry",
    [
        "spherical",
        "rectangular",
        "cylindrical",
        "charged",
        "coupled_spherical",
        "coupled_rectangular",
        "coupled_cylindrical",
    ],
)
def test_wall_shape_preserves_bin_alignment_and_diffusion(geometry, kind):
    """Scaling settling alone is equivalent to changing Stokes density."""
    particle = _dust(kind)
    options = {"wall_eddy_diffusivity": 0.01, "distribution_type": kind}
    if geometry.endswith("rectangular"):
        options["chamber_dimensions"] = (1.0, 1.2, 0.8)
    else:
        options["chamber_radius"] = 0.5
    if geometry.endswith("cylindrical"):
        options["chamber_height"] = 1.0
    if geometry.startswith("coupled"):
        options.update(field_axis="y", wall_electric_field=25.0)
    if geometry == "charged":
        options["chamber_geometry"] = "spherical"
    build = par.dynamics.WallLossFactory().get_strategy
    sphere = build(geometry, options)
    chi = np.array([1.0, 5.0, 1.4])
    shaped = build(geometry, dict(options, shape_factor=chi))
    chi[:] = 1
    material = [0, 2]
    radius = particle.radii[0, material]
    expected = sphere.loss_coefficient_for_particles(
        radius, np.array([2650, 2650 / 1.4]), 298.15, 101325
    )
    coeff = shaped.loss_coefficient(particle, 298.15, 101325)
    np.testing.assert_allclose(coeff[material], expected, rtol=1e-13, atol=0)
    assert coeff[1] == 0
    baseline = sphere.loss_coefficient(particle, 298.15, 101325)
    assert coeff[2] < baseline[2]
    sphere.shape_factor = np.ones(3)
    np.testing.assert_array_equal(
        sphere.loss_coefficient(particle, 298.15, 101325), baseline
    )
    initial = particle.population.copy()
    shaped.step(particle, 298.15, 101325, 0.1)
    np.testing.assert_array_equal(
        particle.population, initial - coeff * initial * 0.1
    )


def test_wall_rate_helpers_apply_shape_only_to_settling():
    """Apply the same Stokes equivalence in the standalone rate APIs."""
    radius = np.array([1e-8, 3e-6])
    factor = np.array([2.0, 1.4])
    for function, extra in [
        (
            get_charged_wall_loss_rate,
            dict(
                particle_charge=np.ones(2),
                chamber_geometry="rectangular",
                chamber_dimensions=(1, 1, 1),
                wall_electric_field=5.0,
            ),
        ),
        (get_rectangle_wall_loss_rate, dict(chamber_dimensions=(1, 1, 1))),
        (get_spherical_wall_loss_rate, dict(chamber_radius=1)),
    ]:
        args = dict(
            wall_eddy_diffusivity=0.1,
            particle_radius=radius,
            particle_concentration=np.ones(2),
            temperature=298.15,
            pressure=101325,
            **extra,
        )
        np.testing.assert_allclose(
            function(**args, particle_density=2650, shape_factor=factor),
            function(**args, particle_density=2650 / factor),
            atol=0,
            rtol=1e-13,
        )


@pytest.mark.parametrize("model", ["stokes", "drag"])
def test_nested_sedimentation_keeps_geometric_area_and_efficiency(model):
    """Use original radii in E and area even after the material mask."""
    particle = _dust()
    factor = np.array([1.0, 4.0, 1.6])
    options = dict(
        distribution_type="discrete",
        settling_model=model,
        collision_efficiency=lambda small, large: small / large,
    )
    build = par.dynamics.CoagulationFactory().get_strategy
    strategy = build("sedimentation", dict(options, shape_factor=factor))
    combine = par.dynamics.CombineCoagulationStrategy
    combined = combine([combine([strategy])])
    kernel = combined.kernel(particle, 298.15, 101325)
    radius = particle.radii[0, [0, 2]]
    density = np.mean(particle.effective_density[0, [0, 2]])
    if model == "drag":
        speed = _drag_speeds(radius, density, 298.15, 101325, factor[[0, 2]])
    else:
        speed = (
            par.particles.get_particle_settling_velocity_via_system_state(
                radius, density, 298.15, 101325
            )
            / factor[[0, 2]]
        )
    expected = (
        np.pi
        * radius.sum() ** 2
        * abs(speed[1] - speed[0])
        * radius[0]
        / radius[1]
    )
    np.testing.assert_allclose(
        kernel,
        [[0, 0, expected], [0, 0, 0], [expected, 0, 0]],
        rtol=1e-13,
        atol=0,
    )
    sphere = build("sedimentation", options).kernel(particle, 298.15, 101325)
    assert kernel[0, 2] < sphere[0, 2]
    strategy.shape_factor = np.ones(3)
    np.testing.assert_array_equal(
        combined.kernel(particle, 298.15, 101325), sphere
    )


@pytest.mark.parametrize("wall", [False, True])
def test_shape_rejection_precedes_mutation(wall):
    """Resolved slots change identity. Binned factors need the full layout."""
    cls = (
        par.dynamics.SphericalWallLossStrategy
        if wall
        else par.dynamics.SedimentationCoagulationStrategy
    )
    args = dict(wall_eddy_diffusivity=0.01, chamber_radius=1) if wall else {}
    with pytest.raises(ValueError, match="scalar shape_factor"):
        cls(
            **args,
            distribution_type="particle_resolved",
            shape_factor=np.ones(3),
        )
    with pytest.raises(ValueError, match="shape_factor"):
        cls(**args, distribution_type="discrete", shape_factor=0.99)
    strategy = cls(
        **args, distribution_type="discrete", shape_factor=np.ones(2)
    )
    particle = _dust()
    before = particle.population.copy()
    with pytest.raises(ValueError, match="one value per bin"):
        strategy.step(particle, 298.15, 101325, 0.1)
    np.testing.assert_array_equal(particle.population, before)


@pytest.mark.parametrize("wall", [False, True])
@pytest.mark.parametrize("duration", [None, 0.0, 0.01])
def test_statistical_shape_preflight_even_without_material(wall, duration):
    """A mutated bin configuration cannot advance empty statistical boxes."""
    from particula.particles.tests.statistical_particle_data_test import (
        _build_test_aerosol,
        _fit_test_population,
        _make_singleton_fixture,
    )

    source = _make_singleton_fixture()
    source.masses.fill(0)
    source.population.fill(0)
    source.charge.fill(0)
    aerosol = _build_test_aerosol(
        _fit_test_population(source, capacity=2, buffer_capacity=1)
    )
    if wall:
        strategy = par.dynamics.SphericalWallLossStrategy(
            0.1, 1.0, shape_factor=np.ones(2)
        )
        process = par.dynamics.WallLoss(strategy)
    else:
        strategy = par.dynamics.SedimentationCoagulationStrategy(
            "discrete", shape_factor=np.ones(2)
        )
        process = par.dynamics.Coagulation(strategy)
    strategy.distribution_type = "particle_resolved"
    with pytest.raises(ValueError, match="scalar shape_factor"):
        if duration is None:
            process.rate(aerosol)
        else:
            process.execute(aerosol, duration)


@pytest.mark.parametrize(
    "geometry", ["spherical", "charged", "coupled_cylindrical"]
)
def test_wall_builder_shape_keys_and_setter(geometry):
    """The public key check accepts the same shape setting as the builder."""
    builder = par.dynamics.WallLossFactory().get_builders()[geometry]
    parameters = dict(
        wall_eddy_diffusivity=0.1, chamber_radius=0.5, shape_factor=1.4
    )
    if geometry == "charged":
        parameters.update(chamber_geometry="spherical")
    if geometry == "coupled_cylindrical":
        parameters.update(
            chamber_height=1.0, field_axis="y", wall_electric_field=0.0
        )
    builder.check_keys(parameters)
    with pytest.raises(ValueError, match="invalid parameter"):
        builder.check_keys(dict(parameters, shape_factor_units="m"))
    builder.set_parameters(parameters)
    assert builder.build().shape_factor == 1.4
    factor = np.array([1.2, 1.6])
    builder.set_shape_factor(factor)
    factor[:] = 1
    np.testing.assert_array_equal(builder.build().shape_factor, [1.2, 1.6])
