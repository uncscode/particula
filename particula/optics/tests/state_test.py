"""Native optical observations respect all supported population measures."""

import numpy as np
import numpy.testing as npt
import pytest
from particula.optics import (
    OpticalConfig,
    get_mie_efficiencies,
    particle_optics,
    population_optics,
)
from particula.particles import ParticleData
from particula.particles._population import number_density_weights


@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
def test_pdf_uses_radius_grid_as_quadrature_and_optical_size(volume):
    """Compare absorption and extinction with direct PDF integration."""
    grid = np.array([70e-9, 83e-9, 145e-9, 317e-9])
    density = np.array([[5e15, 9e15, 2e15, 1e15]])
    particles = ParticleData(
        # Hold the composition fixed independently of the PDF nodes.
        masses=np.full((1, len(grid), 1), 2e-17),
        density=np.array([1110.0]),
        population=density * volume,
        charge=np.zeros_like(density),
        volume=np.array([volume]),
        distribution_type="continuous_pdf",
        radius_grid=grid,
    )
    wavelength = 500e-9
    index = 1.65 + 0.04j
    config = OpticalConfig([wavelength], particle_index=index)
    result = population_optics(particles, config)
    q = get_mie_efficiencies(grid, wavelength, index)
    for name in ("extinction", "absorption"):
        density_integrand = np.pi * grid**2 * getattr(q, name) * density
        expected = np.trapezoid(density_integrand, grid, axis=-1)
        npt.assert_allclose(getattr(result, name)[:, 0], expected, rtol=3e-14)


@pytest.mark.parametrize("water_factor", [1.0, 8.0, 0.0])
def test_pdf_material_radius_keeps_original_number_measure(water_factor):
    """Follow water uptake or loss without moving the integration nodes.

    Use the volume mixing rule in the optical history guide and integrate
    area times dn/dr on the original grid (population extinction guide).
    The two boxes contain different dry cores. Empty end nodes still set
    the outer integration intervals.
    """
    grid = np.array([40, 70, 93, 155, 270]) * 1e-9
    dn_dr = np.array([[0, 3, 5, 1, 0], [0, 2, 1, 4, 0]]) * 1e15
    volume = np.array([0.5, 4.0])
    dry = np.array([[0.25], [0.75]])
    water = (1 - dry) * water_factor
    density = np.array([1800.0, 1000.0])
    initial_volume = (4 * np.pi / 3) * grid**3
    masses = initial_volume[:, None] * np.stack([dry, water], axis=-1) * density
    masses[:, 0] = 0  # The other empty tail retains a material template.
    particles = ParticleData(
        masses=masses,
        density=density,
        population=dn_dr * volume[:, None],
        charge=np.zeros_like(dn_dr),
        volume=volume,
        distribution_type="continuous_pdf",
        radius_grid=grid.copy(),
    )
    wavelength = 532e-9
    indices = np.array([[1.55 + 0.05j, 1.333]])
    config = OpticalConfig(
        [wavelength], species_index=indices, pdf_radius="material"
    )
    bulk = population_optics(particles, config)
    _, areas = particle_optics(particles, config)
    response = (indices**2 - 1) / (indices**2 + 2)
    mixed = (dry * response[0, 0] + water * response[0, 1]) / (dry + water)
    index = np.sqrt((1 + 2 * mixed) / (1 - mixed))
    radius = np.where(dn_dr > 0, grid * np.cbrt(dry + water), 0)
    q = get_mie_efficiencies(radius, wavelength, index)
    for name in ("extinction", "scattering", "absorption"):
        expected = np.pi * radius**2 * getattr(q, name)
        npt.assert_allclose(
            getattr(areas, name)[:, 0], expected, rtol=1e-13, atol=0
        )
        npt.assert_allclose(
            getattr(bulk, name)[:, 0],
            np.trapezoid(dn_dr * expected, grid),
            rtol=1e-13,
            atol=0,
        )
    default = OpticalConfig([wavelength], species_index=indices)
    grid_q = get_mie_efficiencies(grid, wavelength, index)
    npt.assert_allclose(
        population_optics(particles, default).extinction[:, 0],
        np.trapezoid(dn_dr * np.pi * grid**2 * grid_q.extinction, grid),
        rtol=1e-13,
        atol=0,
    )
    npt.assert_array_equal(particles.radius_grid, grid)
    npt.assert_array_equal(particles.population, dn_dr * volume[:, None])


def test_pdf_material_radius_after_complete_evaporation():
    """Prescribed PDF counts can remain when every material has evaporated."""
    particles = ParticleData(
        masses=np.zeros((1, 2, 1)),
        density=np.array([1000.0]),
        population=np.ones((1, 2)),
        charge=np.zeros((1, 2)),
        volume=np.ones(1),
        distribution_type="continuous_pdf",
        radius_grid=np.array([50e-9, 100e-9]),
    )
    for model in ({"particle_index": 1.333}, {"species_index": [[1.333]]}):
        config = OpticalConfig([532e-9], pdf_radius="material", **model)
        bulk = population_optics(particles, config)
        npt.assert_array_equal(bulk.extinction, 0)
        assert not bulk.extinction_valid.any()
    with pytest.raises(ValueError, match="positive active material volume"):
        population_optics(
            particles, OpticalConfig([532e-9], species_index=[[1.333]])
        )


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize(
    "mass,density,count", [(1e-321, 1000.0, 1e15), (1e308, 0.5, 0.0)]
)
def test_pdf_material_volume_boundaries(mixed, mass, density, count):
    """Only the surviving sphere contributes on a partly evaporated grid."""
    grid = np.array([20, 50, 80, 150]) * 1e-9
    # First node has zero representable volume or an unused mass template.
    # Second node has evaporated. Only the third has count and volume.
    particles = ParticleData(
        masses=np.array([[[mass], [0.0], [1e-18], [0.0]]]),
        density=np.array([density]),
        population=np.array([[count, 1e15, 2e15, 0.0]]),
        charge=np.zeros((1, 4)),
        volume=np.ones(1),
        distribution_type="continuous_pdf",
        radius_grid=grid,
    )
    index = 1.333 + 0.01j
    model = {"species_index": [[index]]} if mixed else {"particle_index": index}
    config = OpticalConfig([532e-9], pdf_radius="material", **model)
    # The surviving node retains half of each adjacent interval.
    control = ParticleData(
        masses=np.array([[[1e-18]]]),
        density=np.array([density]),
        population=np.array([[2e15 * (grid[3] - grid[1]) / 2]]),
        charge=np.zeros((1, 1)),
        volume=np.ones(1),
        distribution_type="discrete",
    )
    with np.errstate(over="raise"):
        _, areas = particle_optics(particles, config)
        result = population_optics(particles, config)
    npt.assert_array_equal(areas.extinction[0, 0, [0, 1, 3]], 0)
    expected = population_optics(control, config)
    assert expected.extinction.item() > 0
    for actual, reference in zip(result, expected, strict=True):
        npt.assert_allclose(actual, reference, rtol=1e-14, atol=0)
    if count == 0:
        particles.population[0, 0] = 1e15
        with pytest.raises(FloatingPointError, match="overflow"):
            population_optics(particles, config)


@pytest.mark.parametrize(
    "volume,wavelength,radius",
    [
        (1e308, 1e103, 2.879411911484861e102),
        (5e-324, 1e-107, 1.0565709907915948e-108),
    ],
)
def test_pdf_material_radius_at_float_limits(volume, wavelength, radius):
    """Scaling a finite volume must preserve its representable optical area.

    Synthetic volumes in m³, with wavelengths chosen for moderate size
    parameters. Reference radii solve 4πr³/3 = V using 70-digit decimal
    arithmetic on the exact float64 inputs.
    """
    particles = ParticleData(
        masses=np.full((1, 2, 1), volume),
        density=np.ones(1),
        population=np.ones((1, 2)),
        charge=np.zeros((1, 2)),
        volume=np.ones(1),
        distribution_type="continuous_pdf",
        radius_grid=np.array([1e-7, 2e-7]),
    )
    config = OpticalConfig(
        [wavelength], particle_index=1.5, pdf_radius="material"
    )
    result = population_optics(particles, config)
    q = get_mie_efficiencies(radius, wavelength, 1.5)
    expected = 1e-7 * np.pi * radius**2 * q.extinction
    assert expected > 0
    npt.assert_allclose(result.extinction, expected, rtol=1e-13, atol=0)


def test_pdf_material_volume_sum_overflow():
    """An unrepresentable sum of occupied volumes still fails."""
    particles = ParticleData(
        masses=np.full((1, 2, 2), 1e308),
        density=np.ones(2),
        population=np.ones((1, 2)),
        charge=np.zeros((1, 2)),
        volume=np.ones(1),
        distribution_type="continuous_pdf",
        radius_grid=np.array([1e-7, 2e-7]),
    )
    config = OpticalConfig([1e103], particle_index=1.5, pdf_radius="material")
    with pytest.raises(FloatingPointError, match="overflow"):
        population_optics(particles, config)


def test_pdf_radius_configuration():
    """Preserve old history metadata and distinguish the material option."""
    default = OpticalConfig([532e-9], particle_index=1.5)
    assert "pdf_radius" not in default.metadata()
    material = OpticalConfig(
        [532e-9], particle_index=1.5, pdf_radius="material"
    )
    assert material.metadata() == {
        **default.metadata(),
        "pdf_radius": "material",
    }
    with pytest.raises(ValueError, match="pdf_radius"):
        OpticalConfig([532e-9], particle_index=1.5, pdf_radius="auto")


def test_resolved_boxes_and_empty_population_match_discrete_optics():
    """Matched densities give the same coefficients across physical volumes."""
    radius = np.array([60e-9, 120e-9])
    mass = (4 * np.pi / 3 * 1000 * radius**3)[:, None]
    particles = ParticleData(
        masses=np.stack([mass, mass, np.zeros_like(mass)]),
        population=np.array([[1.0, 2.0], [16.0, 32.0], [0.0, 0.0]]),
        charge=np.zeros((3, 2)),
        density=np.array([1000.0]),
        volume=np.array([0.25, 4.0, 1.0]),
        distribution_type="particle_resolved",
    )
    weights = number_density_weights(particles)
    npt.assert_array_equal(weights, [[4, 8], [4, 8], [0, 0]])
    assert not np.shares_memory(weights, particles.population)
    npt.assert_allclose(
        particles.species_mass_inventory[1],
        16 * particles.species_mass_inventory[0],
        rtol=1e-14,
        atol=0,
    )
    config = OpticalConfig([500e-9, 650e-9], particle_index=1.65 + 0.04j)
    resolved = population_optics(particles, config)
    discrete = ParticleData(
        masses=mass[None],
        population=np.array([[16.0, 32.0]]),
        charge=np.zeros((1, 2)),
        density=particles.density,
        volume=np.array([4.0]),
        distribution_type="discrete",
    )
    binned = population_optics(discrete, config)
    for column, wavelength in enumerate(config.wavelength):
        q = get_mie_efficiencies(radius, wavelength, 1.65 + 0.04j)
        for name in ("absorption", "extinction"):
            expected = np.sum(np.pi * radius**2 * getattr(q, name) * [4, 8])
            npt.assert_allclose(
                getattr(resolved, name)[:, column],
                [expected, expected, 0],
                rtol=3e-14,
                atol=0,
            )
            npt.assert_allclose(
                getattr(binned, name)[0, column], expected, rtol=3e-14, atol=0
            )
    assert not resolved.extinction_valid[2].any()
    assert not resolved.scattering_valid[2].any()
