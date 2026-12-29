"""Synthetic CPU optical budgets, from material volume to angular power.

Allow about 20 float64 epsilons for short products, quotients and sums.
Use no absolute floor for small dimensional signals. The two dipole limits
allow finite-size corrections separately.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from particula.optics import (
    MieEfficiencies,
    OpticalConfig,
    OpticalCrossSections,
    get_cross_sections,
    get_differential_mueller_matrix,
    get_mass_specific_opacity,
    get_phase_matrix,
    get_population_mueller_matrix,
    get_population_optics,
    mix_refractive_index,
    particle_optics,
    population_optics,
)
from particula.optics.state import lorentz_lorenz
from particula.particles import ParticleData


def test_complex_material_response():
    """Keep the absorptive component of synthetic dielectric contrast.

    Zhang et al. (2020), Eq. 7, https://doi.org/10.5194/acp-20-12795-2020
    gives the real-index factor. Particula (2026) applies it to the full
    complex dielectric constant, unlike the paper's separate k rule.
    For n=1.5+0.5i, epsilon=2+1.5i. Rationalizing (epsilon-1)/(epsilon+2)
    gives (25+18i)/73. A vacuum component contributes nothing.
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/optical-history.md#choose-the-sampling-interval-and-optical-properties
    """
    response = lorentz_lorenz([1, 1.5 + 0.5j])
    assert_allclose(response.real, [0, 25 / 73], rtol=4e-15, atol=0)
    assert_allclose(response.imag, [0, 18 / 73], rtol=4e-15, atol=0)


def test_mixed_dielectric_preserves_complex_volume_response():
    """Recover the response of an unequal three-material mixture.

    Particula (2026), volume averaging of dielectric response factors
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/optical-history.md#choose-the-sampling-interval-and-optical-properties
    Synthetic indices 1, 2 and 1.5+0.5i have Lorentz–Lorenz factors
    0, 1/2 and (25+18i)/73. For volume ratios 1:2:1 and 2:1:5, the
    dielectric must satisfy epsilon-1 = L_mean (epsilon+2).
    """
    index = mix_refractive_index(
        [1, 2, 1.5 + 0.5j], [[0.25, 0.5, 0.25], [0.25, 0.125, 0.625]]
    )
    mean = np.array([(98 + 18j) / 292, (323 + 180j) / 1168])
    assert np.all(index.real > 0)
    assert np.all(index.imag > 0)
    assert_allclose(index**2 - 1, mean * (index**2 + 2), rtol=4e-15, atol=0)


def _mixed_spheres(medium_index=1.0):
    """Synthetic mixed and pure spheres with the same two radii."""
    volume = 4 * np.pi / 3 * np.array([2.5e-9, 5e-9]) ** 3
    density = np.array([1000.0, 3000.0])
    masses = volume[:, None] * np.array([[3, 1], [1, 3]]) / 4 * density
    particles = ParticleData(
        masses=np.pad(
            np.stack([masses, np.diag(volume * density)]),
            ((0, 0), (0, 1), (0, 0)),
        ),
        density=density,
        population=np.array([[1.0, 3.0, 0.0], [5.0, 2.0, 0.0]]),
        charge=np.zeros((2, 3)),
        volume=np.array([0.25, 2.0]),
        distribution_type="particle_resolved",
    )
    config = OpticalConfig(
        [40e-6, 80e-6],
        medium_index=medium_index,
        species_index=[[np.sqrt(2), 2], [2, np.sqrt(2)]],
    )
    return particles, config


def test_internal_mixture_dipole_area():
    """Measure each synthetic sphere before any population averaging.

    Zhang et al. (2020), Eqs. 6–8, https://doi.org/10.5194/acp-20-12795-2020
    give factors 1/4 and 1/2, hence 5/16 and 7/16 by volume, reversed
    at the second wavelength. The other box contains pure materials.
    This gives absolute dielectric constants 26/11, 10/3, 2 and 4.
    For a lossless host h=1.25, contrast is (epsilon-h²)/(epsilon+2h²).
    Particula (2026), Eq. 8.2.2.3 gives scattering area in m² proportional
    to h⁴ D⁶ contrast² / wavelength⁴. Here x<0.001 and |m_rel|x<0.0016,
    so allow a few x² for the first omitted terms. Empty slots give zero.
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/theory/optics/sphere-limits.md#theory-8.2.2-eq3
    """
    particles, config = _mixed_spheres(medium_index=1.25)
    _, areas = particle_optics(particles, config)
    mixed = [[47 / 322, 17 / 62, 0], [17 / 62, 47 / 322, 0]]
    pure = [[7 / 82, 13 / 38, 0], [13 / 38, 7 / 82, 0]]
    contrast = np.array([mixed, pure])
    diameter = np.array([5e-9, 10e-9, 0])
    wavelength = np.array([40e-6, 80e-6])[:, None]
    expected = (
        (2 * np.pi**5 / 3)
        * (1.25 / wavelength) ** 4
        * diameter**6
        * contrast**2
    )
    assert_allclose(areas.scattering, expected, rtol=2e-6, atol=0)


def test_external_mixture_scattering_per_metre():
    """Sum independent dipole powers per air volume in two synthetic boxes.

    Particula (2026), Eqs. 8.2.2.1–3 and population coefficients
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/theory/optics/sphere-limits.md#theory-8.2.2-eq1
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/population-extinction.md#population-coefficients-and-path-geometry
    In units of the small sphere's area at 40 µm with contrast 1/16,
    mixed areas are (25,3136), then (49/16,100) at 80 µm. Pure
    factors 1/4 and 1/2 give (16,4096), then (4,64).
    Counts per m³ are (4,12) and (2.5,1). The same O(x²) relative
    correction applies to this positive sum at x<0.0008. Lossless
    dipoles absorb nothing. Radar backscatter is 4π times the backward
    phase density 3/(8π) times scattering (Eqs. 8.4.2.2–3).
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/theory/optics/phase-functions.md#theory-8.4.2-eq2
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/population-extinction.md#use-areas-from-a-nonspherical-calculation

    Prahl (2024), Small Spheres, gives the first nonzero mean cosine
    from interference of the electric dipole with the magnetic dipole
    and electric quadrupole. With real epsilon=m² and |m|x<0.0016,
    g ≈ (b₁+a₂)/a₁ = x²(epsilon+2)[1/30 + 1/(10(2epsilon+3))].
    The omitted O(x⁴) terms give an O(x²) relative error. Weight each
    particle g by its share of scattering, including number density.
    https://miepython.readthedocs.io/en/2.5.5/07_algorithm.html#Small-Spheres
    """
    particles, config = _mixed_spheres()
    bulk = population_optics(particles, config)
    radius = 2.5e-9
    x = 2 * np.pi * radius / 40e-6
    unit = np.pi * radius**2 * (8 / 3) * x**4 / 16**2
    # Axes are box, wavelength and occupied slot. Contributions in units
    # of the reference area times one particle per cubic metre.
    contributions = np.array(
        [[[100, 37632], [12.25, 1200]], [[40, 4096], [10, 64]]]
    )
    expected = unit * contributions.sum(axis=-1)
    assert_allclose(bulk.scattering, expected, rtol=2e-6, atol=0)
    assert_allclose(bulk.extinction, expected, rtol=2e-6, atol=0)
    assert_array_equal(bulk.absorption, 0)
    assert_allclose(bulk.backscatter, 1.5 * expected, rtol=2e-6, atol=0)

    epsilon = np.array(
        [[[26 / 11, 10 / 3], [10 / 3, 26 / 11]], [[2, 4], [4, 2]]]
    )
    size = x * np.array([[1, 2], [0.5, 1]])
    g = size**2 * (epsilon + 2) * (1 / 30 + 1 / (10 * (2 * epsilon + 3)))
    expected_g = np.average(g, weights=contributions, axis=-1)
    assert_allclose(bulk.asymmetry, expected_g, rtol=2e-6, atol=0)


def test_area_channels_preserve_momentum_and_radar_units():
    """Convert synthetic efficiencies to five distinct areas in m².

    Particula (2026), particle spectra and optical area definitions
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/sphere-scattering.md#particle-spectra-and-retained-absorption
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/population-extinction.md#use-areas-from-a-nonspherical-calculation
    The projected disks have areas 1 and 4 in units of 10⁻¹⁴ m².
    Backscatter already includes 4π. Pressure subtracts forward momentum
    g Q_sca from Q_ext, so the backward-biased case gains momentum.
    """
    q = MieEfficiencies(
        extinction=np.array([4, 6]),
        scattering=np.array([2, 5]),
        absorption=np.array([2, 1]),
        asymmetry=np.array([-0.5, 0.4]),
        backscatter=np.array([0.5, 1.5]),
        radiation_pressure=np.array([5, 4]),
        scattering_valid=np.array([True, True]),
    )
    area = get_cross_sections(q, np.sqrt(1e-14 / np.pi) * np.array([1, 2]))
    expected = 1e-14 * np.array([[4, 24], [2, 20], [2, 4], [0.5, 6], [5, 16]])
    assert_allclose(np.stack(area), expected, rtol=4e-15, atol=0)


def test_signed_scattering_momentum_by_band():
    """Keep opposing momenta separate across two synthetic bands.

    Particula (2026), independent contributions and pressure area
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/population-extinction.md#use-areas-from-a-nonspherical-calculation
    For 3 and 1 billion particles per m³, scattering contributions
    are (6,4) and (3,6) in Mm⁻¹. Signed first moments are -3+1 and
    1.5+1.5. Thus pressure is 2 above or 3 below extinction in Mm⁻¹.
    """
    # Rows are species of scatterer, columns are bands. Areas in m².
    areas = OpticalCrossSections(
        extinction=1e-15 * np.array([[3, 2], [5, 9]]),
        scattering=1e-15 * np.array([[2, 1], [4, 6]]),
        absorption=1e-15 * np.array([[1, 1], [1, 3]]),
        backscatter=1e-15 * np.array([[4, 1], [2, 3]]),
        radiation_pressure=1e-15 * np.array([[4, 1.5], [4, 7.5]]),
    )
    bulk = get_population_optics(
        areas, [[-0.5, 0.5], [0.25, 0.25]], [[3e9], [1e9]], particle_axis=0
    )
    expected = 1e-6 * np.array([[14, 15], [10, 9], [4, 6], [14, 6], [16, 12]])
    assert_allclose(np.stack(bulk[:5]), expected, rtol=4e-15, atol=0)
    assert_allclose(bulk.asymmetry, [-0.2, 1 / 3], rtol=4e-15, atol=0)
    assert_allclose(
        bulk.single_scattering_albedo, [5 / 7, 3 / 5], rtol=4e-15, atol=0
    )


def test_absorbing_limit_distinguishes_zero_from_undefined():
    """Separate the two denominators at the synthetic absorber limit.

    Particula (2026), bulk ratios and undefined normalized quantities
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/population-extinction.md#population-coefficients-and-path-geometry
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/sphere-scattering.md#particle-spectra-and-retained-absorption
    With extinction but no scattering, albedo is exactly zero and g
    undefined. With a trace of isotropic scattering, g is defined and
    zero. In vacuum neither ratio exists. A lossless population at
    10⁻¹⁸ m⁻¹ still has unit albedo and retains its particle g. The
    arbitrary g inputs for zero scattering carry no weight.
    """
    scattering = np.array([[0.0], [1e-27], [0.0], [1e-27]])  # m²
    extinction = np.array([[1e-15], [1e-15], [0.0], [1e-27]])
    g = np.array([[0.5], [0.0], [0.5], [0.5]])
    areas = OpticalCrossSections(
        extinction,
        scattering,
        extinction - scattering,
        scattering,
        extinction - g * scattering,
    )
    bulk = get_population_optics(areas, g, 1e9)
    assert_array_equal(bulk.extinction_valid, [True, True, False, True])
    assert_array_equal(bulk.scattering_valid, [False, True, False, True])
    assert_allclose(bulk.asymmetry, [0, 0, 0, 0.5], rtol=4e-15, atol=0)
    assert_allclose(
        bulk.single_scattering_albedo, [0, 1e-12, 0, 1], rtol=4e-15, atol=0
    )


def _dipole_pattern():
    """Raw ideal dipole matrices at 0°, 90° and 180° for unit S1."""
    # Jones diagonal (cos(theta), 1) in the scattering plane.
    forward = np.eye(4)
    side = np.zeros((4, 4))
    side[:2, :2] = [[0.5, -0.5], [-0.5, 0.5]]
    backward = np.diag([1, 1, -1, -1])
    return np.stack([forward, side, backward])


def test_angular_area_in_two_hosts():
    """Scale every signed element by the squared reduced wavelength.

    Particula (2026), host wave number and differential area
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/theory/optics/sphere-limits.md#theory-8.2.2-p9
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/sphere-scattering.md#angular-scattering-and-polarization
    For a fixed synthetic dimensionless dipole pattern, 600 and 900 nm
    in hosts of index 1 and 1.5 give in-medium wavelengths of (600,900)
    and (400,600) nm. Each area in m²/sr scales as 1/k².
    """
    pattern = _dipole_pattern()
    area = get_differential_mueller_matrix(
        pattern, [600e-9, 900e-9], [[1], [1.5]]
    )
    scale = (100e-9 / (2 * np.pi)) ** 2 * np.array([[36, 81], [16, 36]])
    assert_allclose(
        area, scale[..., None, None, None] * pattern, rtol=4e-15, atol=0
    )


def test_phase_matrix_across_scattering_strengths():
    """Preserve the signed dipole pattern even at trace scattering.

    Particula (2026), normalization to unit integral over solid angle
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/sphere-scattering.md#angular-scattering-and-polarization
    For synthetic amplitudes (S1,S2)=(1,mu), mu=cos(theta), integrating
    (1+mu²)/2 over 2π dmu gives 8π/3. Thus the side ray has Q/I=-1
    and normalized intensity 3/(16π) sr⁻¹ for either nonzero scale.
    """
    scale = np.array([1e-16, 0.0, 1e-30])
    differential = scale[:, None, None, None] * _dipole_pattern()
    phase, valid = get_phase_matrix(differential, scale * (8 * np.pi / 3))
    assert_array_equal(valid, [True, False, True])
    assert_array_equal(phase[1], 0)
    expected = (3 / (8 * np.pi)) * _dipole_pattern()
    assert_allclose(phase[[0, 2]], [expected, expected], rtol=4e-15, atol=0)


def test_incoherent_sum_cancels_opposite_retardances():
    """Cancel conversion from incident Stokes U to V while retaining power.

    Particula (2026), incoherent addition in a common reference frame
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/population-extinction.md#population-coefficients-and-path-geometry
    Synthetic quarter-wave retarders convert U to opposite V at one
    angle. The second has twice the differential area. At densities
    (2,1) and (3,4) in 10⁹ m⁻³, intensity weights sum to 4 and 11
    while signed weights differ by 0 and -5, in 10⁻⁶ m⁻¹ sr⁻¹.
    """
    positive = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]]
    )
    matrices = 1e-15 * np.stack([positive, 2 * positive.T])[:, None, None, :, :]
    bulk = get_population_mueller_matrix(
        matrices, 1e9 * np.array([[2, 3], [1, 4]]), particle_axis=-2
    )
    assert bulk.shape == (2, 1, 4, 4)
    assert_array_equal(bulk[:, 0, :2, 2:], 0)
    assert_array_equal(bulk[:, 0, 2:, :2], 0)
    assert_allclose(
        bulk[:, 0, :2, :2],
        1e-6 * np.array([4 * np.eye(2), 11 * np.eye(2)]),
        rtol=4e-15,
        atol=0,
    )
    assert_allclose(
        bulk[:, 0, 2:, 2:],
        1e-6 * np.array([[[0, 0], [0, 0]], [[0, -5], [5, 0]]]),
        rtol=4e-15,
        atol=0,
    )


def test_mass_opacity_for_dry_and_wet_inventories():
    """Change the mass basis while holding the same optical path fixed.

    Particula (2026), synthetic 100 Mm⁻¹ example with 20 µg/m³ dry
    material and 5 µg/m³ water
    https://github.com/uncscode/particula/blob/8b537d55cbeb33d4441d10395b0655f9c78b92a3/docs/guide/optics/population-extinction.md#compare-extinction-per-unit-aerosol-mass
    A 1 km path has depth 0.1 and columns of 20 and 25 mg/m²,
    giving 5000 and 4000 m²/kg. The synthetic transparent band still
    has mass, unlike the empty sample.
    """
    opacity, valid = get_mass_specific_opacity(
        [[100e-6, 0], [100e-6, 0], [0, 0]], [[20e-9], [25e-9], [0]]
    )
    assert_array_equal(valid, [[True, True], [True, True], [False, False]])
    assert_allclose(opacity, [[5000, 0], [4000, 0], [0, 0]], rtol=4e-15, atol=0)
