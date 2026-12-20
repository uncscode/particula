"""Analytical checks of scalar shortwave transport with synthetic inputs."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from particula.optics import radiative_transfer as rt
from particula.optics.column import SpectralColumn
from particula.optics.solar import SolarInput
from particula.optics.surface import (
    Surface,
    lambertian_surface,
    ocean_surface,
    ross_li_surface,
)

# Allow fp64 roundoff in angular projections, repeated doubling and SI edges.
RTOL = 2e-13
NM = 1e-9


def test_phase_basis_reconstructs_first_three_degrees():
    """Recover (2l+1) Pl of the scattering cosine for degrees 0 through 2.

    NIST (2026), DLMF 14.18.2, https://dlmf.nist.gov/14.18.E2
    For synthetic directions with cosines 4/5 and -3/5, the dot product
    is 12(cos(phi) - 1)/25. Pairing orders +/-m doubles nonzero modes.
    """
    phi = np.array([0.0, np.pi / 3, np.pi])
    phase = np.zeros((3, phi.size))
    for order in range(3):
        basis = rt._phase_basis(np.array([0.8, -0.6]), order, 3)
        assert basis.shape == (3 - order, 2)
        modes = basis[:, 0] * basis[:, 1]
        factor = 1 if order == 0 else 2 * np.cos(order * phi)
        phase[order:] += modes[:, None] * factor
    cosine = np.array([0.0, -6 / 25, -24 / 25])
    assert_allclose(phase[0], 1, rtol=RTOL, atol=0)
    # The perpendicular pair cancels to zero at degree one.
    assert_allclose(phase[1], 3 * cosine, rtol=RTOL, atol=2e-15)
    assert_allclose(phase[2], 2.5 * (3 * cosine**2 - 1), rtol=RTOL, atol=0)


def test_thin_exponential_coupled_attenuation():
    """Integrate two synthetic streams with equal dimensionless extinction.

    Stamnes et al. (1988), Eq. 7a, https://doi.org/10.1364/AO.27.002502
    motivates constant-coefficient transport in optical depth t. Here
    y'=-y and x'=-x+y/2, so y decays exponentially and (exp(t)x)'=y(0)/2.
    Reassemble the full depth without prescribing the subdivision count.
    """
    depth = np.array([0.125, 4.0])
    thin, doubles = rt._thin_exponential(
        np.array([[[-1.0, 0.5], [0.0, -1.0]]]), depth
    )
    full = np.linalg.matrix_power(thin, 2**doubles)
    expected = np.array([[[1, 1 / 16], [0, 1]], [[1, 2], [0, 1]]])
    assert_allclose(
        full, np.exp(-depth[:, None, None]) * expected, rtol=RTOL, atol=0
    )


def test_slab_transports_linear_isotropic_source():
    """Check all diffuse streams against an exact conservative solution.

    Stamnes et al. (1988), Eqs. 1–2, https://doi.org/10.1364/AO.27.002502
    With signed cosine u positive downward, synthetic radiance I=4-t+u
    has isotropic scattering source J=4-t. Thus u dI/dt=J-I at every
    depth t. The two-point hemisphere rule integrates this linear field
    exactly. Both faces are illuminated for this diffuse check.

    For a separate unit direct-normal beam, integrating the same equation
    gives constant downward flux F. Multiplying by u before integration
    gives dK/dt=-F for the second angular moment K (including the beam).
    Thus K(top)-K(bottom)=2F, which also distinguishes the two faces.
    """
    mu = (1 + np.array([-1, 1]) / np.sqrt(3)) / 2
    weight = np.full(2, 0.5)
    mu0 = 0.5
    reflection, transmission, up, down, beam = rt._slab(
        np.array([2.0]),
        np.ones(1),
        np.ones((1, 1)),
        np.ones((1, 5)),
        mu,
        weight,
        mu0,
    )
    top, bottom = 4 + mu, 2 - mu
    assert_allclose(
        reflection[0] @ top + transmission[0] @ bottom,
        4 - mu,
        rtol=RTOL,
        atol=0,
    )
    assert_allclose(
        transmission[0] @ top + reflection[0] @ bottom,
        2 + mu,
        rtol=RTOL,
        atol=0,
    )

    transmitted = np.exp(-2 / mu0)
    assert_allclose(beam, transmitted, rtol=RTOL, atol=0)
    upward, downward = up[0, :, 0], down[0, :, 0]
    projected = 2 * np.pi * weight * mu
    flux = mu0 * transmitted + projected @ downward
    assert_allclose(mu0 - projected @ upward, flux, rtol=RTOL, atol=0)
    moment_drop = mu0**2 * (1 - transmitted) + (projected * mu) @ (
        upward - downward
    )
    assert_allclose(moment_drop, 2 * flux, rtol=RTOL, atol=0)


def test_surface_modes_project_mean_and_first_harmonic(monkeypatch):
    """Project a synthetic reciprocal BRDF onto the propagation azimuth.

    Stamnes et al. (1988), Sec. II, https://doi.org/10.1364/AO.27.002502
    For f=uv(1+cos(a)/2)/(4 pi) sr^-1 at incident and outgoing cosines
    u and v, the source direction opposes incident propagation, so
    a=pi-phi. The mean is uv/(4 pi). Since the mean of cos² is 1/2,
    the first cosine moment is -1/4 of that mean. Project by u and
    include the solid angle pi per diffuse node, absent for the beam.
    """

    def harmonic(self, mu_in, mu_out, relative_azimuth_rad):
        angular = 1 + 0.5 * np.cos(relative_azimuth_rad)
        return (mu_in * mu_out * angular)[None] / (4 * np.pi)

    monkeypatch.setattr(Surface, "brdf", harmonic)
    surface = ross_li_surface([550 * NM], 0.25, 0, 0)
    mean, first = rt._surface_modes(
        surface,
        np.array([0.25, 0.75]),
        np.array([0.5, 0.5]),
        0.6,
        1,
        slice(0, 1),
    )
    diffuse = np.array([[[1, 9], [3, 27]]]) / 256
    direct = np.array([[[1], [3]]]) * 0.6**2 / (16 * np.pi)
    for (sky, sun), factor in ((mean, 1), (first, -0.25)):
        assert_allclose(sky, factor * diffuse, rtol=RTOL, atol=0)
        assert_allclose(sun, factor * direct, rtol=RTOL, atol=0)


def test_mode_interfaces_sum_repeated_surface_reflections():
    """Solve a synthetic two-layer column with directional ground reflection.

    Stamnes et al. (1988), Sec. II, https://doi.org/10.1364/AO.27.002502
    Use radiances in W m^-2 sr^-1 m^-1. With cosine 1/2 and normal
    irradiance 8 pi the beam delivers horizontal fluxes 4 pi, 2 pi and
    pi/2. The first slab scatters the lost 2 pi into isotropic radiances
    1.25 up and 0.75 down. The second absorbs and transmits without
    scattering. Ground reflects 1/4 of its beam diffusely and emits 1.

    Diffuse radiance 2 enters at the top. Both slabs transmit half of
    diffuse light. The first reflects half with projected weights 1:3.
    Thus the shared downward radiance D is common to both streams.
    Ground returns G=(1/4, 3/4) D/2 + 9/8. Half of G reaches the upper
    slab, so D = 1 + 3/4 + (G[0]+3G[1])/16, giving D=130/59.
    """
    unit = np.ones((1, 2, 1))
    zero = np.zeros_like(unit)
    half = np.eye(2)[None] / 2
    upper = (
        np.array([[[1, 3], [1, 3]]]) / 8,
        half,
        1.25 * unit / (8 * np.pi),
        0.75 * unit / (8 * np.pi),
        0.5,
    )
    lower = (np.zeros_like(half), half, zero, zero, 0.25)
    ground = (np.diag([0.25, 0.75])[None], unit / (8 * np.pi))
    down, up = rt._mode_interfaces(
        [upper, lower],
        ground,
        np.array([2 * np.pi]),
        np.array([8 * np.pi]),
        unit,
        2,
    )
    middle = np.full(2, 130 / 59)
    outgoing = np.array([0.25, 0.75]) * middle / 2 + 9 / 8
    assert_allclose(down[:, 0], [[2, 2], middle, middle / 2], rtol=RTOL, atol=0)
    assert_allclose(
        up[:, 0],
        [2.25 + outgoing / 4, outgoing / 2, outgoing],
        rtol=RTOL,
        atol=0,
    )


def test_transport_optics_removes_only_forward_scattering():
    """Check absorption and residual moments after delta-M scaling.

    Wiscombe (1977), Eqs. 14–15 and 20a–b.
    https://doi.org/10.1175/1520-0469(1977)034%3C1408:TDMRYA%3E2.0.CO;2
    For synthetic moments 2^-l and M=2, remove 1/16 of the 1.6 scattering
    depth. Absorption stays 0.4. Subtract one forward share from each
    retained moment in sixteenths, leaving 15, 7, 3 and 1 shares.
    """
    column = SpectralColumn(
        [550 * NM],
        [1000, 0],
        [[2.0]],
        [[0.8]],
        (0.5 ** np.arange(6))[None, None],
    )
    depth, albedo, moments = rt._transport_optics(column, slice(0, 1), 2, True)
    assert_allclose(depth * (1 - albedo), [[0.4]], rtol=RTOL, atol=0)
    assert_allclose(depth * albedo, [[1.5]], rtol=RTOL, atol=0)
    assert_allclose(
        moments, np.array([[[15, 7, 3, 1]]]) / 15, rtol=RTOL, atol=0
    )


def test_forward_only_scattering_preserves_horizontal_irradiance():
    """Separate uncollided light from light scattered exactly forward.

    Wiscombe (1977), Eqs. 13 and 20a.
    https://doi.org/10.1175/1520-0469(1977)034%3C1408:TDMRYA%3E2.0.CO;2
    In the synthetic conservative pure-forward limit (f=omega=1), the
    scaled depth vanishes. No residual albedo or moments are needed.
    All 4 W m^-2 m^-1 reach black ground. Slant depths ln(2) then ln(4)
    leave one half and one eighth uncollided at successive interfaces.
    Particula reports the remainder as diffuse.
    """
    wave = np.array([550 * NM])
    column = SpectralColumn(
        wave,
        [2000, 1000, 0],
        np.log(2) * np.array([[0.5], [1.0]]),
        np.ones((2, 1)),
        np.ones((2, 1, 5)),
    )
    flux = rt.solve_shortwave(
        column,
        SolarInput(wave, 0.5, 8.0, 0.0),
        lambertian_surface(wave, 0.0),
        streams=2,
    )
    assert_allclose(flux.direct_down[:, 0], [4, 2, 0.5], rtol=RTOL, atol=0)
    assert_allclose(flux.diffuse_down[:, 0], [0, 2, 3.5], rtol=RTOL, atol=0)
    assert_array_equal(flux.up, 0)


def test_glint_spectrum_at_brewster_and_normal_incidence():
    """Check both relative and absolute glint for synthetic water indices.

    Konijnenberg, Adam and Urbach (2021), Fresnel coefficients and
    Brewster angle, https://doi.org/10.5074/T.2021.003
    For a horizontal facet at cos(i)=3/5, synthetic n=4/3 gives Brewster
    incidence with |rs|=7/25 and rp=0. For n²=52/25, Snell's law gives
    n cos(t)=6/5, hence |rs|=1/3 and |rp|=1/51. The unpolarized power
    ratio is the ratio of the two sums of squared amplitudes.

    At normal incidence with n=4/3, reflectance is (1/7)^2. Cox and
    Munk (1954), p. 847, https://doi.org/10.1364/JOSA.44.000838 give
    total mean square slope v=0.003+0.00512*6 for clean water at 6 m/s.
    The isotropic Gaussian has density 1/(pi v) at zero slope. With
    no shadowing at nadir the BRDF is reflectance times density / 4
    in sr^-1 (Kay et al. 2009, Eq. 12, https://doi.org/10.3390/rs1040697).
    """
    sea = ocean_surface(
        np.array([450, 650]) * NM,
        wind_speed=6.0,
        refractive_index=[4 / 3, np.sqrt(52) / 5],
    )
    normal = sea.brdf(1.0, 1.0, np.pi)[0]
    assert_allclose(normal, 1 / (49 * 4 * np.pi * 0.03372), rtol=RTOL, atol=0)
    blue, red = sea.brdf(0.6, 0.6, np.pi)
    assert_allclose(
        blue / red, (7 / 25) ** 2 / (1 / 9 + 1 / 51**2), rtol=RTOL, atol=0
    )


def test_sampled_interval_clips_both_sides_of_spectral_peak():
    """Integrate a synthetic triangular spectrum over unequal partial bins.

    BIPM (2026), SI Brochure, Table 7, https://doi.org/10.59161/AUEZ1291
    A 4 W m^-2 nm^-1 peak has area 600 W m^-2 over its 300 nm base.
    The excluded 50 nm and 150 nm tails have heights 2 and 3, removing
    50 and 225 W m^-2. Coordinates and densities use metres at the API.
    """
    integral = rt._integrate_interval(
        np.array([400, 500, 700]) * NM,
        np.array([0, 4, 0]) / NM,
        450 * NM,
        550 * NM,
    )
    assert_allclose(integral, 325.0, rtol=RTOL, atol=0)


def test_quadrature_combines_whole_bands_with_unequal_node_weights():
    """Sum two synthetic bands, excluding brighter neighbors on both sides.

    BIPM (2026), SI Brochure, Table 7, https://doi.org/10.59161/AUEZ1291
    In W m^-2, the first selected band contributes 10*2 + 30*4 = 140,
    the second 60*3 = 180. The weights are effective widths in nm,
    independent of node spacing. The second interface gets half the light.
    """
    direct = np.outer([1.0, 0.5], [8, 2, 4, 3, 9]) / NM
    flux = rt.ShortwaveFlux(
        wavelength_m=np.array([420, 460, 480, 510, 580]) * NM,
        interface_height_m=np.array([1000, 0]),
        direct_down=direct,
        diffuse_down=np.zeros_like(direct),
        up=np.zeros_like(direct),
        radiance=None,
        quadrature_weights_m=np.array([50, 10, 30, 60, 50]) * NM,
        sources=(),
        view=None,
        band_bounds_m=np.array(
            [[400, 450], [450, 490], [450, 490], [490, 550], [550, 600]]
        )
        * NM,
    )
    energy = flux.integrate(flux.direct_down, band_m=(450 * NM, 550 * NM))
    assert_allclose(energy, [320, 160], rtol=RTOL, atol=0)


def test_net_flux_retains_upward_surface_source():
    """Check signed flux across a transparent layer with a lower source.

    Stamnes et al. (1988), Sec. II, https://doi.org/10.1364/AO.27.002502
    Synthetic upward radiance 3/pi W m^-2 sr^-1 m^-1 integrates to 3
    over the projected hemisphere. A unit downward beam and 0.5 diffuse
    irradiance leave a net 1.5 W m^-2 m^-1 traveling upward at both faces.
    """
    wave = np.array([550 * NM])
    column = SpectralColumn(wave, [1000, 0], [[0]], [[0]], [[[1]]])
    flux = rt.solve_shortwave(
        column,
        SolarInput(wave, 1.0, 1.0, 0.5),
        Surface(
            wave,
            "lambertian",
            (np.zeros(1),),
            "synthetic",
            leaving_radiance=np.array([3 / np.pi]),
        ),
        streams=2,
    )
    assert_allclose(flux.net_down, [[-1.5], [-1.5]], rtol=RTOL, atol=0)
