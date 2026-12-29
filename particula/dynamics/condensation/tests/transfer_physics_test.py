"""Analytical limits for vapor transport and finite particle inventories."""

import numpy as np
import pytest
from particula.dynamics.condensation import mass_transfer as transfer
from particula.dynamics.condensation import mass_transfer_utils as limits
from particula.dynamics.condensation.condensation_strategies import (
    CondensationIsothermal,
)

# Synthetic gas at 300 K and 100 kPa with RT/M = 100 kJ/kg and ρ = 1 kg/m³.
# M = 0.003 N_A k in SI, using NIST (2024), SP 959, exact defining constants.
# https://physics.nist.gov/cuu/pdf/wallet_2022.pdf
_MOLAR_MASS = 0.02494338785445972  # kg/mol
_MEAN_SPEED = np.sqrt(8 * 1e5 / np.pi)  # m/s
_VISCOSITY = 0.5 * _MEAN_SPEED * 80e-9  # Pa s, for an 80 nm path
# Short float64 products, divisions and square roots, with no fitted data.
_RTOL = 2e-14


@pytest.mark.parametrize("molar", [0.018, 0.200])
@pytest.mark.parametrize("diffusion", [5e-6, 2e-5])
@pytest.mark.parametrize("alpha", [0.01, 0.1, 1.0])
def test_diffusive_transport_limits(molar, diffusion, alpha):
    """Check the collision bound and both limits independently in SI.

    Shiraiwa and Pöschl (2021), Eqs. (1)–(2) and the definition of Kn
    following them, https://doi.org/10.5194/acp-21-1565-2021.
    """
    temperature = 298.15
    speed = np.sqrt(8 * 8.31446261815324 * temperature / (np.pi * molar))
    path = 3 * diffusion / speed
    strategy = CondensationIsothermal(
        molar_mass=molar,
        diffusion_coefficient=diffusion,
        accommodation_coefficient=alpha,
    )
    radius = np.geomspace(1e-9, 1e-5, 101)
    kn = path / radius
    kinetic = np.pi * radius**2 * speed * alpha
    transport = strategy.first_order_mass_transport(radius, temperature, 101325)
    assert np.all((transport > 0) & (transport <= kinetic))
    # Express the correction as resistances relative to the kinetic limit.
    ratio = 1 / (1 + alpha * (0.283 * kn + 0.75) / (kn * (1 + kn)))
    np.testing.assert_allclose(transport / kinetic, ratio, rtol=_RTOL, atol=0)
    if alpha == 1:
        small, large = path / 100, path / 0.01
        for r, limit in (
            (small, np.pi * small**2 * speed),
            (large, 4 * np.pi * large * diffusion),
        ):
            k = strategy.first_order_mass_transport(r, temperature, 101325)
            assert abs(k / limit - 1) < 0.01


def test_diffusion_paths_follow_temperature_and_gas_order():
    """Quadruple M and halve D to hold the path fixed, then change T."""
    strategy = CondensationIsothermal(
        molar_mass=_MOLAR_MASS * np.array([1, 4, 4]),
        diffusion_coefficient=(_MEAN_SPEED * 80e-9 / 3) * np.array([1, 0.5, 1]),
    )
    for temperature, pressure, scale in [(300, 1e5, 1), (1200, 5e4, 0.5)]:
        np.testing.assert_allclose(
            strategy.mean_free_path(temperature, pressure),
            scale * np.array([80, 80, 160]) * 1e-9,
            rtol=_RTOL,
            atol=0,
        )


def test_viscosity_path_for_two_vapors():
    """Recover two synthetic path lengths from molecular momentum transport.

    Kim et al. (2005), Eq. (10), https://doi.org/10.6028/jres.110.005
    gives μ = φ ρ c̄ λ. Use Particula's φ = 1/2 convention. Quadrupling
    molar mass at fixed pressure and viscosity quadruples ideal gas density
    and halves mean speed, so the second path must halve. Halving pressure
    doubles both paths.
    """
    strategy = CondensationIsothermal(molar_mass=_MOLAR_MASS * np.array([1, 4]))
    for pressure, paths_nm in [(1e5, [80, 40]), (5e4, [160, 80])]:
        paths = strategy.mean_free_path(300.0, pressure, _VISCOSITY)
        np.testing.assert_allclose(
            paths, np.array(paths_nm) * 1e-9, rtol=_RTOL, atol=0
        )


def test_knudsen_transition_by_radius_and_vapor():
    """Locate Kn = 1 separately for two synthetic vapors.

    Shiraiwa and Pöschl (2021), following Eq. (2),
    https://doi.org/10.5194/acp-21-1565-2021 define Kn = λ/r. With
    viscosity paths of 80 and 40 nm, only one vapor is at the transition
    in each of the first two rows. The third row has a larger radius.
    """
    strategy = CondensationIsothermal(molar_mass=_MOLAR_MASS * np.array([1, 4]))
    kn = strategy.knudsen_number(
        np.array([40e-9, 80e-9, 160e-9]), 300.0, 1e5, _VISCOSITY
    )
    np.testing.assert_allclose(
        kn, [[2, 1], [1, 0.5], [0.5, 0.25]], rtol=_RTOL, atol=0
    )


def test_partial_accommodation_transport():
    """Resolve finite accommodation at two synthetic transition sizes.

    Shiraiwa and Pöschl (2021), Eqs. (1)–(2),
    https://doi.org/10.5194/acp-21-1565-2021. Choose D = c̄ λ/3 (m²/s)
    so the diffusion and viscosity paths agree. With α = 1/2 and Kn = 2, 1
    the respective fractions of the continuum sink are 1.125/6.658
    and 0.75/2.5165. Divide the per-particle K (m³/s) by 4πDr.
    """
    diffusivity = _MEAN_SPEED * 80e-9 / 3
    strategy = CondensationIsothermal(
        molar_mass=_MOLAR_MASS,
        diffusion_coefficient=diffusivity,
        accommodation_coefficient=0.5,
    )
    radius = np.array([40e-9, 80e-9])
    transport = strategy.first_order_mass_transport(
        radius, 300.0, 1e5, _VISCOSITY
    )
    np.testing.assert_allclose(
        transport / (4 * np.pi * diffusivity * radius),
        [1125 / 6658, 1500 / 5033],
        rtol=_RTOL,
        atol=0,
    )


def test_spherical_sink_with_species_dependent_diffusion():
    """Separate radius and vapor axes of a synthetic first-order sink.

    Shiraiwa and Pöschl (2021), Eq. (1),
    https://doi.org/10.5194/acp-21-1565-2021. For a 1 µm sphere and
    D = 1e-5 m²/s the continuum sink per particle is 4π × 1e-11 m³/s.
    Tripling radius and cutting transmission to a third cancel. Doubling
    D and halving transmission also cancel. Zero transmission blocks uptake.
    """
    transport = transfer.get_first_order_mass_transport_k(
        particle_radius=np.array([1e-6, 3e-6]),
        vapor_transition=np.array([[1.0, 0.5, 0.0], [1 / 3, 1.0, 0.5]]),
        diffusion_coefficient=np.array([1e-5, 2e-5, 4e-5]),
    )
    np.testing.assert_allclose(
        transport,
        4e-11 * np.pi * np.array([[1, 1, 0], [1, 6, 6]]),
        rtol=_RTOL,
        atol=0,
    )


def test_equal_heat_and_diffusion_resistances():
    """Halve both signs of a synthetic near-equilibrium vapor flux.

    Bolot et al. (2013), Eqs. (A5)–(A6),
    https://doi.org/10.5194/acp-13-7903-2013. For steady diffusion
    without ventilation, ρ_sat = 1500/1e5 = 0.015 kg/m³, L/(RᵥT) = 20
    and D L ρ_sat/(k T) = 1/19. Thus heat feedback halves the flux.
    A 1 Pa excess gives 1e-5 kg/m³ times 2e-9 m³/s before feedback.
    """
    rates = transfer.get_mass_transfer_rate_latent_heat(
        pressure_delta=np.array([-2.0, 0.0, 1.0]),
        first_order_mass_transport=2e-9,
        temperature=300.0,
        molar_mass=_MOLAR_MASS,
        latent_heat=2e6,
        thermal_conductivity=0.019,
        vapor_pressure_surface=1500.0,
        diffusion_coefficient=1e-5,
    )
    np.testing.assert_allclose(rates, [-2e-14, 0, 1e-14], rtol=_RTOL, atol=0)


def test_local_exposure_follows_particles():
    """Integrate synthetic signed rates over each bin's particle seconds.

    IUPAC (2025), https://doi.org/10.1351/goldbook.M03713 defines mass
    concentration. In a cubic metre, four particles for half a second
    contribute two particle seconds and three for two seconds contribute
    six. All species in a bin share that exposure. Include a square array
    where scaling species instead of particles silently preserves shape.
    """
    rates = np.array([[1.0, -2.0, 3.0], [-1.0, 3.0, 0.0]]) * 1e-18  # kg/s
    expected = np.array([[2, -4, 6], [-6, 18, 0]]) * 1e-18  # kg/m³
    for width in (2, 3):
        change = limits.calc_mass_to_change(
            rates[:, :width], np.array([0.5, 2.0]), np.array([4.0, 3.0])
        )
        np.testing.assert_allclose(
            change, expected[:, :width], rtol=_RTOL, atol=0
        )


def test_redistribution_without_initial_vapor():
    """Share only released vapor between two sinks in a synthetic closed box.

    IUPAC (2025), https://doi.org/10.1351/goldbook.M03713. In kg/m³,
    the first vapor's 2 units of release must split 1:3 between sinks.
    The second vapor has 3 units available for 2 units of uptake and
    needs no scaling. Neither species can borrow from the other.
    """
    change, release, donors = limits.apply_condensation_limit(
        np.array([[2.0, 2.0], [6.0, -1.0], [-2.0, 0.0]]), np.array([0.0, 2.0])
    )
    np.testing.assert_array_equal(change, [[0.5, 2], [1.5, -1], [-2, 0]])
    np.testing.assert_array_equal(release, [-2, -1])
    np.testing.assert_array_equal(donors, [[0, 0], [0, 1], [1, 0]])


def test_evaporation_budget_leaves_simultaneous_uptake_intact():
    """Exhaust one synthetic species while the other retains inventory.

    IUPAC (2025), https://doi.org/10.1351/goldbook.M03713. At two and
    three particles per m³, the first species has 2 × 1 + 3 × 2 = 8
    kg/m³ against a 16 kg/m³ request. Its positive entry must survive
    unchanged. The second has 5 kg/m³ and releases just 1 kg/m³.
    """
    request = np.array([[-16.0, 3.0], [4.0, -1.0]])
    change = limits.apply_evaporation_limit(
        request,
        np.array([[1.0, 1.0], [2.0, 1.0]]),
        np.array([2.0, 3.0]),
        np.array([-16.0, -1.0]),
        request < 0,
    )
    np.testing.assert_array_equal(change, [[-8, 3], [4, -1]])


def test_local_depletion_with_absent_material():
    """Forbid release of absent material even when other bins contain it.

    IUPAC (2025), https://doi.org/10.1351/goldbook.M03713. In this
    synthetic cubic metre, the first bin has no A and two particles
    carrying 3 kg each of B. The second has 4 kg of A and no B, so
    it can lose 1 kg of A while gaining B.
    """
    change = limits.apply_per_bin_limit(
        np.array([[-2.0, -8.0], [-1.0, 2.0]]),
        np.array([[0.0, 3.0], [1.0, 0.0]]),
        np.array([2.0, 4.0]),
    )
    np.testing.assert_array_equal(change, [[0, -6], [-1, 2]])


def test_competing_bins_share_only_realized_evaporation():
    """Conserve each vapor after clipping different donors in a synthetic box.

    IUPAC (2025), https://doi.org/10.1351/goldbook.M03713. In one m³,
    A has 2 kg of gas plus 4 kg from bin two, split 3:1. B has 1 kg
    of gas plus 1 kg from bin one, split 1:3. Both donors request
    more than they own. The final transfers are exact binary fractions.
    """
    gas = np.array([2.0, 1.0])
    change = transfer.get_mass_transfer_of_multiple_species(
        mass_rate=np.array([[6.0, -10.0], [-5.0, 1.0], [2.0, 6.0]]),
        time_step=1.0,
        gas_mass=gas,
        particle_mass=np.array([[1.0, 1.0], [2.0, 3.0], [5.0, 1.0]]),
        particle_concentration=np.array([1.0, 2.0, 1.0]),
    )
    np.testing.assert_array_equal(change, [[4.5, -1], [-4, 0.5], [1.5, 1.5]])
    np.testing.assert_array_equal(change.sum(axis=0), gas)


def test_species_budget_precedes_local_depletion():
    """Resolve two donors that reach different limits in a synthetic box.

    IUPAC (2025), https://doi.org/10.1351/goldbook.M03713. In one m³,
    use a binary mass unit near 1 pg. The standalone helper shares 8 units
    of particle inventory across requests of 12 and 4, allowing 6 and 2.
    The first donor owns only 1. With no initial vapor, the receiver can
    therefore gain 1 + 2 = 3 units. Clipping bins alone would give it 5.
    """
    unit = 2.0**-50  # kg
    change = transfer.get_mass_transfer_of_single_species(
        mass_rate=unit * np.array([-12, -4, 8]),
        time_step=1.0,
        gas_mass=np.array([0.0]),
        particle_mass=unit * np.array([1, 7, 0]),
        particle_concentration=np.ones(3),
    )
    np.testing.assert_array_equal(change, unit * np.array([-1, -2, 3]))
    assert change.sum() == 0.0
