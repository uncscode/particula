"""Independent water mass and heat balances for condensation and evaporation."""

import numpy as np
import particula as par
import pytest
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.util.constants import GAS_CONSTANT as R
from scipy.optimize import brentq

T, P = 283.15, 101325.0
M, D, K, L = 0.018015, 2.4e-5, 0.0249, 2.477e6
SAT = 1228.0
AIR = 0.02897
HEAT_DIFFUSIVITY = K / (P * AIR / (R * T) * 1005.0)
HEAT_PATH = 3 * HEAT_DIFFUSIVITY / np.sqrt(8 * R * T / (np.pi * AIR))
VAPOR_PATH = 3 * D / np.sqrt(8 * R * T / (np.pi * M))


def _factor(kn, alpha):
    """Fuchs-Sutugin resistance relative to continuum transport."""
    return (1 + kn) / (1 + 0.283 / 0.75 * kn + kn * (1 + kn) / (0.75 * alpha))


def _balance(radius, vapor, heat, delta, conductivity):
    """Solve for surface temperature without linearizing vapor density."""

    def rate(surface):
        pressure = SAT * np.exp(L * M / R * (1 / T - 1 / surface))
        gap = M / R * ((SAT + delta) / T - pressure / surface)
        return 4 * np.pi * radius * D * vapor * gap

    conductance = 4 * np.pi * radius * conductivity * heat
    root = brentq(
        lambda t: L * rate(t) - conductance * (t - T), T - 1, T + 1, xtol=1e-12
    )
    return rate(root)


@pytest.mark.parametrize("delta", [0.005 * SAT, -0.005 * SAT])
@pytest.mark.parametrize("radius", [1e-6, 3e-6, 10e-6])
@pytest.mark.parametrize("alpha", [1.0, 0.1])
def test_water_balance(radius, alpha, delta):
    """Compare the two conductances to both steady surface balances."""
    vapor = _factor(VAPOR_PATH / radius, alpha)
    heat = _factor(HEAT_PATH / radius, 1.0)
    transport = 4 * np.pi * radius * D * vapor
    args = (delta, transport, T, M, L, K, SAT, D)
    rate = par.dynamics.get_mass_transfer_rate_latent_heat
    shared = rate(*args)
    assert shared == rate(
        *args, vapor_transition_factor=vapor, heat_transition_factor=vapor
    )
    assert shared == pytest.approx(
        _balance(radius, vapor, vapor, delta, K), rel=0.01, abs=0
    )
    actual = rate(
        *args, vapor_transition_factor=vapor, heat_transition_factor=heat
    )
    assert actual == pytest.approx(
        _balance(radius, vapor, heat, delta, K), rel=0.01, abs=0
    )


@pytest.mark.parametrize("viscosity", [None, 1.8e-5])
@pytest.mark.parametrize("alpha", [1.0, 0.1, 1e-10])
def test_native_vapor_path_and_low_accommodation(viscosity, alpha):
    """Use actual vapor path and conductivity at fixed heat conductance."""
    radii = np.array([1e-6, 3e-6, 10e-6])
    gas = par.gas.GasData(
        name=["water"],
        molar_mass=np.array([M]),
        concentration=np.array([[1.005 * SAT * M / (R * T)]]),
        partitioning=np.array([True]),
    )
    particle = par.particles.create_resolved_particle_data(
        masses=(4 * np.pi / 3 * 1000 * radii**3)[:, None],
        density=np.array([1000.0]),
        volume=1.0,
    )
    strategy = par.dynamics.CondensationLatentHeat(
        molar_mass=M,
        diffusion_coefficient=D,
        accommodation_coefficient=alpha,
        latent_heat=L,
        heat_transition_factor=0.8,
        activity_strategy=par.particles.ActivityIdealMolar(np.array([M])),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            density=1000.0, surface_tension=0.072
        ),
        vapor_pressure_strategy=par.gas.ConstantVaporPressureStrategy(SAT),
        species_map=CondensationSpeciesMap(("water",), ((0, 0),)),
    )
    actual = strategy.mass_transfer_rate(particle, gas, T, P, viscosity)[:, 0]
    path = (
        VAPOR_PATH
        if viscosity is None
        else viscosity / P * np.sqrt(np.pi * R * T / (2 * M))
    )
    transport = 4 * np.pi * radii * D * _factor(path / radii, alpha)
    surface = SAT * np.exp(2 * 0.072 * M / (1000 * R * T * radii))
    iso = transport * M * (1.005 * SAT - surface) / (R * T)
    # Linearize saturation density, then eliminate the temperature rise
    # using the heat conductance in W/K.
    slope = surface * M / (R * T**2) * (L * M / (R * T) - 1)
    conductance = 4 * np.pi * radii * 0.8 * (4.39 + 0.071 * T) * 1e-3
    expected = iso / (1 + transport * slope * L / conductance)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
    if alpha < 1e-9:
        np.testing.assert_allclose(iso / actual, 1.0, rtol=1e-7)
    strategy._latent_heat_strategy = None
    unheated = strategy.mass_transfer_rate(particle, gas, T, P, viscosity)
    np.testing.assert_allclose(unheated[:, 0], iso, rtol=1e-12, atol=0)
    strategy.heat_transition_factor = np.ones(3)
    with pytest.raises(ValueError, match="full-gas"):
        strategy.mass_transfer_rate(particle, gas, T, P)


def test_broadcast_and_zero_limits():
    """Broadcast particle and gas axes without modifying input transport."""
    vapor = np.array([[0.2], [0.7]])
    heat = np.array([0.4, 0.6, 1.0])
    transport = 4 * np.pi * 1e-6 * D * vapor
    delta = np.array([1.0, 0.0, -1.0])
    actual = par.dynamics.get_mass_transfer_rate_latent_heat(
        delta,
        transport,
        T,
        M,
        np.array([0.0, L, L]),
        K,
        SAT,
        D,
        vapor_transition_factor=vapor,
        heat_transition_factor=heat,
    )
    iso = par.dynamics.get_mass_transfer_rate(delta, transport, T, M)
    np.testing.assert_array_equal(actual[:, :2], iso[:, :2])
    assert np.all((actual[:, 2] < 0) & (actual[:, 2] > iso[:, 2]))


@pytest.mark.parametrize(
    "bad", [0, -1, 1.1, np.inf, np.nan, None, True, np.array([True]), [], "1"]
)
def test_invalid_factors(bad):
    """The helper needs a pair. The strategy derives the vapor factor."""
    for vapor, heat in ((bad, 1), (1, bad)):
        with pytest.raises(ValueError, match="transition"):
            par.dynamics.get_mass_transfer_rate_latent_heat(
                1,
                1,
                T,
                M,
                L,
                K,
                SAT,
                D,
                vapor_transition_factor=vapor,
                heat_transition_factor=heat,
            )
    if bad is not None:
        with pytest.raises(ValueError, match="heat_transition_factor"):
            par.dynamics.CondensationLatentHeat(M, heat_transition_factor=bad)


def test_extreme_heat_limitation_and_nonpositive_resistance():
    """The finite result can be representable even if f_v/f_h overflows."""
    rate = par.dynamics.get_mass_transfer_rate_latent_heat
    factors = dict(vapor_transition_factor=0.9, heat_transition_factor=1e-310)
    args = (1.0, 1.0, T, M)
    iso = par.dynamics.get_mass_transfer_rate(*args)
    assert rate(*args, 0.0, K, SAT, D, **factors) == iso
    actual = rate(*args, L, K, SAT, D, **factors)
    slope = SAT * M / (R * T**2) * (L * M / (R * T) - 1)
    expected = iso / (D * slope * L * 0.9 / K) * 1e-310
    assert actual > 0
    assert actual / expected == pytest.approx(1.0, rel=1e-6)
    with pytest.raises(ValueError, match="Thermal resistance"):
        rate(*args, 1e5, K, SAT, D, **factors)


@pytest.mark.parametrize("heat", [0.5, 0.6])
def test_explicit_factors_reject_overflowing_thermal_resistance(heat):
    """An explicit equal pair validates the same domain as a distinct pair."""
    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match="Thermal resistance"),
    ):
        par.dynamics.get_mass_transfer_rate_latent_heat(
            1.0,
            1.0,
            T,
            M,
            L,
            K,
            1e308,
            D,
            vapor_transition_factor=0.5,
            heat_transition_factor=heat,
        )
