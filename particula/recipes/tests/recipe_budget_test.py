"""Independent budgets for synthetic closed water and size analysis recipes."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from particula.dynamics import MassCondensation
from particula.recipes import run_analysis, run_simulation, save_aerosol
from particula.recipes._condensation import build_condensation, inventory
from particula.recipes.analysis import _check_totals, _positive_radii
from particula.recipes.tests.analysis_test import request_for
from particula.recipes.tests.isothermal_test import WATER, water_box
from particula.util.constants import GAS_CONSTANT


def test_closed_inventory_counts_liquid_only_once():
    """Count synthetic liquid and vapor in units of 2^-14 kg.

    Particula (2026), check closed water transfer.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/getting-started/simulation-recipes.md#check-closed-water-transfer
    In 1/4 m^3 vapor at 2^-10 kg/m^3 contributes four units.
    In bins of 2^-50, 2^-49, 2^-48 and 2^-47 kg per particle,
    the raw counts contribute 1, 0, 3 and 2 units. Air is inert in either gas order.
    All products and sums are exactly representable.
    """
    state = water_box(volume=0.25)
    state.environment.saturation_ratio[0, 1] *= (
        2.0**-10 / state.gas.concentration[0, 1]
    )
    state.gas.concentration[0, 1] = 2.0**-10
    state.particles.masses[0, :, 0] = np.array([1, 2, 4, 8]) * 2.0**-50
    state.particles.population[0] = [2**36, 0, 3 * 2**34, 2**34]
    assert inventory(state, 1) == 10 * 2.0**-14
    gas = state.gas
    gas.name.reverse()
    gas.molar_mass[:] = gas.molar_mass[::-1]
    gas.partitioning[:] = gas.partitioning[::-1]
    gas.concentration[:] = gas.concentration[:, ::-1]
    ratio = state.environment.saturation_ratio
    ratio[:] = ratio[:, ::-1]
    assert inventory(state, 0) == 10 * 2.0**-14


def test_recipe_surface_tension_sets_growth_crossover():
    """Bracket the equilibrium radius in one synthetic isothermal step.

    Petters and Kreidenweis (2007), Eq. 1,
    https://doi.org/10.5194/acp-7-1961-2007
    Particula (2026), isothermal growth, Eq. 1,
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/theory/dynamics/condensation-equations.md#condensation-isothermal
    For pure water a_w=1 and D=2r. Set log(S)=2σM/(ρRT r*) with
    r*=1 µm. Surface pressure exceeds the gas pressure below r*,
    and falls below it above r*. The ±1% bracket tests the configured
    tension in N/m. The fixture shares the planar Buck reference.
    """
    tension = 0.055
    ratio = np.exp(
        2 * tension * 0.01801528 / (1000 * GAS_CONSTANT * 298.15 * 1e-6)
    )
    state = water_box(ratio=ratio)
    radii = np.array([0.5, 0.99, 1.01, 2.0]) * 1e-6
    initial = 4 * np.pi / 3 * 1000 * radii**3
    state.particles.masses[0, :, 0] = initial
    process = json.loads(WATER)["processes"][0]
    process["parameters"]["surface_tension"] = tension
    build_condensation(process, state).execute(state, time_step=1e-5)
    final = state.particles.masses[0, :, 0]
    assert np.all(np.isfinite(final) & (final > 0))
    change = final - initial
    assert_array_equal(np.sign(change), [-1, -1, 1, 1])


def test_unrecorded_steps_cannot_temporarily_lose_water(tmp_path, monkeypatch):
    """Detect a synthetic leak even if it would heal before the next record.

    Particula (2026), check closed water transfer.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/getting-started/simulation-recipes.md#check-closed-water-transfer
    In 0.25 m^3 a vapor deficit of 2^-36 kg/m^3 loses 2^-38 kg.
    At roughly 0.006 kg total this exceeds the per-step 1e-12 relative
    budget but would pass a 1e-8 kg absolute tolerance.
    """
    binding = tmp_path / "input"
    save_aerosol(water_box(volume=0.25), binding)
    changes = iter([-(2.0**-36), 2.0**-36])

    def transient_leak(self, state, **kwargs):
        state.gas.concentration[0, 1] += next(changes, 0.0)

    monkeypatch.setattr(MassCondensation, "execute", transient_leak)
    with pytest.raises(ValueError, match="closed water inventory"):
        run_simulation(WATER, aerosol=binding, output=tmp_path / "output")
    assert next(changes, None) == 2.0**-36


def test_histogram_radius_uses_material_density():
    """Recover sphere radii from synthetic masses in kg.

    Particula (2026), rebin an existing history.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/getting-started/simulation-recipes.md#rebin-an-existing-history
    A sphere of radius 30 nm and density 1500 kg/m^3 has mass
    4πρr³/3. Eight times the mass doubles r, eight times the
    density halves it. Allow a few ulps for the cube root.
    """
    mass = 4 * np.pi / 3 * 1500 * (30e-9) ** 3
    masses = mass * np.array([1, 8, 125])
    for density, scale in [(1500, 1), (12000, 0.5)]:
        assert_allclose(
            _positive_radii(masses, density),
            np.array([30, 60, 150]) * 1e-9 * scale,
            rtol=3e-15,
            atol=0,
        )


@pytest.mark.parametrize("field", ["number_density", "particle_mass_density"])
def test_missing_trace_totals_in_selected_row(field):
    """A synthetic dilute row must agree with both recorded moments.

    Particula (2026), rebin an existing history.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/getting-started/simulation-recipes.md#rebin-an-existing-history
    Two fractional bins contribute (1+3)e-10 m^-3 and
    (1*2 + 3*5)e-28 kg/m^3. A default absolute tolerance could
    accept losing either entire total. Also reject a one part per
    million discrepancy, far above rounding in these two-term sums.
    """
    weights = np.array([1e-10, 3e-10])
    arrays = {
        "particle_masses": np.array([[[[1.0], [4.0]]], [[[2.0], [5.0]]]])
        * 1e-18,
        "number_density": np.array([[1.0], [4e-10]]),
        "particle_mass_density": np.array([[[1e-18]], [[17e-28]]]),
    }
    _check_totals(arrays, 1, weights)
    arrays[field][1] *= 1.000001
    with pytest.raises(ValueError, match=field):
        _check_totals(arrays, 1, weights)
    arrays[field][1] = 0
    with pytest.raises(ValueError, match=field):
        _check_totals(arrays, 1, weights)


def test_histogram_retains_rare_bins_after_a_dominant_mode(tmp_path):
    """Keep a synthetic sparse tail below one ulp of the leading count.

    Particula (2026), rebin an existing history.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/getting-started/simulation-recipes.md#rebin-an-existing-history
    At 0.25 m^3 multiply each raw count by four. The last two
    intervals each carry less than half an ulp of 2^32 m^-3 so
    subtracting successive cumulative totals erases both. The
    empty interval between 1 and 2 µm must remain empty.
    """
    state = water_box(volume=0.25)
    state.particles.population[0] = [2**30, 0.25, 2.0**-30, 3 * 2.0**-30]
    binding, parent = tmp_path / "input", tmp_path / "history"
    save_aerosol(state, binding)
    config = json.loads(WATER)
    config["integration"]["steps"] = 1
    config["observations"]["every_steps"] = 1
    run_simulation(json.dumps(config), aerosol=binding, output=parent)
    request = request_for(
        parent,
        time_row=0,
        radius_edges=[0, 0.75e-6, 1.2e-6, 1.8e-6, 3e-6, 5e-6],
    )
    result = run_analysis(request, parent=parent)
    assert result.number_density_m3 == (2**32, 1, 0, 2.0**-28, 3 * 2.0**-28)
