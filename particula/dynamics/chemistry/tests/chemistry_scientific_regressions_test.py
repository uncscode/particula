"""Deterministic references for chemistry rates and physical inventories."""

import json
from math import log

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.dynamics.chemistry.binding import (
    MolarKinetics,
    _sparse_stoichiometry,
)
from particula.dynamics.chemistry.catalog.native import compile_channel
from particula.dynamics.chemistry.mechanism import Reaction, ReactionMechanism
from particula.dynamics.chemistry.ncar import import_ncar
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.resolved import _BoxKinetics
from particula.dynamics.chemistry.tests.mechanism_test import conversion, gas
from particula.dynamics.chemistry.tests.process_test import state_and_process
from particula.dynamics.chemistry.tests.resolved_test import experiment


def test_reaction_order_includes_kinetic_modifier_without_consuming_it():
    """An empirical third-order law needs m⁶ mol⁻² s⁻¹."""
    record = {
        "id": "modified",
        "reactants": {"gas:A": 1},
        "products": {"gas:B": 1},
        "orders": {"gas:M": 2},
        "rate": {"type": "constant", "k": 2, "units": "m^6/mol^2/s"},
    }
    names = ("gas:A", "gas:B", "gas:M")
    reaction = Reaction.parse(record, names)
    assert dict(reaction.orders) == {"gas:A": 1, "gas:M": 2}
    record["rate"]["units"] = "1/s"
    with pytest.raises(ValueError, match="rate units"):
        Reaction.parse(record, names)


def test_net_stoichiometry_cancels_a_catalyst_and_retains_multiplicities():
    """The catalyst turns over without an inventory change."""
    reaction = Reaction.parse(
        {
            "id": "catalyzed_decomposition",
            "reactants": {"gas:A": 1, "gas:M": 1},
            "products": {"gas:B": 2, "gas:M": 1},
            "rate": {"type": "constant", "k": 2, "units": "m^3/mol/s"},
        },
        ("gas:A", "gas:B", "gas:M"),
    )
    assert reaction.signed_coefficients() == {"gas:A": -1, "gas:B": 2}


def test_closed_mass_balance_checks_fractional_discrepancy_in_molar_masses():
    """A small absolute imbalance can be large relative to the species mass."""
    reaction = Reaction.parse(
        {
            "id": "split",
            "reactants": {"gas:A": 1},
            "products": {"gas:B": 2},
            "rate": {"type": "constant", "k": 1, "units": "1/s"},
        },
        ("gas:A", "gas:B"),
    )
    signed = {"gas:A": -1, "gas:B": 2}
    reaction.validate_masses(signed, {"gas:A": 0.04, "gas:B": 0.02})
    # 4e-12 kg/mol is a few nanograms per mol but exceeds 1e-12 in relative terms.
    with pytest.raises(ValueError, match="molar masses do not balance"):
        reaction.validate_masses(signed, {"gas:A": 0.04, "gas:B": 0.02 + 2e-12})


def test_sparse_stoichiometry_preserves_an_empty_reaction_row_and_species_order():
    """A zero net row cannot shift the next reaction's chemical extents."""
    rows = [[-2, 0, 1, 0], [0, 0, 0, 0], [0, 1, -1, 0]]
    offsets, lanes, multipliers = _sparse_stoichiometry(rows)
    assert_array_equal(offsets, [0, 2, 2, 4])
    assert_array_equal(lanes, [0, 2, 1, 2])
    assert_array_equal(multipliers, [-2, 1, 1, -1])


def test_bound_arrhenius_rate_retains_reference_temperature_power():
    """Temperature doubling changes the activation and power factors separately."""
    record = conversion()
    record["reactions"][0]["rate"] = {
        "type": "arrhenius",
        "A": 6,
        "b": -1,
        "Ea_J_per_mol": 8.31446261815324 * 250 * log(3),
        "T_ref_K": 250,
        "units": "m^3/mol/s",
    }
    bound = ReactionMechanism(record).bind(gas(), {"gas:B": "precursor"})
    # E/R = T_ref ln(3). At T_ref the Boltzmann factor is one third.
    # Doubling T halves T_ref/T and takes the square root of that factor.
    assert_allclose(bound.kinetics(250).coefficients, [2], rtol=1e-13, atol=0)
    assert_allclose(
        bound.kinetics(500).coefficients, [np.sqrt(3)], rtol=1e-13, atol=0
    )


def test_molar_rate_sums_competing_extents_with_a_zero_order_channel():
    """A zero-order extent and catalytic loss both contribute to the same lane."""
    kinetics = MolarKinetics(
        net=np.array([[-2, 0], [1, -1], [0, 1], [0, 0]]),
        orders=np.array([[0, 0, 0, 0], [0, 1, 0, 2]]),
        coefficients=np.array([3, 0.5]),
    )
    # Two extents are 3 and 0.5×2×4² = 16 mol/(m³ s).
    rate = kinetics.rate(0, np.array([3.0, 2.0, 0.0, 4.0]))
    assert_array_equal(rate, [-6, -13, 16, 0])
    assert_allclose(rate @ [0.01, 0.02, 0.02, 0.04], 0, atol=2e-16)


def test_resolved_uptake_rate_uses_current_area_and_number_weighted_gas_sink():
    """An eightfold volume increase quadruples collision area in each live slot."""
    initial, process, _ = experiment("uptake")
    p = initial.particles
    kinetics = _BoxKinetics(process.bound, initial)
    molar = kinetics.initial.copy()
    molar[2:] *= 8
    rate = kinetics.rate(0, molar)
    volumes = (p.masses[0, :2] / p.density).sum(axis=1)
    # A sphere of volume 8 V has area (36π)^(1/3) (8 V)^(2/3).
    area = np.cbrt(36 * np.pi) * (8 * volumes) ** (2 / 3)
    speed = np.sqrt(
        8
        * 8.31446261815324
        * initial.environment.temperature[0]
        / (0.04 * np.pi)
    )
    gas_molar = initial.gas.concentration[0, 1] / 0.04
    extent = (0.008 / 4) * speed * gas_molar * area
    number = p.population[0, :2] / p.volume[0]
    assert_allclose(rate[:2], [0, -(number @ extent)], rtol=1e-13, atol=0)
    expected_particles = np.zeros((3, 4))
    expected_particles[:2, 1] = 0.25 * extent / volumes
    expected_particles[:2, 3] = 0.75 * extent / volumes
    assert_allclose(
        rate[2:].reshape(3, 4), expected_particles, rtol=1e-13, atol=0
    )


def test_resolved_publication_preserves_closed_inventory_and_inert_lanes():
    """Convert a synthetic molar transfer back to each slot's own kg basis."""
    state, process, _ = experiment("uptake")
    p = state.particles
    before = p.masses.copy()
    gas_before = state.gas.concentration.copy()
    kinetics = _BoxKinetics(process.bound, state)
    final = kinetics.initial.copy()
    volumes = (before[0, :2] / p.density).sum(axis=1)
    taken = np.array([4e-19, 2e-19])
    # Send each slot's uptake to a different product lane with molar mass 0.04.
    final[2:].reshape(3, 4)[[0, 1], [1, 3]] += taken / volumes
    delta_molar_density = p.population[0, :2] @ taken / p.volume[0]
    final[1] -= delta_molar_density
    kinetics.publish(state, final)
    expected = before.copy()
    expected[0, [0, 1], [1, 3]] += 0.04 * taken
    assert_allclose(p.masses, expected, rtol=1e-13, atol=0)
    gas_before[0, 1] -= 0.04 * delta_molar_density
    assert_allclose(state.gas.concentration, gas_before, rtol=1e-13, atol=0)


def test_gas_advance_uses_catalyst_as_a_fixed_concentration_in_closed_box():
    """A conserved catalyst induces an exact pseudo-first-order decay."""
    state, _ = state_and_process("arrhenius", "rk23")
    state.gas.name[:] = ["carrier", "B", "M", "A"]
    state.gas.molar_mass[:] = [0.028, 0.06, 0.032, 0.06]
    state.gas.concentration[0] = [0.028, 0.0, 3 * 0.032, 1.25 * 0.06]
    before = state.gas.concentration.copy()
    record = {
        "version": 1,
        "basis": "mol/m^3-air",
        "species": {"gas:A": {}, "gas:B": {}, "gas:M": {}},
        "reactions": [
            {
                "id": "catalysis",
                "reactants": {"gas:A": 1, "gas:M": 1},
                "products": {"gas:B": 1, "gas:M": 1},
                "rate": {"type": "constant", "k": 0.5, "units": "m^3/mol/s"},
            }
        ],
    }
    process = GasChemistry(
        ReactionMechanism(record).bind(state.gas),
        ChemistrySolver(rtol=1e-9, atol=1e-14),
    )
    process.advance(state, time=0, time_step=0.25, context=None)
    surviving = before[0, 3] * np.exp(-0.5 * 3 * 0.25)
    expected = [0.028, before[0, 3] - surviving, 0.096, surviving]
    # RK23 error against the closed-form molar reaction is controlled by rtol.
    assert_allclose(state.gas.concentration[0], expected, rtol=1e-8, atol=0)
    assert_array_equal(state.gas.concentration[0, [0, 2]], before[0, [0, 2]])


def test_ncar_import_preserves_two_product_molecules_per_reaction(tmp_path):
    """A first-order decomposition produces two product molecules per extent."""
    path = tmp_path / "split.json"
    path.write_text(
        json.dumps(
            {
                "version": "1.3.0",
                "name": "split",
                "species": [{"name": "A"}, {"name": "B"}],
                "phases": [
                    {"name": "g", "species": [{"name": "A"}, {"name": "B"}]}
                ],
                "reactions": [
                    {
                        "name": "split",
                        "type": "ARRHENIUS",
                        "gas phase": "g",
                        "A": 0.4,
                        "reactants": [{"species name": "A"}],
                        "products": [{"species name": "B", "coefficient": 2}],
                    }
                ],
            }
        )
    )
    imported = import_ncar(path)
    reaction = imported.to_dict()["reactions"][0]
    assert reaction["products"] == {"gas:B": 2}
    assert reaction["rate"]["units"] == "1/s"


def test_catalog_first_order_channel_keeps_its_inverse_second_prefactor():
    """Concentration unit conversion is absent for a unimolecular rate."""
    native, species = compile_channel(
        {
            "id": "thermal_split",
            "reason": "",
            "metadata": {},
            "reactants": {"N2O5": 1},
            "products": {"NO2": 1, "NO3": 1},
            "equation": "N2O5 = NO2 + NO3",
            "kinetics": (0.25, -200, 0, 300),
        }
    )
    assert native["rate"]["A"] == 0.25
    assert native["rate"]["units"] == "1/s"
    assert_allclose(
        native["rate"]["Ea_J_per_mol"], 1662.892523630648, rtol=1e-13, atol=0
    )
    assert species["gas:N2O5"]["elements"] == {"N": 2, "O": 5}
