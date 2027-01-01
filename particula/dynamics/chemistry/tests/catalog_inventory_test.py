"""Synthetic CPU checks of gas catalog conversion and inventory limits.

The examples isolate individual contracts before integration. Extreme
volumes and subnormal amounts probe binary64 arithmetic only.
"""

from fractions import Fraction
from math import exp, log, ulp
from types import SimpleNamespace

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog import closed_box, gas_box, native
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
)
from particula.dynamics.chemistry.catalog.reservoir import GasTerm
from particula.gas import GasData


def test_peroxide_counts_repeated_atoms():
    """Count both groups in the synthetic inventory of one CH₃OOH molecule.

    CH₃ supplies three H and one C. OOH adds two O and another H.
    Particula contributors (2026), reviewed formula list and atom counts:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/particula/dynamics/chemistry/catalog/native.py#L19-L66
    """
    assert native._elements("CH3OOH") == {"C": 1, "H": 4, "O": 2}


def test_oxygen_states_keep_distinct_columns():
    """Preserve excitation in a synthetic mixture with three oxygen atoms.

    One excited O and two ground-state O have identical atomic composition
    per particle but different kinetic identities. Neither label denotes O₃.
    Particula contributors (2026), catalog aliases and identity conflicts:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/particula/dynamics/chemistry/catalog/native.py#L58-L59
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/docs/guide/processes/gas-chemistry.md#L1680-L1697
    """
    side = {"O1D_CB4": 1, "O3P": 2}
    declared = {"O1D_CB4": {"O": 1}, "O3P": {"O": 1}}
    assert native._normalize(side, declared) == {"O1D": 1, "O": 2}
    declared["O3P"] = {"O": 3}
    with pytest.raises(ValueError, match="conflicting molecular identities"):
        native._normalize(side, declared)


def test_atom_balance_rejects_equal_total_with_element_swap():
    """Conserve each element separately in a synthetic peroxide split.

    Two HO₂ contain H₂O₄, as do H₂O₂ and O₂ together. Replacing O₂ with
    H₂ still gives six atoms but creates two H and destroys two O.
    Particula contributors (2026), HO₂ reaction and elemental closure:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/docs/guide/processes/gas-chemistry.md#L2883-L2895
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/particula/dynamics/chemistry/catalog/native.py#L224-L240
    """
    lhs = {"HO2": 2}
    reaction, _ = native._balanced_sides("split", lhs, {"H2O2": 1, "O2": 1}, {})
    assert reaction["reactants"] == {"gas:HO2": 2}
    assert reaction["products"] == {"gas:H2O2": 1, "gas:O2": 1}
    with pytest.raises(ValueError, match="external material budget"):
        native._balanced_sides("swap", lhs, {"H2O2": 1, "H2": 1}, {})


def test_omitted_oxygen_must_supply_four_atoms():
    """Check the material declaration for synthetic complete CH₄ oxidation.

    CO₂ + 2 H₂O requires four O atoms per event, hence two O₂ on the
    reactant side. Declaring monatomic O under that name halves the supply.
    This is a bookkeeping example with zero kinetic order in oxygen.
    Particula contributors (2026), omitted gas term contract:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/particula/dynamics/chemistry/catalog/native.py#L168-L188
    """
    lhs, rhs = {"CH4": 1}, {"CO2": 1, "H2O": 2}
    bad = GasTerm("O2", (("O", 1),), -2, 0, ("synthetic",))
    with pytest.raises(ValueError, match="invalid omitted gas term"):
        native._add_term(bad, lhs, rhs, {})
    assert lhs == {"CH4": 1}
    term = GasTerm("O2", (("O", 2),), -2, 0, ("synthetic",))
    declared = native._add_term(term, lhs, rhs, {})
    assert declared == {"O2": {"O": 2}}
    assert lhs == {"CH4": 1, "O2": 2}
    assert rhs == {"CO2": 1, "H2O": 2}


def test_molecular_and_molar_collision_frequencies_agree():
    """Recover the same synthetic first-order loss frequency in s⁻¹.

    At 240 K, C = 240 ln 2 K doubles the source prefactor and b = −2
    contributes (300/240)². At 300 K only the 2^(4/5) exponential
    factor remains. Multiply the molecular coefficient by the
    partner density in molecules/cm³, or the molar one by mol/m³.
    The SI values give 6.02214076 × 10¹⁰ molecules/cm³ at 10⁻⁷ mol/m³
    and Eₐ = −240 ln(2) k_B N_A ≈ −1383.155117194555 J/mol.
    A unimolecular loss already has units s⁻¹, so its prefactor must
    survive unchanged. Use the SI product k_B N_A as an independent
    reference for R in J/(mol K).
    Particula contributors (2026), source and native Arrhenius laws:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/particula/dynamics/chemistry/catalog/readers.py#L11
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/docs/guide/processes/gas-chemistry.md#L2776-L2803
    BIPM (2019), SI Brochure, Table 1, https://doi.org/10.59161/AUEZ1291
    """
    decay = native._native_rate((0.125, 0, 0, 300), 1)
    assert decay["units"] == "1/s"
    assert decay["A"] == 0.125

    reference_r = 8.31446261815324
    rate = native._native_rate((3e-12, 240 * log(2), -2, 300), 2)
    assert rate["units"] == "m^3/mol/s"
    assert rate["Ea_J_per_mol"] == pytest.approx(
        -1383.155117194555, rel=1e-15, abs=0
    )
    partner = 6.02214076e10  # molecules/cm³
    molar = 1e-7  # mol/m³
    for temperature, factor in [(240, 2 * (5 / 4) ** 2), (300, 2**0.8)]:
        coefficient = rate["A"] * (temperature / rate["T_ref_K"]) ** rate["b"]
        frequency = (
            molar
            * coefficient
            * exp(-rate["Ea_J_per_mol"] / (temperature * reference_r))
        )
        # A few binary64 products and a log/exp round trip.
        assert frequency == pytest.approx(
            3e-12 * factor * partner, rel=3e-15, abs=0
        )


def test_dry_air_closure_resolves_second_step_above_unity():
    """Separate synthetic dry gas closure from the water inventory.

    At 100 kPa total and 2 kPa water, dry H₂O is 2/98 mol/mol.
    N₂ and O₂ alone fill the dry basis. One binary64 step above unity
    is permitted for conversion rounding, two are an excess.
    Particula contributors (2026), Change concentration units:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/docs/guide/processes/gas-chemistry.md#L2042-L2054
    """
    oxygen = dict(name="O2", initial=0.25 + ulp(1.0))
    data = dict(
        units="mol/mol",
        air_basis="dry",
        pressure_Pa=100000,
        water_pressure_Pa=2000,
        columns=[
            dict(name="N2", initial=0.75),
            dict(name="H2O", initial=2 / 98),
            oxygen,
        ],
    )
    closed_box._check_fractions(data)
    oxygen["initial"] = 0.25 + 2 * ulp(1.0)
    with pytest.raises(IncompatibleBoxInputError, match="exceeds one"):
        closed_box._check_fractions(data)


def test_water_and_tracked_gases_share_each_air_bath():
    """Fill one synthetic bath and overfill only the second at 300 K.

    From SI defining constants, set P = 40 k_B N_A T in Pa and water
    to 0.8 N_A / 10⁶ molecules/cm³. The first box therefore fills
    40 mol/m³ exactly. The second exceeds it by 0.0005 mol/m³, smaller
    than a 0.1% shift in water but well above binary64 roundoff.
    The capacity check accommodates the host's rounded k_B.
    Particula contributors (2026), EAM shared air inventory:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/particula/dynamics/chemistry/catalog/closed_box.py#L432-L442
    BIPM (2019), SI Brochure, Table 1, https://doi.org/10.59161/AUEZ1291
    """
    mass = np.array([0.033, 0.034, 0.032])
    molar = np.array([[0.1, 0.1, 39.0], [0.1, 0.1005, 39.0]])
    gas = GasData(["HO2", "H2O2", "O2"], mass, molar * mass, np.zeros(3, bool))
    water = {"water_molecules_cm3": 4.817712608e17}
    pressure = 99773.55141783888
    closed_box._check_air_inventory(gas, 300, pressure, water, box=0)
    with pytest.raises(IncompatibleBoxInputError, match="exceed air"):
        closed_box._check_air_inventory(gas, 300, pressure, water, box=1)


def test_oxygen_excess_follows_each_limiting_reactant():
    """Switch the limiting reagent in synthetic A + B + 2 O₂ → C.

    Evolving O₂ must exceed twice min(A, B) in mol/m³. The two boxes
    need 4 and 6 respectively. A maintained target during stepping only
    needs to stay positive after the initial excess check.
    For a second synthetic balance, 2 CO + O₂ → 2 CO₂, 6 mol/m³ of
    CO limits the extent to 3 mol/m³, so 4 mol/m³ of O₂ is in excess.
    Particula contributors (2026), two-O₂ uptake and supply guard:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/docs/guide/processes/gas-chemistry.md#L1474-L1485
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/particula/dynamics/chemistry/catalog/closed_box.py#L618-L644
    """
    bound = SimpleNamespace(
        gas_names=("O2", "C", "A", "B"),
        indices=(2, 3, 0, 1),
        stoichiometry=((-1, -1, -2, 1),),
    )
    molar = np.array([[2.0, 8.0, 5.0, 0.0], [9.0, 3.0, 7.0, 0.0]])
    closed_box._check_oxygen_supply(bound, molar)
    for box, demand in enumerate((4, 6)):
        limited = molar.copy()
        limited[box, 2] = demand
        with pytest.raises(
            IncompatibleBoxInputError, match="stoichiometric demand"
        ):
            closed_box._check_oxygen_supply(bound, limited)
    molar[1, 2] = 1
    closed_box._check_oxygen_supply(bound, molar, prescribed=True)
    molar[1, 2] = 0
    with pytest.raises(IncompatibleBoxInputError, match="positive targets"):
        closed_box._check_oxygen_supply(bound, molar, prescribed=True)

    pair = SimpleNamespace(
        gas_names=("CO", "O2", "CO2"),
        indices=(0, 1, 2),
        stoichiometry=((-2, -1, 2),),
    )
    closed_box._check_oxygen_supply(pair, np.array([6.0, 4.0, 0.0]))
    with pytest.raises(
        IncompatibleBoxInputError, match="stoichiometric demand"
    ):
        closed_box._check_oxygen_supply(pair, np.array([6.0, 3.0, 0.0]))


def test_target_change_resolves_below_density_precision():
    """Scale a synthetic signed target change before rounding to box mol.

    A quarter of the smallest positive binary64 step per m³ rounds to
    zero as a density but occupies two such steps in an 8 m³ box.
    Particula contributors (2026), independent box and density scales:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/docs/guide/processes/gas-chemistry.md#L3135-L3145
    """
    step = ulp(0.0)
    for sign in (-1, 1):
        change = sign * Fraction(step) / 4
        assert gas_box._scaled(change, 1.0) == 0
        assert gas_box._scaled(change, 8.0) == sign * 2 * step


def test_trace_mass_needs_one_rounding():
    """Recover a synthetic box exchange lost through either intermediate.

    In units of the smallest binary64 step, 2 mol/m³ × 1/16 kg/mol
    × 65/16 m³ gives 65/128 kg, just above half a step. Rounding the
    density first gives zero. Rounding box mol first gives 8 steps,
    then exactly half a mass step, which ties to even at zero.
    Particula contributors (2026), single rounding for derived kg:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/docs/guide/processes/gas-chemistry.md#L3135-L3145
    """
    step = ulp(0.0)
    for sign in (-1, 1):
        row = gas_box._amount(sign * 2 * step, 1 / 16, 65 / 16)
        assert row == dict(
            mol_m3=sign * 2 * step, mol=sign * 8 * step, kg_m3=0, kg=sign * step
        )


def test_initial_hydrogen_overflow_only_after_combining_species():
    """Reject a synthetic box where only the combined H inventory overflows.

    At 3/8 mol/m³ each, CH₄ and H₂O contribute 1.5 and 0.75 mol H/m³.
    At 0.75 × 2¹⁰²³ m³ each element fits separately, while pooling all
    atoms (3 mol/m³) would overflow. At 2¹⁰²³ m³ each H contribution
    still fits, but their sum of 2.25 × 2¹⁰²³ mol exceeds binary64.
    Particula contributors (2026), initial inventories and atom totals:
    https://github.com/uncscode/particula/blob/ada01dda63b2f56e49849c1562f7f86cb07135d9/particula/dynamics/chemistry/catalog/gas_box.py#L52-L81
    """
    species = (("CH4", (("C", 1), ("H", 4))), ("H2O", (("H", 2), ("O", 1))))
    bound = SimpleNamespace(
        mechanism=SimpleNamespace(species=species), molar_masses=(0.016, 0.018)
    )
    density = [0.375 * mass for mass in bound.molar_masses]
    volume = 0.75 * 2.0**1023
    amounts = gas_box._initial_inventory(bound, density, volume)
    assert [row["mol"] for row in amounts] == [0.375 * volume] * 2
    with pytest.raises(
        IncompatibleBoxInputError, match="total outside numeric range"
    ):
        gas_box._initial_inventory(bound, density, 2.0**1023)
