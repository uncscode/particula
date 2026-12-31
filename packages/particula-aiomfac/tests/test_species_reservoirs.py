"""Verify exclusive reservoirs, individual ion budgets and native publication."""

import os
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from particula_aiomfac import (
    ConvergenceError,
    GasReaction,
    IonSurface,
    MixtureSpec,
    SolidSalt,
    SpeciesInventory,
    SpeciesLayout,
)
from particula_aiomfac.reservoirs import HCL_298, NH3_298, _ion_mw
from scipy.constants import Avogadro, R

pytest.importorskip("particula")
from particula.equilibria import Equilibria, EquilibriaFactory
from particula.particles import ActivityFactory


def provider():
    """Bind acidic sodium chloride and its references at 298.15 K."""
    groups = {
        "water": {16: 1},
        "NaCl": {202: 1, 242: 1},
        "HCl": {205: 1, 242: 1},
    }
    return ActivityFactory().get_strategy(
        "aiomfac",
        {
            "mixture": MixtureSpec(groups),
            "material_mapping": dict(enumerate(groups)),
            "phase_mode": "stable",
            "solids": {"NaCl": "halite"},
        },
    )


def test_salt_changes_mass_owner_and_dry_residue_redissolves():
    """Salt label, dissolved ions and dry residuals never duplicate mass."""
    model = provider()
    assert deepcopy(model).prepared_identity() == model.prepared_identity()
    solve = (
        EquilibriaFactory()
        .get_strategy("liquid_vapor", {"activity_model": model})
        .solve
    )
    initial = SpeciesInventory(
        solids={"NaCl": 1.0}, liquid_neutrals={"water": 1000.0}
    )
    wet = solve(species_inventory=initial, temperature=298.15).inventory
    assert wet.solids["NaCl"] == 0
    np.testing.assert_allclose(
        [wet.liquid_ions[202], wet.liquid_ions[242]],
        [0.3933747412, 0.6066252588],
        rtol=1e-8,
    )
    dry = solve(
        species_inventory=replace(wet, liquid_neutrals={}), temperature=298.15
    ).inventory
    assert dry.solids["NaCl"] == pytest.approx(1.0)
    assert sum(dry.liquid_ions.values()) == 0.0
    charged = solve(
        species_inventory=replace(dry, residual_ions={202: 0.1}),
        temperature=298.15,
    )
    assert charged.inventory.residual_ions[202] == pytest.approx(0.1)
    back = solve(
        species_inventory=replace(dry, liquid_neutrals={"water": 1000.0}),
        temperature=298.15,
    )
    assert back.inventory.liquid_ions == pytest.approx(wet.liquid_ions)
    assert back.mass_balance_error < 1e-12


@pytest.fixture
def ammonium_chloride():
    """Use a synthetic NH4Cl dissolution product at 298.15 K."""
    return _ammonium_chloride()


def _ammonium_chloride(**extra):
    groups = {
        "water": {16: 1},
        "NH4Cl": {204: 1, 242: 1},
        "HCl": {205: 1, 242: 1},
        "NaCl": {202: 1, 242: 1},
        **extra,
    }
    return ActivityFactory().get_strategy(
        "aiomfac",
        {
            "mixture": MixtureSpec(groups),
            "material_mapping": dict(enumerate(groups)),
            "phase_mode": "stable",
            "solids": {"NH4Cl": SolidSalt(np.log10(22.1))},
        },
    )


@pytest.mark.parametrize("gas", [1000.0, 0.0, 500.0])
def test_dry_ammonium_chloride_exchange_is_unsupported(ammonium_chloride, gas):
    """Hold N and Cl at 1000 nmol/m³ each across initial phase splits."""
    # nmol/m³ times kg/mol gives µg/m³. Use the model's ion masses.
    feed = SpeciesInventory(
        gases={"NH3": gas * 0.017030, "HCl": gas * 0.036461},
        solids={"NH4Cl": (1000 - gas) * 0.053491},
    )
    original = deepcopy(feed)
    with pytest.raises(ValueError, match="dry NH4Cl gas-solid exchange"):
        ammonium_chloride.equilibrate_species(
            species_inventory=feed,
            temperature=298.15,
            gas_reactions={"NH3": NH3_298, "HCl": HCL_298},
        )
    assert feed == original


def test_dry_ammonium_chloride_uses_declared_chemistry(ammonium_chloride):
    """Gas aliases preserve the reaction, disabling the crystal removes it."""
    feed = SpeciesInventory(gases={"base": 17.030, "acid": 36.461})
    options = {
        "species_inventory": feed,
        "temperature": 298.15,
        "gas_reactions": {"acid": HCL_298, "base": NH3_298},
    }
    with pytest.raises(ValueError, match="dry NH4Cl gas-solid exchange"):
        ammonium_chloride.equilibrate_species(**options)
    out = ammonium_chloride.equilibrate_species(**options, solids={})
    assert out.inventory.gases == pytest.approx(feed.gases)
    assert out.inventory.solids == {}


@pytest.mark.parametrize("reactions", [{}, {"HCl": HCL_298}])
def test_dry_ammonium_chloride_without_exchange(ammonium_chloride, reactions):
    """Dry crystal accounting remains available without the reaction pair."""
    dry = ammonium_chloride.equilibrate_species(
        species_inventory=SpeciesInventory(solids={"NH4Cl": 1.0}),
        temperature=298.15,
        gas_reactions=reactions,
    )
    assert dry.inventory.solids == pytest.approx({"NH4Cl": 1.0})
    assert dry.residual == 0.0


@pytest.mark.parametrize("name", ["NH3", "HCl"])
def test_dry_ammonium_chloride_single_gas(ammonium_chloride, name):
    """Chloride in halite cannot substitute for HCl gas."""
    gas = ammonium_chloride.equilibrate_species(
        species_inventory=SpeciesInventory(
            gases={name: 1.0}, solids={"NaCl": 1.0}
        ),
        solids={**ammonium_chloride.solids, "NaCl": "halite"},
        temperature=298.15,
        gas_reactions={"NH3": NH3_298, "HCl": HCL_298},
    )
    assert gas.inventory.gases[name] == pytest.approx(1.0)
    assert gas.inventory.solids == pytest.approx({"NaCl": 1.0, "NH4Cl": 0.0})
    assert gas.residual == 0.0


def test_dry_ammonium_chloride_from_ions(ammonium_chloride):
    """Drying a brine can supply the crystal even with empty gas lanes."""
    with pytest.raises(ValueError, match="dry NH4Cl gas-solid exchange"):
        ammonium_chloride.equilibrate_species(
            species_inventory=SpeciesInventory(
                liquid_ions={204: 18.038, 242: 35.453}
            ),
            temperature=298.15,
            gas_reactions={"NH3": NH3_298, "HCl": HCL_298},
        )


@pytest.mark.parametrize("fraction", [1.0, 0.5, 0.0])
def test_wet_ammonium_chloride_exchange(ammonium_chloride, fraction):
    """Both gases partition into water with separate N and Cl closure."""
    feed = SpeciesInventory(
        liquid_neutrals={"water": 1000.0},
        gases={"NH3": 17.030 * fraction, "HCl": 36.461 * fraction},
        solids={"NH4Cl": 53.491 * (1 - fraction)},
    )
    original = deepcopy(feed)
    out = ammonium_chloride.equilibrate_species(
        species_inventory=feed,
        temperature=298.15,
        gas_reactions={"NH3": NH3_298, "HCl": HCL_298},
    )
    assert feed == original
    inv = out.inventory
    # The original all-gas solution in µg/m³ is independent of the split.
    assert inv.gases == pytest.approx(
        {"NH3": 0.943975821685, "HCl": 1.80378628438}, rel=1e-8
    )
    assert inv.liquid_neutrals["water"] == pytest.approx(1000.0, rel=1e-10)
    assert out.residual < 1e-7
    assert out.mass_balance_error < 1e-8
    assert abs(out.charge_balance_mol_m3) < 1e-15
    assert inv.solids["NH4Cl"] == 0.0
    pressures = {}
    for gas, ion, gas_mw, ion_mw in (
        ("NH3", 204, 0.017030, 0.018038),
        ("HCl", 242, 0.036461, 0.035453),
    ):
        vapor = inv.gases[gas] / gas_mw
        assert 0 < vapor < 1000
        pressures[gas] = vapor * 1e-9 * R * 298.15
        assert vapor + inv.liquid_ions[ion] / ion_mw == pytest.approx(
            1000, rel=1e-8
        )
    # Multiplying the two dissolution laws cancels the proton activity.
    liquid = out.condensed.liquids.alpha
    product = liquid.ion_activity_products[
        liquid.electrolyte_ids.index((204, 242))
    ]
    expected = product * 101325**2 * np.exp(-NH3_298.log_k - HCL_298.log_k)
    assert pressures["NH3"] * pressures["HCl"] == pytest.approx(
        expected, rel=1e-8, abs=0.0
    )
    acid_product = liquid.ion_activity_products[
        liquid.electrolyte_ids.index((205, 242))
    ]
    assert pressures["HCl"] == pytest.approx(
        101325 * acid_product / 1.971e6, rel=1e-8, abs=0.0
    )


def test_wet_ammonium_chloride_with_excess_ammonia(ammonium_chloride):
    """Keep the ammonia-rich solution when only 1 nmol/m³ of Cl is present."""
    inv = ammonium_chloride.equilibrate_species(
        species_inventory=SpeciesInventory(
            liquid_neutrals={"water": 10.0},
            gases={"NH3": 17.030},
            solids={"NH4Cl": 0.053491},
        ),
        temperature=298.15,
        phase_mode="single_liquid",
        gas_reactions={"NH3": NH3_298, "HCl": HCL_298},
    ).inventory
    assert inv.solids["NH4Cl"] == 0.0
    assert inv.gases["HCl"] == pytest.approx(0.00163421848417, rel=1e-8)
    assert inv.gases["NH3"] / 0.017030 + inv.liquid_ions[204] / 0.018038 == (
        pytest.approx(1001, rel=1e-8)
    )
    assert inv.gases["HCl"] / 0.036461 + inv.liquid_ions[242] / 0.035453 == (
        pytest.approx(1, rel=1e-8)
    )


@pytest.mark.parametrize(
    "water, nitrogen, chloride, sodium_nitrate, shift",
    [
        (10.0, 2000, 1000, 1, 0),
        (1e6, 1000, 2000, 1, 0),
        (1e6, 1000, 2000, 1e-9, 0),
        (1000.0, 1000, 1000, 1, 65),
    ],
)
@pytest.mark.parametrize("inactive_gas", [False, True])
def test_wet_ammonium_chloride_with_nitrate(
    water, nitrogen, chloride, sodium_nitrate, shift, inactive_gas
):
    """Conserve dissolved NaNO3 even at trace amounts in acid or base excess."""
    model = _ammonium_chloride(NaNO3={202: 1, 245: 1}, KNO3={203: 1, 245: 1})
    na, nitrate, nh4, h, cl = _ion_mw([202, 245, 204, 205, 242])
    reactions = {
        name: replace(reaction, log_k=reaction.log_k + shift)
        for name, reaction in (("NH3", NH3_298), ("HCl", HCL_298))
    }
    if inactive_gas:
        # No potassium is present, so this synthetic gas cannot form.
        reactions["KNO3"] = GasReaction({203: 1, 245: 1}, 0.0, 298.15)
    for crystal in (0, 500, 1000):
        feed = SpeciesInventory(
            liquid_neutrals={"water": water},
            liquid_ions={
                202: sodium_nitrate * na,
                245: sodium_nitrate * nitrate,
            },
            solids={"NH4Cl": crystal * (nh4 + cl)},
            gases={
                "NH3": (nitrogen - crystal) * (nh4 - h),
                "HCl": (chloride - crystal) * (h + cl),
            },
        )
        inv = model.equilibrate_species(
            species_inventory=feed,
            temperature=298.15,
            phase_mode="single_liquid",
            gas_reactions=reactions,
        ).inventory
        assert inv.gases.get("KNO3", 0.0) == 0.0
        for ion in (202, 245):
            assert inv.liquid_ions[ion] == pytest.approx(
                feed.liquid_ions[ion], rel=1e-8, abs=0.0
            )
        salt = inv.solids["NH4Cl"] / (nh4 + cl)
        base = inv.gases["NH3"] / (nh4 - h)
        acid = inv.gases["HCl"] / (h + cl)
        assert salt + base + inv.liquid_ions[204] / nh4 == pytest.approx(
            nitrogen, rel=1e-8
        )
        assert salt + acid + inv.liquid_ions[242] / cl == pytest.approx(
            chloride, rel=1e-8
        )
        assert inv.liquid_ions[205] / h + acid == pytest.approx(
            base + (chloride - nitrogen), rel=1e-8, abs=0.0
        )
        if crystal == 0:
            reference = inv.gases
        else:
            assert inv.gases == pytest.approx(reference, rel=1e-8, abs=0.0)


def test_wet_ammonium_chloride_with_remaining_crystal(ammonium_chloride):
    """Two wet starts converge to the same saturated brine and vapor."""
    gas, solid = (
        ammonium_chloride.equilibrate_species(
            species_inventory=feed,
            temperature=298.15,
            phase_mode="single_liquid",
            gas_reactions={"acid": HCL_298, "base": NH3_298},
        ).inventory
        for feed in (
            SpeciesInventory(
                liquid_neutrals={"water": 50.0},
                gases={"base": 17.030, "acid": 36.461},
            ),
            SpeciesInventory(
                liquid_neutrals={"water": 50.0}, solids={"NH4Cl": 53.491}
            ),
        )
    )
    assert solid.solids["NH4Cl"] > 0.0
    assert solid.solids == pytest.approx(gas.solids, rel=1e-8)
    assert solid.gases == pytest.approx(gas.gases, rel=1e-8)
    assert solid.liquid_ions == pytest.approx(gas.liquid_ions, rel=1e-8)
    for inv in (gas, solid):
        crystal = inv.solids["NH4Cl"] / 0.053491
        nitrogen = (
            inv.gases["base"] / 0.017030 + inv.liquid_ions[204] / 0.018038
        )
        chloride = (
            inv.gases["acid"] / 0.036461 + inv.liquid_ions[242] / 0.035453
        )
        assert nitrogen + crystal == pytest.approx(1000, rel=1e-8)
        assert chloride + crystal == pytest.approx(1000, rel=1e-8)
    # A present crystal fixes the aqueous ion product at the supplied Ksp.
    factor = R * 298.15 * 1e-9
    p_base = solid.gases["base"] / 0.017030 * factor
    p_acid = solid.gases["acid"] / 0.036461 * factor
    expected = 22.1 * 101325**2 * np.exp(-NH3_298.log_k - HCL_298.log_k)
    assert p_base * p_acid == pytest.approx(expected, rel=1e-8, abs=0.0)


@pytest.mark.parametrize(
    "start, shift", [("ions", 45), ("gas", 45), ("solid", 40), ("solid", 50)]
)
@pytest.mark.parametrize("extra", [{}, {"NaNO3": {202: 1, 245: 1}}])
def test_wet_ammonium_chloride_trace_exchange(start, shift, extra):
    """Trace closure must hold even with unused ions in the recipe."""
    ammonium_chloride = _ammonium_chloride(**extra)
    feed = SpeciesInventory(liquid_neutrals={"water": 1000.0})
    ammonium, proton, chloride = _ion_mw([204, 205, 242])
    if start == "gas":
        # Use the table precision so that subtracting the two initial
        # 1000 nmol/m³ gases leaves exactly zero net proton inventory.
        feed = replace(
            feed,
            gases={
                "NH3": 1000 * (ammonium - proton),
                "HCl": 1000 * (proton + chloride),
            },
        )
    elif start == "solid":
        feed = replace(feed, solids={"NH4Cl": 1000 * (ammonium + chloride)})
    else:
        feed = replace(feed, liquid_ions={204: 18.038, 242: 35.453})
    out = ammonium_chloride.equilibrate_species(
        species_inventory=feed,
        temperature=298.15,
        solids=ammonium_chloride.solids if start == "solid" else {},
        gas_reactions={
            name: replace(reaction, log_k=reaction.log_k + shift)
            for name, reaction in (("NH3", NH3_298), ("HCl", HCL_298))
        },
    )
    assert out.residual < 1e-7
    inv = out.inventory
    base = inv.gases["NH3"] / 0.017030
    acid = inv.gases["HCl"] / 0.036461
    assert 0 < acid < base < (1e-8 if shift >= 45 else 1e-7)
    assert inv.liquid_ions[205] / 0.001008 + acid == pytest.approx(
        base, rel=1e-8, abs=0.0
    )


def test_neutral_acid_gas_uses_two_aqueous_activities():
    """Compare modeled HCl pressure to the published activity-product law."""
    inv = SpeciesInventory(
        liquid_neutrals={"water": 1000.0},
        solids={"NaCl": 50.0},
        gases={"HCl": 1.0},
    )
    out = provider().equilibrate_species(
        species_inventory=inv,
        temperature=298.15,
        gas_reactions={"HCl": HCL_298},
    )
    state = out.condensed.liquids.alpha
    product = state.ion_activity_products[
        state.electrolyte_ids.index((205, 242))
    ]
    pressure = (
        out.inventory.gases["HCl"] * 1e-9 / (0.001008 + 0.035453) * R * 298.15
    )
    assert pressure == pytest.approx(101325 * product / 1.971e6, rel=2e-4)
    assert sum(out.inventory.liquid_ions.values()) + out.inventory.gases[
        "HCl"
    ] == pytest.approx(51.0)
    assert out.charge_balance_mol_m3 == pytest.approx(0.0, abs=1e-15)


def charged_options():
    """Use explicit test parameters to put measurable amounts in each reservoir."""
    return dict(
        gas_reactions={"Na+": GasReaction({202: 1}, np.log(1e10), 298.15, 1)},
        surface=IonSurface(2e-7, 1.0, {242: -2.0}),
    )


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                os.getenv("AIOMFAC_TEST_CUDA") != "1",
                reason="requires real CUDA",
            ),
        ),
    ],
)
def execution(request):
    return request.param


@pytest.mark.parametrize("water", [10.0, 50.0])
def test_wet_mixed_salt_starts(execution, water):
    """Vary the initial NH4Cl split with fixed dissolved NaNO3."""
    groups = {
        "NaNO3": {202: 1, 245: 1},
        "water": {16: 1},
        "NH4Cl": {204: 1, 242: 1},
        "HCl": {205: 1, 242: 1},
    }
    # Synthetic product for a numerical test of the single-liquid model.
    model = ActivityFactory().get_strategy(
        "aiomfac",
        {
            "mixture": MixtureSpec(groups),
            "material_mapping": dict(enumerate(groups)),
            "phase_mode": "stable",
            "solids": {"NH4Cl": SolidSalt(np.log10(22.1))},
        },
    )
    for crystal in (0, 500, 1000):
        feed = SpeciesInventory(
            liquid_neutrals={"water": water},
            liquid_ions={202: 22.990, 245: 62.004},
            solids={"NH4Cl": crystal * 0.053491},
            gases={
                "NH3": (1000 - crystal) * 0.017030,
                "HCl": (1000 - crystal) * 0.036461,
            },
        )
        out = model.equilibrate_species(
            species_inventory=feed,
            temperature=298.15,
            gas_reactions={"NH3": NH3_298, "HCl": HCL_298},
            phase_mode="single_liquid",
            execution=execution,
        )
        inv = out.inventory
        assert out.residual < 1e-7
        assert out.mass_balance_error < 1e-8
        assert inv.liquid_neutrals["water"] == pytest.approx(water, rel=1e-10)
        # Reconstruct nmol/m³ from the physical reservoirs.
        na = inv.liquid_ions[202] / 0.022990
        nitrate = inv.liquid_ions[245] / 0.062004
        ammonium = inv.liquid_ions[204] / 0.018038
        proton = inv.liquid_ions[205] / 0.001008
        chloride = inv.liquid_ions[242] / 0.035453
        salt = inv.solids["NH4Cl"] / 0.053491
        base = inv.gases["NH3"] / 0.017030
        acid = inv.gases["HCl"] / 0.036461
        np.testing.assert_allclose(
            [
                na,
                nitrate,
                ammonium + salt + base,
                chloride + salt + acid,
                proton + acid,
                na + ammonium + proton,
            ],
            [1000, 1000, 1000, 1000, base, nitrate + chloride],
            rtol=1e-9,
            atol=0,
        )
        assert salt > 0
        assert out.condensed.liquids.beta is None
        liquid = out.condensed.liquids.alpha
        product = liquid.ion_activity_products[
            liquid.electrolyte_ids.index((204, 242))
        ]
        assert product == pytest.approx(22.1, rel=1e-8)
        # Saturation fixes the pressure product irrespective of H+ activity.
        pressure = R * 298.15 * 1e-9 / 101325
        assert base * acid * pressure**2 == pytest.approx(
            22.1 * np.exp(-NH3_298.log_k - HCL_298.log_k), rel=1e-8, abs=0
        )
        # Check each pressure too. The ratio of activity products gives
        # a(NH4+) / a(H+) because both products contain chloride.
        acid_product = liquid.ion_activity_products[
            liquid.electrolyte_ids.index((205, 242))
        ]
        np.testing.assert_allclose(
            [base * pressure, acid * pressure],
            [
                product / acid_product * np.exp(-NH3_298.log_k),
                acid_product * np.exp(-HCL_298.log_k),
            ],
            rtol=1e-8,
            atol=0,
        )
        amounts = [base, acid, salt, ammonium, chloride, proton]
        if crystal == 0:
            reference = amounts
        else:
            np.testing.assert_allclose(amounts, reference, rtol=1e-8, atol=0)


def _hcl_exchange(amount, execution="cpu"):
    groups = {
        "water": {16: 1},
        "NaNO3": {202: 1, 245: 1},
        "HCl": {205: 1, 242: 1},
    }
    model = ActivityFactory().get_strategy(
        "aiomfac",
        {
            "mixture": MixtureSpec(groups),
            "material_mapping": dict(enumerate(groups)),
            "phase_mode": "stable",
        },
    )
    feed = SpeciesInventory(
        liquid_neutrals={"water": 1e6},
        liquid_ions={202: amount * 0.022990, 245: amount * 0.062004},
        gases={"HCl": 72.922},
    )
    out = model.equilibrate_species(
        species_inventory=feed,
        temperature=298.15,
        gas_reactions={"HCl": HCL_298},
        phase_mode="single_liquid",
        execution=execution,
    )
    return feed, out


@pytest.mark.parametrize("amount", [1.0, 1e-5, 1e-9])
def test_hcl_preserves_each_sodium_nitrate_ion(execution, amount):
    """HCl cannot change either ion of dissolved NaNO3 (nmol/m³)."""
    feed, out = _hcl_exchange(amount, execution)
    inv = out.inventory
    assert out.residual <= 1e-7
    for ion in (202, 245):
        assert inv.liquid_ions[ion] == pytest.approx(
            feed.liquid_ions[ion], rel=1e-8, abs=0.0
        )
    acid = inv.gases["HCl"] / 0.036461
    for ion, mw in ((205, 0.001008), (242, 0.035453)):
        assert inv.liquid_ions[ion] / mw + acid == pytest.approx(2000, rel=1e-8)


@pytest.mark.parametrize(
    "exchange, chloride",
    [("NH3", 1000), ("NH3", 2000), ("pair", 2000), ("pair_with_HNO3", 2000)],
)
def test_trace_nitrate_across_wet_starts(execution, exchange, chloride):
    """Count nitrate in both reservoirs, independently of the NH4Cl split."""
    model = _ammonium_chloride(NaNO3={202: 1, 245: 1})
    reactions = {"NH3": NH3_298}
    if exchange != "NH3":
        reactions["HCl"] = HCL_298
    if exchange == "pair_with_HNO3":
        # Synthetic dissolution constant for this conservation test.
        reactions["HNO3"] = GasReaction(
            {205: 1, 245: 1}, np.log(2.511e6), 298.15
        )
    for crystal in (0, 500, 1000):
        # Amounts in nmol/m³, molar masses in kg/mol, inputs in µg/m³.
        ions = {202: 1e-9 * 0.022990, 245: 1e-9 * 0.062004}
        gases = {"NH3": (1000 - crystal) * 0.017030}
        if exchange == "NH3":
            ions.update(
                {
                    205: (chloride - crystal) * 0.001008,
                    242: (chloride - crystal) * 0.035453,
                }
            )
        else:
            gases["HCl"] = (chloride - crystal) * 0.036461
        feed = SpeciesInventory(
            liquid_neutrals={"water": 1e6},
            liquid_ions=ions,
            solids={"NH4Cl": crystal * 0.053491},
            gases=gases,
        )
        out = model.equilibrate_species(
            species_inventory=feed,
            temperature=298.15,
            gas_reactions=reactions,
            phase_mode="single_liquid",
            execution=execution,
        )
        inv = out.inventory
        assert out.residual <= 1e-7
        nitrate_gas = inv.gases.get("HNO3", 0.0) / 0.063012
        if exchange == "pair_with_HNO3":
            assert 0 < nitrate_gas < 1e-9
        salt = inv.solids["NH4Cl"] / 0.053491
        base = inv.gases["NH3"] / 0.017030
        acid = inv.gases.get("HCl", 0.0) / 0.036461
        np.testing.assert_allclose(
            [
                inv.liquid_ions[202] / 0.022990,
                inv.liquid_ions[245] / 0.062004 + nitrate_gas,
                inv.liquid_ions[204] / 0.018038 + base + salt,
                inv.liquid_ions[242] / 0.035453 + acid + salt,
                inv.liquid_ions[205] / 0.001008 + acid + nitrate_gas,
            ],
            [1e-9, 1e-9, 1000, chloride, (chloride - 1000) + base],
            rtol=1e-8,
            atol=0,
        )


@pytest.mark.parametrize("ion", [245, 242])  # Explicit and charge-derived rows.
def test_wet_balance_rechecks_returned_anion(monkeypatch, ion):
    """Recheck both anions after phase recovery, even with a good fit."""
    from particula_aiomfac import solids

    solve = solids.solve_ionic_solid_liquid

    def drop_anion(*args, **kwargs):
        result = solve(*args, **kwargs)
        result.ion_masses[:, result.ion_ids.index(ion)] = 0
        return result

    monkeypatch.setattr(solids, "solve_ionic_solid_liquid", drop_anion)
    with pytest.raises(
        ConvergenceError, match=f"unresolved wet component {ion}"
    ):
        _hcl_exchange(1e-9)


def test_wet_anion_ratio_outside_fit_bounds():
    """Report an unresolved trace instead of a generic optimizer error."""
    with pytest.raises(ConvergenceError, match="anion charge ratio"):
        _hcl_exchange(1e-50)


def test_individual_ion_transfer_keeps_charge_and_each_element(execution):
    """A sodium ion can enter the gas while chloride stays on the particle."""
    model = provider()
    initial = SpeciesInventory(
        liquid_neutrals={"water": 1000.0}, solids={"NaCl": 50.0}
    )
    reference = model.equilibrate_species(
        species_inventory=initial, temperature=298.15
    ).inventory
    out = model.equilibrate_species(
        species_inventory=initial,
        temperature=298.15,
        execution=execution,
        **charged_options(),
    )
    final = out.inventory
    assert final.gases["Na+"] > 0.1
    assert final.surface_ions[242] > 0.0
    assert final.liquid_ions[202] + final.gases["Na+"] == pytest.approx(
        reference.liquid_ions[202], rel=1e-8
    )
    assert final.liquid_ions[242] + final.surface_ions[242] == pytest.approx(
        reference.liquid_ions[242], rel=1e-8
    )
    assert final.total_mass == pytest.approx(initial.total_mass, rel=1e-10)
    assert out.surface_potential_v < 0
    again = model.equilibrate_species(
        species_inventory=final,
        temperature=298.15,
        execution=execution,
        **charged_options(),
    )
    assert again.inventory.gases == pytest.approx(final.gases, rel=1e-8)


@pytest.fixture(params=["discrete", "particle_resolved"])
def native_chloride(request, ammonium_chloride):
    """Seed equal water and vapor densities in two air volumes."""
    from particula import Aerosol
    from particula.gas import EnvironmentData, GasData
    from particula.particles import ParticleData

    volume = np.array([0.125, 3.0])
    masses = np.zeros((2, 3, 5))
    masses[:, 0, 0] = 1e-15
    population = np.zeros((2, 3))
    population[:, 0] = 8e8 * volume
    aerosol = Aerosol(
        particles=ParticleData(
            masses=masses,
            population=population,
            charge=np.zeros_like(population),
            density=np.array([1000.0, 1500.0, 1500.0, 1500.0, 1530.0]),
            volume=volume,
            distribution_type=request.param,
        ),
        gas=GasData(
            ["NH3", "HCl", "inert"],
            np.array([0.017030, 0.036461, 0.028]),
            np.array([[1.703e-8, 3.6461e-8, 1.2e-3]] * 2),
            np.array([True, True, False]),
        ),
        environment=EnvironmentData(
            [298.15] * 2, [101325.0] * 2, np.zeros((2, 3))
        ),
    )
    run = Equilibria(
        EquilibriaFactory().get_strategy(
            "liquid_vapor", {"activity_model": ammonium_chloride}
        ),
        species_layout=SpeciesLayout(
            {"water": 0}, {204: 1, 205: 2, 242: 3}, {"NH4Cl": 4}, slots=(0, 1)
        ),
        species_options={"gas_reactions": {"NH3": NH3_298, "HCl": HCL_298}},
    )
    return aerosol, run


def test_native_mixed_volumes(native_chloride):
    """Compare intensive inventories and represented counts after uptake."""
    aerosol, run = native_chloride
    p = aerosol.particles
    population = p.population
    run.execute(aerosol, 1.0)
    assert p.population is population
    np.testing.assert_array_equal(p.volume, [0.125, 3.0])
    np.testing.assert_array_equal(population[:, 0], [1e8, 2.4e9])
    np.testing.assert_array_equal(population[:, 1:], 0)
    np.testing.assert_array_equal(p.masses[:, 1:], 0)
    np.testing.assert_array_equal(p.charge, 0)
    nh3, hcl, inert = aerosol.gas.concentration.T
    np.testing.assert_array_equal(inert, 1.2e-3)
    np.testing.assert_allclose(nh3, 1.12199072e-9, rtol=1e-7)
    np.testing.assert_allclose(hcl, 2.22582889e-9, rtol=1e-7)
    material = p.species_mass_inventory / p.volume[:, None]
    np.testing.assert_allclose(material[0], material[1], rtol=1e-8)
    np.testing.assert_allclose(material[:, 0], 8e-7, rtol=1e-12)
    np.testing.assert_allclose(
        material.sum(axis=1) + nh3 + hcl, 8.53491e-7, rtol=1e-10
    )
    # Check N and Cl separately in mol/m³, including any crystal.
    crystal = material[:, 4] / 0.053491
    nitrogen = nh3 / 0.017030 + material[:, 1] / 0.018038 + crystal
    chloride = hcl / 0.036461 + material[:, 3] / 0.035453 + crystal
    np.testing.assert_allclose([nitrogen, chloride], 1e-6, rtol=1e-7)


@pytest.mark.parametrize(
    "error, message",
    [
        ("outside", "every occupied slot"),
        ("duplicate", "distinct slots"),
        ("readonly", "must be writable"),
        ("empty", "nonempty seed"),
        ("charge", "native charge disagrees"),
        ("volume", "volume must be positive"),
        ("pdf", "discrete or resolved"),
    ],
)
def test_native_rejection_is_atomic(native_chloride, error, message):
    """Reject invalid layouts and later box failures before publication."""
    aerosol, run = native_chloride
    p = aerosol.particles
    if error == "outside":
        p.population[1, 2] = 1
        p.masses[1, 2, 0] = 1e-15
    elif error == "duplicate":
        run.species_layout = replace(run.species_layout, slots=(0, 0))
    elif error == "readonly":
        p.population.flags.writeable = False
    elif error == "empty":
        p.population[1] = p.masses[1] = 0
    elif error == "charge":
        p.charge[1, 0] = 1
    elif error == "volume":
        p.volume[1] = 0
    elif error == "pdf":
        p.distribution_type = "continuous_pdf"

    arrays = (
        p.population,
        p.masses,
        p.charge,
        p.volume,
        aerosol.gas.concentration,
    )
    original = [a.copy() for a in arrays]
    with pytest.raises(ValueError, match=message):
        run.execute(aerosol, 1.0)
    for actual, expected in zip(arrays, original, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind", ["discrete", "particle_resolved"])
@pytest.mark.parametrize("volume", [0.125, 1.0, 3.0])
def test_native_runnable_transfers_actual_lanes_and_rolls_back_on_capacity(
    kind, volume
):
    """Write solid, ion, and gas mass while keeping integer particle charges."""
    from particula import Aerosol
    from particula.gas import EnvironmentData, GasData
    from particula.particles import ParticleData

    number_density = 1e14
    count = number_density * volume
    particles = ParticleData(
        masses=np.array([[[1000.0, 0, 0, 50.0, 0], [0.0, 0, 0, 0, 0]]])
        * 1e-9
        / number_density,
        population=np.array([[count, 0.0]]),
        charge=np.zeros((1, 2)),
        density=np.full(5, 1000.0),
        volume=np.array([volume]),
        distribution_type=kind,
    )
    aerosol = Aerosol(
        particles=particles,
        gas=GasData(
            ["Na+"],
            np.array([0.02299]),
            np.zeros((1, 1)),
            np.ones(1, dtype=bool),
        ),
        environment=EnvironmentData([298.15], [101325.0], [[0.0]]),
    )
    strategy = EquilibriaFactory().get_strategy(
        "liquid_vapor", {"activity_model": provider()}
    )
    layout = SpeciesLayout(
        {"water": 0},
        {202: 1, 242: 2},
        {"NaCl": 3},
        surface_ions={242: 4},
        slots=(0,),
    )
    prescribed = EquilibriaFactory().get_strategy(
        "liquid_vapor", {"activity_model": provider(), "water_activity": 0.8}
    )
    original = particles.masses.copy()
    with pytest.raises(ValueError, match="closed gas reservoir"):
        prescribed.solve(
            species_inventory=SpeciesInventory(), temperature=298.15
        )
    with pytest.raises(ValueError, match="closed gas reservoir"):
        Equilibria(
            prescribed, species_layout=layout, species_options=charged_options()
        ).execute(aerosol, 1.0)
    np.testing.assert_array_equal(particles.masses, original)
    np.testing.assert_array_equal(aerosol.gas.concentration, [[0.0]])
    np.testing.assert_array_equal(particles.population, [[count, 0.0]])
    np.testing.assert_array_equal(particles.charge, [[0.0, 0.0]])
    with pytest.raises(ValueError, match="second slot"):
        Equilibria(
            strategy, species_layout=layout, species_options=charged_options()
        ).execute(aerosol, 1.0)
    np.testing.assert_array_equal(particles.masses, original)
    run = Equilibria(
        strategy,
        species_layout=replace(layout, slots=(0, 1)),
        species_options=charged_options(),
    )
    run.execute(aerosol, 1.0)
    assert particles.population.sum() == pytest.approx(count)
    np.testing.assert_array_equal(particles.charge, np.round(particles.charge))
    material = particles.population[0] @ particles.masses[0] / volume
    assert material[3] == 0.0
    assert np.all(material[[1, 2, 4]] > 0.0)
    assert 1e9 * (
        material.sum() + aerosol.gas.concentration.sum()
    ) == pytest.approx(1050.0)
    net_charge = particles.population[0] @ particles.charge[0] / Avogadro
    assert net_charge == pytest.approx(
        -aerosol.gas.concentration.sum() * volume / 0.02299, rel=1e-4, abs=0
    )
    run.execute(aerosol, 1.0)
    np.testing.assert_allclose(
        particles.population[0] @ particles.masses[0] / volume,
        material,
        rtol=1e-8,
    )


@pytest.mark.parametrize("inventory_water, dry", [(5.0, True), (9.0, False)])
def test_closed_water_gas_over_halite(inventory_water, dry):
    """Start with dry salt and water vapor below and above deliquescence."""
    model = provider()
    molar_mass = model.prepared.neutral_mw[
        model.prepared.neutrals.index("water")
    ]
    saturation = 10.0
    k = 101325 * molar_mass * 1e9 / (R * 298.15 * saturation)
    options = {
        "temperature": 298.15,
        "gas_reactions": {
            "water vapor": GasReaction({"water": 1}, np.log(k), 298.15)
        },
    }
    out = model.equilibrate_species(
        species_inventory=SpeciesInventory(
            solids={"NaCl": 1.0}, gases={"water vapor": inventory_water}
        ),
        **options,
    )
    assert (out.condensed.liquids is None) == dry
    assert out.inventory.total_mass == pytest.approx(1 + inventory_water)
    assert out.inventory.liquid_neutrals["water"] + out.inventory.gases[
        "water vapor"
    ] == pytest.approx(inventory_water)
    repeat = model.equilibrate_species(
        species_inventory=out.inventory, **options
    )
    assert repeat.inventory.solids == pytest.approx(out.inventory.solids)
    assert repeat.inventory.gases == pytest.approx(out.inventory.gases)


def test_bicarbonate_supplies_co2_gas_and_restarts_from_actual_species():
    """Carbon can leave bicarbonate even when no molecular CO2 was supplied."""
    groups = {"water": {16: 1}, "NaHCO3": {202: 1, 250: 1}}
    activity = ActivityFactory().get_strategy(
        "aiomfac",
        {
            "mixture": MixtureSpec(groups),
            "material_mapping": dict(enumerate(groups)),
            "carbonate_model": "gibbs_consistent",
            "phase_mode": "stable",
        },
    )
    model = activity.prepared
    co2 = model.neutrals[model.co2]
    sodium = 2.3
    # kg/mol from the pinned ion parameter table, scaled to µg/m³.
    ion_masses = _ion_mw([202, 250])
    feed = SpeciesInventory(
        liquid_neutrals={"water": 1000.0},
        liquid_ions={202: sodium, 250: sodium * ion_masses[1] / ion_masses[0]},
    )
    options = {
        "temperature": 298.15,
        "gas_reactions": {
            "CO2 gas": GasReaction({co2: 1}, np.log(0.034), 298.15)
        },
    }
    out = activity.equilibrate_species(species_inventory=feed, **options)
    assert out.inventory.gases["CO2 gas"] > 0
    assert out.inventory.total_mass == pytest.approx(feed.total_mass, rel=1e-8)
    assert out.inventory.liquid_ions[202] == pytest.approx(sodium)
    ag = (
        out.inventory.gases["CO2 gas"]
        * 1e-9
        / model.neutral_mw[model.co2]
        * R
        * 298.15
        / 101325
    )
    assert out.condensed.liquids.alpha.neutral_activities[
        model.co2
    ] == pytest.approx(0.034 * ag, rel=1e-8)
    repeat = activity.equilibrate_species(
        species_inventory=out.inventory, **options
    )
    assert repeat.inventory.gases == pytest.approx(
        out.inventory.gases, rel=1e-8
    )
    assert repeat.inventory.liquid_neutrals == pytest.approx(
        out.inventory.liquid_neutrals, rel=1e-8
    )


def test_dry_halite_seed_uses_deliquescence_activity():
    """The exactly dry seed approaches the same water activity as wet salt."""
    strategy = provider()
    activities = strategy.activities_at_temperature(
        np.array([[0.0, 1.0, 0.0], [0.01, 1.0, 0.0]]), 298.15, ["water"]
    )
    np.testing.assert_allclose(activities[:, 0], 0.755334857, rtol=1e-8)


def test_charged_gas_from_reacting_brine():
    """Conserve Na, carbon and charge across bicarbonate surface adsorption."""
    groups = {"water": {16: 1}, "NaHCO3": {202: 1, 250: 1}, "CO2": {173: 1}}
    model = ActivityFactory().get_strategy(
        "aiomfac",
        dict(
            mixture=MixtureSpec(groups),
            material_mapping=dict(enumerate(groups)),
            carbonate_model="gibbs_consistent",
        ),
    )
    masses = _ion_mw([202, 250]) * 1000
    initial = SpeciesInventory(
        liquid_neutrals={"water": 1000.0},
        liquid_ions=dict(zip([202, 250], masses, strict=True)),
    )
    out = model.equilibrate_species(
        species_inventory=initial,
        temperature=298.15,
        phase_mode="single_liquid",
        gas_reactions=charged_options()["gas_reactions"],
        surface=IonSurface(2e-7, 1.0, {250: -2.0}),
    )
    assert out.inventory.gases["Na+"] > 0
    assert out.inventory.surface_ions[250] > 0
    assert out.mass_balance_error < 1e-8
    assert abs(out.charge_balance_mol_m3) < 1e-14
    activities = model.activities_at_temperature(
        [1000, masses.sum(), 0.1], 298.15, ["CO2"]
    )
    pressure = model.partial_pressures_at_temperature(
        [1000, masses.sum(), 0.1], 298.15, ["CO2"], [101325 / 0.034]
    )
    np.testing.assert_allclose(pressure, activities * 101325 / 0.034)
    assert deepcopy(model).prepared_identity() == model.prepared_identity()
    with pytest.raises(ValueError, match="direct"):
        ActivityFactory().get_strategy(
            "aiomfac",
            dict(
                mixture=MixtureSpec(groups),
                material_mapping=dict(enumerate(groups)),
                carbonate_model="gibbs_consistent",
                evaluation="hybrid",
                table="unused",
            ),
        )


def bisulfate_provider():
    """Prepare a sulfate reaction that may or may not have inventory."""
    groups = {"water": {16: 1}, "NH4HSO4": {204: 1, 248: 1}}
    return ActivityFactory().get_strategy(
        "aiomfac",
        {
            "mixture": MixtureSpec(groups),
            "material_mapping": dict(enumerate(groups)),
            "phase_mode": "stable",
        },
    )


def water_vapor_at_ten(model):
    """Return a 298.15 K water reaction with saturation at 10 µg/m³."""
    mw = model.prepared.neutral_mw[model.prepared.neutrals.index("water")]
    ln_k = np.log(101325 * mw * 1e9 / (R * 298.15 * 10))
    return GasReaction({"water": 1}, ln_k, 298.15)


@pytest.mark.parametrize("make_model", [provider, bisulfate_provider])
@pytest.mark.parametrize(
    "initial_water, expected_gas", [(3.0, 3.0), (10.0, 10.0), (15.0, 10.0)]
)
def test_physical_pure_water_vapor_limit(
    make_model, initial_water, expected_gas, execution
):
    """An unoccupied salt leaves the pure-water dew point unchanged."""
    model = make_model()
    out = model.equilibrate_species(
        species_inventory=SpeciesInventory(gases={"vapor": initial_water}),
        temperature=298.15,
        solids={},
        gas_reactions={"vapor": water_vapor_at_ten(model)},
        execution=execution,
    )
    assert out.inventory.gases["vapor"] == pytest.approx(expected_gas)
    assert out.inventory.liquid_neutrals["water"] == pytest.approx(
        initial_water - expected_gas
    )
    assert (out.condensed.liquids is None) == (initial_water <= 10.0)
    assert sum(out.inventory.liquid_ions.values()) == 0
    assert out.inventory.total_mass == pytest.approx(initial_water)


def test_occupied_bisulfate_speciates_with_closed_water_vapor(execution):
    """Dissolved bisulfate still dissociates and lowers the water pressure."""
    model = bisulfate_provider()
    ammonium, bisulfate, sulfate = _ion_mw([204, 248, 261])
    initial = SpeciesInventory(
        liquid_neutrals={"water": 100.0},
        liquid_ions={204: ammonium, 248: bisulfate},
    )
    out = model.equilibrate_species(
        species_inventory=initial,
        temperature=298.15,
        gas_reactions={"vapor": water_vapor_at_ten(model)},
        execution=execution,
    )
    ions = out.inventory.liquid_ions
    assert ions[205] > 0 and ions[248] > 0 and ions[261] > 0
    assert ions[248] / bisulfate + ions[261] / sulfate == pytest.approx(1.0)
    assert 0 < out.inventory.gases["vapor"] < 10
    assert out.inventory.total_mass == pytest.approx(initial.total_mass)


@pytest.mark.parametrize(
    "total, expected_gas", [(3.0, 3.0), (10.0, 10.0), (15.0, 10.0)]
)
def test_alcohol_vapor_without_exchanging_water(total, expected_gas):
    """A closed alcohol vapor can remain dry or condense at its saturation."""
    groups = {"alcohol": {141: 2, 151: 1, 153: 1}, "water": {16: 1}}
    model = ActivityFactory().get_strategy(
        "aiomfac",
        {
            "mixture": MixtureSpec(groups),
            "material_mapping": dict(enumerate(groups)),
        },
    )
    mw = model.prepared.neutral_mw[model.prepared.neutrals.index("alcohol")]
    reaction = GasReaction(
        {"alcohol": 1}, np.log(101325 * mw * 1e9 / (R * 298.15 * 10)), 298.15
    )
    out = model.equilibrate_species(
        species_inventory=SpeciesInventory(gases={"IPA": total}),
        temperature=298.15,
        gas_reactions={"IPA": reaction},
    )
    assert out.inventory.gases == pytest.approx({"IPA": expected_gas})
    assert out.inventory.liquid_neutrals == pytest.approx(
        {"water": 0.0, "alcohol": total - expected_gas}
    )
    assert (out.condensed.liquids is None) == (total <= 10.0)
    assert out.inventory.total_mass == pytest.approx(total)


@pytest.mark.parametrize("total, condensed", [(7.0, 0.0), (15.0, 5.0)])
def test_two_closed_alcohol_vapors_at_the_dew_point(total, condensed):
    """Identical modeled solvents give an ideal binary dew point of 10 µg/m³."""
    groups = {
        "A": {141: 2, 151: 1, 153: 1},
        "water": {16: 1},
        "B": {141: 2, 151: 1, 153: 1},
    }
    model = ActivityFactory().get_strategy(
        "aiomfac",
        {
            "mixture": MixtureSpec(groups),
            "material_mapping": dict(enumerate(groups)),
        },
    )
    mw = model.prepared.neutral_mw[model.prepared.neutrals.index("A")]
    log_k = np.log(101325 * mw * 1e9 / (R * 298.15 * 10))
    fractions = {"B": 0.7, "A": 0.3}
    out = model.equilibrate_species(
        species_inventory=SpeciesInventory(
            liquid_neutrals={key: total * x for key, x in fractions.items()}
        ),
        temperature=298.15,
        gas_reactions={
            key: GasReaction({key: 1}, log_k, 298.15) for key in fractions
        },
    )
    for key, x in fractions.items():
        assert out.inventory.gases[key] == pytest.approx(
            (total - condensed) * x
        )
        assert out.inventory.liquid_neutrals[key] == pytest.approx(
            condensed * x
        )
    assert (out.condensed.liquids is None) == (condensed == 0)
