"""Analytical checks for bulk partitioning at fixed liquid allocations.

All examples are synthetic. Concentrations are per m³ of air, in µg for
mass and µmol for amount. Molar masses are in g/mol. Relative tolerances
allow for float64 arithmetic (1e-14) or nested root solves (1e-12).
Zero expectations require exact exclusion of that species or phase.

The extra phase weighting and empty-liquid conventions follow Particula
developers (2026), “Solving for liquid moles” in Equilibria Theory
https://particula.science/theory/thermodynamics/equilibria-theory/#solving-for-liquid-moles
These checks do not establish phase stability.
"""

import numpy as np
from numpy.testing import assert_allclose
from particula.equilibria import LiquidVaporPartitioningStrategy, partitioning


def test_phase_water_follows_each_allocated_organic_mass():
    """Recover wet masses from synthetic binary water fractions.

    Gorkowski et al. (2019), Eq. 5 and §4,
    https://doi.org/10.5194/acp-19-13383-2019
    allocate organic mass first. Water makes up 3/4, 2/5, 1/4 or zero
    of each wet pair, so it weighs 3, 2/3, 1/3 or 0 times its organic.
    """
    organic, water, wet_total, water_total, _ = partitioning._calculate_phase(
        np.array([[8.0], [12.0]]),
        np.array([[0.25, 0.75], [0.75, 0.25]]),
        np.array([[0.75, 0.4], [0.25, 0.0]]),
    )
    assert_allclose(organic, [[2, 6], [9, 3]], rtol=1e-14, atol=0)
    assert_allclose(water, [[6, 4], [3, 0]], rtol=1e-14, atol=0)
    assert_allclose([wet_total, water_total], [33, 13], rtol=1e-14, atol=0)


def test_molar_saturation_preserves_trace_volatility_and_mass_units():
    """Equal effective mass need not mean equal molar saturation.

    Gorkowski et al. (2019), Eq. 4, https://doi.org/10.5194/acp-19-13383-2019
    gives the gas mass per unit mole fraction. The first two synthetic
    vapors both give 2 µg/m³, but the second molecule is twice as heavy.
    The third has 10^-12 of the first's volatility at the same molar mass.
    """
    saturation = partitioning._molar_saturation(
        np.array([8.0, 1.0, 8e-12]),
        np.array([0.25, 2.0, 0.25]),
        np.array([100.0, 200.0, 100.0]),
    )
    assert_allclose(saturation, [0.02, 0.01, 2e-14], rtol=1e-14, atol=0)


def test_volatility_uses_both_allocation_factors():
    """Resolve each phase's contribution before dividing by liquid moles.

    Gorkowski et al. (2019), Eq. 7, https://doi.org/10.5194/acp-19-13383-2019
    includes one allocation in the solute mole fraction. Particula also
    weights each phase estimate by its allocation. Thus the first synthetic
    vapor's 0.16 µmol/m³ takes weights 1/16 and 9/16. The second has
    equal shares but a fourfold gamma contrast.
    """
    terms = partitioning._volatility_terms(
        np.array([16.0, 8.0, 6.0]),
        np.array([100.0, 200.0, 150.0]),
        np.array([[1.0, 1.0], [2.0, 0.5], [1.0, 3.0]]),
        np.array([[0.25, 0.75], [0.5, 0.5], [0.0, 1.0]]),
    )
    assert_allclose(
        terms, [[0.01, 0.09], [0.02, 0.005], [0.0, 0.12]], rtol=1e-14, atol=0
    )


def test_absent_liquid_excludes_only_species_that_require_it():
    """Distinguish trace volatility from zero in an empty synthetic phase.

    Gorkowski et al. (2019), Eq. 8, https://doi.org/10.5194/acp-19-13383-2019
    gives a quarter condensed for a gas/liquid ratio of three. At fixed
    positive volatility the ratio diverges as required liquid vanishes.
    A zero term imposes no such constraint, even on an involatile seed.
    """
    fractions = partitioning._partition_fractions(
        np.array([[0.06, 0.0], [0.06, 1e-20], [0.0, 0.0], [0.0, 0.02]]),
        np.array([0.02, 0.0]),
    )
    assert_allclose(fractions, [0.25, 0, 1, 0], rtol=1e-14, atol=0)


def test_equal_and_opposite_transfers_leave_a_species_residual():
    """Swapping synthetic solutes preserves total mass but fails closure.

    Gorkowski et al. (2019), Eqs. 8–9, https://doi.org/10.5194/acp-19-13383-2019
    give gas/liquid ratios 3 and 1/3 over 4 µg/m³ of equal-mass dry
    molecules. The update swaps 3 and 1 µg/m³. The mass residual is
    zero but the squared fraction changes sum to 2 × (1/2)².
    """
    inputs = (
        np.array([0.75, 0.25]),
        np.array([12.0, 4 / 3]),
        np.array([4.0, 4.0]),
        np.ones((2, 2)),
        np.zeros((2, 2)),
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        np.full(2, 100.0),
    )
    alpha, _, system = partitioning.liquid_vapor_obj_function(
        *inputs, error_only=False
    )
    assert_allclose(alpha[0], [1, 3], rtol=1e-14, atol=0)
    assert_allclose(system[2], [0.25, 0.75], rtol=1e-14, atol=0)
    error = partitioning.liquid_vapor_obj_function(*inputs)
    assert_allclose([error, system[3]], [0.5, 0.5], rtol=1e-14, atol=0)


def test_two_subsaturated_vapors_sustain_one_liquid_together():
    """Each synthetic vapor alone reaches only 80% of saturation.

    Gorkowski et al. (2019), Eqs. 3–4, https://doi.org/10.5194/acp-19-13383-2019
    give vapor amounts 0.004 and 0.018 µmol/m³ at ideal liquid mole
    fractions 0.4 and 0.6. The remaining 0.004 and 0.006 realize that
    composition. The divided balance decreases, so this root is unique
    among positive amounts.
    """
    moles = partitioning._single_phase_moles(
        np.array([0.008, 0.024]), np.array([0.01, 0.03])
    )
    assert_allclose(moles, 0.01, rtol=1e-12, atol=0)


def test_single_vapor_diluted_differently_by_two_seeds():
    """Recover a quarter condensed with unequal synthetic seed amounts.

    Gorkowski et al. (2019), Eqs. 3–5, https://doi.org/10.5194/acp-19-13383-2019
    give mole fractions 1/2 and 1/4 when 0.005 and 0.015 µmol/m³ join
    the seeds. With allocation already in the limits, vapor contributions
    are 4/2 + 16/4 = 6 µg/m³. That leaves 2 of 8 µg/m³ in the liquids.
    """
    moles = partitioning._single_vapor_moles(
        seed=np.array([0.005, 0.045]),
        available=np.array([0.02, 0.06]),
        vapor_limit=np.array([4.0, 16.0]),
        inventory=8.0,
    )
    assert_allclose(moles, [0.01, 0.06], rtol=1e-12, atol=0)


def test_common_split_weights_activity_but_hydrates_each_species():
    """A shared 1:3 split keeps each synthetic liquid composition identical.

    Gorkowski et al. (2019), Eqs. 4–9 and §4,
    https://doi.org/10.5194/acp-19-13383-2019 supply the activity and
    water balances. Particula's allocation-weighted gammas are 3 and 2.
    At 0.04 µmol/m³ wet total, organic amounts 0.005 and 0.01 give gas
    masses 1.5 and 2 µg/m³, closing both inventories. Including one and
    two waters per organic gives 0.01 + 0.03 µmol/m³ as required.
    """
    moles = partitioning._solve_phase_moles(
        available=np.array([[0.01, 0.03], [0.015, 0.045]]),
        volatility=np.array([[0.015, 0.045], [0.000625, 0.028125]]),
        inventory=np.array([2.0, 4.0]),
        dry=np.array([4.0, 4.0]),
        molar_mass=np.array([100.0, 200.0]),
        gamma=np.array([[6.0, 2.0], [0.5, 2.5]]),
        allocation=np.array([[0.25, 0.75], [0.25, 0.75]]),
        hydration=np.array([[2.0, 2.0], [3.0, 3.0]]),
    )
    assert_allclose(moles, [0.01, 0.03], rtol=1e-12, atol=0)


def test_shared_vapor_cannot_sustain_the_second_liquid():
    """Only the exclusive synthetic vapor can condense, in either order.

    From Gorkowski et al. (2019), Eqs. 7–9,
    https://doi.org/10.5194/acp-19-13383-2019 the shared species alone
    would need its condensed fraction f to satisfy f ≤ 0.01 f / 0.02
    from the first phase alone. Thus f = 0. The pure second species
    leaves 0.03 of 0.08 µmol/m³ in the gas.
    """
    available = np.array([[0.01, 0.01], [0.0, 0.08]])
    volatility = np.array([[0.02, 0.02], [0.0, 0.03]])
    for order in (slice(None), slice(None, None, -1)):
        moles = partitioning._coupled_phase_moles(
            available[:, order], volatility[:, order]
        )
        assert_allclose(moles[order], [0, 0.05], rtol=1e-12, atol=0)


def test_two_unseeded_wet_liquids_have_the_same_vapor():
    """Construct synthetic liquids with equal activities phase by phase.

    Gorkowski et al. (2019), Eqs. 3–5 and 10,
    https://doi.org/10.5194/acp-19-13383-2019 give a common gas when
    each solute has the same activity in both liquids. Start with organic
    amounts (0.03, 0.01) and (0.01, 0.03) µmol/m³ in alpha and beta.
    Add 0.04 and 0.01 µmol/m³ of water (18.015 g/mol). Multiplying the
    wet mole fractions by gamma gives (0.30, 0.45) in either liquid.
    Hence add (3, 9) µg/m³ of vapor to (4, 8) of condensed organics.
    """
    alpha, beta, system, fit = partitioning.liquid_vapor_partitioning(
        c_star_j_dry=np.array([10.0, 20.0]),
        concentration_organic_matter=np.array([7.0, 17.0]),
        molar_mass=np.array([100.0, 200.0]),
        gamma_organic_ab=np.array([[0.8, 1.5], [3.6, 0.75]]),
        mass_fraction_water_ab=np.array(
            [[0.7206 / 3.7206, 0.0], [0.0, 0.18015 / 6.18015]]
        ),
        q_ab=np.array([[0.75, 0.25], [0.25, 0.75]]),
    )
    assert fit.success
    assert_allclose(alpha[0], [3, 2], rtol=1e-12, atol=0)
    assert_allclose(beta[0], [1, 6], rtol=1e-12, atol=0)
    assert_allclose(alpha[1], [0.7206, 0], rtol=1e-12, atol=0)
    assert_allclose(beta[1], [0, 0.18015], rtol=1e-12, atol=0)
    assert_allclose(alpha[2:], [5.7206, 0.7206], rtol=1e-12, atol=0)
    assert_allclose(beta[2:], [7.18015, 0.18015], rtol=1e-12, atol=0)
    assert_allclose(fit.x, [4 / 7, 8 / 17], rtol=1e-12, atol=0)
    assert_allclose(system[:2], [12, 0.90075], rtol=1e-12, atol=0)
    assert_allclose(system[2], [4 / 7, 8 / 17], rtol=1e-12, atol=0)


def test_dry_strategy_keeps_a_pure_vapor_out_of_the_mixed_liquid():
    """Resolve three synthetic volatiles without any seed or shared water.

    In the dry BAT limit the two miscible high-O:C species share alpha.
    The low-O:C species occupies its organic-rich branch, beta. See
    Gorkowski et al. (2019), Fig. 2a and §4.1. Equations 3–4 of
    https://doi.org/10.5194/acp-19-13383-2019 give ideal vapor masses
    of 3 and 6 µg/m³ for alpha mole fractions 1/4 and 3/4 (0.01 and
    0.03 µmol/m³). Pure beta leaves its full 5 µg/m³ saturation in gas.
    """
    result = LiquidVaporPartitioningStrategy(water_activity=0.0).solve(
        c_star_j_dry=np.array([12.0, 8.0, 5.0]),
        concentration_organic_matter=np.array([4.0, 12.0, 7.0]),
        molar_mass=np.array([100.0, 200.0, 200.0]),
        oxygen2carbon=np.array([0.8, 0.8, 0.2]),
        density=np.full(3, 1400.0),
    )
    assert result.beta_phase is not None
    assert result.water_content == (0.0, 0.0)
    assert_allclose(
        result.alpha_phase.species_concentrations, [1, 6, 0], rtol=1e-12, atol=0
    )
    assert_allclose(
        result.beta_phase.species_concentrations, [0, 0, 2], rtol=1e-12, atol=0
    )
    assert_allclose(
        result.partition_coefficients, [0.25, 0.5, 2 / 7], rtol=1e-12, atol=0
    )
