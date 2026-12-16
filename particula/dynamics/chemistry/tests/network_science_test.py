"""Analytical checks for reaction discovery and kinetic model selection."""

from math import log, pi

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.dynamics.chemistry.binding import MolarKinetics
from particula.dynamics.chemistry.discovery import (
    SearchResult,
    balanced_steps,
    compile_network,
    enumerate_networks,
)
from particula.dynamics.chemistry.inference import (
    CandidateFit,
    ExperimentLoss,
    fit_experiments,
    fit_networks,
)
from particula.dynamics.chemistry.observations import ObservationSeries
from particula.gas.gas_data import GasData


def test_two_pool_exchange_conserves_each_atom_type():
    """Only X2 + Y2 ⇌ 2 XY shares both atom totals on disjoint sides.

    For these synthetic gas species every molecule has two atoms. Matching
    their total alone would also admit X2 → Y2. With one or two molecules
    per side, only (2 X, 2 Y) has two distinct decompositions. See the
    elementary step constraints in de Carvalho Servia et al. (2026), §2.1,
    https://doi.org/10.1039/D5SC01473E.
    """
    steps = balanced_steps(["gas"] * 3, [(2, 0), (0, 2), (1, 1)])
    assert len(steps) == 2
    assert set(steps) == {(-1, -1, 2), (1, 1, -2)}


def test_net_target_counts_each_selected_step_once():
    """Only direct dimerization sums to 2 A → P with unit step weights.

    In this synthetic bank, A → I followed by 2 I → P can make P, but
    sums to A + I → P. Reaching the target would require the first row
    twice. Use the overall stoichiometry constraint of de Carvalho Servia
    et al. (2026), §2.1, https://doi.org/10.1039/D5SC01473E.
    """
    direct = (-2, 0, 1)
    result = enumerate_networks(
        [direct, (-1, 1, 0), (0, -2, 1)],
        initial=[True, False, False],
        products=[2],
        net=direct,
        max_steps=2,
        max_trials=10,
        max_candidates=10,
    )
    assert result.limit is None
    assert result.networks == ((direct,),)


def test_catalytic_cycle_needs_an_initial_carrier():
    """An unseeded synthetic cycle cannot start even though X cancels.

    A + X → Y and Y → P + X sum to A → P. With X and Y absent,
    both mass-action rates vanish. A seed of X enables both steps in
    sequence. Only presence matters here, independent of concentration.
    """
    cycle = ((-1, -1, 1, 0), (0, 1, -1, 1))

    def candidates(seed):
        return enumerate_networks(
            cycle,
            initial=[True, seed, False, False],
            products=[3],
            net=(-1, 0, 0, 1),
            max_steps=2,
            max_trials=3,
            max_candidates=3,
        ).networks

    assert candidates(False) == ()
    (seeded,) = candidates(True)
    assert set(seeded) == set(cycle)


def test_reversible_exchange_propagates_only_within_a_connected_pool():
    """Exchange supplies a substrate and carries its product to another phase.

    In a synthetic chain 0 ⇌ 1 ⇌ 2, starting at 2 supplies 1 and then
    0. No exchange can populate the disconnected pair 3 ⇌ 4. Only
    0 → 5 can therefore supply 6 through 5 ⇌ 6. This checks availability
    without assuming phase equilibrium or adding fitted exchange steps.
    """
    connected = (-1, 0, 0, 0, 0, 1, 0)
    disconnected = (0, 0, 0, -1, 0, 1, 0)
    result = enumerate_networks(
        [connected, disconnected],
        initial=[False, False, True, False, False, False, False],
        products=[6],
        exchange_pairs=[(0, 1), (1, 2), (3, 4), (5, 6)],
        max_steps=1,
        max_trials=2,
        max_candidates=2,
    )
    assert result.networks == ((connected,),)


def test_hidden_renaming_preserves_branch_connectivity():
    """Equivalent hidden isomers can swap only across the whole network.

    With synthetic A, X, Y, P, consider paths with one entry, one
    isomerization and one exit. From A → X, only X → Y can start.
    Y → P then completes a chain, while X → P makes a shorter branch.
    Swapping X and Y throughout gives one more labeling of each topology.
    """
    ax, ay = (-1, 1, 0, 0), (-1, 0, 1, 0)
    xy, yx = (0, -1, 1, 0), (0, 1, -1, 0)
    xp, yp = (0, -1, 0, 1), (0, 0, -1, 1)
    result = enumerate_networks(
        [ax, ay, xy, yx, xp, yp],
        initial=[True, False, False, False],
        products=[3],
        interchangeable=(1, 2),
        max_steps=3,
        max_trials=50,
        max_candidates=50,
    )
    assert result.limit is None
    paths = [
        set(rows)
        for rows in result.networks
        if len(rows) == 3 and (xy in rows or yx in rows)
    ]
    assert len(paths) == 2
    assert any(path in ({ax, xy, yp}, {ay, yx, xp}) for path in paths)
    assert any(path in ({ax, xy, xp}, {ay, yx, yp}) for path in paths)


def test_compiled_dimer_splits_and_recombines_in_catalog_order():
    """Check synthetic D ⇌ 2 A with D first in the gas catalog.

    Translating signed rows as in de Carvalho Servia et al. (2026), §2.2,
    https://doi.org/10.1039/D5SC01473E, gives dissociation 3 D (3 s⁻¹)
    and association 2 A² (2 m³ mol⁻¹ s⁻¹). At D=2, A=3 mol/m³ the
    net gain of 12 mol D/m³/s consumes 24 mol A/m³/s.
    """
    mechanism = compile_network(
        ((-1, 2), (1, -2)), {"gas:D": {}, "gas:A": {}}, [3.0, 2.0]
    )
    gas = GasData(
        ["D", "A"], np.array([0.02, 0.01]), np.zeros((1, 2)), np.zeros(2, bool)
    )
    bound = mechanism.bind(gas)
    # The mechanism can normalize species order after interpreting the rows.
    names = [name for name, _ in mechanism.species]
    assert [f"gas:{gas.name[i]}" for i in bound.indices] == names
    concentrations = {"gas:D": 2.0, "gas:A": 3.0}
    state = np.array([concentrations[name] for name in names])
    rate = bound.kinetics(300.0).rate(0, state)
    assert dict(zip(names, rate, strict=True)) == {"gas:D": 12, "gas:A": -24}


def test_binding_rejects_equal_mass_substitution_of_one_element():
    """Mass and atom number alone cannot certify elemental conservation.

    Synthetic X and Y each weigh 0.01 kg/mol. For A + B → C with A=X
    and B=Y, both XY and X2 weigh 0.02 kg/mol. Only XY retains the Y
    atom and avoids creating an extra X. Check the native binding step.
    """
    gas = GasData(
        ["A", "B", "C"],
        np.array([0.01, 0.01, 0.02]),
        np.zeros((1, 3)),
        np.zeros(3, bool),
    )
    species = {
        "gas:A": {"elements": {"X": 1}},
        "gas:B": {"elements": {"Y": 1}},
        "gas:C": {"elements": {"X": 1, "Y": 1}},
    }
    compile_network(((-1, -1, 1),), species, [1.0]).bind(gas)
    species["gas:C"]["elements"] = {"X": 2}
    invalid = compile_network(((-1, -1, 1),), species, [1.0])
    with pytest.raises(ValueError, match="elemental imbalance"):
        invalid.bind(gas)


def test_modifier_changes_the_jacobian_without_being_consumed():
    """Differentiate a synthetic empirical rate for A → P at fixed T.

    For concentrations A, P, M in mol/m³ and k=3 m⁶ mol⁻² s⁻¹, the
    derivative of k A M² is (k M², 0, 2 k A M) in s⁻¹. The modifier M
    affects both species rates while its own tendency is identically zero.
    """
    kinetics = MolarKinetics(
        np.array([[-1], [1], [0]]), np.array([[1, 0, 2]]), np.array([3.0])
    )
    assert_array_equal(
        kinetics.jacobian(0, np.array([3.0, 1.0, 4.0])),
        [[-48, 0, -72], [48, 0, 72], [0, 0, 0]],
    )


def test_missing_channel_retains_marginal_covariance():
    """Marginalizing a missing signal leaves the observed covariance intact.

    In synthetic concentration units (µmol/m³), channels 0 and 2 have
    variances 4 and 9 and covariance -2 in squared units. Discarding
    channel 1 leaves those entries unchanged even though it correlates
    with both. The resulting covariance has determinant 32 and maps
    (3/8, -1/4) to residual (2, -3), giving a quadratic form of 1.5.
    See Do (2008), More on Multivariate Gaussians, §§1 and 3.2,
    https://cs229.stanford.edu/section/cs229-moregaussians.pdf.
    """
    series = ObservationSeries.create(
        [0], [[1, np.nan, 3]], [[4, 1, -2], [1, 5, 2], [-2, 2, 9]]
    )
    loss, gradient = series.loss([[3.0, np.nan, 0.0]])
    assert_allclose(
        loss, 0.75 + log(2 * pi) + 0.5 * log(32), rtol=2e-15, atol=0
    )
    assert_allclose(gradient, [[0.375, 0.0, -0.25]], rtol=2e-15, atol=0)


def test_correlated_loss_has_signed_gradient_and_volume_factor():
    """Evaluate a bivariate density with one positive and one negative error.

    For synthetic signals in µmol/m³, the covariance in squared units
    maps (1, -1) to residual (2, -3). The prediction gradient is thus
    (1, -1) in reciprocal units, the quadratic form is 5 and det(C)=16.
    The density denominator is 2π√16. See Do (2008), §1,
    https://cs229.stanford.edu/section/cs229-moregaussians.pdf.
    """
    series = ObservationSeries.create([0], [[2, 4]], [[4, 2], [2, 5]])
    loss, gradient = series.loss([[4, 1]])
    assert_allclose(loss, 2.5 + log(8 * pi), rtol=2e-15, atol=0)
    assert_array_equal(gradient, [[1, -1]])


def test_tied_rates_accumulate_both_channel_sensitivities():
    """Two synthetic channels share the same first-order rate in s⁻¹.

    Measured rates 1 and 5 with independent standard errors 1 and 2
    give loss ((k-1)² + (k-5)²/4)/2. Setting its derivative to zero
    gives k=9/5 and loss=8/5. The tolerance allows for the optimizer's
    1e-8 normalized gradient stopping threshold on a six-unit interval.
    """

    def measure(rates, gradient):
        errors = rates - [1.0, 5.0]
        derivative = errors / [1.0, 4.0]
        return float(errors @ derivative / 2), derivative if gradient else None

    fit = fit_experiments(
        [ExperimentLoss((0, 0), measure)], [(0, 6)], [np.array([4.0])]
    )
    assert fit.converged == (True,)
    assert_allclose(fit.parameters, [1.8], rtol=0, atol=1e-8)
    assert_allclose(fit.loss, 1.6, rtol=1e-13, atol=0)


def test_aic_counts_only_adjustable_rates():
    """A fixed direct rate can beat a perfectly fitted two-step model.

    Synthetic rate measurements (1, 3) s⁻¹ with independent unit Gaussian
    errors compare a common fixed rate 1.5 against two free rates. The
    direct model adds 0.5² + 1.5² to twice the common log normalization.
    The chain adds 2×2 for its fitted parameters. See Akaike (1974),
    abstract, https://doi.org/10.1109/TAC.1974.1100705, and Do (2008), §1,
    https://cs229.stanford.edu/section/cs229-moregaussians.pdf.
    """
    direct = ((-1, 0, 1),)
    chain = ((-1, 1, 0), (0, -1, 1))

    def measure(rates, gradient):
        errors = rates - [1.0, 3.0]
        loss = log(2 * pi) + float(errors @ errors) / 2
        return loss, errors if gradient else None

    def prepare(network):
        if network == direct:
            return CandidateFit(
                [ExperimentLoss((0, 0), measure)],
                [(1.5, 1.5)],
                [np.array([1.5])],
            )
        return CandidateFit(
            [ExperimentLoss((0, 1), measure)],
            [(0, 4)] * 2,
            [np.array([2.0, 2.0])],
        )

    first, second = fit_networks(
        SearchResult((chain, direct), 2, None),
        prepare,
        criterion="aic",
        tolerance=1.0,
    )
    assert (first.network, second.network) == (direct, chain)
    assert first.delta == 0
    assert second.fit.converged == (True,)
    assert first.competitive and not second.competitive
    assert_allclose(
        [first.score, second.score, second.delta],
        [2 * log(2 * pi) + 2.5, 2 * log(2 * pi) + 4, 1.5],
        rtol=2e-15,
        atol=0,
    )
