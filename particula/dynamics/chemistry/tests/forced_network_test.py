"""Analytical checks for two synthetic channels with shared gas forcing.

A = X, B = X2, C = X2Y and D = Y. Only C evolves freely. Concentrations
are in mol/m³ of air unless specified. The integration window [1, 9] s
cuts both outer ramps. All fixture values are invented.
"""

import numpy as np
import pytest
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog.gas_box import _totals
from particula.dynamics.chemistry.process import (
    ChemistrySolver,
    GasChemistry,
    _extent_problem,
)
from particula.dynamics.chemistry.tests.process_test import state_and_process
from particula.gas import GasData


def _series(values, interpolation):
    return dict(
        source="model",
        provenance="Synthetic X and X2",
        interpolation=interpolation,
        max_gap_s=4,
        values=values,
        qc=[0] * 4,
    )


def _forcing():
    return dict(
        format="particula.gas-targets/1",
        times_s=[0, 3, 7, 11],
        units="mol/m^3",
        targets={
            "B": _series([5, 1, 3, 8], "previous"),
            "monomer": _series([1, 4, 0, 2], "linear"),
        },
    )


@pytest.fixture
def network():
    """Bind 2A → B and B + D → C in a different order from the gas."""
    mechanism = ReactionMechanism(
        {
            "version": 1,
            "basis": "mol/m^3-air",
            "species": {
                "gas:A": {"elements": {"X": 1}},
                "gas:B": {"elements": {"X": 2}},
                "gas:C": {"elements": {"X": 2, "Y": 1}},
                "gas:D": {"elements": {"Y": 1}},
            },
            "reactions": [
                dict(
                    id="pair",
                    reactants={"gas:A": 2},
                    products={"gas:B": 1},
                    rate=dict(type="constant", k=0.375, units="m^3/mol/s"),
                ),
                dict(
                    id="capture",
                    reactants={"gas:B": 1, "gas:D": 1},
                    products={"gas:C": 1},
                    rate=dict(type="constant", k=0.25, units="m^3/mol/s"),
                ),
            ],
        }
    )
    state, _ = state_and_process("arrhenius", "rk23")
    state.particles.volume[:] = [0.25, 3]
    masses = np.array([0.05, 0.03, 0.01, 0.02])
    molar = np.array([[0.5, 0.5, 2, 5], [0.5, 1.5, 2, 5]])
    state.gas = GasData(
        ["C", "D", "monomer", "B"], masses, molar * masses, np.zeros(4, bool)
    )
    bound = mechanism.bind(state.gas, {"gas:A": "monomer"})
    # The third-order update integrates each quadratic rate exactly.
    # Allow large steps so an embedded second-order estimate is inexpensive.
    gas = GasChemistry(
        bound,
        ChemistrySolver(first_step=4, max_step=4, atol=0.1),
        prescribed=["D"],
        forcing=_forcing(),
    )
    gas.initialize_budget(state, time=1.0)
    return state, gas


def test_number_and_mass_histories_bind_both_molar_masses(network):
    """One synthetic mol/m³ is 6.02214076e17 molecules/cm³.

    BIPM (2019), SI Brochure, 9th ed., definition of the mole
    https://doi.org/10.59161/AUEZ1291
    Divide the exact count per mole by 100³ for cm³. The same number
    density gives twice the mass density for dimers (0.02 vs 0.01 kg/mol).
    """
    _, gas = network
    for units, scale_a, scale_b in [
        ("molecule/cm^3", 6.02214076e17, 6.02214076e17),
        ("kg/m^3", 0.01, 0.02),
    ]:
        data = _forcing()
        data["units"] = units
        for name, scale in [("monomer", scale_a), ("B", scale_b)]:
            row = data["targets"][name]
            row["values"] = [scale * n for n in row["values"]]
        process = GasChemistry(
            gas.bound, gas.solver, prescribed=["D"], forcing=data
        )
        # Both histories reach 1 mol/m³ at different knots.
        for time, expected in [
            (0, [[1, 0.01], [5, 0.1]]),
            (3, [[4, 0.04], [1, 0.02]]),
        ]:
            samples = {
                i: value for i, value, _ in process._budget.schedule.at(time, 0)
            }
            assert samples.keys() == {0, 1}
            np.testing.assert_allclose(
                [samples[0], samples[1]], expected, rtol=1e-15, atol=0
            )


def test_jump_and_shift_from_inside_a_ramp(network):
    """A synthetic jump at simulation time 3 s changes inventory instantly.

    Particula (2026), Check jumps, restart and exchange
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#check-jumps-restart-and-exchange
    In the two seconds since budget initialization at t=1 s, A rises
    2 → 4 and B falls 5 → 1 mol/m³. Multiplying
    signed differences by 10 and 20 g/mol gives +20 and −80 g/m³.
    Restarting at 5 s uses the descending limb and the low B plateau.
    By 9 s the shifts have reversed to −10 and +40 g/m³.
    From knot to knot [3, 11], B starts at 1 and finishes at 8.
    """
    _, gas = network
    for origin, stop, expected in [
        (1, 3, [[4, 0.04, 2, 0.02], [1, 0.02, -4, -0.08]]),
        (5, 9, [[1, 0.01, -1, -0.01], [3, 0.06, 2, 0.04]]),
        (3, 11, [[2, 0.02, -2, -0.02], [8, 0.16, 7, 0.14]]),
    ]:
        samples = {
            i: (*value, *change)
            for i, value, change in gas._budget.schedule.at(stop, origin)
        }
        assert samples.keys() == {0, 1}
        np.testing.assert_allclose(
            [samples[0], samples[1]], expected, rtol=1e-15, atol=0
        )


def test_stage_limits_on_clipped_intervals(network):
    """Sample synthetic ramps and both sides of each B discontinuity.

    Particula (2026), Check jumps, restart and exchange
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#check-jumps-restart-and-exchange
    A has slopes +1, −1, +1/2 mol/m³/s. B holds its incoming value
    through the last stage. C and D are outside the sampled histories.
    """
    _, gas = network
    schedule = gas._budget.schedule
    # A full interval contains one incoming endpoint and no extra jumps.
    for start, stop, a, b in [(3, 7, 0, 1), (7, 11, 2, 3)]:
        aligned = list(schedule.segments(start, stop))
        assert [dt for dt, _, _ in aligned] == [4]
        stage = np.zeros(4)
        aligned[0][1](4, stage)
        np.testing.assert_allclose(stage, [a, b, 0, 0], rtol=1e-15, atol=0)
    segments = schedule.segments(1, 9)
    expected = [(2, 2, 3.5, 4, 5), (4, 4, 1, 0, 1), (2, 0, 0.75, 1, 3)]
    for (dt, apply, _), (span, a0, a75, a1, b) in zip(
        segments, expected, strict=True
    ):
        assert dt == span
        for offset, a in [(0, a0), (0.75 * dt, a75), (dt, a1)]:
            stage = np.array([9.0, 8.0, 7.0, 6.0])
            apply(offset, stage)
            np.testing.assert_allclose(stage, [a, b, 7, 6], rtol=1e-15, atol=0)


def test_partial_exposure_across_and_within_knots(network):
    """Integrate synthetic concentrations geometrically in mol s/m³.

    Particula (2026), Specify the clock and sample quality
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#specify-the-clock-and-sample-quality
    On [2, 8] the ramp areas are 3.5 + 8 + 0.25 and the steps give
    5 + 4 + 3. On [4, 5.5] the ramp falls from 3 to 1.5 within one bin.
    """
    _, gas = network
    targets = gas._budget.schedule.targets
    for start, stop, expected in [(2, 8, [11.75, 12]), (4, 5.5, [3.375, 1.5])]:
        np.testing.assert_allclose(
            [targets[name].exposure(start, stop) for name in ("monomer", "B")],
            expected,
            rtol=1e-15,
            atol=0,
        )


def test_stage_rates_use_targets_without_spending_inventory(network):
    """Two synthetic rates distinguish a target from the stored state.

    Particula (2026), Rates, units and temperature
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#rates-units-and-temperature
    At 2 s the first segment has A=3 and B=5. With D=2 mol/m³,
    (3/8)A² and BD/4 give 27/8 and 5/2 mol/m³/s. Only C accumulates.
    Neither cumulative extent participates in the rate law.
    """
    _, gas = network
    kinetics = gas.bound.kinetics(298)
    net = kinetics.net.copy()
    net[[0, 1, 3]] = 0
    _, targets, _ = next(gas._budget.schedule.segments(1, 9))
    problem = _extent_problem(kinetics, net, 4, targets, None)
    trial = np.array([11.0, 12, 13, 2, 14, 15])
    rate = problem.rate(1, trial)
    np.testing.assert_array_equal(rate, [0, 0, 2.5, 0, 3.375, 2.5])
    np.testing.assert_array_equal(trial, [11, 12, 13, 2, 14, 15])


def test_extents_integrate_squared_ramp_and_held_dimer(network):
    """Integrate both synthetic channels over [1, 9] s.

    Particula (2026), Rates, units and temperature
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#rates-units-and-temperature
    Integrating (a + bt)² on each piece gives 56/3 + 64/3 + 2/3
    mol² s/m⁶. Thus (3/8) times the integral is 15.25 mol/m³.
    B contributes 5×2 + 1×4 + 3×2 = 20 mol s/m³. Multiplication by
    0.25 m³/mol/s gives a dimensionless factor of 5, so the capture
    extent density is q = 5 c_D with c_D in mol/m³. The third-order
    update integrates these constant and quadratic rates to roundoff
    even across the cut at 5 s.
    """
    state, gas = network
    gas.execute(state, 4, time=1)
    gas.execute(state, 4, time=5)
    for i, (volume, captured) in enumerate([(0.25, 2.5), (3, 7.5)]):
        channels = gas.report(state, box=i)["channels"]
        for name, extent in [("pair", 15.25), ("capture", captured)]:
            row = channels[name]
            np.testing.assert_allclose(
                [row["extent_mol_m3"], row["extent_mol"]],
                [extent, extent * volume],
                rtol=1e-14,
                atol=0,
            )


def test_publish_in_full_gas_order_at_jump_and_stop(network):
    """Publish synthetic native mass densities in kg/m³ at 3 and 9 s.

    Particula (2026), Check jumps, restart and exchange
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#check-jumps-restart-and-exchange
    At 3 s B has jumped to 1, but capture used B=5 for two seconds.
    C starts at 0.5 mol/m³ and gains 2.5 times the D concentration
    by 3 s, then as much again by 9 s. Multiply by 0.05 kg/mol for
    mass density, independent of the represented air volume.
    """
    state, gas = network
    gas.execute(state, 2, time=1)
    np.testing.assert_allclose(
        state.gas.concentration,
        [[0.0875, 0.015, 0.04, 0.02], [0.2125, 0.045, 0.04, 0.02]],
        rtol=1e-14,
        atol=0,
    )
    gas.execute(state, 6, time=3)
    np.testing.assert_allclose(
        state.gas.concentration,
        [[0.15, 0.015, 0.01, 0.06], [0.4, 0.045, 0.01, 0.06]],
        rtol=1e-14,
        atol=0,
    )


def test_exposure_combines_scheduled_and_constant_reservoirs(network):
    """Only maintained gases have prescribed doses in mol s/m³.

    Particula (2026), Combine gas chemistry with other processes
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#combine-gas-chemistry-with-other-processes
    The synthetic window starts at 1 s. A contributes 6 + 8 + 1, B
    contributes 10 + 4 + 6 and D contributes eight times its box value.
    """
    state, gas = network
    gas.execute(state, 8, time=1, sub_steps=2)
    for i, dose in enumerate([4, 12]):
        exposure = gas.report(state, box=i)["exposure_mol_s_m3"]
        assert exposure == pytest.approx(
            {"monomer": 15, "B": 20, "D": dose}, rel=1e-15, abs=0
        )


@pytest.fixture
def exchanged(network):
    """Exchange C between cycles and again immediately before observation."""
    state, gas = network
    gas.execute(state, 4, time=1)
    state.gas.concentration[:, 0] += [0.025, -0.0375]
    gas.execute(state, 4, time=5)
    state.gas.concentration[:, 0] += [-0.0125, 0.0125]
    return [gas.report(state, box=i) for i in range(2)]


def test_rebase_only_the_external_product_change(exchanged):
    """A synthetic neighbor shifts C without changing chemical capture.

    Particula (2026), Read the material budget
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#read-the-material-budget
    Sum 25 − 12.5 and −37.5 + 12.5 g/m³, respectively. Divide by
    50 g/mol for +0.25 and −0.5 mol/m³. Add each net change once
    to the initial 0.5 mol/m³ plus five times the D concentration.
    """
    for report, delta, final in zip(
        exchanged, [0.25, -0.5], [3.25, 7.5], strict=True
    ):
        species = report["species"]
        for name in ["monomer", "B", "D"]:
            assert species[name]["other_processes"]["kg"] == 0
        c = species["C"]
        np.testing.assert_allclose(
            [c["other_processes"]["mol_m3"], c["final"]["mol_m3"]],
            [delta, final],
            rtol=1e-14,
            atol=0,
        )


def test_shared_dimer_replacement_is_net_of_both_channels(exchanged):
    """Separate synthetic chemical replacement and moving baselines.

    IUPAC (2025), extent of reaction, https://doi.org/10.1351/goldbook.E02283
    Particula (2026), Read the material budget
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#read-the-material-budget
    For extent densities p and q, dn = ν dξ gives (−2p,p−q,q,−q).
    Cancel these changes only for maintained species. A and B also
    shift by −1 and −2 mol/m³ from the interior start.
    """
    for report, q in zip(exchanged, [2.5, 7.5], strict=True):
        for name, change, replacement, shift in [
            ("monomer", -30.5, 30.5, -1),
            ("B", 15.25 - q, q - 15.25, -2),
            ("C", q, 0, 0),
            ("D", -q, q, 0),
        ]:
            row = report["species"][name]
            np.testing.assert_allclose(
                [
                    row[key]["mol_m3"]
                    for key in ("chemistry", "replacement", "target_change")
                ],
                [change, replacement, shift],
                rtol=1e-14,
                atol=0,
            )


def test_element_and_mass_closure_with_opposing_exchanges(exchanged):
    """Balance X, Y and mass independently for two synthetic boxes.

    Particula (2026), Read the material budget
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#read-the-material-budget
    Initial X = 2 + 2×5 + 2×0.5 = 13 mol/m³. External X = 2q − 5
    (two X per capture less the baseline drop), external Y = q.
    A neighbor adds or removes X2Y. X and Y weigh 10 and 30 g/mol.
    Allow 1e−13 absolute for cancellation of terms up to 92 mol.
    """
    for report, volume, y, q, delta in zip(
        exchanged, [0.25, 3], [1, 2], [2.5, 7.5], [0.25, -0.5], strict=True
    ):
        atoms = report["atoms_mol"]
        for budget, initial, external, other in [
            (atoms["X"], 13, 2 * q - 5, 2 * delta),
            (atoms["Y"], y, q, delta),
            (report["mass_kg"], 0.13 + 0.03 * y, 0.05 * q - 0.05, 0.05 * delta),
        ]:
            for key, scale in [("per_m3", 1), ("per_box", volume)]:
                fields = (
                    "initial",
                    "external",
                    "other_processes",
                    "final",
                    "residual",
                )
                final = initial + external + other
                expected = np.array([initial, external, other, final, 0])
                np.testing.assert_allclose(
                    [budget[key][field] for field in fields],
                    expected * scale,
                    rtol=0,
                    atol=1e-13,
                )


def test_unreported_product_loss_leaves_signed_element_deficit(exchanged):
    """An omitted synthetic withdrawal must leave a negative residual.

    Particula (2026), Read the material budget
    https://github.com/uncscode/particula/blob/fea8b16f9de4ce153602f0b964383ead7cf299de/docs/guide/processes/gas-chemistry.md#read-the-material-budget
    Removing 1/8 mol of X2Y from the final box alone loses 1/4 mol X.
    This deliberately inconsistent detached report tests the sign and
    magnitude of the imbalance independently of the balanced cases.
    """
    rows = exchanged[0]["species"]
    rows["C"]["final"]["mol"] -= 0.125
    counts = {"monomer": 1, "B": 2, "C": 2, "D": 0}
    totals = _totals(rows, "mol", [counts[name] for name in rows])
    assert totals["residual"] == pytest.approx(-0.25, rel=0, abs=1e-14)
