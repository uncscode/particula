"""Deterministic CPU checks of air-ion rates and finite parcel inventories."""

from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import Aerosol
from particula.dynamics.coagulation.statistical_coagulation import (
    StatisticalCoagulationLayout,
)
from particula.dynamics.ions import attachment, statistical
from particula.dynamics.ions.attachment_table import centered_attachment_tables
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData, StatisticalParticleData
from scipy.constants import atomic_mass


def _row(sign, charge):
    """Read original decimal tokens by signed charge, independent of row order."""
    root = Path(__file__).resolve().parents[3] / "util" / "lf2013_coagulation"
    lines = (root / {-1: "S1.txt", 1: "S2.txt"}[sign]).read_text().splitlines()
    return next(
        list(map(Decimal, line.split()[1:]))
        for line in lines[1:]
        if int(line.split()[0]) == charge
    )


def _flux(sign, charge, radius):
    """Sum original powers with guard digits for cancellation in log10 space."""
    with localcontext() as ctx:
        ctx.prec = 80
        x = Decimal.from_float(float(radius)).log10()
        terms = _row(sign, charge)[:24]
        return float(Decimal(10) ** sum(b * x**i for i, b in enumerate(terms)))


def test_centered_fit_preserves_log_slope():
    """Verify the center value and derivative of both extreme charge fits.

    Particula contributors (2022), bundled S1 and S2, B0 through B23.
    https://github.com/uncscode/particula/tree/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/util/lf2013_coagulation
    At the geometric mean radius (m), x = log10(r) = c. For log10 of
    flux in m³/s, the first two Taylor coefficients in (x-c)/h are
    P(c) and h P'(c), with h half the log span. This tests the bundled
    transformation only. López-Yglesias and Flagan (2013) describe the
    model. The origin of these particular 24-term fits is unverified.
    https://doi.org/10.1080/02786826.2013.783684
    """
    with localcontext() as ctx:
        ctx.prec = 80
        for table, sign in zip(
            centered_attachment_tables(), (-1, 1), strict=True
        ):
            for charge in (-100, 100):
                row = _row(sign, charge)
                low, high = row[-2:]
                center = (low * high).sqrt().log10()
                half = (high / low).sqrt().log10()
                value = sum(b * center**i for i, b in enumerate(row[:24]))
                slope = sum(
                    i * b * center ** (i - 1)
                    for i, b in enumerate(row[1:24], 1)
                )
                # Decimal cancellation leaves ample digits for one fp64 cast.
                expected = [value, half * slope, center, half, low, high]
                assert_array_equal(
                    table[charge + 100, [0, 1, -4, -3, -2, -1]],
                    np.array(expected, dtype=float),
                )


def test_repulsive_cutoff_is_local_to_each_fit():
    """Only radii strictly below a same-sign row minimum get bounds.

    Particula contributors (2026), S1/S2 convention and omission policy.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/docs/guide/getting-started/recording-restart.md#L1028-L1044
    Synthetic conductive spheres at 298.15 K and 101325 Pa. Compare the
    first valid radius (m) and its attractive counterpart directly with
    the bundled decimal polynomial in log10(m), returning m³/s. The fit
    provenance is unverified. Allow for fp64 log and exponent rounding
    near the steep endpoint, with no absolute floor on small rates.
    A second omitted radius at 0.2 nm would overflow if extrapolated.
    """
    for sign, charge in ((-1, -100), (1, 73)):
        edge = float(_row(sign, charge)[-2])
        below = np.nextafter(edge, 0.0)
        radii = [2e-10, below, edge, below, 1e-5]
        charges = [charge, charge, charge, -charge, charge]
        expected = [
            _flux(sign, q, r)
            for q, r in zip(charges[2:], radii[2:], strict=True)
        ]
        with pytest.raises(ValueError, match="omitted"):
            attachment._evaluate(radii, charges, sign, "reject")
        for policy, bound in (("lower", 0.0), ("upper", 1e-15)):
            with np.errstate(over="raise"):
                rates, omitted = attachment._evaluate(
                    radii, charges, sign, policy
                )
            assert_array_equal(omitted, [True, True, False, False, False])
            assert_array_equal(rates[:2], [bound, bound])
            assert_allclose(rates[2:], expected, rtol=2e-12, atol=0)


def _parcels(*, empty=False):
    """Two synthetic boxes with water first and reversed ion material order."""
    volume = 4 * np.pi / 3 * np.array([40e-9, 80e-9]) ** 3
    masses = np.zeros((2, 1, 4))
    if not empty:
        masses[:, 0, 0] = 0.75 * volume * 1000
        masses[:, 0, 2] = 0.25 * volume * 1600
    source = ParticleData(
        masses=masses,
        population=np.zeros((2, 1)) if empty else np.array([[0.5], [3.5]]),
        charge=np.zeros((2, 1)) if empty else np.array([[2.0], [-3.0]]),
        density=np.array([1000.0, 900.0, 1600.0, 1200.0]),
        volume=np.array([2e-12, 8e-12]),
        distribution_type="particle_resolved",
    )
    particles = StatisticalParticleData.from_resolved(
        source,
        species=("negative", "core", "positive"),
        water_index=0,
        capacity=4,
        buffer_capacity=0,
        attempts=0,
    )
    particles.box_ids = (41, 17)
    particles.boxes[0].rng[0] = 23
    particles.boxes[1].rng[0] = 61
    state = Aerosol(
        particles=particles,
        gas=GasData(
            name=["inert"],
            molar_mass=np.array([0.028]),
            concentration=np.ones((2, 1)),
            partitioning=np.array([False]),
        ),
        environment=EnvironmentData(
            temperature=np.full(2, 298.15),
            pressure=np.full(2, 101325.0),
            saturation_ratio=np.ones((2, 1)),
        ),
    )
    ions = statistical.StatisticalIonInventory.from_particles(
        particles, 2, 0, counts=[[2.5, 0.125, 4], [0.375, 3, 7]]
    )
    return state, ions


def _parcel_keys():
    """Identify each synthetic stream by its root seed and physical box ID."""
    return [
        np.random.SeedSequence(pair).generate_state(1, dtype=np.uint64)[0]
        for pair in ((23, 41), (61, 17))
    ]


def _stage(*, empty=False):
    """Pack a fresh copy with space for daughters."""
    state, ions = _parcels(empty=empty)
    layout = StatisticalCoagulationLayout.from_particles(state.particles)
    return statistical._get_stage(layout, ions, max_events=4)


def test_pool_ceiling_applies_to_each_physical_count():
    """Check the inclusive count ceiling in every pool of a nonunit box.

    Particula contributors (2026), StatisticalIonInventory.validate.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L90-L118
    At 2**52 the binary64 spacing above the limit is one whole ion or
    neutral pair. The cap is per pool, independent of m³ and of the sum.
    """
    state, ions = _parcels()
    for lane in range(3):
        ions.counts[1, lane] = 2**52
        ions.validate(state.particles)
        for outside in (2**52 + 1, -(2.0**-40)):
            ions.counts[1, lane] = outside
            with pytest.raises(ValueError, match="ion counts"):
                ions.validate(state.particles)
        ions.counts[1, lane] = 2**52


def test_wet_stage_retains_box_inventories():
    """Recover synthetic sphere volume, charge and water before attachment.

    Particula contributors (2026), wet stage and physical counts.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L156-L195
    Each 40 or 80 nm radius sphere has water to core volume ratio 3:1.
    Count times mass/density gives m³ per box, not a volume fraction.
    Allow a few binary64 roundings through geometry and cohort packing.
    Each parcel keeps its seed and physical ID for the event stream.
    """
    stage = _stage()
    assert_array_equal(stage.keys, _parcel_keys())
    assert_array_equal(stage.volume, [2e-12, 8e-12])
    assert_array_equal(stage.pools, [[2.5, 0.125, 4], [0.375, 3, 7]])
    assert_array_equal(stage.density, [900, 1600, 1200, 1000])
    assert_array_equal(stage.count.sum(1), [0.5, 3.5])
    assert_array_equal((stage.count * stage.charge).sum(1), [1, -10.5])
    totals = np.einsum("ij,ijk->ik", stage.count, stage.mass) / stage.density
    unit = np.pi / 6 * (80e-9) ** 3
    expected = unit * np.outer([0.5, 28], [0, 0.25, 0, 0.75])
    assert_allclose(totals, expected, rtol=3e-15, atol=0)


def test_fractional_event_flux():
    """Recover the mass-action transfer rate across packet-size changes.

    Particula contributors (2026), fractional event convention.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L198-L210
    For synthetic unlike populations L,R the reaction flux is k L R/V
    per second. Divide it among events moving at most one pair. The
    dyadic inputs and nonzero expected fluxes are exact in binary64.
    """
    right = np.array([0.0, 0.125, 0.5, 4.0])
    for left, packets in (
        (0.25, [0, 0.125, 0.25, 0.25]),
        (3, [0, 0.125, 0.5, 1]),
    ):
        rates = statistical._get_frequency(2.0**-39, left, right, 2.0**-37)
        assert rates[0] == 0
        assert_array_equal(rates * packets, left * right / 4)
    assert_array_equal(statistical._get_frequency(1e-12, 0, right, 2e-12), 0)


def test_wet_attachment_competes_with_pair_processes():
    """Resolve all six active hazards (s⁻¹) in each synthetic wet parcel.

    Particula contributors (2026), event channels. Bundled S1/S2 (2022).
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L213-L244
    https://github.com/uncscode/particula/tree/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/util/lf2013_coagulation
    At 298.15 K and 101325 Pa, births scale as source density times
    volume. Divide pair flux kLR/V by the transferable count. Box 0
    transfers 1/8 in recombination, 1/2 or 1/8 on its first cohort.
    Box 1 transfers 3/8, 3/8 or 1 respectively. Add two members of
    the opposite box's size and charge beyond a vacancy. Their two
    hazard multipliers LR/min(1,L,R) are (5,2) and (2,6). Use original
    wet radii in the decimal fits and allow for log, radius and power
    rounding in binary64.
    """
    stage = _stage()
    stage.mass[:, 2] = stage.mass[::-1, 0]
    stage.charge[:, 2] = stage.charge[::-1, 0]
    stage.count[:, 2] = 2
    expected = [
        [
            1,
            2.5,
            2.5 * _flux(1, 2, 40e-9) / 2e-12,
            0.5 * _flux(-1, 2, 40e-9) / 2e-12,
            0,
            0,
            5 * _flux(1, -3, 80e-9) / 2e-12,
            2 * _flux(-1, -3, 80e-9) / 2e-12,
        ],
        [
            4,
            0.75,
            3.5 * _flux(1, -3, 80e-9) / 8e-12,
            10.5 * _flux(-1, -3, 80e-9) / 8e-12,
            0,
            0,
            2 * _flux(1, 2, 40e-9) / 8e-12,
            6 * _flux(-1, 2, 40e-9) / 8e-12,
        ],
    ]
    for box, row in enumerate(expected):
        rates, _ = statistical._get_rates(
            stage, box, 5e11, 2e-12, "reject", None
        )
        inactive = np.zeros(2 * (stage.count.shape[1] - 3))
        assert_allclose(rates, np.r_[row, inactive], rtol=2e-12, atol=0)


def test_depletion_scales_with_transferred_count():
    """Distinguish roundoff from one more spacing of physical ions.

    Particula contributors (2026), depletion convention and count update.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L30-L33
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L247-L259
    For a synthetic power-of-two debit the allowance is exactly eight
    spacings above that debit. Nine survive, even at fractional scale.
    A credit has no depletion allowance.
    """
    for debit in (1.0, 2.0**-32):
        step = np.spacing(debit)
        counts = np.array([debit + 8 * step, debit + 9 * step, 0.0])
        statistical._change(counts, 0, -debit)
        statistical._change(counts, 1, -debit)
        statistical._change(counts, 2, step)
        assert_array_equal(counts, [0, 9 * step, step])


def test_fractional_daughters_keep_full_monomers():
    """Fractional population scales inventory, never mass per daughter.

    Particula contributors (2026), monomer masses and statistical transfer.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/docs/guide/gpu/prepared.md#L224-L228
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L262-L294
    Attach negative ions to 1/8 of a particle and positive ions to 3/8
    in the other box. Each daughter inherits core and water and gains
    one elementary charge of the selected sign and one monomer in kg.
    Counts are dyadic. Inherited masses are copied without arithmetic.
    Even when the parent slot is reused, the new charge and material
    must replace the original cohort on restoration.
    """
    stage = _stage()
    # Previously attached ions must survive the new attachment.
    stage.mass[0, 0, 0] = 90 * atomic_mass
    stage.mass[1, 0, 2] = 300 * atomic_mass
    parent = stage.mass[:, 0].copy()
    statistical._apply_event(stage, 0, 3, (2, 0))
    statistical._apply_event(stage, 1, 2, (2, 0))
    assert_array_equal(stage.pools, [[2.5, 0, 4], [0, 3, 7]])
    assert_array_equal(stage.ledger, [[0, 0, 0, 0.125], [0, 0, 0.375, 0]])
    assert_array_equal(stage.count[:, :2], [[0.375, 0.125], [3.125, 0.375]])
    assert_array_equal(stage.count[:, 2:], 0)
    assert_array_equal(stage.charge[:, :2], [[2, 1], [-3, -2]])
    assert_array_equal(stage.mass[:, 0], parent)
    daughter = parent.copy()
    daughter[0, 0] += 90 * atomic_mass
    daughter[1, 2] += 150 * atomic_mass
    assert_array_equal(stage.mass[:, 1], daughter)
    assert_array_equal(stage.origin[:, :2], [[0, -1], [0, -1]])

    # Now the positive pool can charge the entire remaining parent.
    statistical._apply_event(stage, 0, 2, (2, 0))
    assert stage.origin[0, 0] == -1
    assert stage.count[0, 0] == 0.375
    assert stage.charge[0, 0] == 3
    replaced = parent[0].copy()
    replaced[2] = 150 * atomic_mass
    assert_array_equal(stage.mass[0, 0], replaced)
    assert_array_equal(stage.mass[0, 1], daughter[0])
    assert_array_equal(stage.pools[0], [2.125, 0, 4])
    assert_array_equal(stage.ledger[0], [0, 0, 0.375, 0.125])


def test_race_restarts_after_recombination(monkeypatch):
    """Bracket two events under competing synthetic hazards.

    Gillespie (1977), section III.C, https://doi.org/10.1021/j100540a008
    For the first box, production and recombination start at 1 and
    2 s⁻¹. With CDF draw 3/4, survival 1/4 gives t1 = ln(4)/3 s.
    Selection draw 0.4 exceeds the birth share 1/3. With negatives
    exhausted only production remains, so t2 = t1 + ln(2) s for draw
    1/2. A control draw of 0.25 selects production instead. Bracket
    to a nanosecond, far above binary64 roundoff. Continue distinct
    per-box streams. A rejected wait consumes only the time draw.
    Particula contributors (2026), NumPy ticket convention.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L330-L372
    """
    first = np.log(4.0) / 3
    second = first + np.log(2.0)
    for duration, selection, ledger, pools, draws in (
        (first - 1e-9, 0.4, [0, 0], [2, 1, 4], 1),
        (first + 1e-9, 0.4, [0, 1], [1, 0, 5], 3),
        (first + 1e-9, 0.25, [1, 0], [3, 2, 4], 3),
        (second - 1e-9, 0.4, [0, 1], [1, 0, 5], 3),
        (second + 1e-9, 0.4, [1, 1], [2, 1, 5], 5),
    ):
        stage = _stage(empty=True)
        stage.pools[:] = [[2, 1, 4], [0, 0, 0]]
        stage.counters[:] = [7, 19]
        calls = {key: [] for key in stage.keys}

        def ticket(
            key, counter, other=stage.keys[1], draw=selection, log=calls
        ):
            log[key].append(counter)
            if key == other:
                return 1 - 2.0**-10  # ln(1024)/4 s exceeds both events.
            assert 7 <= counter < 12
            return (0.75, draw, 0.5, 0.8, 0.5)[counter - 7]

        monkeypatch.setattr(statistical, "get_statistical_ticket", ticket)
        statistical._advance_numpy(
            stage, (2, 0), duration, 5e11, 2e-12, "reject", 2, None
        )
        assert_array_equal(stage.ledger[:, :2], [ledger, [0, 0]])
        assert_array_equal(stage.pools, [pools, [0, 0, 0]])
        assert calls[stage.keys[0]] == list(range(7, 7 + draws))
        assert calls[stage.keys[1]] == [19]
        assert_array_equal(stage.counters, [7 + draws, 20])


def test_air_limits_in_every_parcel():
    """A second synthetic box one spacing off the fit conditions must fail.

    Particula contributors (2026), fixed air temperature (K) and pressure
    (Pa), with no temperature or pressure interpolation permitted.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L375-L413
    """
    state, ions = _parcels()
    statistical.advance_statistical_ions(state, ions, 0)
    for field in (state.environment.temperature, state.environment.pressure):
        reference = field[1]
        for direction in (0, np.inf):
            field[1] = np.nextafter(reference, direction)
            with pytest.raises(ValueError, match="LF2013"):
                statistical.advance_statistical_ions(state, ions, 0)
        field[1] = reference


def test_neutral_exports_are_local_and_include_prior_products(monkeypatch):
    """Close both synthetic polarity budgets with opposite limiting ions.

    Particula contributors (2026), statistical ion result and cleanup.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L414-L452
    Gillespie (1977), section III.C, https://doi.org/10.1021/j100540a008
    No aerosol, no source. With draws 1/2, both first waits are below
    1 s (ln(2)/2.5 and ln(2)/0.75 s). Each pair consumes one of each
    sign. Export initial plus newly formed neutrals only after positive
    time, retaining all products when cleanup is off. Counts are dyadic.
    Each accepted pair uses two draws, then no hazards remain.
    https://github.com/uncscode/particula/blob/dd716886a5af29c05295dcf64c7d8ea5759506f2/particula/dynamics/ions/statistical.py#L528-L550
    """
    calls = {}

    def midpoint(key, counter):
        calls.setdefault(key, []).append(counter)
        return 0.5

    monkeypatch.setattr(statistical, "get_statistical_ticket", midpoint)
    for duration, cleanup in ((0, True), (1, False), (1, True)):
        calls.clear()
        state, ions = _parcels(empty=True)
        for box, start in zip(state.particles.boxes, (5, 13), strict=True):
            box.rng[1] = start
        result = statistical.advance_statistical_ions(
            state,
            ions,
            duration,
            recombination=2e-12,
            cleanup=cleanup,
            max_events=1,
        )
        if duration:
            first, second = _parcel_keys()
            assert calls == {first: [5, 6], second: [13, 14]}
        else:
            assert not calls
        assert_array_equal(
            [box.rng[1] for box in state.particles.boxes],
            [5 + 2 * duration, 13 + 2 * duration],
        )
        reacted = duration * np.array([0.125, 0.375])
        products = np.array([4, 7]) + reacted
        exported = products if duration and cleanup else np.zeros(2)
        assert_array_equal(result.pairs, 0)
        assert_array_equal(result.attached, 0)
        assert_array_equal(result.recombined, reacted)
        assert_array_equal(result.exported, exported)
        assert_array_equal(result.inventory.counts[:, 2], products - exported)
        assert_array_equal(ions.counts, [[2.5, 0.125, 4], [0.375, 3, 7]])
        assert_array_equal(
            result.inventory.counts[:, :2] + reacted[:, None],
            ions.counts[:, :2],
        )
