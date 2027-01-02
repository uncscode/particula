"""Independent budget, accuracy and admission checks for one SB2001 box."""

import math

import numpy as np
import pytest

from particula import citations
from particula.dynamics.bulk.sb2001_step import advance_sb2001_collection
from particula.dynamics.sb2001 import THRESHOLD_MASS, collection_rates
from particula.particles.cloud_moments import project_cloud_moments
from particula.particles.particle_data import ParticleData

_EMPTY = dict(qc=0, nc=0, qr=0, nr=0, dry_air_density=1.25, nu=1)
_CLOUD = {**_EMPTY, "qc": 6e-4, "nc": 1e8}
_RAIN = {**_EMPTY, "qr": 0.001, "nr": 2e4}
_MIXED = {**_CLOUD, "qc": 8e-4, "qr": 2e-4, "nr": 2e4}
# Absolute errors at 128 s for the finest 1/8 s mixed Euler run,
# in kg/kg, drops/kg, kg/kg and drops/kg dry air, respectively.
_MIXED_ATOL = np.array([5e-8, 6000, 5e-8, 8])


def _check_budget(initial, result):
    """Require separately admissible components and a tight water balance."""
    assert (result.qc == 0) == (result.nc == 0)
    assert (result.qr == 0) == (result.nr == 0)
    assert min(result[:4]) >= 0
    total = initial["qc"] + initial["qr"]
    assert abs(result.qc + result.qr - total) <= math.ulp(total)
    assert result.nc + result.nr <= initial["nc"] + initial["nr"]


@pytest.mark.parametrize(
    "density,transfer,cloud_loss,rain_gain",
    [
        (0.75, 7.062394166370267e-7, 92635.19177431281, 57.784163240477724),
        (1.25, 1.1770656943950447e-6, 154391.9862905214, 96.30693873412957),
    ],
)
def test_dry_air_units(density, transfer, cloud_loss, rain_gain):
    """Compare both rates and a 32 s update to independent cgs balances."""
    # For 1 kg, V = 1e6 / density cm³. Appendix A with L = 1000 q/V,
    # n = N/V, x_t = 2.6e-7 g and nu = 1 gives cloud number loss
    # 1.5 k_c Lc² + B_ac nc/Lc. Multiply by V once (water also /1000).
    state = {**_MIXED, "dry_air_density": density}
    expected = np.array([-transfer, -cloud_loss, transfer, rain_gain])
    rates = collection_rates(**state)
    np.testing.assert_allclose(
        np.sum(rates, axis=0), expected, rtol=3e-15, atol=0
    )
    result = advance_sb2001_collection(**state, time_step=32)
    assert result[4:] == (1, 0, 32)
    np.testing.assert_allclose(
        result[:4], [8e-4, 1e8, 2e-4, 2e4] + 32 * expected, rtol=3e-15, atol=0
    )
    _check_budget(state, result)


def test_mixed_refinement():
    """Compare with an independent continuous solution at a common time."""
    # DOP853 on the same cgs volume equations as test_dry_air_units,
    # rtol=1e-13, atol=1e-25. Caps of 8 and 1 s agree to 14 digits.
    reference = np.array(
        [
            0.0006108471366493794,
            75730605.62669788,
            0.00038915286335062095,
            26430.571887927566,
        ]
    )
    errors = []
    for h in (1, 0.5, 0.25, 0.125):
        result = advance_sb2001_collection(
            **_MIXED, time_step=128, max_substep=h
        )
        assert result[4:] == (128 / h, 0, h)
        _check_budget(_MIXED, result)
        errors.append(abs(result[:4] - reference))
    ratios = np.array(errors[:-1]) / errors[1:]
    assert np.all((1.95 < ratios) & (ratios < 2.05))
    assert np.all(errors[-1] < _MIXED_ATOL)


def test_rain_decay():
    """Rain water stays fixed and Eq. (A.8) gives exponential decay."""
    a = 5.78 * 1.25 * 0.001
    exact = 2e4 * math.exp(-a * 100)
    errors = []
    for h in (0.5, 0.25, 0.125):
        result = advance_sb2001_collection(
            **_RAIN, time_step=100, max_substep=h
        )
        assert result[4:] == (100 / h, 0, h)
        assert result[:3] == (0, 0, 0.001)
        assert result.nr == pytest.approx(
            2e4 * math.exp(result.substeps * math.log1p(-h * a)),
            rel=2e-15,
            abs=0,
        )
        errors.append(abs(result.nr / exact - 1))
    assert errors[2] < 3.4e-4
    assert errors[0] > 2 * errors[1] > 4 * errors[2]


def test_donor_bounds():
    """Resolve rain number and combined cloud losses before they overdraw."""
    a = 5.78 * 1.25 * 0.001
    rain = advance_sb2001_collection(**_RAIN, time_step=160)
    assert rain[4:] == (3, 2, pytest.approx(0.5 / a, rel=2e-15, abs=0))
    assert rain.nr == pytest.approx(
        2e4 / 4 * (1 - (160 * a - 1)), rel=2e-15, abs=0
    )
    _check_budget(_RAIN, rain)
    mixed = advance_sb2001_collection(**_MIXED, time_step=1000)
    # At t=0 the combined Nc sink binds before either other donor.
    assert mixed.largest_substep == pytest.approx(
        5e7 / 154391.9862905214, rel=2e-15, abs=0
    )
    assert (mixed.substeps, mixed.donor_limited_steps) == (10, 9)
    assert 0 < mixed.qc < 8e-4 and 0 < mixed.nc < 1e8
    _check_budget(_MIXED, mixed)


def test_first_rain_and_trace_seed():
    """Preserve a first increment and a seed smaller than a cloud spacing."""
    first = advance_sb2001_collection(**_CLOUD, time_step=1)
    # Zero rain. Combined sink C = 1.25 * 9.44e9 * 0.0006² * 1.5.
    water = 6372 * 2.5 * (6e-12) ** 2 / (20 * 2.6e-10)
    np.testing.assert_allclose(
        first[:4],
        [6e-4 - water, 1e8 - 6372, water, water / 2.6e-10],
        rtol=2e-15,
        atol=0,
    )
    assert first.qr == math.nextafter(THRESHOLD_MASS * first.nr, 0)
    seed = dict(qc=0.001, nc=1e8, qr=1e-24, nr=1e-15, dry_air_density=1, nu=0)
    tiny = advance_sb2001_collection(**seed, time_step=1e-16)
    np.testing.assert_allclose(
        tiny[:4],
        [0.001, 1e8, 1.1452307692312265e-24, 1.558579881658564e-15],
        rtol=2e-15,
        atol=0,
    )
    _check_budget(seed, tiny)


def test_accumulated_threshold_rain():
    """Keep threshold rain admissible through 4096 tiny transfers."""
    # 60-digit Decimal Euler in g and cm³, with independent running totals.
    # Ordinary binary64 running sums can fall five predecessors below
    # the threshold product within a few hundred such updates.
    result = advance_sb2001_collection(
        **_CLOUD, time_step=4096e-8, max_substep=1e-8
    )
    assert result[4:] == (4096, 0, 1e-8)
    np.testing.assert_allclose(
        result[:4],
        [
            0.0005999999999954827,
            99999999.73900288,
            4.517301893255918e-15,
            1.73742380509843e-5,
        ],
        rtol=2e-15,
        atol=0,
    )
    _check_budget(_CLOUD, result)


def test_from_projected_threshold():
    """Advance interleaved resolved cloud and exact threshold drops."""
    water = np.tile([THRESHOLD_MASS, 6e-12], 200)[None, :]
    particles = ParticleData(
        masses=water[:, :, None],
        population=np.tile([0.1, 550000.0], 200)[None, :],
        charge=np.zeros_like(water),
        density=np.array([1000.0]),
        volume=np.ones(1),
        distribution_type="particle_resolved",
    )
    fields = project_cloud_moments(
        particles,
        water_index=0,
        materials=(("water", 1000.0),),
        dry_air_mass=np.array([1.1]),
        liquid_mass_cutoff=THRESHOLD_MASS,
    ).values
    state = dict(
        qc=fields["mass", "cloud"][0],
        nc=fields["number", "cloud"][0],
        qr=fields["mass", "rain"][0],
        nr=fields["number", "rain"][0],
        dry_air_density=1.1,
        nu=1,
    )
    result = advance_sb2001_collection(
        **state, time_step=2048e-8, max_substep=1e-8
    )
    assert result.substeps == 2048
    assert result.qr > state["qr"] and result.nr > state["nr"]
    assert result.qr >= math.nextafter(THRESHOLD_MASS * result.nr, 0, steps=4)
    _check_budget(state, result)


@pytest.mark.parametrize("state,seconds", [(_EMPTY, 100), (_MIXED, 0)])
def test_no_update(state, seconds):
    """Empty or zero-time calls validate without evidence or updates."""
    with citations.collect() as run:
        result = advance_sb2001_collection(**state, time_step=seconds)
    assert result[:4] == (state["qc"], state["nc"], state["qr"], state["nr"])
    assert result[4:] == (0, 0, 0)
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "changes",
    [
        {"time_step": -1},
        {"time_step": np.inf},
        {"time_step": True},
        {"max_substep": 0},
        {"max_substep": np.nan},
        {"max_substeps": 0},
        {"max_substeps": True},
        {"max_substeps": 1.5},
        {"nu": 3.1},
        {"dry_air_density": 0},
        {"qc": np.array(0.001)},
        {"nc": 2**53 + 1},
        {"nr": 0},
        {"qr": -1},
    ],
)
def test_admission(changes):
    """Preserve the scalar contract including on validation-only paths."""
    with pytest.raises(ValueError):
        advance_sb2001_collection(**{**_MIXED, "time_step": 0, **changes})


def test_four_predecessors():
    """Validate both boundaries even if a valid seed drifts on one update."""
    seed = {
        **_CLOUD,
        "nr": 1.0,
        "qr": math.nextafter(THRESHOLD_MASS, 0, steps=4),
    }
    assert advance_sb2001_collection(**seed, time_step=0).qr == seed["qr"]
    with citations.collect() as run:
        with pytest.raises(ValueError, match="Rain mean"):
            advance_sb2001_collection(
                **{**seed, "qr": math.nextafter(seed["qr"], 0)}, time_step=0
            )
        # This seed already has a deficit. Independent rounding of the
        # updated components gives a fifth predecessor at the endpoint.
        with pytest.raises(ValueError, match="Rain mean"):
            advance_sb2001_collection(**seed, time_step=1e-9)
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "changes,exception,reason",
    [
        ({"nc": 2.31e6, "time_step": 1}, ValueError, "Cloud mean"),
        ({"nc": 2.4e6}, ValueError, "Conversion exceeds"),
        ({"max_substeps": 1}, RuntimeError, "exhausted"),
        ({"time_step": 1e30}, FloatingPointError, "advance time"),
        ({"time_step": 1e-310}, FloatingPointError, "underflow"),
        (
            {"qr": 1e-16, "nr": math.ulp(1e8) / 2, "time_step": 1e-13},
            FloatingPointError,
            "total number",
        ),
    ],
)
def test_atomic_failure(changes, exception, reason):
    """Discard all contributions on arithmetic, time or late domain failure."""
    args = {**_CLOUD, "time_step": 2, "max_substep": 1, **changes}
    with pytest.raises(exception, match=reason):
        advance_sb2001_collection(**args)
    with citations.collect() as run, pytest.raises(exception, match=reason):
        advance_sb2001_collection(**args)
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "state,seconds,methods",
    [
        (_CLOUD, 1, ["cloud"]),
        (_CLOUD, 2, ["accretion", "cloud", "rain"]),
        (_RAIN, 1, ["rain"]),
        (_MIXED, 1, ["accretion", "cloud", "rain"]),
    ],
)
def test_contributing_rates_only(state, seconds, methods):
    """Exclude endpoint probes, the pair method and simulation-level credit."""
    args = {**state, "time_step": seconds, "max_substep": 1}
    result = advance_sb2001_collection(**args)
    with citations.collect() as run:
        assert advance_sb2001_collection(**args) == result
    report = run.cite()
    assert report.snapshots()[0].data()["observed"] == [
        "coagulation.sb2001." + method for method in methods
    ]
    assert "10.1016/S0169-8095(01)00126-0" in str(
        report.explain("Seifert2001Collection")
    )
