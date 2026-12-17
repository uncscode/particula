"""Aerosol response, uncertainty, likelihood and finite-test reference checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import experimental_design as ed
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.tests.native_runnable_test import state
from particula.optics.state import OpticalConfig
from particula.particles.properties.ccn import CCNConfig
from scipy.stats import norm


def number():
    """Number density in the first chamber."""
    return ed.StateResponse(
        "number",
        "m^-3",
        ("particles",),
        lambda s: s.particles.number_density[0],
    )


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_dilution_observers_and_exposures(device):
    """A dilute cloud's three linear responses follow the same survival law."""
    if device != "numpy":
        wp = pytest.importorskip("warp")
        if device == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
    initial = state(volume=0.03)
    population = initial.particles.population.copy()
    process = Dilution(DilutionStrategy(0.2))
    responses = [
        number(),
        ed.equilibrium_ccn_response(
            "ccn",
            CCNConfig(kappa=0.5, water_index=None, saturation_ratios=(1.1,)),
        ),
        ed.extinction_response(
            "light", OpticalConfig([550e-9], particle_index=1.55 + 0.02j)
        ),
    ]
    windows = [[0, 0], [0, 0.4], [0.2, 0.6], [1, 1]]
    result = ed.predict(
        initial, process, windows, responses, time_step=0.1, device=device
    )
    factor = np.exp(-0.2 * np.arange(11) * 0.1)
    expected = np.array(
        [
            1,
            np.trapezoid(factor[:5]) / 4,
            np.trapezoid(factor[2:7]) / 4,
            factor[10],
        ]
    )
    assert (result.values[0] > 0).all()
    assert_allclose(
        result.values / result.values[0],
        np.tile(expected[:, None], (1, 3)),
        rtol=1e-9,
    )
    assert result.names == ("number", "ccn", "light")
    assert_allclose(result.values[0, 0], population.sum() / 0.03)
    assert_array_equal(initial.particles.population, population)


def test_realizations_detached_and_partition_independent():
    """Stable run IDs reproduce the same forecasts when split into batches."""
    initial = state()
    original = initial.particles.population.copy()
    process = Dilution(DilutionStrategy(0.2))

    def draw(s, p, rng):
        s.particles.population *= rng.uniform(0.7, 1.3)
        return s, Dilution(DilutionStrategy(rng.uniform(0.1, 0.3)))

    instrument = ed.InstrumentUncertainty(
        ["number"], campaign_cov=[[1e12]], reading_cov=[[1e10]]
    )

    def simulate(i):
        return ed.simulate_experiment(
            initial,
            process,
            [0, 1],
            [number()],
            instrument,
            time_step=0.5,
            seed=2026,
            run_id=i,
            realize=draw,
        )

    first = [simulate(i) for i in range(5)]
    replay = {i: simulate(i) for batch in ([4, 2], [3, 1, 0]) for i in batch}
    for i, result in enumerate(first):
        assert_array_equal(result.observed.values, replay[i].observed.values)
    assert len({r.expected.values[0, 0] for r in first}) == 5
    assert_array_equal(initial.particles.population, original)


def test_covariance_scopes_counting_resolution_censoring():
    """Common offsets persist across replicated runs and correlated channels."""
    expected = ed.Signals([0, 1], ("a", "b"), ("1", "1"), [[2, 4], [2, 4]])
    instrument = ed.InstrumentUncertainty(
        ["b", "a"], campaign_cov=[[4, 2], [2, 1]]
    )
    for run in range(4):
        sample = instrument.observe(expected, seed=5, run_id=run)
        error = sample.observed.values - expected.values
        assert_allclose(error[0], error[1])
        assert_allclose(error[0, 1], 2 * error[0, 0])
        assert_array_equal(
            sample.observed.values,
            instrument.observe(expected, seed=5).observed.values,
        )
    campaign2 = instrument.observe(expected, seed=5, campaign_id=1)
    assert not np.array_equal(campaign2.observed.values, sample.observed.values)
    detector = ed.InstrumentUncertainty(
        ["a", "b"],
        counts_per_unit=[2, 0],
        resolution=[0.5, 3],
        detection_limit=[1000, 0],
    )
    sample = detector.observe(expected, seed=1)
    assert (
        np.isnan(sample.observed.values[:, 0]).all()
        and sample.censored[:, 0].all()
    )
    assert_array_equal(sample.observed.values[:, 1], [3, 3])
    with pytest.raises(ValueError, match="semidefinite"):
        ed.InstrumentUncertainty(["a", "b"], run_cov=[[1, 2], [2, 1]])


def test_analytical_power_and_separate_validation():
    """Fresh campaigns reproduce a Gaussian oracle conditional on the cutoff."""

    def simulate(settings, truth, n, rng):
        effect = settings if truth == "alternative" else 0
        return rng.normal(effect, 1, n)

    results = ed.evaluate_designs(
        {"design": 1.4, "null": 0.0}, simulate, campaigns=25000, seed=42
    )
    res = results["design"]
    assert abs(res.power - norm.sf(res.threshold - 1.4)) < 0.012
    assert abs(res.false_positive_rate - 0.05) < 0.009
    assert res.table.sum(axis=1).tolist() == [25000, 25000]
    assert res.power_interval[0] < res.power < res.power_interval[1]
    # With no shift both truths have the same N(0,1) score distribution.
    # Allow about five standard errors for two independent 25k samples
    # at a 5% rejection rate, including variation in the calibrated cutoff.
    null = results["null"]
    assert abs(null.power - 0.05) < 0.01
    assert abs(null.false_positive_rate - 0.05) < 0.01
    assert abs(null.power - norm.sf(null.threshold)) < 0.01
    assert ed.calibrate_test([1, 2, 3], [3], [1e10]).power == 0
    assert ed.monte_carlo_pvalue([1, 2, 3], 3) == 0.5
    assert ed.calibrate_test([1] * 99, [1, 1], [1, 2]).table.tolist() == [
        [2, 0],
        [1, 1],
    ]


def test_profiled_fits_masks_named_channels_and_conditional_holdout():
    """Recover a GLS estimate and an independent conditional Gaussian score."""
    observed = ed.Signals([0, 1], ["a", "b"], ["m", "s"], [[3, 4], [np.nan, 7]])
    covariance = np.array(
        [[1, 0.2, 0, 0.25], [0.2, 2, 0, 0], [0, 0, 5, 0], [0.25, 0, 0, 1]]
    )

    def model(p):
        return ed.Signals(
            [0, 1], ["b", "a"], ["s", "m"], [[p[0] + 1, p[0]], [p[0] + 3, p[0]]]
        )

    out = ed.fit_observations(
        observed,
        {"model": model},
        covariance=covariance,
        starts=[[0], [5]],
        heldout=np.array([[False, False], [False, True]]),
    )["model"]
    assert_allclose(out.parameters, [3])
    assert out.predicted.names == observed.names
    assert out.predicted.units == observed.units
    assert_allclose(out.predicted.schedule, observed.schedule)
    assert_allclose(out.predicted.values, [[3, 4], [3, 6]])
    assert_allclose(out.residuals, [[0, 0], [np.nan, -1]], atol=1e-9)
    assert_allclose(
        out.parameter_covariance,
        1 / (np.ones(2) @ np.linalg.solve(covariance[:2, :2], np.ones(2))),
    )
    assert_allclose(
        out.heldout_score,
        0.5
        / (
            1
            - np.array([0.25, 0])
            @ np.linalg.solve(covariance[:2, :2], [0.25, 0])
        ),
    )
    assert out.train_score < 1e-16 and out.converged_starts == 2
    assert ed.rank_candidates({"A": 1, "B": 1}, minimum_gap=0) is None
    assert ed.rank_candidates({"A": 1, "B": 2}, minimum_gap=0.5) == "A"


def test_invalid_grid_and_unit_mismatch():
    """Incompatible observation coordinates fail before scoring."""
    with pytest.raises(ValueError, match="grid"):
        ed.predict(
            state(),
            Dilution(DilutionStrategy(0.1)),
            [0.3],
            [number()],
            time_step=0.2,
        )
    with pytest.raises(ValueError, match="units"):
        ed.Signals([0], ["a"], ["nm"], [[2]]).aligned(
            ed.Signals([0], ["a"], ["m"], [[2e-9]])
        )


def test_local_covariance_equivalent_to_joint_with_heldout_rows():
    """Rows with only holdouts or missing data need no training factor."""
    from scipy.linalg import block_diag

    observed = ed.Signals(
        [1, 2, 3],
        ("a", "b"),
        ("1", "1"),
        [[2, 3], [3, np.nan], [np.nan, np.nan]],
    )
    model = ed.Signals(
        [1, 2, 3], ("a", "b"), ("1", "1"), [[2.5, 4], [4, 1], [1, 1]]
    )
    holdout = np.array([[True, True], [False, True], [False, False]])
    matrix = np.array([[1, 0.25], [0.25, 2]])
    scores = []
    for cov in (matrix, block_diag(matrix, matrix, matrix)):
        result = ed.fit_observations(
            observed,
            {"model": lambda parameters: model},
            starts=[[]],
            covariance=cov,
            heldout=holdout,
        )
        scores.append(
            (result["model"].train_score, result["model"].heldout_score)
        )
    assert_allclose(scores[0], scores[1])


def test_physical_contrast_cancels_common_uncertainty():
    """A shared offset cancels in an independently measured difference."""
    data = ed.Signals([0, 5], ["diameter"], ["nm"], [[10], [7]])
    contrast = ed.signal_contrast(data, [[-1], [1]], [[5, 4], [4, 5]])
    assert contrast.unit == "nm" and contrast.estimate == -3
    assert_allclose(contrast.standard_error, np.sqrt(2))
    zero = ed.signal_contrast(data, [[-1], [1]], [[4, 4], [4, 4]])
    assert_allclose(zero.standard_error, 0, atol=1e-14)
    result = ed.calibrate_test(
        np.arange(99), np.repeat(-1, 100), np.repeat(100, 100)
    )
    assert ed.qualifying_designs(
        {"good": result}, target_power=0.95, maximum_false_positive_rate=0.05
    ) == ("good",)
    assert (
        ed.qualifying_designs(
            {"good": result},
            target_power=0.999,
            maximum_false_positive_rate=0.05,
        )
        == ()
    )


def test_native_measurement_transfer(tmp_path):
    """Imported scalar fields retain calibrated profile units and scan order."""
    pytest.importorskip("polars")
    pytest.importorskip("pint")
    pytest.importorskip("jsonschema")
    from particula.data import read_measurement

    path = tmp_path / "counter.csv"
    path.write_text("1700000000,12,20,0,0\n1700000002,13,21,0,0\n")
    scans = read_measurement(path, profile="cpc-3010")
    values = ed.Signals.from_measurement(
        scans, schedule=[0, 2], columns=["count_rate", "temperature"]
    )
    assert values.units == ("count/s", "K")
    assert_allclose(values.values, [[12, 293.15], [13, 294.15]])


def test_count_exposure_and_campaign_gain():
    """Per-exposure counting factors include noiseless and censored channels."""
    expected = ed.Signals([0, 1], ["a", "b"], ["1", "1"], [[0, 8], [1, 8]])
    model = ed.InstrumentUncertainty(
        expected.names,
        counts_per_unit=[[1, 0], [2, 0]],
        campaign_gain_cov=[[0, 0], [0, 0.02]],
        detection_limit=[0.1, -np.inf],
    )
    sample = model.observe(expected, seed=22)
    assert (
        sample.censored[0, 0]
        and sample.observed.values[0, 1] == sample.observed.values[1, 1]
    )
    assert sample.observed.values[0, 1] != 8


def test_chamber_binding_preserves_exposure_and_covariance_order():
    """A record binds physical names, units, masks and exposure boundaries."""
    data = ed.Signals(
        [[0, 0.2], [0.3, 0.6]],
        ["fragment", "gas:V"],
        ["mol/m3", "kg/m3"],
        [[2, np.nan], [4, 1]],
    )
    binding = data.chamber_inputs([[2, 0.2], [0.2, 3]])
    assert binding["channels"] == (("fragment", "mol/m3"), ("gas:V", "kg/m3"))
    assert_array_equal(binding["times"], [0.2, 0.6])
    assert_array_equal(binding["exposure_starts"], [0, 0.3])
    assert_array_equal(binding["observations"].indices[0], [0])


def test_missing_observation_may_have_undefined_prediction():
    """An unavailable channel supplies neither a residual nor a constraint."""
    data = ed.Signals([0], ["valid", "missing"], ["1", "1"], [[1, np.nan]])
    kw = dict(starts=[[]], covariance=np.eye(2))
    fit = ed.fit_observations(data, {"A": lambda p: data}, **kw)["A"]
    assert fit.train_score == 0
    with pytest.raises(ValueError, match="nonfinite predictions"):
        ed.fit_observations(
            data,
            {
                "A": lambda p: ed.Signals(
                    data.schedule, data.names, data.units, [[np.nan, 0]]
                )
            },
            **kw,
        )


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_template_bank_uses_training_and_preserves_batch_parity(device):
    """Hand-selected nuisance settings score only their held-out replicates."""
    if device != "numpy":
        wp = pytest.importorskip("warp")
        if device == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
    bank = np.array([[[[0, 1]], [[4, 3]]], [[[10, 5]], [[20, 9]]]])
    train = np.array([[[0, 1]], [[15, 7]], [[10, 5]]])
    hold = np.array([[[4, 3]], [[20, 9]], [[0, 1]]])
    # Middle train lies exactly between candidate 2's templates: choose first.
    idx = np.array([[0, 0], [1, 0], [1, 0]])
    oracle = np.array(
        [
            [
                np.sum(((hold[i] - bank[j, idx[i, j]]) / [2, 1]) ** 2) / 2
                for j in range(2)
            ]
            for i in range(3)
        ]
    )
    for size in (1, 3):
        assert_allclose(
            ed.score_template_bank(
                train, hold, bank, scale=[2, 1], device=device, batch_size=size
            ),
            oracle,
        )
