"""Independent piecewise gas-decay oracle for fitting a finite exposure."""

from dataclasses import replace

# ruff: noqa: E402  # Warp is optional and must be checked before imports.
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import least_squares

wp = pytest.importorskip("warp")
from particula.dynamics.chemistry.inference import (
    ExperimentLoss,
    fit_experiments,
)
from particula.dynamics.chemistry.observations import ObservationSeries
from particula.execution._condensation_ode_kernels import (
    FloatMatrix,
    FloatVector,
    IntVector,
)
from particula.execution.chamber_fitting import ChamberFitExperiment
from particula.execution.chamber_observation import ChamberResponse, GasPurge
from particula.execution.inverse_chemistry import (
    ChamberReplay,
    simulate_chamber,
)
from particula.execution.tests.inverse_chemistry_test import coupled_case


@wp.kernel
def _external(
    state: FloatMatrix,
    geometry: FloatMatrix,
    ids: IntVector,
    cal: FloatVector,
    out: FloatVector,
):
    # The second channel requested by this external instrument is a structural zero.
    value = state[0, ids[0]]
    if ids[1] >= 0:
        value += state[0, ids[1]]
    out[0] = cal[0] * value


TIMES = np.array([0.3, 0.8, 1.3])
EXPOSURES = np.array([[0.3, 0.2], [0.8, 0.4], [1.3, 0.9]])
CHANNELS = (("gas:A", "kg/m3"), ("gain_tracer", "mol/m3"))
COV = np.array([[4e-18, 8e-18], [8e-18, 4e-16]])


def experiment(device, rate=0.5, gain=1.1):
    """Supply two calibrated channels for the same gas precursor."""
    response = ChamberResponse(
        (CHANNELS[1],),
        ("gas:A", "gas:absent"),
        _external,
        ((0.75, 1.5),),
        ("gas:absent",),
    )
    return dict(
        dose=[1e-7, 0],
        rates=[rate, 0.2],
        saturation=[0],
        seed=[1e10, 100e-9, 1, 0],
        max_step=0.04,
        device=device,
        responses=(response,),
        calibration=(gain,),
        channels=CHANNELS,
        purge=GasPurge(0.5, 1.1, 0.8),
        exposure_starts=EXPOSURES,
    )


def oracle(rate, gain):
    """Exact first-order decay integrated on either side of each purge edge."""

    def c(t):
        return 1e-7 * np.exp(-rate * t - 0.8 * np.clip(t - 0.5, 0, 0.6))

    data = []
    for t, (_, start) in zip(TIMES, EXPOSURES, strict=True):
        edges = [x for x in (0.5, 1.1) if start < x < t]
        averaged = quad(c, start, t, points=edges)[0] / (t - start)
        data.append([0.1 * c(t), gain * averaged])
    return np.array(data)


@pytest.mark.warp
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]
)
def test_purge_gradient_and_shared_fit(device):
    """Compare sampled states, masked Gaussian loss, gradients and fitted values."""
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    chamber = coupled_case()
    settings = experiment(device)
    solved = simulate_chamber(chamber, TIMES, **settings)
    np.testing.assert_allclose(solved.predictions, oracle(0.5, 1.1), rtol=5e-4)
    ns = len(solved.species)
    gas_a = solved.species.index("gas:A")
    withdrawn = 0.8e-7 * np.exp(-0.5 * 0.5) * (-np.expm1(-1.3 * 0.6)) / 1.3
    assert solved.final_state[0, ns + gas_a] == pytest.approx(
        withdrawn, rel=0.0006
    )
    initial = simulate_chamber(
        chamber, [0.0], **{**settings, "exposure_starts": None}
    )
    assert solved.final_state[:, : 2 * ns].sum() == pytest.approx(
        initial.final_state[:, : 2 * ns].sum(), rel=1e-12, abs=0
    )
    observed = oracle(0.65, 0.92)
    observed[0, 0] = np.nan
    data = ObservationSeries.create(TIMES, observed, COV)
    replay = ChamberReplay(
        chamber, TIMES, **settings, observations=data, gradient=True
    )
    exp = ChamberFitExperiment(
        replay, (("rates", 0), ("calibration", 0)), (0, 1)
    )
    x = np.array([0.5, 1.1])
    loss, grad = exp.evaluate(x, True)
    assert loss == pytest.approx(data.loss(solved.predictions)[0], abs=1e-10)
    for j in range(2):
        direction = np.eye(2)[j] * 1e-4
        finite = (
            exp.evaluate(x + direction, False)[0]
            - exp.evaluate(x - direction, False)[0]
        ) / 2e-4
        assert grad[j] == pytest.approx(finite, rel=1e-6)
    reordered = ObservationSeries.create(
        TIMES, observed[:, ::-1], COV[::-1, ::-1]
    )
    swapped = simulate_chamber(
        chamber,
        TIMES,
        **{
            **settings,
            "channels": CHANNELS[::-1],
            "exposure_starts": EXPOSURES[:, ::-1],
        },
        observations=reordered,
        gradient=True,
    )
    np.testing.assert_allclose(swapped.loss, loss, atol=1e-10)
    np.testing.assert_allclose(
        [swapped.gradients["rates"][0], swapped.gradients["calibration"][0]],
        grad,
        rtol=1e-10,
    )
    fit = fit_experiments(
        [exp],
        [(0.2, 1.0), (0.75, 1.5)],
        [[0.85, 1.3], [0.4, 0.8]],
        max_iterations=80,
    )
    reference = least_squares(
        lambda z: ((oracle(*z) - observed) / np.sqrt(np.diag(COV)))[
            np.isfinite(observed)
        ],
        x,
    )
    np.testing.assert_allclose(fit.parameters, reference.x, rtol=6e-4)
    assert fit.loss == pytest.approx(
        data.loss(oracle(*reference.x))[0], abs=5e-5
    )
    assert all(fit.converged)


@pytest.mark.warp
@pytest.mark.parametrize("native_first", [False, True])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]
)
def test_mixed_experiments_use_host_optimizer_in_either_order(
    native_first, device
):
    """A host objective and a fixed chamber contribute to the same fit."""
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    observations = ObservationSeries.create(TIMES, oracle(0.5, 1.1), COV)
    replay = ChamberReplay(
        coupled_case(),
        TIMES,
        **experiment(device),
        observations=observations,
        gradient=True,
    )
    chamber = ChamberFitExperiment(replay, (("rates", 0),), (0,))
    chamber_loss, _ = chamber.evaluate([0.5], False)

    def quadratic(x, gradient):
        delta = x - 0.75
        return float(delta @ delta) + 2, 2 * delta if gradient else None

    host = ExperimentLoss((1,), quadratic)
    experiments = (chamber, host) if native_first else (host, chamber)
    fit = fit_experiments(experiments, [(0.5, 0.5), (0, 1)], [[0.5, 0.2]])
    np.testing.assert_allclose(fit.parameters, [0.5, 0.75])
    assert fit.loss == pytest.approx(chamber_loss + 2)


def test_response_binding_validation():
    """Reject unknown names, inconsistent units and discontinuous fitted kernels."""
    settings = experiment("cpu")
    chamber = coupled_case()
    res = settings["responses"][0]
    for overrides, match in [
        ({"responses": (replace(res, absent=()),)}, "Unknown response species"),
        ({"channels": (("gas:A", "mol/m3"),)}, "incompatible units"),
        ({"responses": (res, res), "calibration": [1, 1]}, "Duplicate"),
        (
            {
                "responses": (replace(res, differentiable=False),),
                "gradient": True,
            },
            "discontinuous",
        ),
        ({"calibration": [1.6]}, "bounds"),
    ]:
        with pytest.raises(ValueError, match=match):
            simulate_chamber(chamber, TIMES, **{**settings, **overrides})


@pytest.mark.warp
def test_observed_chamber_fit():
    """The normalized loss and resident fit have separate evidence."""
    from particula import citations

    series = ObservationSeries.create(TIMES, oracle(0.5, 1.1), COV)
    replay = ChamberReplay(
        coupled_case(),
        TIMES,
        **experiment("cpu"),
        observations=series,
        gradient=True,
    )
    exp = ChamberFitExperiment(replay, (("rates", 0),), (0,))
    with citations.collect() as scored:
        loss, _ = exp.evaluate([0.5], False)
    assert scored.cite().snapshots()[0].data()["observed"] == ["design.chamber"]
    with citations.collect() as fitted:
        result = fit_experiments([exp], [(0.2, 1.0)], [[0.5]], max_iterations=1)
    assert result.loss == pytest.approx(loss)
    assert fitted.cite().snapshots()[0].data()["observed"] == [
        "design.chamber",
        "design.projected",
    ]
