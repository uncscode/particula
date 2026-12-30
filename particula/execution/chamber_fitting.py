"""Device-resident bounded fits of differentiable seeded chamber experiments."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from particula.citations._collection import mark, successful
from particula.dynamics.chemistry.inference import FitResult, _parameter_domain
from particula.execution._condensation_ode_kernels import FloatVector, IntVector
from particula.execution.inverse_chemistry import ChamberReplay


@wp.kernel
def _bind(
    x: FloatVector,
    lower: FloatVector,
    width: FloatVector,
    i: int,
    destination: FloatVector,
    j: int,
):
    destination[j] = lower[i] + width[i] * x[i]


@wp.kernel
def _collect(
    source: FloatVector,
    j: int,
    i: int,
    width: FloatVector,
    gradient: FloatVector,
):
    wp.atomic_add(gradient, i, width[i] * source[j])


@wp.kernel
def _collect_loss(source: FloatVector, bad: IntVector, loss: FloatVector):
    if bad[0] == 0:
        wp.atomic_add(loss, 0, source[0])
    else:
        loss[0] = wp.float64(wp.inf)


@wp.kernel
def _update(
    x: FloatVector,
    loss: FloatVector,
    grad: FloatVector,
    best: FloatVector,
    anchor: FloatVector,
    anchor_grad: FloatVector,
    step: FloatVector,
    done: IntVector,
    evaluations: IntVector,
):
    # Small parameter space. One lane owns the line search and box projection.
    if done[0] != 0:
        return
    evaluations[0] += 1
    change = wp.float64(0)
    curvature = wp.float64(0)
    directional = wp.float64(0)
    projected = wp.float64(0)
    valid = wp.isfinite(loss[0])
    for i in range(x.shape[0]):
        delta = x[i] - anchor[i]
        change += delta * delta
        directional += anchor_grad[i] * delta
        curvature += delta * (grad[i] - anchor_grad[i])
        projected = wp.max(
            projected,
            wp.abs(
                x[i] - wp.clamp(x[i] - grad[i], wp.float64(0), wp.float64(1))
            ),
        )
        if not wp.isfinite(grad[i]):
            valid = wp.bool(False)
    if valid and loss[0] <= best[0] + wp.float64(1e-4) * directional:
        best[0] = loss[0]
        if curvature > wp.float64(0):  # type: ignore[operator]
            step[0] = wp.clamp(
                change / curvature, wp.float64(1e-16), wp.float64(1e6)
            )
        for i in range(x.shape[0]):
            anchor[i] = x[i]
            anchor_grad[i] = grad[i]
        if projected <= wp.float64(1e-7):  # type: ignore[operator]
            done[0] = 1
    elif not wp.isfinite(best[0]):
        done[0] = -1
    else:
        step[0] *= wp.float64(0.5)
    for i in range(x.shape[0]):
        x[i] = wp.clamp(
            anchor[i] - step[0] * anchor_grad[i], wp.float64(0), wp.float64(1)
        )


@dataclass(frozen=True)
class ChamberFitExperiment:
    """Map a fixed replay's local rate/calibration slots into a shared fit.

    Each `(group, slot)` in controls is paired with a global parameter index.
    Reusing an index across experiments shares the parameter. Distinct indices
    permit separate instrument calibrations. The replay must own observations.
    """

    replay: ChamberReplay
    controls: tuple[tuple[str, int], ...]
    parameter_indices: tuple[int, ...]

    def __post_init__(self):
        """Validate all local-to-global control bindings."""
        if (
            self.replay.loss is None
            or len(self.controls) != len(self.parameter_indices)
            or len(set(self.controls)) != len(self.controls)
        ):
            raise ValueError(
                "Expected one index per distinct observed replay control"
            )
        for (name, i), global_id in zip(
            self.controls, self.parameter_indices, strict=True
        ):
            if (
                name not in ("rates", "calibration")
                or not 0 <= i < self.replay.controls[name].size
                or global_id < 0
            ):
                raise ValueError(
                    "Invalid rate, calibration or global parameter index"
                )

    @staticmethod
    def fit_joint(experiments, bounds, starts, **budget):
        """Use the resident optimizer for a compatible set of experiments."""
        if not all(isinstance(e, ChamberFitExperiment) for e in experiments):
            raise ValueError(
                "All native experiments must use ChamberFitExperiment"
            )
        return fit_chamber_experiments(experiments, bounds, starts, **budget)

    def evaluate(self, parameters, gradient):
        """Evaluate one held-out or reference experiment."""
        values = np.asarray(parameters, dtype=float)
        if (
            values.shape != (len(self.controls),)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid experiment parameters")
        for (name, i), value in zip(self.controls, values, strict=True):
            lower, upper = (
                (0.0, np.inf) if name == "rates" else self.replay.bounds[i]
            )
            if not lower <= value <= upper:
                raise ValueError("Infeasible chamber parameter")
            self.replay.controls[name][i : i + 1].fill_(float(value))
        self.replay.run(gradient)
        if self.replay.download(self.replay.bad)[0]:
            raise ValueError("Invalid trajectory stage; reduce max_step")
        result = self.replay.download(self.replay.loss)[0]
        if not np.isfinite(result):
            raise ValueError("Nonfinite measurement loss")
        grads = None
        if gradient:
            grads = np.array(
                [
                    self.replay.download(
                        self.replay.controls[n].grad[i : i + 1]
                    )[0]
                    for n, i in self.controls
                ]
            )
        if type(self.replay) is ChamberReplay:
            mark("design.chamber")
        return float(result), grads


def _validate_experiments(experiments, bounds, device):
    for exp in experiments:
        if exp.replay.device != device or not exp.replay.gradient:
            raise ValueError(
                "All fit experiments require gradients on the same device"
            )
        for (group, j), i in zip(
            exp.controls, exp.parameter_indices, strict=True
        ):
            if i >= len(bounds):
                raise ValueError("Parameter index outside global bounds")
            lo, hi = (0, np.inf) if group == "rates" else exp.replay.bounds[j]
            if bounds[i][0] < lo or bounds[i][1] > hi:
                raise ValueError("Fit bounds exceed chamber control bounds")


def _repeat_iterations(device, budget, done, iteration, graph):
    if device.is_cuda and budget > 1:
        if graph is None:
            with wp.ScopedCapture(device=device) as capture:
                iteration()
            graph = capture.graph
        for _ in range(1, budget):
            wp.capture_launch(graph)
    else:
        for _ in range(1, budget):
            if done.numpy()[0]:
                break
            iteration()
    return graph


def _joint_loss(experiments, launch, x, low, scale, loss, grad):
    for exp in experiments:
        for (group, j), i in zip(
            exp.controls, exp.parameter_indices, strict=True
        ):
            launch(_bind, [x, low, scale, i, exp.replay.controls[group], j])
        exp.replay.run(True)
        if type(exp.replay) is ChamberReplay:
            mark("design.chamber")
        launch(_collect_loss, [exp.replay.loss, exp.replay.bad, loss])
        for (group, j), i in zip(
            exp.controls, exp.parameter_indices, strict=True
        ):
            launch(
                _collect,
                [exp.replay.controls[group].grad, j, i, scale, grad],
            )


@successful("design.projected")
def fit_chamber_experiments(
    experiments, bounds, starts, *, max_iterations, max_evaluations
):
    """Fit shared parameters by projected spectral gradient with Armijo search.

    Each start receives at most min(max_iterations,max_evaluations) trajectory
    evaluations. Read final estimates and convergence flags once per start.
    Warp CPU and CUDA run the same updates. CUDA captures and replays the
    iteration on private chamber buffers with no intermediate host transfers.
    """
    lower, width, starts = _parameter_domain(bounds, starts)
    if min(max_iterations, max_evaluations) < 1:
        raise ValueError("Expected a positive fitting budget")
    device = experiments[0].replay.device
    _validate_experiments(experiments, bounds, device)
    replay = experiments[0].replay

    def array(data):
        value = wp.array(data, dtype=wp.float64, device=device)
        if device.is_cuda:
            replay.traffic["host_to_device"] += value.size * 8
        return value

    def zeros(n, dtype=wp.float64):
        return wp.zeros(n, dtype=dtype, device=device)

    low, scale = array(lower), array(width)
    n = len(lower)
    x, grad, anchor, anchor_grad = [zeros(n) for _ in range(4)]
    loss, best, step = [zeros(1) for _ in range(3)]
    done, evaluations = zeros(1, int), zeros(1, int)

    def launch(kernel, args):
        wp.launch(kernel, 1, args, device=device)

    def iteration():
        grad.zero_()
        loss.zero_()
        _joint_loss(experiments, launch, x, low, scale, loss, grad)
        launch(
            _update,
            [x, loss, grad, best, anchor, anchor_grad, step, done, evaluations],
        )

    rows = []
    graph = None
    budget = min(max_iterations, max_evaluations)
    for initial in starts:
        start = array(
            np.divide(
                initial - lower,
                width,
                out=np.zeros_like(width),
                where=width > 0,
            )
        )
        wp.copy(x, start)
        wp.copy(anchor, start)
        anchor_grad.zero_()
        done.zero_()
        evaluations.zero_()
        best.fill_(float("inf"))
        step.fill_(1.0)
        iteration()
        graph = _repeat_iterations(device, budget, done, iteration, graph)
        status = int(replay.download(done)[0])
        rows.append(
            (
                float(replay.download(best)[0]),
                lower + width * replay.download(anchor),
                status == 1,
                int(replay.download(evaluations)[0]),
            )
        )
    best_start, (value, parameters, _, _) = min(
        enumerate(rows), key=lambda pair: pair[1][0]
    )
    if not np.isfinite(value):
        raise ValueError("No feasible finite chamber fit across starts")
    return FitResult(
        parameters,
        value,
        tuple(row[2] for row in rows),
        tuple(row[3] for row in rows),
        best_start,
    )
