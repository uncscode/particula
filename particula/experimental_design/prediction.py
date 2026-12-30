"""Non-destructive aerosol forecasts on an explicit observation schedule."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from particula import _cpu_batch
from particula.citations._collection import attempt, mark
from particula.execution.ccn_recording import CCNObserver
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.optical_recording import (
    OpticalHistory,
    OpticalObserver,
    read_optical_history,
)
from particula.experimental_design.signals import Signals, intervals


def _validate_response(name, unit, fields, operation):
    labels = (name, unit)
    if any(not isinstance(v, str) or not v.strip() for v in labels):
        raise ValueError("Declare a nonempty channel name and unit")
    if (
        isinstance(fields, str)
        or not fields
        or any(not isinstance(f, str) or not f.strip() for f in fields)
    ):
        raise ValueError("Declare the state fields used by the response")
    if not callable(operation):
        raise TypeError("Response implementation must be callable")


@dataclass(frozen=True)
class StateResponse:
    """Define a scalar channel evaluated on a detached aerosol snapshot.

    inputs documents the state fields used, unit labels the scalar result,
    and sample(state) selects the appropriate box and species explicitly.
    A Warp simulation downloads a snapshot for each sampled step if a state
    response is present. CCN and extinction responses use reduced observers.
    """

    name: str
    unit: str
    inputs: tuple[str, ...]
    sample: Callable

    def __post_init__(self):
        """Require named inputs for user-defined signals."""
        _validate_response(self.name, self.unit, self.inputs, self.sample)


@dataclass(frozen=True)
class ObserverResponse:
    """Scalar channel from an existing observer bound to one simulation.

    bind(owner, exit_stack) returns (record, values). record() appends one
    sample; values() flushes and returns the corresponding 1-D vector. Use
    exit_stack for temporary per-realization resources. Response authors can
    aggregate resident state before transfer using the owner's observer API.
    """

    name: str
    unit: str
    inputs: tuple[str, ...]
    bind: Callable

    def __post_init__(self):
        """Validate metadata before binding or advancing a simulation."""
        _validate_response(self.name, self.unit, self.inputs, self.bind)


def equilibrium_ccn_response(name, config, *, box=0, saturation_index=0):
    """Sample equilibrium activated number density [m^-3] at one setting."""

    def bind(owner, stack):
        observer = CCNObserver(owner, config)

        def values():
            data = observer.arrays()["equilibrium_ccn_number_concentration"]
            return data[:, box, saturation_index]

        return observer.record, values

    return ObserverResponse(name, "m^-3", ("particles", "temperature"), bind)


def extinction_response(name, config, *, box=0, wavelength_index=0):
    """Sample population extinction [m^-1] through the live optical observer."""

    def bind(owner, stack):
        directory = stack.enter_context(TemporaryDirectory())
        path = Path(directory) / "optics.sqlite"
        history = OpticalHistory(path, config, variables=("extinction",))
        observer = OpticalObserver(owner, history)

        def values():
            observer.flush()
            return np.concatenate(
                [
                    chunk["extinction"][:, box, wavelength_index]
                    for _, chunk in read_optical_history(path)
                ]
            )

        return observer.record, values

    return ObserverResponse(name, "m^-1", ("particles",), bind)


def _step_windows(windows, dt):
    if not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("time_step must be finite and positive")
    steps = windows / dt
    tolerance = 8 * np.spacing(np.maximum(1.0, steps))
    if (
        not np.isfinite(steps).all()
        or np.any(tolerance >= 0.25)
        or np.any(np.abs(steps - np.rint(steps)) > tolerance)
    ):
        raise ValueError(
            "Exposure boundaries must lie on the simulation step grid"
        )
    return np.rint(steps).astype(np.int64)


def _collect(owner, steps, responses, stack, dt):
    states = [r for r in responses if isinstance(r, StateResponse)]
    bound = {
        r.name: r.bind(owner, stack)
        for r in responses
        if isinstance(r, ObserverResponse)
    }
    rows: dict = {r.name: [] for r in states}
    previous = 0
    for step in steps:
        if isinstance(owner, CPUSimulation):
            # One numerical cycle per accepted grid step.
            for i in range(previous + 1, step + 1):
                owner.step(i * dt)
        else:
            owner.run(int(step - previous))
        previous = step
        for record, _ in bound.values():
            record()
        if states:
            snapshot = owner.snapshot()
            for response in states:
                sample = (
                    _cpu_batch.detached(snapshot)
                    if len(states) > 1
                    else snapshot
                )
                rows[response.name].append(response.sample(sample))
    data = {**rows, **{name: values() for name, (_, values) in bound.items()}}
    if any(
        np.asarray(v).shape != (len(steps),) or not np.isfinite(v).all()
        for v in data.values()
    ):
        raise ValueError(
            "Each response must supply one finite scalar per sample"
        )
    return np.column_stack([data[r.name] for r in responses])


def predict(
    state, process, schedule, responses, *, time_step, device="numpy", seed=0
):
    """Advance a detached realization and predict exposure-mean signals.

    Use simulation-relative seconds for schedule (point times or start/end
    pairs). All endpoints must lie on the fixed timestep. Finite exposures
    use the composite trapezoidal rule over every enclosed step. Refine the
    timestep to check convergence. An instrument with a nonlinear response
    is evaluated before time averaging. Simulation physics and supported
    particle representations are those of the selected runnable and backend.
    Use 'numpy' for native CPU, 'cpu' for Warp CPU or 'cuda:0' for CUDA.
    """
    windows = intervals(schedule)
    indices = _step_windows(windows, time_step)
    responses = tuple(responses)
    if not all(
        isinstance(r, (StateResponse, ObserverResponse)) for r in responses
    ):
        raise TypeError("Expected state or observer responses")
    names = tuple(r.name for r in responses)
    units = tuple(r.unit for r in responses)
    if not names or len(names) != len(set(names)):
        raise ValueError("Supply uniquely named responses")
    steps = np.unique(
        np.concatenate([np.arange(start, end + 1) for start, end in indices])
    )
    with attempt() as accept:
        with ExitStack() as stack:
            if device == "numpy":
                owner = CPUSimulation(
                    state, process, time_step=time_step, root_seed=seed
                )
            else:
                owner = stack.enter_context(
                    process.prepare(
                        state,
                        time_step=time_step,
                        device=device,
                        root_seed=seed,
                    )
                )
            raw = _collect(owner, steps, responses, stack, time_step)
        means = []
        for start, end in np.searchsorted(steps, indices):
            if start == end:
                means.append(raw[start])
            else:
                mark("design.exposure")
                means.append(
                    np.trapezoid(raw[start : end + 1], axis=0) / (end - start)
                )
        result = Signals(windows, names, units, means)
        accept()
        return result
