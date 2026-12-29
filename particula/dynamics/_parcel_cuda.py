"""Warp CUDA execution and explicit readback of a forced water interval."""

from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np
import warp as wp

from particula.dynamics import forced_parcel as api
from particula.dynamics import parcel
from particula.dynamics._parcel_device import (
    DEVICE,
    PARTICLE,
    CudaParcelBatch,
    detached,
    upload,
)
from particula.dynamics._parcel_exchange import TrialState, _Step
from particula.dynamics._parcel_forcing import background
from particula.dynamics._parcel_warp import WarpStep
from particula.execution._condensation_ode_kernels import stage
from particula.execution.ode import TrialDomainError
from particula.gpu.kernels import _forced_air as air
from particula.gpu.kernels import _forced_ledger as ledger
from particula.gpu.kernels import forced_parcel as kernels

__all__ = ["CudaIntervalTrial", "CudaParcelBatch", "dispatch", "upload"]


@dataclass(frozen=True)
class _Probe:
    state: TrialState
    outputs: tuple
    step: Any


class _Workspace:
    """Keep packed inventories, scratch and accumulators on one stream."""

    def __init__(self, io, batch, classes, process, forcing):
        self.io = io
        self.n = classes.ids.size
        self.b = len(classes.groups)
        self.offsets = io.send(
            "offsets", [0] + [g.stop for g in classes.groups], wp.int32
        )
        self.mass = io.send("dry_mass", forcing.dry_mass)
        self.density = io.send("density", forcing.density[0])
        self.slot = io.send("slot", classes.slot, wp.int32)
        self.status = io.array(self.b)
        self.initial, self.counts, self.dry_r3, self.dry = self.vectors(4)
        self.carrier = self.vectors(3)
        self.sums = io.array((2, self.n), zero=True)
        self.correction = io.array((2, self.n), zero=True)
        if self.n:
            io.launch(
                ledger.pack,
                self.n,
                batch.particles.masses,
                batch.particles.population,
                io.send("box", classes.box, wp.int32),
                self.slot,
                process.dry_lane,
                process.liquid_lane,
                process.dry_density,
                self.initial,
                self.counts,
                self.dry_r3,
                self.dry,
            )

    def vectors(self, count):
        return tuple(self.io.array(self.n) for _ in range(count))

    def check(self):
        values = self.io.read("status", self.status)
        if not np.isfinite(values).all():
            raise RuntimeError("nonfinite CUDA status")
        for value in values[values < 0]:
            raise TrialDomainError(air.ERRORS[value])
        return float(values.max())


class _CudaStep(WarpStep):
    """Reuse the Warp RK tableau with device-side proposals and reductions."""

    device = DEVICE

    def __init__(self, workspace, *args):
        super().__init__(*args)
        self.work = workspace

    def _call(self, kernel, dim, *args):
        if kernel in (air.air, air.check_growth, air.error_norm):
            # A stale success from the previous stage cannot authorize a step.
            self.work.status.fill_(float("nan"))
        self.work.io.launch(kernel, dim, *args)
        self.launches += 1

    def propose(self, time, water):
        w = self.work
        p = self.process
        temp, q, pressure, rh = (w.io.array(w.b) for _ in range(4))
        wet = w.io.array(w.n)
        t_class, p_class, rh_class = w.carrier
        t0, q0 = background(self.forcing, self.segment, time)
        self._call(
            air.air,
            w.b,
            w.offsets,
            w.counts,
            w.dry_r3,
            w.initial,
            self.start.water_kg,
            water,
            w.mass,
            w.density,
            w.io.send("blank T", t0),
            w.io.send("blank q", q0),
            self.start.q,
            p.rd,
            p.rv,
            p.cp,
            temp,
            q,
            pressure,
            rh,
            wet,
            t_class,
            p_class,
            rh_class,
            w.status,
        )
        w.check()
        return TrialState(time, temp, q, pressure, rh, water, wet), (
            t_class,
            p_class,
            rh_class,
        )

    def _probe(self, time, water, evaluations, fixed_h=0.0):
        state, carrier = self.propose(time, water)
        w = self.work
        outputs = w.vectors(10)
        self._call(
            kernels.growth,
            w.n,
            water,
            w.dry,
            state.wet_radius,
            *carrier,
            self.process.kappa,
            float(fixed_h),
            *outputs,
        )
        self._call(
            air.check_growth,
            w.b,
            w.offsets,
            w.counts,
            w.mass,
            *outputs,
            w.status,
        )
        w.check()
        # Updated water is checked above and consumed on device. Only
        # the nine growth fields belong to the diagnostic record.
        evaluations.append(_Probe(state, outputs[:-1], self))
        return outputs[-2:]

    def _stage(self, h, k1, k2, k3, a, b, c):
        w = self.work
        result = w.io.array(w.n)
        self._call(
            stage,
            w.n,
            self.start.water_kg,
            k1,
            k2,
            k3,
            float(h),
            float(a),
            float(b),
            float(c),
            result,
        )
        return result

    def _norm(self, final, water, h, k1, k2, k3, k4):
        w = self.work
        defect = w.io.array(w.n)
        self._call(kernels.defect, w.n, k1, k2, k3, k4, float(h), defect)
        c = self.controls
        self._call(
            air.error_norm,
            w.b,
            w.offsets,
            w.counts,
            w.mass,
            water,
            final.water_kg,
            self.start.q,
            final.q,
            self.start.temperature,
            final.temperature,
            defect,
            self.process.cp,
            c.rtol,
            c.atol_water,
            c.atol_q,
            c.atol_temperature,
            w.status,
        )
        return w.check()


def _run(io, batch, classes, process, forcing, controls, initial, attempts):
    w = _Workspace(io, batch, classes, process, forcing)
    start = replace(
        initial[0],
        water_kg=w.initial,
        q=io.send("initial q", initial[0].q),
        temperature=io.send("initial T", initial[0].temperature),
    )
    steps = []
    for step, candidate, records in api._walk(
        forcing,
        process,
        controls,
        classes,
        start,
        attempts,
        partial(_CudaStep, w),
    ):
        io.launch(
            ledger.accumulate,
            w.b,
            w.offsets,
            w.counts,
            step.start.water_kg,
            candidate.water_kg,
            w.sums,
            w.correction,
        )
        steps.append((step, candidate, records))
    particles = detached(io, batch.particles)
    per_class = w.vectors(3)
    per_box = tuple(io.array(w.b) for _ in range(4))
    io.launch(
        ledger.finish,
        w.b,
        w.offsets,
        w.slot,
        w.initial,
        w.counts,
        steps[-1][1].water_kg,
        process.liquid_lane,
        w.sums,
        w.correction,
        particles.masses,
        *per_class,
        *per_box,
    )
    io.barrier("interval complete")
    return CudaIntervalTrial(
        particles,
        per_box[0],
        per_box[1],
        per_box[2],
        per_box[3],
        per_class[0],
        per_class[1],
        per_class[2],
        io,
        (
            batch._native,
            forcing,
            process,
            controls,
            classes,
            initial,
            attempts,
            steps,
        ),
    )


class _Reader:
    """Decode the recorded stages without re-evaluating any growth rates."""

    def __init__(self, io, classes, initial):
        self.io = io
        self.classes = classes
        self.initial = initial
        self.states: dict[int, TrialState] = {}

    def state(self, source):
        if source.time_s == self.initial.time_s and isinstance(
            source.rh, np.ndarray
        ):
            return self.initial
        key = id(source)
        if key not in self.states:
            values = {
                field: self.io.read(field, value)
                for field, value in vars(source).items()
                if field != "time_s"
            }
            if not all(np.isfinite(array).all() for array in values.values()):
                raise ValueError("nonfinite device state")
            self.states[key] = TrialState(source.time_s, **values)
        return self.states[key]

    def step(self, step):
        return _Step(
            step.classes,
            step.process,
            step.forcing,
            step.controls,
            step.segment,
            self.state(step.start),
        )

    def probe(self, data):
        step = self.step(data.step)
        state = self.state(data.state)
        arrays = [self.io.read("growth", x) for x in data.outputs]
        if not np.isfinite(arrays).all():
            raise ValueError("nonfinite device growth")
        es, diff, cond, aw, kelvin, eq, resistance, raw, rate = arrays
        growth = parcel._WaterGrowth(
            raw, eq, diff, resistance, cond, aw, kelvin
        )
        delta, gross = step.check_donors(state.water_kg)
        saturation = parcel._saturation_pressure(state.temperature)
        saturation[self.classes.box] = es
        return step.record(state, delta, gross, saturation, growth, rate)

    def accepted(self, steps):
        for step, candidate, records in steps:
            state = self.state(candidate)
            # Event histories use the same mass-to-radius conversion on
            # every restart. Preserve the actual CUDA radii in evaluations.
            wet = np.cbrt(
                self.classes.dry_r3 + state.water_kg / parcel.WATER_FACTOR
            )
            if not np.allclose(
                wet, state.wet_radius, rtol=8 * np.finfo(float).eps, atol=0
            ):
                raise ValueError("inconsistent device wet radius")
            host_step = self.step(step)
            host_step.check_donors(state.water_kg)
            yield host_step, replace(state, wet_radius=wet), records


def _summary(attempts):
    """Avoid leaking any tentative device buffers through a failed call."""
    return tuple(replace(a, evaluations=()) for a in attempts)


@dataclass(frozen=True)
class CudaIntervalTrial:
    """Synchronized, provisional CUDA output. Call readback before acceptance.

    The packed class order is cell order then ascending occupied ID. Signed
    heat is in joules, vapor and class gains in kg. The caller may discard
    these buffers at any time. Leave all fields untouched until readback.
    """

    particles: Any
    vapor_kg: Any
    heat_pos_J: Any  # noqa: N815 - SI joules
    heat_neg_J: Any  # noqa: N815 - SI joules
    heat_net_J: Any  # noqa: N815 - SI joules
    class_gain_kg: Any
    class_heat_pos_J: Any  # noqa: N815 - SI joules
    class_heat_neg_J: Any  # noqa: N815 - SI joules
    _io: Any
    _trace: tuple
    device: str = DEVICE

    @property
    def operations(self):
        """Return transfers, launches and explicit barriers."""
        return tuple(self._io.operations)

    @property
    def allocated_bytes(self):
        """Cumulative device array payload including upload."""
        return self._io.allocated

    def _totals(self, classes, steps, end):
        names = (
            "vapor_kg",
            "heat_pos_J",
            "heat_neg_J",
            "heat_net_J",
            "class_gain_kg",
            "class_heat_pos_J",
            "class_heat_neg_J",
        )
        actual = tuple(
            self._io.read(name, getattr(self, name)) for name in names
        )
        expected = api._ledger(classes, steps, end)
        # Net fields are computed from endpoint differences. Cycling
        # through large gross transfers must not inflate their tolerance.
        absolute_gain = np.abs(expected[4])
        mass_scale = classes.totals(absolute_gain)
        scales = (
            mass_scale,
            expected[1],
            -expected[2],
            mass_scale * parcel.LATENT,
            absolute_gain,
            expected[5],
            -expected[6],
        )
        for x, y, scale in zip(actual, expected, scales, strict=True):
            if (
                x.shape != y.shape
                or not np.isfinite(x).all()
                or np.any(np.abs(x - y) > 32 * np.finfo(float).eps * scale)
            ):
                raise ValueError("inconsistent CUDA ledger")
        return actual

    def readback(self) -> api.IntervalTrial:
        """Check transfers, activation and continuation before release."""
        batch, forcing, process, controls, classes, initial, attempts, steps = (
            self._trace
        )
        try:
            with (
                wp.ScopedStream(self._io.stream, sync_exit=True),
                np.errstate(divide="raise", invalid="raise", over="raise"),
            ):
                classes, initial = deepcopy((classes, initial))
                reader = _Reader(self._io, classes, initial[0])
                trace = [
                    replace(
                        a,
                        evaluations=tuple(
                            reader.probe(p) for p in a.evaluations
                        ),
                    )
                    for a in attempts
                ]
                trial = api._integrate(
                    batch,
                    forcing,
                    process,
                    controls,
                    classes,
                    initial,
                    trace,
                    _CudaStep,
                    accepted=reader.accepted(steps),
                    totals=self._totals,
                )
                if self.particles.distribution_kind != 1:
                    raise ValueError("invalid CUDA output representation")
                for field in PARTICLE:
                    observed = self._io.read(
                        field, getattr(self.particles, field)
                    )
                    expected = getattr(trial.particles, field)
                    if (
                        observed.shape != expected.shape
                        or observed.tobytes() != expected.tobytes()
                    ):
                        raise ValueError(f"inconsistent CUDA particle {field}")
                return replace(trial, operations=self.operations)
        except Exception as exc:
            raise api.IntervalFailure(
                str(exc), batch.epoch, _summary(attempts)
            ) from exc


def dispatch(batch, forcing, process, controls, classes, initial):
    """Run entirely on the bound stream, returning no data after a fault."""
    attempts: list[api.Attempt] = []
    io = None
    try:
        with wp.ScopedStream(batch._storage.stream, sync_exit=True):
            io = batch.begin()
            return _run(
                io,
                batch,
                classes,
                process,
                deepcopy(forcing),
                controls,
                initial,
                attempts,
            )
    except Exception as exc:
        if io is None and isinstance(exc, ValueError):
            raise
        raise api.IntervalFailure(
            str(exc), batch._native.epoch, _summary(attempts)
        ) from exc
