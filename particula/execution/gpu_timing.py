"""Measure complete CUDA simulations with fresh state for every trial."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from random import Random
from statistics import fmean, median
from time import perf_counter_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from particula.gpu.kernels._coagulation_budget import CoagulationWorkConfig


@dataclass(frozen=True)
class GpuTiming:
    """Wall times in seconds for one validated execution configuration."""

    configuration: str
    samples_s: tuple[float, ...]

    @property
    def minimum_s(self) -> float:
        """Fastest complete trial, used to rank configurations."""
        return min(self.samples_s)

    @property
    def median_s(self) -> float:
        """Median complete trial duration."""
        return median(self.samples_s)

    @property
    def mean_s(self) -> float:
        """Arithmetic mean complete trial duration."""
        return fmean(self.samples_s)


def time_gpu_configurations[T](
    cases: Mapping[str, Callable[[], T]],
    *,
    validate: Callable[[T], None],
    device: str = "cuda:0",
    repetitions: int = 32,
    seed: int = 1828,
) -> tuple[GpuTiming, ...]:
    """Rank equivalent simulations by their minimum synchronized wall time.

    Args:
        cases: Named callbacks. Each must build fresh equivalent initial state,
            run the same physical workload on the selected device, and return
            the desired output. All work in the callback is timed.
        validate: Check each returned output against the scientific reference
            outside the timed region. Raise on failure to abort the comparison.
        device: CUDA device on which every callback enqueues its work.
        repetitions: Positive number of measured trials per configuration.
            One additional complete trial warms each configuration.
        seed: Seed for shuffling the execution order within each round.

    Returns:
        Results ordered fastest first. Ties retain the input mapping order.
    """
    import warp as wp

    if not cases or type(repetitions) is not int or repetitions < 1:
        raise ValueError(
            "provide cases and a positive integer repetition count"
        )
    target = wp.get_device(device)
    if not target.is_cuda:
        raise ValueError("GPU timing requires a CUDA device")
    order = list(cases)
    rng = Random(seed)  # noqa: S311 - shuffle measurement order
    samples: dict[str, list[float]] = {key: [] for key in cases}
    for trial in range(repetitions + 1):
        rng.shuffle(order)
        for name in order:
            wp.synchronize_device(target)
            start = perf_counter_ns()
            value = cases[name]()
            wp.synchronize_device(target)
            elapsed = (perf_counter_ns() - start) * 1e-9
            validate(value)
            del value
            if trial:
                samples[name].append(elapsed)
    return tuple(
        sorted(
            (GpuTiming(key, tuple(times)) for key, times in samples.items()),
            key=lambda result: result.minimum_s,
        )
    )


def _run_prepared(process, aerosol, time_step, steps, device, capture, options):
    with process.prepare(
        aerosol,
        time_step=time_step,
        device=device,
        **options,
    ) as simulation:
        if capture:
            simulation.capture()
        simulation.run(steps)
        return simulation.snapshot()


def tune_condensation_reduction(
    process,
    aerosol,
    *,
    time_step: float,
    steps: int,
    validate,
    device: str = "cuda:0",
    capture: bool = True,
    repetitions: int = 32,
    seed: int = 1828,
    **prepare_options,
) -> tuple[GpuTiming, ...]:
    """Compare serial and chunked summation on a user's prepared simulation.

    Args:
        process: Runnable or ordered sequence including built-in condensation.
        aerosol: Initial host aerosol, uploaded afresh for every run.
        time_step: Fixed outer step in seconds.
        steps: Number of outer steps in the production workload.
        validate: Check each detached final aerosol against a reference.
        device: CUDA device for all trials.
        capture: Include CUDA graph capture and replay when true.
        repetitions: Number of measured runs per mode after warm-up.
        seed: Measurement-order seed, independent of the simulation RNG.
        **prepare_options: Other shared prepare options such as root_seed.

    Returns:
        Timings ranked by minimum complete preparation, advance, snapshot
        and close time. Pass the first configuration as condensation_reduction
        when preparing the production run.
    """
    return time_gpu_configurations(
        {
            mode: partial(
                _run_prepared,
                process,
                aerosol,
                time_step,
                steps,
                device,
                capture,
                dict(condensation_reduction=mode, **prepare_options),
            )
            for mode in ("serial", "chunked")
        },
        validate=validate,
        device=device,
        repetitions=repetitions,
        seed=seed,
    )


@dataclass(frozen=True)
class CoagulationTiming(GpuTiming):
    """A measured pair-lane cap and condensation mode ready for prepare()."""

    coagulation_work_config: "CoagulationWorkConfig"
    condensation_reduction: str

    @property
    def prepare_options(self) -> dict:
        """Return the selected execution settings for a new simulation."""
        return dict(
            coagulation_work_config=self.coagulation_work_config,
            condensation_reduction=self.condensation_reduction,
        )


def tune_coagulation_work(
    process,
    aerosol,
    *,
    time_step: float,
    steps: int,
    validate,
    lane_caps: tuple[int, ...] = (4096, 1024, 16384, 65536),
    coagulation_work_config: "CoagulationWorkConfig | None" = None,
    device: str = "cuda:0",
    capture: bool = True,
    repetitions: int = 32,
    seed: int = 1828,
    **prepare_options,
) -> tuple[CoagulationTiming, ...]:
    """Rank pair-work splits on a fixed coagulation or coupled workload.

    Args:
        process: Built-in coagulation runnable or sequence containing it.
            A sequence containing built-in condensation also tests both of its
            reductions unless a condensation_reduction is supplied.
        aerosol: Initial native aerosol uploaded afresh for each trial.
        time_step: Fixed outer step [s].
        steps: Number of outer steps per trial.
        validate: Check each detached final aerosol against a reference.
        lane_caps: Maximum pair-reduction lanes per box to compare. Caps
            producing identical lane counts at this capacity are tested once.
        coagulation_work_config: Shared admission and memory budgets.
        device: CUDA device for every trial.
        capture: Include graph capture and replay when true.
        repetitions: Number of measured trials per distinct configuration.
        seed: Measurement-order seed. Pass root_seed for simulation randomness.
        **prepare_options: Shared production options passed to prepare().

    Returns:
        Timings ordered by minimum complete elapsed time. Apply the winning
        prepare_options alongside the same timestep, seed and other settings.
    """
    from particula.dynamics import Coagulation, MassCondensation
    from particula.dynamics.ions.coagulation import AtmosphericCoagulation
    from particula.gpu.kernels._coagulation_budget import (
        CoagulationWorkConfig,
        pair_reduction_lanes,
    )
    from particula.runnable import RunnableSequence

    processes = (
        tuple(process._leaf_processes())
        if isinstance(process, RunnableSequence)
        else (process,)
    )
    if not any(
        type(p) in (Coagulation, AtmosphericCoagulation) for p in processes
    ):
        raise ValueError("tuning requires built-in coagulation")
    modes: tuple[str, ...]
    if "condensation_reduction" in prepare_options:
        modes = (prepare_options.pop("condensation_reduction"),)
    elif any(type(p) is MassCondensation for p in processes):
        modes = ("serial", "chunked")
    else:
        modes = ("auto",)
    base = (
        CoagulationWorkConfig()
        if coagulation_work_config is None
        else coagulation_work_config
    )
    if not isinstance(base, CoagulationWorkConfig):
        raise TypeError("expected CoagulationWorkConfig")
    settings = {}
    cases = {}
    seen_lanes = set()
    for cap in lane_caps:
        config = replace(base, max_pair_lanes=cap)
        lanes = pair_reduction_lanes(aerosol.particles.n_particles, cap)
        if lanes in seen_lanes:
            continue
        seen_lanes.add(lanes)
        for mode in modes:
            name = f"max_pair_lanes={cap}, condensation_reduction={mode}"
            settings[name] = (config, mode)
            options = dict(
                prepare_options,
                coagulation_work_config=config,
                condensation_reduction=mode,
            )
            cases[name] = partial(
                _run_prepared,
                process,
                aerosol,
                time_step,
                steps,
                device,
                capture,
                options,
            )
    ranked = time_gpu_configurations(
        cases,
        validate=validate,
        device=device,
        repetitions=repetitions,
        seed=seed,
    )
    return tuple(
        CoagulationTiming(
            r.configuration, r.samples_s, *settings[r.configuration]
        )
        for r in ranked
    )
