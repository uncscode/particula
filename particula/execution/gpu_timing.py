"""Measure complete CUDA simulations with fresh state for every trial."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from random import Random
from statistics import fmean, median
from time import perf_counter_ns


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

    def run(mode):
        with process.prepare(
            aerosol,
            time_step=time_step,
            device=device,
            condensation_reduction=mode,
            **prepare_options,
        ) as simulation:
            if capture:
                simulation.capture()
            simulation.run(steps)
            return simulation.snapshot()

    return time_gpu_configurations(
        {mode: partial(run, mode) for mode in ("serial", "chunked")},
        validate=validate,
        device=device,
        repetitions=repetitions,
        seed=seed,
    )
