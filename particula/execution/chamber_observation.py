"""Named differentiable measurements of a deterministic seeded chamber."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp
from scipy.linalg import solve_triangular

from particula.execution._condensation_ode_kernels import (
    FloatMatrix,
    FloatTensor,
    FloatVector,
    IntVector,
)


@dataclass(frozen=True)
class ChamberResponse:
    """One external Warp kernel and the channels it predicts.

    Launch dimension is the number of channels. The kernel takes the
    declared fields in order, bound species indices, the response calibration
    vector, and a writable output vector. All real arrays are float64. In the
    state matrix row zero holds gas and subsequent rows hold suspended cohorts.
    The first species columns contain mol/m³ air (already population weighted).
    Geometry columns are suspended volume fraction, number/m³, diameter (m)
    and total suspended mol/m³. Kernels must only write their output vector.
    An explicitly absent species binds to -1 and must be handled by the kernel.
    Calibration bounds are inclusive. Fitting requires differentiable=True and
    an actual Warp adjoint throughout the kernel's parameter-dependent path.
    """

    channels: tuple[tuple[str, str], ...]
    species: tuple[str, ...]
    kernel: Any
    calibration_bounds: tuple[tuple[float, float], ...] = ()
    absent: tuple[str, ...] = ()
    differentiable: bool = True
    fields: tuple[str, ...] = ("state", "geometry")

    def __post_init__(self):
        """Validate the chamber fields expected by the external kernel."""
        if len(set(self.fields)) != len(self.fields) or not set(
            self.fields
        ) <= {"state", "geometry"}:
            raise ValueError(
                "Response fields must be unique state or geometry inputs"
            )
        if self.species and "state" not in self.fields:
            raise ValueError("Named species require the chamber state field")


@dataclass(frozen=True)
class GasPurge:
    """First-order gas-only removal in [start_s, stop_s), in inverse seconds."""

    start_s: float
    stop_s: float
    rate_s: float

    def __post_init__(self):
        """Check the finite physical forcing interval."""
        values = (self.start_s, self.stop_s, self.rate_s)
        if (
            not np.isfinite(values).all()
            or self.start_s < 0
            or self.stop_s <= self.start_s
            or self.rate_s < 0
        ):
            raise ValueError(
                "Expected finite ordered purge times and nonnegative rate"
            )

    def rate_at(self, time):
        """Return the gas loss coefficient after an exact grid boundary."""
        return self.rate_s if self.start_s <= time < self.stop_s else 0.0


def channel_layout(chamber, responses):
    """Return default and external channel names and units."""
    channels = [(gas, "kg/m3") for gas in chamber.measured_gases]
    channels.append(("organic_mass", "kg/m3"))
    channels.extend(
        (f"size_bin_{i}", "1/m3") for i in range(len(chamber.edges_m) + 1)
    )
    for response in responses:
        if not response.channels:
            raise ValueError("A response requires at least one channel")
        channels.extend(response.channels)
    if any(not name or not unit for name, unit in channels):
        raise ValueError("Every channel needs a name and unit")
    if len({name for name, _ in channels}) != len(channels):
        raise ValueError("Duplicate chamber response channel name")
    return tuple(channels)


def bind_species(response, names):
    """Resolve declared species once, including explicit structural zeros."""
    if not set(response.absent) <= set(response.species) or set(
        response.absent
    ) & set(names):
        raise ValueError(
            "Declared absent species must be requested and physically absent"
        )
    unknown = set(response.species) - set(names) - set(response.absent)
    if unknown:
        raise ValueError(f"Unknown response species: {sorted(unknown)}")
    return [names.index(n) if n in names else -1 for n in response.species]


def selected_channels(layout, channels):
    """Resolve requested (name, unit) pairs in measurement covariance order."""
    selected = layout if channels is None else tuple(channels)
    if not selected or len({name for name, _ in selected}) != len(selected):
        raise ValueError("Expected unique observed channels")
    if any(pair not in layout for pair in selected):
        raise ValueError("Unknown measured channel or incompatible units")
    return selected, np.array([layout.index(pair) for pair in selected])


def sample_grid(times, starts, channels, max_step, purge):
    """Build exact boundaries and piecewise-linear exposure weights.

    The returned sparse rows hold (sample, channel, weight) indices. A finite
    exposure uses composite trapezoids over every accepted midpoint step.
    """
    shape = (len(times), channels)
    if starts is None:
        starts = times[:, None]
    starts = np.asarray(starts, dtype=float)
    if starts.shape == times.shape:
        starts = starts[:, None]
    starts = np.broadcast_to(starts, shape)
    if (
        not np.isfinite(starts).all()
        or np.any(starts < 0)
        or np.any(starts > times[:, None])
    ):
        raise ValueError("Invalid exposure start")
    boundaries = {0.0, *times, *starts.flat}
    if purge:
        boundaries.update(
            t for t in (purge.start_s, purge.stop_s) if t < times[-1]
        )
    edges = sorted(boundaries)
    steps = [0.0]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        steps.extend(
            np.linspace(a, b, int(np.ceil((b - a) / max_step)) + 1)[1:]
        )
    grid = np.array(steps)
    samples = [[] for _ in steps]
    for i, j in np.ndindex(shape):
        lo, hi = np.searchsorted(grid, [starts[i, j], times[i]])
        if lo == hi:
            samples[hi].append((i, j, 1.0))
            continue
        widths = np.diff(grid[lo : hi + 1]) / (2 * (times[i] - starts[i, j]))
        weights = np.r_[0, widths] + np.r_[widths, 0]
        for k, weight in enumerate(weights, lo):
            samples[k].append((i, j, weight))
    return grid, samples


def whitening(series, channels):
    """Pad inverse Cholesky rows with zeros for absent observations."""
    if series.values.shape[1] != channels:
        raise ValueError(
            "Measured channel count differs from requested channels"
        )
    factors = np.zeros((series.times.size, channels, channels))
    constant = 0.0
    for t, (idx, lower) in enumerate(
        zip(series.indices, series.factors, strict=True)
    ):
        if idx.size:
            factors[t][np.ix_(idx, idx)] = solve_triangular(
                lower, np.eye(idx.size), lower=True
            )
            constant += np.log(
                lower.diagonal()
            ).sum() + 0.5 * idx.size * np.log(2 * np.pi)
    return factors, constant


@wp.kernel
def copy_channel(source: FloatVector, offset: int, out: FloatVector):
    """Write response channels into their contiguous segment."""
    i = wp.tid()
    out[offset + i] = source[i]  # type: ignore[operator]


@wp.kernel
def exposure_add(
    signal: FloatVector,
    samples: IntVector,
    channels: IntVector,
    source_indices: IntVector,
    weights: FloatVector,
    prediction: FloatMatrix,
):
    """Accumulate trapezoidal contributions in the measured channel order."""
    i = wp.tid()
    wp.atomic_add(
        prediction,
        samples[i],
        channels[i],
        weights[i] * signal[source_indices[i]],
    )


@wp.kernel
def whiten_residual(
    prediction: FloatMatrix,
    observed: FloatMatrix,
    whiten: FloatTensor,
    output: FloatMatrix,
):
    """Apply masked inverse Cholesky factors to predicted residuals."""
    t, i = wp.tid()  # type: ignore[misc]
    residual = wp.float64(0)
    for j in range(prediction.shape[1]):
        residual += whiten[t, i, j] * (prediction[t, j] - observed[t, j])
    output[t, i] = residual


@wp.kernel
def gaussian_loss(residual: FloatMatrix, loss: FloatVector):
    """Accumulate squared whitened residuals on device."""
    t, i = wp.tid()  # type: ignore[misc]
    value = residual[t, i]
    wp.atomic_add(loss, 0, wp.float64(0.5) * value * value)


@wp.kernel
def extract_values(source: FloatVector, offset: int, result: FloatVector):
    """Read this response’s contiguous calibration parameters."""
    i = wp.tid()
    result[i] = source[offset + i]  # type: ignore[operator]
