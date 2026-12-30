"""Named scalar channels, exposure intervals, and measured signals."""

from dataclasses import dataclass

import numpy as np

from particula.citations._collection import successful
from particula.dynamics.chemistry.observations import ObservationSeries


def _labels(values, label):
    values = tuple(values)
    if not values or any(
        not isinstance(v, str) or not v.strip() for v in values
    ):
        raise ValueError(f"Supply nonempty {label}")
    return values


def _readonly(values):
    array = np.array(values, dtype=float, copy=True)
    array.setflags(write=False)
    return array


def intervals(schedule):
    """Return validated (start, end) pairs in seconds, ordered by end time."""
    windows = np.asarray(schedule, dtype=float)
    if windows.ndim == 1:
        windows = np.column_stack((windows, windows))
    if (
        windows.ndim != 2
        or windows.shape[1] != 2
        or not len(windows)
        or not np.isfinite(windows).all()
        or np.any(windows < 0)
        or np.any(windows[:, 1] < windows[:, 0])
        or np.any(np.diff(windows[:, 1]) <= 0)
    ):
        raise ValueError(
            "Use nonnegative exposure intervals with increasing end times"
        )
    return _readonly(windows)


@dataclass(frozen=True)
class Signals:
    """Expected or measured time-by-channel values in declared physical units.

    A one-dimensional schedule denotes instantaneous readings. Missing observed
    values use NaN. Censoring flags from simulated readings are retained in
    the corresponding simulated experiment result.
    """

    schedule: np.ndarray
    names: tuple[str, ...]
    units: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self):
        """Copy inputs and validate the time and channel coordinates."""
        windows = intervals(self.schedule)
        names = _labels(self.names, "channel names")
        units = _labels(self.units, "channel units")
        if len(names) != len(set(names)) or len(units) != len(names):
            raise ValueError(
                "Use unique channel names with one unit per channel"
            )
        values = _readonly(self.values)
        if values.shape != (len(windows), len(names)) or np.isinf(values).any():
            raise ValueError(
                "Expected one finite value or NaN per interval and channel"
            )
        for field, value in (
            ("schedule", windows),
            ("names", names),
            ("units", units),
            ("values", values),
        ):
            object.__setattr__(self, field, value)

    def aligned(self, reference):
        """Return values in reference order with matching units and times."""
        if set(self.names) != set(reference.names) or not np.array_equal(
            self.schedule, reference.schedule
        ):
            raise ValueError("Observation intervals or channel names differ")
        columns = [self.names.index(name) for name in reference.names]
        if tuple(self.units[i] for i in columns) != reference.units:
            raise ValueError("Channel units differ")
        return self.values[:, columns]

    def likelihood(self, covariance):
        """Build a masked Gaussian likelihood in this object's channel order.

        Supply one channel covariance matrix or one per reading. Cross-time
        systematic errors require explicit nuisance parameters or a joint
        covariance (see fit_observations).
        """
        return ObservationSeries.create(
            self.schedule[:, 1], self.values, covariance
        )

    def chamber_inputs(self, covariance):
        """Bind these measurements to a native chemistry replay by name.

        Pass the returned keywords to ChamberReplay along with physical
        settings. Units must equal those declared by the chamber responses.
        Each channel shares its row's exposure interval. For different dwell
        times within one scan, supply explicit per-channel exposure starts.
        """
        return {
            "times": self.schedule[:, 1],
            "exposure_starts": self.schedule[:, 0],
            "channels": tuple(zip(self.names, self.units, strict=True)),
            "observations": self.likelihood(covariance),
        }

    @classmethod
    def from_measurement(cls, measurement, *, schedule, columns):
        """Import scalar scan columns already selected in the experiment frame.

        schedule supplies model-relative seconds for each recorded scan in
        source row order. Use the imported profile's output units and apply
        its quality policy and time alignment before selecting these rows.
        """
        names = tuple(columns)
        profile = measurement.manifest["profile"]
        declared = {f["name"]: f["output_unit"] for f in profile["fields"]}
        if any(name not in declared for name in names):
            raise ValueError("Choose scalar fields declared by the profile")
        values = measurement.lazy_frame.select(list(names)).collect().to_numpy()
        return cls(schedule, names, tuple(declared[n] for n in names), values)


def covariance_factor(cov, width):
    """Factor a positive semidefinite channel covariance in mixed units."""
    if cov is None:
        return np.zeros((width, width))
    matrix = np.asarray(cov, dtype=float)
    if (
        matrix.shape != (width, width)
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix, matrix.T)
    ):
        raise ValueError(
            "Supply finite symmetric channel covariance in declared order"
        )
    variances = matrix.diagonal()
    if np.any(variances < 0) or np.any(matrix[variances == 0] != 0):
        raise ValueError("Invalid covariance for a zero or negative variance")
    sd = np.sqrt(variances)
    scale = np.where(sd > 0, sd, 1)
    corr = matrix / scale[:, None] / scale[None, :]
    values, vectors = np.linalg.eigh(corr)
    if values.min() < -100 * width * np.finfo(float).eps:
        raise ValueError("Channel covariance must be positive semidefinite")
    return sd[:, None] * vectors * np.sqrt(np.maximum(values, 0))


@dataclass(frozen=True)
class SignalContrast:
    """Linear physical effect and normal interval for known covariance."""

    estimate: float
    standard_error: float
    interval: tuple[float, float]
    unit: str


@successful("design.contrast")
def signal_contrast(observations, weights, covariance, *, confidence=0.95):
    """Estimate a prespecified linear effect across readings in like units.

    For dimensionless weights w, the effect is w.T y and its variance is
    w.T covariance w. Weights have the same shape as observations.values.
    Supply full time-by-channel covariance in flattened row-major order.
    Use the measurement (or estimator) covariance appropriate to these values.
    The normal interval assumes a known covariance and Gaussian contrast.
    """
    from scipy.special import ndtri

    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != observations.values.shape
        or not np.isfinite(weights).all()
        or not np.any(weights)
        or not 0 < confidence < 1
    ):
        raise ValueError(
            "Supply finite nonzero contrast weights and a confidence level"
        )
    units = {
        observations.units[i]
        for i in np.flatnonzero(np.any(weights != 0, axis=0))
    }
    if len(units) != 1:
        raise ValueError(
            "A physical contrast requires compatible channel units"
        )
    idx = np.flatnonzero(weights)
    values = observations.values.ravel()[idx]
    cov = np.asarray(covariance, dtype=float)
    if (
        cov.shape != (weights.size, weights.size)
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "Contrast needs observed values and a full covariance matrix"
        )
    block = cov[np.ix_(idx, idx)]
    factor = covariance_factor(block, idx.size)
    active = weights.ravel()[idx]
    estimate = float(active @ values)
    se = float(np.linalg.norm(active @ factor))
    half = ndtri(0.5 + confidence / 2) * se
    return SignalContrast(
        estimate, se, (estimate - half, estimate + half), units.pop()
    )
