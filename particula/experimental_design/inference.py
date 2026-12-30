"""Bounded Gaussian fits and held-out comparisons of aerosol processes."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, qr, solve_triangular
from scipy.optimize import least_squares

from particula.citations._collection import _current, mark, successful, suppress
from particula.experimental_design.signals import Signals


@dataclass(frozen=True)
class CandidateFit:
    """One converged model fit; scores are half squared whitened residuals.

    parameter_covariance is a local linear approximation conditional on the
    specified measurement covariance. It is None for fixed predictions,
    active bounds, a numerically rank-deficient training Jacobian or
    unrepresentable covariance (see fit_observations).
    Predictions and residuals follow the observed schedule, channel order
    and units. Residuals are predicted minus observed and are NaN wherever
    the observation is missing.
    """

    parameters: np.ndarray
    parameter_covariance: np.ndarray | None
    predicted: Signals
    residuals: np.ndarray
    train_score: float
    heldout_score: float | None
    converged_starts: int


class _CovarianceBlock:
    """Factor a joint Gaussian over the observed entries of one block."""

    def __init__(self, cov, present, heldout, offset):
        self.train = np.flatnonzero(present & ~heldout)
        self.test = np.flatnonzero(present & heldout)
        active = np.r_[self.train, self.test]
        selected = cov[np.ix_(active, active)]
        if not np.isfinite(selected).all() or not np.array_equal(
            selected, selected.T
        ):
            raise ValueError("Observed covariance must be finite and symmetric")
        try:
            factor = np.linalg.cholesky(selected)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "Observed covariance must be positive definite"
            ) from exc
        self.train += offset
        self.test += offset
        cut = self.train.size
        self.training_factor = factor[:cut, :cut]
        self.training_sd = np.sqrt(selected.diagonal()[:cut])
        self.cross_factor = factor[cut:, :cut]
        self.heldout_factor = factor[cut:, cut:]

    def whiten(self, residual):
        return solve_triangular(
            self.training_factor, residual.ravel()[self.train], lower=True
        )

    def score_test(self, residual, white):
        if not self.test.size:
            return None
        # Independent test blocks use just the marginal Gaussian loss.
        if _current() is not None and np.any(self.cross_factor):
            mark("design.conditional")
        conditional = residual.ravel()[self.test] - self.cross_factor @ white
        held = solve_triangular(self.heldout_factor, conditional, lower=True)
        return float(held @ held / 2)


class _GaussianBlocks:
    """Keep time-local covariance block diagonal without dense expansion."""

    def __init__(self, observed, covariance, heldout):
        rows, channels = observed.values.shape
        present = np.isfinite(observed.values)
        if heldout is None:
            heldout = np.zeros(present.shape, dtype=bool)
        heldout = np.asarray(heldout)
        if heldout.shape != present.shape or heldout.dtype != bool:
            raise ValueError("heldout must be a boolean time-by-channel mask")
        if not np.any(present & ~heldout):
            raise ValueError(
                "At least one finite training observation is required"
            )
        cov = np.asarray(covariance, dtype=float)
        if cov.shape == (channels, channels):
            cov = np.broadcast_to(cov, (rows, channels, channels))
        if cov.shape == (rows, channels, channels):
            self.blocks = [
                _CovarianceBlock(cov[t], present[t], heldout[t], t * channels)
                for t in range(rows)
                if present[t].any()
            ]
        elif cov.shape == (rows * channels, rows * channels):
            self.blocks = [_CovarianceBlock(cov, present, heldout, 0)]
        else:
            raise ValueError(
                "Expected channel, per-time, or joint row-major covariance"
            )

    def whiten(self, residual):
        return np.concatenate([block.whiten(residual) for block in self.blocks])

    def rank_inputs(self, result, observed):
        """Undo correlation mixing before estimating finite-difference error."""
        jacobian = np.empty_like(result.jac)
        relative_signal = np.empty_like(result.fun)
        step_scale = np.maximum(1.0, np.abs(result.x))
        # Normalize both sides of the rank comparison before multiplying
        # large sensitivities by large parameter scales.
        largest_step = step_scale.max()
        step_scale /= largest_step
        offset = 0
        for block in self.blocks:
            end = offset + block.train.size
            rows = slice(offset, end)
            # Rounding occurs in the original channels. A shared background
            # can cancel during whitening even as differences are amplified.
            factor = block.training_factor
            raw = factor @ result.jac[rows]
            # Discard entries indistinguishable from cancellation in this
            # dot product, especially in correlated blank channels.
            absolute_factor = np.abs(factor)
            error = (block.train.size * np.finfo(float).eps) * (
                absolute_factor @ np.abs(result.jac[rows])
            )
            raw[np.abs(raw) <= error] = 0.0
            # Even a nonzero derivative can lose significant digits when
            # a high-gain channel cancels. Convert its rounding bound to
            # the signal scale used by the sqrt(eps) rank tolerance.
            # Apply the precision margin before tiny relative steps to
            # avoid rounding a representable scale down to zero.
            mixing_scale = np.max(
                (error / np.sqrt(np.finfo(float).eps)) * step_scale, axis=1
            )
            # Use the marginal standard deviation as a floor so a blank
            # or stationary reading cannot normalize its own roundoff.
            # Cancellation in a reconstructed residual does not cancel
            # the rounding error in its whitened finite differences.
            residual_scale = absolute_factor @ np.abs(result.fun[rows])
            measured = np.abs(observed.ravel()[block.train])
            # Add before dividing to preserve subnormal sums. Halve both
            # sides of the comparison only for rows that risk overflow.
            weight = np.where(
                np.maximum(measured, residual_scale) > np.finfo(float).max / 2,
                0.5,
                1.0,
            )
            jacobian[rows] = raw * weight[:, None]
            relative_signal[rows] = np.maximum(
                np.maximum(block.training_sd / largest_step, mixing_scale)
                * weight,
                (measured * weight + residual_scale * weight) / largest_step,
            )
            offset = end
        return jacobian, relative_signal

    def score_test(self, residual, white):
        offset, scores = 0, []
        for block in self.blocks:
            end = offset + block.train.size
            score = block.score_test(residual, white[offset:end])
            if score is not None:
                scores.append(score)
            offset = end
        return sum(scores) if scores else None


def _local_covariance(result, rank_jacobian=None, relative_signal=0.0):
    count = result.x.size
    if np.any(result.active_mask) or result.jac.shape[0] < count:
        return None

    # Compare changes on the scales of the solver's two-point steps.
    magnitude = np.abs(result.x)
    scale = np.maximum(1.0, magnitude)
    if rank_jacobian is None:
        rank_jacobian = result.jac
    if not np.isfinite(rank_jacobian).all():
        return None

    # Keep each reading's rounding scale local to its row. A large signal
    # elsewhere need not limit the resolution of an independent channel.
    scaled = rank_jacobian * (scale / scale.max())
    contribution = np.max(np.abs(scaled) * (magnitude / scale), axis=1)
    reference = np.maximum(relative_signal, contribution)
    scaled /= np.where(reference > 0, reference, 1.0)[:, None]
    # Cap the peak change in each column, then pivot on readings so many
    # copies of one response cannot swamp a single independent contrast.
    scaled /= np.maximum(1.0, np.max(np.abs(scaled), axis=0))
    # QR breaks ties by input position. Orient each row by its first
    # nonzero entry so reversing a reading cannot change the tie-break.
    if scaled.shape[0] > count > 1:
        first = np.argmax(scaled != 0, axis=1)
        scaled[scaled[np.arange(len(scaled)), first] < 0] *= -1
        scaled = scaled[np.lexsort(scaled.T)]
    _, pivots = qr(scaled.T, mode="r", pivoting=True)
    singular = np.linalg.svd(scaled[pivots[:count]], compute_uv=False)
    # Reserve five guard bits beyond the nominal sqrt(eps) error per
    # column for cancellation and first-order truncation in curved models.
    tolerance = 32 * np.sqrt(count * np.finfo(float).eps)
    if singular[-1] <= tolerance * max(1, singular[0]):
        return None

    # Keep the inverse information in the caller's parameter units.
    _, upper = np.linalg.qr(result.jac, mode="reduced")
    if not np.isfinite(upper).all():
        return None
    # Undoing whitening can itself lose precision at extreme channel gains.
    # Check the actual triangular factor at machine precision before solving.
    peaks = np.max(np.abs(upper), axis=0)
    if np.any(peaks == 0) or np.linalg.matrix_rank(upper / peaks) < count:
        return None
    covariance = cho_solve((upper, False), np.eye(count))
    if not np.isfinite(covariance).all() or np.any(covariance.diagonal() <= 0):
        return None
    return covariance


def _fit_one(predictor, observed, blocks, starts, bounds, max_nfev):
    measured = np.isfinite(observed.values)

    def residual(parameters):
        # Trial evaluations may be rejected by the optimizer.
        with suppress():
            values = predictor(parameters).aligned(observed)
        if not np.isfinite(values[measured]).all():
            raise ValueError("A fitted model produced nonfinite predictions")
        return values - observed.values

    def objective(parameters):
        return blocks.whiten(residual(parameters))

    solutions = []
    if starts.shape[1]:
        for start in starts:
            solution = least_squares(
                objective, start, bounds=bounds, max_nfev=max_nfev
            )
            if solution.success:
                solutions.append(solution)
        if not solutions:
            raise RuntimeError("Candidate failed to converge from every start")
        best = min(solutions, key=lambda s: s.cost)
        parameters = best.x
        covariance = _local_covariance(
            best, *blocks.rank_inputs(best, observed.values)
        )
        mark("design.least_squares")
        if covariance is not None:
            mark("design.covariance")
    else:
        parameters, covariance = np.empty(0), None
    values = predictor(parameters).aligned(observed)
    if not np.isfinite(values[measured]).all():
        raise ValueError("A fitted model produced nonfinite predictions")
    delta = values - observed.values
    white = blocks.whiten(delta)
    return CandidateFit(
        parameters,
        covariance,
        Signals(observed.schedule, observed.names, observed.units, values),
        delta,
        float(white @ white / 2),
        blocks.score_test(delta, white),
        len(solutions) if starts.shape[1] else 1,
    )


@successful("design.gaussian")
def fit_observations(
    observed: Signals,
    candidates: Mapping[str, Callable],
    *,
    covariance,
    starts,
    bounds=(-np.inf, np.inf),
    heldout=None,
    max_nfev=500,
):
    """Refit each candidate with shared nuisance bounds, starts and budget.

    Each candidate maps a parameter vector to Signals. Use starts=[[]] for
    fixed predictions. Covariance follows observed.names and is shared across
    models. Supply a channel matrix, a matrix per time, or a full joint matrix
    in row-major time/channel order. Missing readings (NaN) drop out. A
    detection limit is informative censoring; use a censored likelihood or
    calibrate the entire missing-value rule in independent simulated campaigns.
    heldout marks observations scored conditionally on the training residuals
    with the same fixed covariance, without fitting to their values.

    For p fitted parameters, the covariance check scales each training
    Jacobian column by max(1, abs(parameter)), following the nominal
    two-point difference steps. Each row is scaled by the largest of
    the reading's marginal standard deviation, absolute observation plus
    a bound on the residual, largest absolute local parameter contribution,
    and a rounding scale for reversing the whitening.
    Column peaks are capped at one. Pivoted QR on the transpose selects
    p rows for the numerical rank test.

    The minimum singular value must exceed 32 * sqrt(p * float64 epsilon)
    times the larger of one and the maximum singular value. Weak but
    identifiable directions can fall below this cutoff. Parameter units,
    curvature, backgrounds and model noise can affect the result. With
    small assumed errors, numerical slopes at a stationary point can
    make a redundant model appear resolved.
    The whitened triangular factor must also retain full numerical rank
    after column normalization.
    The fit and covariance calculation retain the full measurement covariance.
    """
    starts = np.asarray(starts, dtype=float)
    if (
        not candidates
        or starts.ndim != 2
        or not starts.shape[0]
        or not np.isfinite(starts).all()
    ):
        raise ValueError(
            "Supply named candidates and finite parameter starting vectors"
        )
    blocks = _GaussianBlocks(observed, covariance, heldout)
    return {
        name: _fit_one(fn, observed, blocks, starts, bounds, max_nfev)
        for name, fn in candidates.items()
    }


@successful("design.gap")
def rank_candidates(losses, *, minimum_gap):
    """Return the best candidate or None when its runner-up is too close.

    Use comparable losses evaluated on the same data. Calibrate minimum_gap
    with the entire fitting/search procedure, including the unresolved call.
    Exact ties always remain unresolved.
    """
    if (
        len(losses) < 2
        or not np.isfinite(minimum_gap)
        or minimum_gap < 0
        or not np.isfinite(list(losses.values())).all()
    ):
        raise ValueError(
            "Supply at least two finite losses and a nonnegative finite gap"
        )
    ordered = sorted(losses, key=losses.__getitem__)
    return (
        ordered[0]
        if losses[ordered[1]] - losses[ordered[0]] > minimum_gap
        else None
    )
