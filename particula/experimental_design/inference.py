"""Bounded Gaussian fits and held-out comparisons of aerosol processes."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, norm, solve_triangular
from scipy.optimize import least_squares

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
        readings = np.empty_like(result.fun)
        residuals = np.empty_like(result.fun)
        offset = 0
        for block in self.blocks:
            end = offset + block.train.size
            rows = slice(offset, end)
            # Rounding occurs in the original channels. Express them in
            # marginal standard deviations so different units are comparable.
            transform = block.training_factor / block.training_sd[:, None]
            jacobian[rows] = transform @ result.jac[rows]
            residuals[rows] = transform @ result.fun[rows]
            readings[rows] = observed.ravel()[block.train] / block.training_sd
            offset = end
        return jacobian, norm(readings) + norm(residuals)

    def score_test(self, residual, white):
        offset, scores = 0, []
        for block in self.blocks:
            end = offset + block.train.size
            score = block.score_test(residual, white[offset:end])
            if score is not None:
                scores.append(score)
            offset = end
        return sum(scores) if scores else None


def _local_covariance(result, rank_jacobian=None, signal_scale=0.0):
    count = result.x.size
    if np.any(result.active_mask) or result.jac.shape[0] < count:
        return None

    # Compare changes on the scales of the solver's two-point steps.
    # A common divisor keeps the scaling from overflowing the Jacobian.
    magnitude = np.abs(result.x)
    scale = np.maximum(1.0, magnitude)
    if rank_jacobian is None:
        rank_jacobian = result.jac
    scaled = rank_jacobian * (scale / scale.max())
    peak = np.max(np.abs(scaled), axis=0)
    if np.any(peak == 0):
        return None

    # Normalize large columns without amplifying differences that are
    # tiny relative to the readings or individual contributions |J_ij x_j|.
    reference = max(
        signal_scale / scale.max(), np.max(peak * (magnitude / scale))
    )
    scaled /= np.maximum(peak, reference)
    singular = np.linalg.svd(scaled, compute_uv=False)
    # Reserve five guard bits beyond the nominal sqrt(eps) error per
    # column for cancellation and first-order truncation in curved models.
    tolerance = 32 * np.sqrt(count * np.finfo(float).eps)
    if singular[-1] <= tolerance * max(1, singular[0]):
        return None

    # Keep the inverse information in the caller's parameter units.
    _, upper = np.linalg.qr(result.jac, mode="reduced")
    covariance = cho_solve((upper, False), np.eye(count))
    if not np.isfinite(covariance).all() or np.any(covariance.diagonal() <= 0):
        return None
    return covariance


def _fit_one(predictor, observed, blocks, starts, bounds, max_nfev):
    measured = np.isfinite(observed.values)

    def residual(parameters):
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

    For p fitted parameters, the covariance check expresses training rows
    in marginal standard deviations, then scales each Jacobian column
    by max(1, abs(parameter)), following the nominal
    two-point difference steps. Columns are normalized relative to their
    peak magnitudes, the readings and local parameter contributions.
    The minimum singular value must exceed 32 * sqrt(p * float64 epsilon)
    times the larger of one and the maximum singular value. Weak but
    identifiable directions can fall below this cutoff. Parameter units,
    curvature, backgrounds and model noise can affect the result.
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
