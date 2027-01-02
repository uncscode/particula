"""Finite warm collection in a closed, pure-liquid box on NumPy CPU.

The rates are Seifert and Beheng (2001), Eqs. (24)–(29) and Appendix A,
https://doi.org/10.1016/S0169-8095(01)00126-0. Forward Euler, donor bounds
and accumulation are Particula numerical choices. No Eq. (4) pair sampling,
fallout, breakup, phase change or activation enters this calculation.
"""

from fractions import Fraction
from typing import NamedTuple

import numpy as np

from particula.citations._collection import attempt, suppress
from particula.dynamics.sb2001 import CollectionRates, _scalar, collection_rates


class CollectionStep(NamedTuple):
    """Final water [kg] and counts per kg dry air, with step diagnostics.

    Attributes:
        qc: Cloud liquid water.
        nc: Cloud drop count.
        qr: Rainwater.
        nr: Rain drop count.
        substeps: Number of Euler updates.
        donor_limited_steps: Updates shortened by a donor bound.
        largest_substep: Largest actual update interval [s], zero if none.
    """

    qc: float
    nc: float
    qr: float
    nr: float
    substeps: int
    donor_limited_steps: int
    largest_substep: float


def _increments(
    rates: CollectionRates, qc: float, nc: float, nr: float, requested: float
) -> tuple[float, Fraction, Fraction, Fraction]:
    """Limit gross losses to half of each donor and stage one Euler update."""
    conversion, sweep, cloud_self, rain_self = rates
    transfer = conversion.qr + sweep.qr
    # (A.9) is the signed residual. Adding (A.5) restores the combined
    # sink once. New rain from (A.7) cannot fund (A.8) in this update.
    cloud_loss = -(conversion.nc + cloud_self.nc + sweep.nc)
    rain_loss = -rain_self.nr
    h = requested
    for donor, loss in ((qc, transfer), (nc, cloud_loss), (nr, rain_loss)):
        if loss:
            # An infinite binary64 ratio leaves the finite request intact.
            h = min(h, 0.5 * donor / float(loss))
    return (
        h,
        Fraction(float(h * transfer)),
        Fraction(float(h * cloud_loss)),
        Fraction(float(h * (conversion.nr - rain_loss))),
    )


def advance_sb2001_collection(
    *,
    qc: float,
    nc: float,
    qr: float,
    nr: float,
    dry_air_density: float,
    nu: float,
    time_step: float,
    max_substep: float | None = None,
    max_substeps: int = 10_000,
) -> CollectionStep:
    """Advance a fixed box without modifying any inputs.

    Each Euler update uses the initial rates of that substep. Limit each
    gross donor loss to half the available amount to retain positive pairs.
    This ensures donor availability only. Refine max_substep for accuracy.
    Apply the scalar closure's mean-mass and rate checks at every boundary,
    including the endpoint and zero time. See the method table in
    scripts/citation_coverage/sb2001.md for calibration and rounding limits.

    Args:
        qc: Cloud water [kg/kg dry air].
        nc: Cloud number [1/kg dry air].
        qr: Rainwater [kg/kg dry air].
        nr: Rain number [1/kg dry air].
        dry_air_density: Fixed positive dry air density [kg/m³].
        nu: Fixed cloud mass gamma exponent in [0, 3].
        time_step: Finite nonnegative duration [s].
        max_substep: Positive finite ceiling [s], by default the duration.
        max_substeps: Positive integer work limit for this call.

    Returns:
        Final moments and actual step statistics. Empty boxes and zero
        duration take no substeps. Only contributing rates are credited.

    Raises:
        ValueError: Invalid inputs or any state outside the scalar domain.
        FloatingPointError: Arithmetic range error, stalled clock or
            increasing total number after rounding.
        RuntimeError: The substep budget would be exceeded.
    """
    duration = float(_scalar(time_step))
    limit = duration if max_substep is None else float(_scalar(max_substep))
    if max_substep is not None and not limit:
        raise ValueError("max_substep must be positive")
    if type(max_substeps) is not int or max_substeps < 1:
        raise ValueError("max_substeps must be a positive integer")

    qc, nc, qr, nr = (float(_scalar(v)) for v in (qc, nc, qr, nr))
    # Sum binary64 increments exactly within this call. Independently
    # rounding running totals can push threshold rain out of admission.
    cloud, drops, rain, falling = map(Fraction, (qc, nc, qr, nr))
    remaining = Fraction(duration)
    steps = limited = 0
    largest = 0.0
    with attempt() as accept, np.errstate(all="raise"):
        while remaining > 0 and (qc or qr):
            rates = collection_rates(
                qc=qc,
                nc=nc,
                qr=qr,
                nr=nr,
                dry_air_density=dry_air_density,
                nu=nu,
            )
            if steps == max_substeps:
                raise RuntimeError("SB2001 max_substeps exhausted")
            seconds = float(remaining)
            requested = min(seconds, limit)
            h, transfer, loss, gain = _increments(rates, qc, nc, nr, requested)
            if seconds - h == seconds:
                raise FloatingPointError("SB2001 substep cannot advance time")

            cloud -= transfer
            rain += transfer
            drops -= loss
            falling += gain
            previous = nc + nr
            qc, nc, qr, nr = map(float, (cloud, drops, rain, falling))
            if nc + nr > previous:
                raise FloatingPointError("Rounded total number increased")
            steps += 1
            limited += h < requested
            largest = max(largest, h)
            if h == seconds:
                break
            remaining -= Fraction(h)

        # Endpoint validation must not credit newly available processes.
        with suppress():
            collection_rates(
                qc=qc,
                nc=nc,
                qr=qr,
                nr=nr,
                dry_air_density=dry_air_density,
                nu=nu,
            )
        accept()
    return CollectionStep(qc, nc, qr, nr, steps, limited, largest)
