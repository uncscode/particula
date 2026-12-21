"""Optimized native NumPy CPU kernels for Brownian and charged coagulation.

Implements algebraically equivalent fast paths for
``algorithm_mode="optimized"`` while preserving exact reference fallbacks
outside the qualified finite normal range. All public ``"reference"``
implementations remain intact in their owning modules for equation-by-equation
scientific auditing and A/B verification.
"""

from typing import Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import current_witness
from particula.gas.properties.dynamic_viscosity import _unobserved_viscosity
from particula.gas.properties.mean_free_path import _unobserved_path
from particula.particles import (
    get_cunningham_slip_correction,
    get_knudsen_number,
)
from particula.particles.properties.friction_factor_module import (
    _unobserved_friction,
)
from particula.util.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRIC_PERMITTIVITY,
    ELEMENTARY_CHARGE_VALUE,
)

COAGULATION_ALGORITHM_MODES = ("optimized", "reference")

MODEL_HARD_SPHERE = 0
MODEL_DYACHKOV_2007 = 1
MODEL_GATTI_2008 = 2
MODEL_GOPALAKRISHNAN_2012 = 3
MODEL_CHAHL_2019 = 4

DEFAULT_TILE_SIZE = 256

# Qualified physical/numerical domain for algebraic transport reuse on native
# NumPy CPU. Inputs outside these bounds automatically delegate to the
# reference implementation so extreme or unphysical regimes stay exact to
# textbook formulas without silent precision loss.
_RADIUS_MIN = 1.0e-11  # m (sub-molecular cluster)
_RADIUS_MAX = 1.0  # m (macroscopic droplet/particle)
_MASS_MIN = 1.0e-27  # kg (~1 atomic mass unit)
_MASS_MAX = 1.0e6  # kg
_CHARGE_MAX = 1.0e9  # elementary charges
_TEMP_MIN = 50.0  # K (cryogenic gas)
_TEMP_MAX = 1.0e5  # K (thermal plasma)
_PRESS_MIN = 1.0e-2  # Pa (high-vacuum dusty plasma, ~75 uTorr)
_PRESS_MAX = 1.0e9  # Pa (10,000 bar)
_KN_OVERFLOW_GUARD = 1.0e12  # active diffusive Knudsen number ceiling

_PI = float(np.pi)
_FOUR_PI = 4.0 * _PI
_SQRT_PI = float(np.sqrt(_PI))
_SQRT_2PI = float(np.sqrt(2.0 * _PI))
_SQRT_8PI = float(np.sqrt(8.0 * _PI))

# Gopalakrishnan & Hogan (2012) eq. (5) hard-sphere fit constants.
_HS_C0 = 25.836
_HS_C1 = 11.211
_HS_C2 = 3.502
_HS_C3 = 7.211
_HS_SQRT8PI_C1 = _SQRT_8PI * _HS_C1

# Gatti & Kortshagen (2008) constants.
_GATTI_FACTOR = 1.22
_GATTI_FACTOR_CUBED = 1.22**3
_GATTI_ZERO_COEFF = _SQRT_PI * 1.22 * 1.0e-16 / 2.0
# Allow four ulps at unity in (1 + x) exp(-x). After scaling by 4*pi*Kn,
# that uncertainty must stay below 1e-11 of the complete H / Kn result.
_GATTI_ROUNDOFF_SCALE = 4.0 * np.finfo(np.float64).eps * _FOUR_PI / 1.0e-11

# Gopalakrishnan & Hogan (2012) Coulomb transition constants.
_GOPAL_PHI_THRESHOLD = 0.5
_GOPAL_MIN_THRESHOLD = 2.5
_GOPAL_COEFF = 1.598
_GOPAL_EXP = 1.1709
_GOPAL_CUTOFF_GUARD = 1.0e-12

# Chahl & Gopalakrishnan (2019) GEV correction constants.
_CHAHL_C0 = 2.5
_CHAHL_PHI_MIN = 1.0e-12
# Fall back when the GEV exponent -1/c3 can amplify a rounding error
# in the base by more than half the available float64 precision.
_CHAHL_C3_EPS = np.sqrt(np.finfo(np.float64).eps)

# Coulomb potential and repulsion cutoff constants.
_KINETIC_ENHANCE_MIN = 1.0e-80
_PHI_LOWER_LIMIT = -200.0
# Near neutrality, 1 - exp(-phi) loses O(eps / abs(phi)) relative precision.
# Keep that reference arithmetic before the loss approaches 1e-11.
_PHI_CANCELLATION_GUARD = 1.0e-4
_PHI_REPULSION_CUTOFF = float(np.log(_KINETIC_ENHANCE_MIN))
_COULOMB_NUM_SCALE = -(ELEMENTARY_CHARGE_VALUE**2)
_COULOMB_DEN_SCALE = 4.0 * _PI * ELECTRIC_PERMITTIVITY


def validate_algorithm_mode(algorithm_mode: object) -> str:
    """Validate the coagulation CPU/GPU algorithm mode selector.

    Args:
        algorithm_mode: Requested implementation mode.

    Returns:
        Validated mode string (``"optimized"`` or ``"reference"``).

    Raises:
        ValueError: If ``algorithm_mode`` is not ``"optimized"`` or
            ``"reference"``.
    """
    if (
        not isinstance(algorithm_mode, str)
        or algorithm_mode not in COAGULATION_ALGORITHM_MODES
    ):
        raise ValueError("algorithm_mode must be 'optimized' or 'reference'")
    return algorithm_mode


def _hard_sphere_over_kn(
    kn: NDArray[np.float64],
) -> Optional[NDArray[np.float64]]:
    """Evaluate ``H_hs(Kn_D) / Kn_D`` using Horner's method.

    Returns ``None`` if ``Kn_D`` exceeds the quartic overflow guard or
    produces non-finite values so callers fall back to reference.
    """
    if np.any((kn < 0.0) | (kn > _KN_OVERFLOW_GUARD) | ~np.isfinite(kn)):
        return None
    numerator = kn * (_FOUR_PI + kn * (_HS_C0 + _HS_SQRT8PI_C1 * kn))
    denominator = 1.0 + kn * (_HS_C2 + kn * (_HS_C3 + _HS_C1 * kn))
    result = numerator / denominator
    if not np.all(np.isfinite(result)):
        return None
    return result


def _dimensionless_over_kn_zero_phi(
    model: int,
    kn: NDArray[np.float64],
) -> Optional[NDArray[np.float64]]:
    """Evaluate exact ``H_model(Kn_D, phi=0) / Kn_D`` for models 0 through 4.

    Models 0 (hard sphere), 3 (Gopalakrishnan 2012), and 4 (Chahl 2019)
    reduce identically to the hard-sphere fit at ``phi == 0``. Model 1
    (Dyachkov 2007) uses its exact ``phi -> 0+`` analytic limit
    ``4*pi*Kn_D / (sqrt(2*pi)*Kn_D + 1/(1 + Kn_D))``. Model 2 (Gatti 2008)
    delegates to the reference when its ``1e-16`` clamp affects the decay.
    """
    if model == MODEL_GOPALAKRISHNAN_2012 and (witness := current_witness()):
        witness.charged_neutral()
    if model in (
        MODEL_HARD_SPHERE,
        MODEL_GOPALAKRISHNAN_2012,
        MODEL_CHAHL_2019,
    ):
        return _hard_sphere_over_kn(kn)
    if np.any((kn <= 0.0) | (kn > _KN_OVERFLOW_GUARD) | ~np.isfinite(kn)):
        return None
    if model == MODEL_DYACHKOV_2007:
        result = (_FOUR_PI * kn) / (_SQRT_2PI * kn + 1.0 / (1.0 + kn))
        return result if np.all(np.isfinite(result)) else None
    if model == MODEL_GATTI_2008:
        x = _GATTI_ZERO_COEFF / kn
        # At the reference clamp, phi / (1 - exp(-phi)) can round to
        # ~0.901 rather than unity. Limit the resulting exponent error
        # to ~1e-12; smaller Kn requires the reference continuum factor.
        if np.any(x > 1.0e-11):
            return None
        decay = np.exp(-x)
        result = _FOUR_PI * kn * (1.0 - (1.0 + x) * decay) + _SQRT_8PI * decay
        return result if np.all(np.isfinite(result)) else None
    return None


def _dyachkov_attractive_over_kn(
    kn: NDArray[np.float64],
    phi: NDArray[np.float64],
    kinetic: NDArray[np.float64],
    continuum: NDArray[np.float64],
    neg_expm1: NDArray[np.float64],
) -> Optional[NDArray[np.float64]]:
    """Evaluate Dyachkov (2007) ``H / Kn_D`` for attractive pairs."""
    p = phi
    kin = kinetic
    cont = continuum
    t4 = neg_expm1
    small = p < 1.0e-16
    if np.any(small):
        p = np.maximum(p, 1.0e-16)
        kin = np.where(small, 1.0 + p, kin)
        t4 = np.where(small, -np.expm1(-p), t4)
        cont = np.where(small, p / t4, cont)
    ratio = kn * (kin / cont)
    adj = 1.0 + ratio
    p_over_adj = p / adj
    t3 = -np.expm1(-p_over_adj)
    # t3 can round to one while kn * kin still amplifies the decay.
    exp_decay = np.exp(-p_over_adj)
    t1 = _SQRT_2PI * kn * kin * exp_decay
    two_plus_r = 2.0 + ratio
    t2 = 1.0 + two_plus_r * ratio * (-np.expm1(-p_over_adj / two_plus_r))
    result = (_FOUR_PI * kn) / (t1 / t2 + t3 / t4)
    return result if np.all(np.isfinite(result)) else None


def _gatti_attractive_over_kn(
    kn: NDArray[np.float64],
    phi: NDArray[np.float64],
    kinetic: NDArray[np.float64],
    continuum: NDArray[np.float64],
) -> Optional[NDArray[np.float64]]:
    """Evaluate Gatti (2008) ``H / Kn_D`` for non-negative pairs."""
    p = phi
    kin = kinetic
    cont = continuum
    small = p < 1.0e-16
    if np.any(small):
        p = np.maximum(p, 1.0e-16)
        kin = np.where(small, 1.0 + p, kin)
        cont = np.where(small, p / (-np.expm1(-p)), cont)
    x = (_SQRT_PI * _GATTI_FACTOR * cont * p) / (2.0 * kin * kn)
    decay = np.exp(-np.minimum(x, 709.0))
    t1 = _FOUR_PI * kn * (1.0 - (1.0 + x) * decay)
    t2 = (
        _SQRT_8PI
        * (
            1.0
            + (2.0 * _SQRT_PI * _GATTI_FACTOR_CUBED * cont * (p * p * p))
            / (9.0 * (kin * kin) * kn)
        )
        * decay
    )
    result = t1 + t2
    if np.any(result <= _GATTI_ROUNDOFF_SCALE * kn):
        return None
    return result if np.all(np.isfinite(result)) else None


def _gopalakrishnan_attractive_over_kn(
    kn: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> Optional[NDArray[np.float64]]:
    """Evaluate Gopalakrishnan (2012) ``H / Kn_D`` for ``phi >= 0``.

    Returns ``None`` if any pair lies within fp64 rounding distance of the
    discontinuous ``phi = 0.5`` or ``min_fxn = 2.5`` branch boundaries so
    callers fall back to exact reference regime decisions.
    """
    if np.any(np.abs(phi - _GOPAL_PHI_THRESHOLD) <= _GOPAL_CUTOFF_GUARD):
        return None
    high_phi = phi > _GOPAL_PHI_THRESHOLD
    if not np.any(high_phi):
        if witness := current_witness():
            witness.charged_terms(fit=True, correction=False)
        return _hard_sphere_over_kn(kn)
    out = np.empty_like(kn)
    idx_phi = np.flatnonzero(high_phi)
    k_sub = kn.ravel()[idx_phi]
    p_sub = phi.ravel()[idx_phi]
    min_fxn = np.maximum(np.minimum(k_sub, 1.5 * k_sub / p_sub), 1.0e-16)
    if np.any(np.abs(min_fxn - _GOPAL_MIN_THRESHOLD) <= _GOPAL_CUTOFF_GUARD):
        return None
    use_gopal = min_fxn < _GOPAL_MIN_THRESHOLD
    if not np.any(use_gopal):
        if witness := current_witness():
            witness.charged_terms(fit=True, correction=False)
        return _hard_sphere_over_kn(kn)
    mask_flat = np.zeros(kn.size, dtype=bool)
    mask_flat[idx_phi[use_gopal]] = True
    mask = mask_flat.reshape(kn.shape)
    mf = min_fxn[use_gopal]
    out[mask] = (_FOUR_PI * k_sub[use_gopal]) / (
        1.0 + _GOPAL_COEFF * (mf**_GOPAL_EXP)
    )
    if not np.all(mask):
        hs = _hard_sphere_over_kn(kn[~mask])
        if hs is None:
            return None
        out[~mask] = hs
    if witness := current_witness():
        # Mixed blocks overwrite the fit at kinetic cutoffs (Kn_D = 0).
        witness.charged_terms(
            fit=mf.size < np.count_nonzero(kn), correction=True
        )
    return out if np.all(np.isfinite(out)) else None


def _chahl_attractive_over_kn(
    kn: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> Optional[NDArray[np.float64]]:
    """Evaluate Chahl (2019) ``H / Kn_D`` for attractive pairs (``phi > 0``)."""
    hs = _hard_sphere_over_kn(kn)
    if hs is None:
        return None
    if np.any(kn <= 0.0):
        return None
    p = np.maximum(phi, _CHAHL_PHI_MIN)
    c1 = 4.528 * np.exp(-1.088 * p) + 0.7091 * np.log(1.0 + 1.527 * p)
    c2 = 11.36 * (p**0.272) - 10.33
    c3 = -0.003533 * p + 0.05971
    if np.any(np.abs(c3) < _CHAHL_C3_EPS):
        return None
    base = 1.0 + c3 * (np.log(kn) - c1) / _CHAHL_C0
    if np.any(base <= 0.0):
        return None
    inv_c3 = -1.0 / c3
    pw = base**inv_c3
    mu = (c2 / _CHAHL_C0) * (pw / base) * np.exp(-pw)
    if not np.all(np.isfinite(mu)):
        return None
    result = hs * np.exp(np.clip(mu, -709.0, 709.0))
    return result if np.all(np.isfinite(result)) else None


def _eval_charged_entries(  # noqa: C901
    model: int,
    sum_r: NDArray[np.float64],
    v_th: NDArray[np.float64],
    kn0: NDArray[np.float64],
    charge_product: NDArray[np.float64],
    temperature: float,
) -> Optional[NDArray[np.float64]]:
    """Evaluate dimensional charged rates for entries with ``q_i * q_j != 0``.

    Keeps Coulomb limit and Knudsen arithmetic contiguous for SIMD execution
    while guarding ``exp(phi)`` against overflow for arbitrarily large
    attractive ``phi > 709`` and short-circuiting strongly repulsive blocks.
    """
    # Match get_coulomb_enhancement_ratio's operation order: even a one-ulp
    # change in phi can shift the Chahl GEV coefficient near its zero.
    denominator = _COULOMB_DEN_SCALE * sum_r * BOLTZMANN_CONSTANT * temperature
    phi = np.maximum(
        (charge_product * _COULOMB_NUM_SCALE) / denominator, _PHI_LOWER_LIMIT
    )
    # Exact zero-charge products already use the separate neutral limit.
    if np.any(np.abs(phi) < _PHI_CANCELLATION_GUARD):
        return None
    pos = phi >= 0.0
    if not np.any(pos):
        return _eval_repulsive_entries(model, sum_r, v_th, kn0, phi)

    all_pos = bool(np.all(pos))
    if all_pos:
        return _eval_attractive_entries(model, sum_r, v_th, kn0, phi)

    # Mixed-sign charged entries: evaluate kinetic/continuum/kn contiguously
    # (SIMD-friendly, zero gather/scatter) and restrict model-specific
    # transcendentals to attractive entries only.
    kinetic = np.where(pos, 1.0 + phi, np.exp(np.minimum(phi, 0.0)))
    neg_expm1 = -np.expm1(-phi)
    continuum = np.divide(
        phi, neg_expm1, out=np.ones_like(phi), where=neg_expm1 != 0.0
    )
    valid_kin = kinetic >= _KINETIC_ENHANCE_MIN
    all_valid = bool(np.all(valid_kin))
    if all_valid:
        kn = kn0 * (continuum / kinetic)
    else:
        kn = np.where(valid_kin, kn0 * (continuum / kinetic), 0.0)

    if model == MODEL_HARD_SPHERE:
        dim_over_kn = _hard_sphere_over_kn(kn)
    elif model == MODEL_DYACHKOV_2007:
        dim_over_kn = _dyachkov_mixed_over_kn(
            kn, phi, kinetic, continuum, neg_expm1, pos, valid_kin
        )
    elif model == MODEL_GATTI_2008:
        dim_over_kn = _gatti_mixed_over_kn(kn, phi, kinetic, continuum, pos)
    elif model == MODEL_GOPALAKRISHNAN_2012:
        dim_over_kn = _gopalakrishnan_attractive_over_kn(kn, phi)
    elif model == MODEL_CHAHL_2019:
        dim_over_kn = _chahl_mixed_over_kn(kn, phi, pos)
    else:
        return None
    if dim_over_kn is None:
        return None
    result = dim_over_kn * (sum_r * sum_r) * v_th * kinetic
    if not all_valid:
        if model == MODEL_GOPALAKRISHNAN_2012 and (
            witness := current_witness()
        ):
            witness.charged_cutoff(kinetic=True)
        result = np.where(valid_kin, result, 0.0)
    return result if np.all(np.isfinite(result)) else None


def _dyachkov_mixed_over_kn(
    kn: NDArray[np.float64],
    phi: NDArray[np.float64],
    kinetic: NDArray[np.float64],
    continuum: NDArray[np.float64],
    neg_expm1: NDArray[np.float64],
    pos: NDArray[np.bool_],
    valid_kin: NDArray[np.bool_],
) -> Optional[NDArray[np.float64]]:
    """Evaluate Dyachkov (2007) ``H / Kn_D`` on mixed-sign charged arrays."""
    if np.any((kn < 0.0) | (kn > _KN_OVERFLOW_GUARD) | ~np.isfinite(kn)):
        return None
    safe_kn = np.where(valid_kin, kn, 1.0)
    out = (_FOUR_PI * safe_kn) / (_SQRT_2PI * safe_kn + 1.0 / (1.0 + safe_kn))
    if not np.all(valid_kin):
        out = np.where(valid_kin, out, 0.0)
    att = _dyachkov_attractive_over_kn(
        kn[pos], phi[pos], kinetic[pos], continuum[pos], neg_expm1[pos]
    )
    if att is None:
        return None
    out[pos] = att
    return out


def _gatti_mixed_over_kn(
    kn: NDArray[np.float64],
    phi: NDArray[np.float64],
    kinetic: NDArray[np.float64],
    continuum: NDArray[np.float64],
    pos: NDArray[np.bool_],
) -> Optional[NDArray[np.float64]]:
    """Evaluate Gatti (2008) ``H / Kn_D`` on mixed-sign charged arrays."""
    out = _hard_sphere_over_kn(kn)
    if out is None:
        return None
    att = _gatti_attractive_over_kn(
        kn[pos], phi[pos], kinetic[pos], continuum[pos]
    )
    if att is None:
        return None
    out[pos] = att
    return out


def _chahl_mixed_over_kn(
    kn: NDArray[np.float64],
    phi: NDArray[np.float64],
    pos: NDArray[np.bool_],
) -> Optional[NDArray[np.float64]]:
    """Evaluate Chahl (2019) ``H / Kn_D`` on mixed-sign charged arrays."""
    out = _hard_sphere_over_kn(kn)
    if out is None:
        return None
    p = np.maximum(phi[pos], _CHAHL_PHI_MIN)
    k = kn[pos]
    if np.any(k <= 0.0):
        return None
    c1 = 4.528 * np.exp(-1.088 * p) + 0.7091 * np.log(1.0 + 1.527 * p)
    c2 = 11.36 * (p**0.272) - 10.33
    c3 = -0.003533 * p + 0.05971
    if np.any(np.abs(c3) < _CHAHL_C3_EPS):
        return None
    base = 1.0 + c3 * (np.log(k) - c1) / _CHAHL_C0
    if np.any(base <= 0.0):
        return None
    inv_c3 = -1.0 / c3
    pw = base**inv_c3
    mu = (c2 / _CHAHL_C0) * (pw / base) * np.exp(-pw)
    if not np.all(np.isfinite(mu)):
        return None
    out[pos] *= np.exp(np.clip(mu, -709.0, 709.0))
    return out if np.all(np.isfinite(out)) else None


def _eval_attractive_entries(
    model: int,
    sum_r: NDArray[np.float64],
    v_th: NDArray[np.float64],
    kn0: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> Optional[NDArray[np.float64]]:
    """Evaluate dimensional rates for attractive charged entries."""
    kinetic = 1.0 + phi
    neg_expm1 = -np.expm1(-phi)
    continuum = np.divide(
        phi, neg_expm1, out=np.ones_like(phi), where=neg_expm1 != 0.0
    )
    kn = kn0 * (continuum / kinetic)
    if np.any((kn <= 0.0) | (kn > _KN_OVERFLOW_GUARD) | ~np.isfinite(kn)):
        return None
    if model == MODEL_HARD_SPHERE:
        dim_over_kn = _hard_sphere_over_kn(kn)
    elif model == MODEL_DYACHKOV_2007:
        dim_over_kn = _dyachkov_attractive_over_kn(
            kn, phi, kinetic, continuum, neg_expm1
        )
    elif model == MODEL_GATTI_2008:
        dim_over_kn = _gatti_attractive_over_kn(kn, phi, kinetic, continuum)
    elif model == MODEL_GOPALAKRISHNAN_2012:
        dim_over_kn = _gopalakrishnan_attractive_over_kn(kn, phi)
    elif model == MODEL_CHAHL_2019:
        dim_over_kn = _chahl_attractive_over_kn(kn, phi)
    else:
        return None
    if dim_over_kn is None:
        return None
    result = dim_over_kn * (sum_r * sum_r) * v_th * kinetic
    return result if np.all(np.isfinite(result)) else None


def _eval_repulsive_entries(  # noqa: C901
    model: int,
    sum_r: NDArray[np.float64],
    v_th: NDArray[np.float64],
    kn0: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> Optional[NDArray[np.float64]]:
    """Evaluate dimensional rates for repulsive charged entries (``phi < 0``).

    All five charged models avoid model-specific transcendentals for
    ``phi < 0``: models 0, 2, 3, and 4 evaluate the hard-sphere fit, and
    model 1 (Dyachkov) evaluates its exact ``phi <= 0`` analytic limit.
    """
    above_cutoff = phi >= _PHI_REPULSION_CUTOFF
    witness = current_witness() if model == MODEL_GOPALAKRISHNAN_2012 else None
    if not np.any(above_cutoff):
        if witness is not None:
            witness.charged_cutoff()
        return np.zeros(sum_r.shape, dtype=np.float64)

    if bool(np.all(above_cutoff)):
        kinetic = np.exp(phi)
        valid = kinetic >= _KINETIC_ENHANCE_MIN
        if not np.any(valid):
            if witness is not None:
                witness.charged_cutoff(kinetic=True)
            return np.zeros(sum_r.shape, dtype=np.float64)
        expm1_phi = np.where(phi <= -1.0, kinetic - 1.0, np.expm1(phi))
        kn = kn0 * (phi / expm1_phi)
        if not np.all(valid):
            if witness is not None:
                witness.charged_cutoff(kinetic=True)
            kn = np.where(valid, kn, 0.0)
        dim_over_kn = _repulsive_dim_over_kn(model, kn, valid)
        if dim_over_kn is None:
            return None
        result = dim_over_kn * (sum_r * sum_r) * v_th * kinetic
        if not np.all(valid):
            result = np.where(valid, result, 0.0)
        return result if np.all(np.isfinite(result)) else None

    if witness is not None:
        witness.charged_cutoff()
    out = np.zeros(sum_r.shape, dtype=np.float64)
    p = phi[above_cutoff]
    kinetic = np.exp(p)
    valid = kinetic >= _KINETIC_ENHANCE_MIN
    if not np.any(valid):
        if witness is not None:
            witness.charged_cutoff(kinetic=True)
        return out
    expm1_phi = np.where(p <= -1.0, kinetic - 1.0, np.expm1(p))
    kn = kn0[above_cutoff] * (p / expm1_phi)
    if not np.all(valid):
        kn = np.where(valid, kn, 0.0)
    dim_over_kn = _repulsive_dim_over_kn(model, kn, valid)
    if dim_over_kn is None:
        return None
    sr = sum_r[above_cutoff]
    res = dim_over_kn * (sr * sr) * v_th[above_cutoff] * kinetic
    if not np.all(valid):
        res = np.where(valid, res, 0.0)
    if not np.all(np.isfinite(res)):
        return None
    out[above_cutoff] = res
    return out


def _repulsive_dim_over_kn(
    model: int,
    kn: NDArray[np.float64],
    valid: NDArray[np.bool_],
) -> Optional[NDArray[np.float64]]:
    """Evaluate ``H / Kn_D`` for repulsive (``phi < 0``) entries."""
    if model == MODEL_GOPALAKRISHNAN_2012 and (witness := current_witness()):
        witness.charged_terms(fit=True, correction=False)
    if model in (
        MODEL_HARD_SPHERE,
        MODEL_GATTI_2008,
        MODEL_GOPALAKRISHNAN_2012,
        MODEL_CHAHL_2019,
    ):
        return _hard_sphere_over_kn(kn)
    if model == MODEL_DYACHKOV_2007:
        if np.any((kn < 0.0) | (kn > _KN_OVERFLOW_GUARD) | ~np.isfinite(kn)):
            return None
        safe_kn = np.where(valid, kn, 1.0)
        result = (_FOUR_PI * safe_kn) / (
            _SQRT_2PI * safe_kn + 1.0 / (1.0 + safe_kn)
        )
        if not np.all(valid):
            result = np.where(valid, result, 0.0)
        return result if np.all(np.isfinite(result)) else None
    return None


def _eval_charged_block(
    model: int,
    r_i: NDArray[np.float64],
    r_j: NDArray[np.float64],
    d_i: NDArray[np.float64],
    d_j: NDArray[np.float64],
    u_i: NDArray[np.float64],
    u_j: NDArray[np.float64],
    q_i: NDArray[np.float64],
    q_j: NDArray[np.float64],
    temperature: float,
    nz_i: NDArray[np.intp],
    nz_j: NDArray[np.intp],
) -> Optional[NDArray[np.float64]]:
    """Evaluate one 2D tile reusing transport and zero-charge limits."""
    sum_r = r_i + r_j
    sum_d = d_i + d_j
    v_th = np.sqrt(u_i + u_j)
    kn0 = sum_d / (sum_r * v_th)

    if nz_i.size == 0 or nz_j.size == 0:
        dim_over_kn = _dimensionless_over_kn_zero_phi(model, kn0)
        if dim_over_kn is None:
            return None
        out = dim_over_kn * (sum_r * sum_r) * v_th
        return out if np.all(np.isfinite(out)) else None

    if nz_i.size == r_i.shape[0] and nz_j.size == r_j.shape[1]:
        return _eval_charged_entries(
            model, sum_r, v_th, kn0, q_i * q_j, temperature
        )

    # Mixed block: fast contiguous neutral evaluation + subgrid overwrite for
    # the (nz_i, nz_j) charged Cartesian product.
    dim_over_kn = _dimensionless_over_kn_zero_phi(model, kn0)
    if dim_over_kn is None:
        return None
    out = dim_over_kn * (sum_r * sum_r) * v_th
    if not np.all(np.isfinite(out)):
        return None

    ix = np.ix_(nz_i, nz_j)
    charged_vals = _eval_charged_entries(
        model,
        sum_r[ix],
        v_th[ix],
        kn0[ix],
        q_i[nz_i] * q_j[:, nz_j],
        temperature,
    )
    if charged_vals is None:
        return None
    out[ix] = charged_vals
    return out


def is_qualified_charged_particle(
    radius: float,
    mass: float,
    charge: float,
) -> bool:
    """Return whether a single particle lies inside the optimized domain."""
    return bool(
        np.isfinite(radius)
        and _RADIUS_MIN <= radius <= _RADIUS_MAX
        and np.isfinite(mass)
        and _MASS_MIN <= mass <= _MASS_MAX
        and np.isfinite(charge)
        and abs(charge) <= _CHARGE_MAX
    )


def _prepare_charged_transport(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    particle_charge: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
) -> Optional[
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        float,
    ]
]:
    """Validate inputs against the qualified range and precompute 1D transport.

    Computes per-particle Stokes-Einstein diffusivity ``D_i = k_B T / f_i``
    [m²/s] and thermal speed squared scale ``u_i = k_B T / m_i`` [m²/s²],
    alongside scalar temperature [K] for the Coulomb potential.

    Returns ``None`` if any input is non-numeric, non-1D, mismatched in length,
    or outside the qualified finite normal range so callers delegate cleanly to
    the reference implementation.
    """
    if isinstance(temperature, (bool, np.bool_)) or isinstance(
        pressure, (bool, np.bool_)
    ):
        return None
    try:
        temp_f = float(temperature)
        press_f = float(pressure)
    except (TypeError, ValueError):
        return None
    if not (
        np.isfinite(temp_f)
        and _TEMP_MIN <= temp_f <= _TEMP_MAX
        and np.isfinite(press_f)
        and _PRESS_MIN <= press_f <= _PRESS_MAX
    ):
        return None

    r_raw = np.asarray(particle_radius)
    m_raw = np.asarray(particle_mass)
    q_raw = np.asarray(particle_charge)
    if (
        r_raw.ndim > 1
        or m_raw.ndim > 1
        or q_raw.ndim > 1
        or r_raw.dtype.kind not in "fiu"
        or m_raw.dtype.kind not in "fiu"
        or q_raw.dtype.kind not in "fiu"
    ):
        return None

    r = np.atleast_1d(np.asarray(r_raw, dtype=np.float64))
    m = np.atleast_1d(np.asarray(m_raw, dtype=np.float64))
    q = np.atleast_1d(np.asarray(q_raw, dtype=np.float64))
    if not (r.size == m.size == q.size) or r.size == 0:
        return None

    if not (
        np.all(np.isfinite(r))
        and np.all((r >= _RADIUS_MIN) & (r <= _RADIUS_MAX))
        and np.all(np.isfinite(m))
        and np.all((m >= _MASS_MIN) & (m <= _MASS_MAX))
        and np.all(np.isfinite(q))
        and np.all(np.abs(q) <= _CHARGE_MAX)
    ):
        return None

    dynamic_viscosity = float(_unobserved_viscosity(temperature=temp_f))
    mean_free_path = float(
        _unobserved_path(
            temperature=temp_f,
            dynamic_viscosity=dynamic_viscosity,
            pressure=press_f,
        )
    )
    knudsen = np.asarray(
        get_knudsen_number(mean_free_path=mean_free_path, particle_radius=r),
        dtype=np.float64,
    )
    slip = np.asarray(
        get_cunningham_slip_correction(knudsen_number=knudsen),
        dtype=np.float64,
    )
    friction = np.asarray(
        _unobserved_friction(
            particle_radius=r,
            dynamic_viscosity=dynamic_viscosity,
            slip_correction=slip,
        ),
        dtype=np.float64,
    )
    if not (np.all(np.isfinite(friction)) and np.all(friction > 0.0)):
        return None

    kt = float(BOLTZMANN_CONSTANT) * temp_f
    diffusivity = kt / friction
    thermal_u = kt / m
    if not (
        np.all(np.isfinite(diffusivity))
        and np.all(diffusivity > 0.0)
        and np.all(np.isfinite(thermal_u))
        and np.all(thermal_u > 0.0)
    ):
        return None
    return r, diffusivity, thermal_u, q, temp_f


def charged_kernel_matrix_optimized(
    model: int,
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    particle_charge: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    *,
    block_size: int = DEFAULT_TILE_SIZE,
) -> Optional[NDArray[np.float64]]:
    """Compute a symmetric ``(N, N)`` charged coagulation kernel matrix [m³/s].

    Reuses per-particle transport ``(r, D, u, q)``, evaluates only the upper
    triangle in L2-cache-sized tiles (mirroring off-diagonal blocks), applies
    exact zero-charge-product limits, and computes Coulomb enhancements only
    for charged subgrids.

    Returns ``None`` if any input or intermediate falls outside the qualified
    normal finite range so callers transparently delegate to the reference
    implementation.
    """
    prepared = _prepare_charged_transport(
        particle_radius, particle_mass, particle_charge, temperature, pressure
    )
    if prepared is None:
        return None
    r, d, u, q, temperature = prepared
    n = r.size

    if n <= block_size:
        nz = np.flatnonzero(q != 0.0)
        return _eval_charged_block(
            model,
            r[:, None],
            r[None, :],
            d[:, None],
            d[None, :],
            u[:, None],
            u[None, :],
            q[:, None],
            q[None, :],
            temperature,
            nz,
            nz,
        )

    out = np.empty((n, n), dtype=np.float64)
    block_starts = list(range(0, n, block_size))
    has_any_charge = bool(np.any(q != 0.0))
    if has_any_charge:
        nz_blocks = [
            np.flatnonzero(q[start : min(start + block_size, n)] != 0.0)
            for start in block_starts
        ]
    else:
        empty_nz = np.empty(0, dtype=np.intp)
        nz_blocks = [empty_nz] * len(block_starts)

    for bi, i0 in enumerate(block_starts):
        i1 = min(i0 + block_size, n)
        ri = r[i0:i1, None]
        di = d[i0:i1, None]
        ui = u[i0:i1, None]
        qi = q[i0:i1, None]
        nz_i = nz_blocks[bi]
        diag_blk = _eval_charged_block(
            model,
            ri,
            r[None, i0:i1],
            di,
            d[None, i0:i1],
            ui,
            u[None, i0:i1],
            qi,
            q[None, i0:i1],
            temperature,
            nz_i,
            nz_i,
        )
        if diag_blk is None:
            return None
        out[i0:i1, i0:i1] = diag_blk

        for bj in range(bi + 1, len(block_starts)):
            j0 = block_starts[bj]
            j1 = min(j0 + block_size, n)
            blk = _eval_charged_block(
                model,
                ri,
                r[None, j0:j1],
                di,
                d[None, j0:j1],
                ui,
                u[None, j0:j1],
                qi,
                q[None, j0:j1],
                temperature,
                nz_i,
                nz_blocks[bj],
            )
            if blk is None:
                return None
            out[i0:i1, j0:j1] = blk
            out[j0:j1, i0:i1] = blk.T
    return out


def charged_kernel_pairs_from_transport(
    model: int,
    r: NDArray[np.float64],
    d: NDArray[np.float64],
    u: NDArray[np.float64],
    q: NDArray[np.float64],
    temperature: float,
    first_idx: NDArray[np.intp],
    second_idx: NDArray[np.intp],
) -> Optional[NDArray[np.float64]]:
    """Evaluate charged pair rates [m³/s] for 1D index arrays."""
    sum_r = r[first_idx] + r[second_idx]
    sum_d = d[first_idx] + d[second_idx]
    v_th = np.sqrt(u[first_idx] + u[second_idx])
    kn0 = sum_d / (sum_r * v_th)
    qp = q[first_idx] * q[second_idx]
    charged = qp != 0.0
    if not np.any(charged):
        dok = _dimensionless_over_kn_zero_phi(model, kn0)
        if dok is None:
            return None
        out = dok * (sum_r * sum_r) * v_th
        return out if np.all(np.isfinite(out)) else None

    if bool(np.all(charged)):
        return _eval_charged_entries(model, sum_r, v_th, kn0, qp, temperature)

    out = np.empty(sum_r.shape, dtype=np.float64)
    neut = ~charged
    dok_n = _dimensionless_over_kn_zero_phi(model, kn0[neut])
    if dok_n is None:
        return None
    sr_n = sum_r[neut]
    out_n = dok_n * (sr_n * sr_n) * v_th[neut]
    if not np.all(np.isfinite(out_n)):
        return None
    out[neut] = out_n

    out_c = _eval_charged_entries(
        model,
        sum_r[charged],
        v_th[charged],
        kn0[charged],
        qp[charged],
        temperature,
    )
    if out_c is None:
        return None
    out[charged] = out_c
    return out


def charged_kernel_row_from_transport(
    model: int,
    r_one: float,
    d_one: float,
    u_one: float,
    q_one: float,
    r_all: NDArray[np.float64],
    d_all: NDArray[np.float64],
    u_all: NDArray[np.float64],
    q_all: NDArray[np.float64],
    temperature: float,
) -> Optional[NDArray[np.float64]]:
    """Evaluate one charged kernel row against all particles [m³/s]."""
    sum_r = r_one + r_all
    sum_d = d_one + d_all
    v_th = np.sqrt(u_one + u_all)
    kn0 = sum_d / (sum_r * v_th)
    if q_one == 0.0:
        dok = _dimensionless_over_kn_zero_phi(model, kn0)
        if dok is None:
            return None
        out = dok * (sum_r * sum_r) * v_th
        return out if np.all(np.isfinite(out)) else None

    qp = q_one * q_all
    charged = qp != 0.0
    if not np.any(charged):
        dok = _dimensionless_over_kn_zero_phi(model, kn0)
        if dok is None:
            return None
        out = dok * (sum_r * sum_r) * v_th
        return out if np.all(np.isfinite(out)) else None

    if bool(np.all(charged)):
        return _eval_charged_entries(model, sum_r, v_th, kn0, qp, temperature)

    out = np.empty(r_all.shape, dtype=np.float64)
    neut = ~charged
    dok_n = _dimensionless_over_kn_zero_phi(model, kn0[neut])
    if dok_n is None:
        return None
    sr_n = sum_r[neut]
    out_n = dok_n * (sr_n * sr_n) * v_th[neut]
    if not np.all(np.isfinite(out_n)):
        return None
    out[neut] = out_n

    out_c = _eval_charged_entries(
        model,
        sum_r[charged],
        v_th[charged],
        kn0[charged],
        qp[charged],
        temperature,
    )
    if out_c is None:
        return None
    out[charged] = out_c
    return out


def build_optimized_charged_pair_evaluator(
    model: int,
    particle_radius: NDArray[np.float64],
    particle_mass: NDArray[np.float64],
    particle_charge: NDArray[np.float64],
    temperature: float,
    pressure: float,
    fallback_index_func: Callable[
        [NDArray[np.int64], NDArray[np.int64]], NDArray[np.float64]
    ],
) -> Optional[
    Callable[[NDArray[np.int64], NDArray[np.int64]], NDArray[np.float64]]
]:
    """Build a vectorized index-pair evaluator reusing per-particle transport.

    Precomputes per-particle ``(r, D, u, q)`` once per step instead of running
    a Python loop over 2×2 system-state evaluations. Falls back to
    ``fallback_index_func`` automatically if any input or pair leaves the
    qualified finite normal range.
    """
    prepared = _prepare_charged_transport(
        particle_radius, particle_mass, particle_charge, temperature, pressure
    )
    if prepared is None:
        return None
    r, d, u, q, temperature = prepared

    def evaluate_pairs(
        small_index: NDArray[np.int64],
        large_index: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        small_arr = np.asarray(small_index, dtype=np.int64)
        large_arr = np.asarray(large_index, dtype=np.int64)
        if small_arr.ndim == 1 and large_arr.shape == small_arr.shape:
            if small_arr.size == 0:
                return np.empty(0, dtype=np.float64)
            result = charged_kernel_pairs_from_transport(
                model, r, d, u, q, temperature, small_arr, large_arr
            )
            if result is not None:
                return result
            return fallback_index_func(small_arr, large_arr)

        b_small, b_large = np.broadcast_arrays(
            np.atleast_1d(small_arr), np.atleast_1d(large_arr)
        )
        s_flat = b_small.ravel()
        l_flat = b_large.ravel()
        if s_flat.size == 0:
            return np.empty(b_small.shape, dtype=np.float64)
        result = charged_kernel_pairs_from_transport(
            model, r, d, u, q, temperature, s_flat, l_flat
        )
        if result is not None:
            return result.reshape(b_small.shape)
        return fallback_index_func(small_index, large_index)

    return evaluate_pairs


def brownian_kernel_optimized(
    particle_radius: Union[float, NDArray[np.float64]],
    diffusivity_particle: Union[float, NDArray[np.float64]],
    g_collection_term_particle: Union[float, NDArray[np.float64]],
    mean_thermal_speed_particle: Union[float, NDArray[np.float64]],
    alpha_collision_efficiency: Union[float, NDArray[np.float64]] = 1.0,
    *,
    block_size: int = DEFAULT_TILE_SIZE,
) -> Optional[NDArray[np.float64]]:
    """Compute the Fuchs Brownian coagulation kernel matrix [m³/s] via tiling.

    Eliminates redundant ``np.tile`` copies and 2D squaring, and evaluates only
    the upper triangle in L2-cache-friendly tiles when
    ``alpha_collision_efficiency`` is a scalar. Returns ``None`` if inputs are
    non-numeric or non-1D so the caller delegates to the reference path.
    """
    r_raw = np.asarray(particle_radius)
    d_raw = np.asarray(diffusivity_particle)
    g_raw = np.asarray(g_collection_term_particle)
    v_raw = np.asarray(mean_thermal_speed_particle)
    a_raw = np.asarray(alpha_collision_efficiency)
    if (
        r_raw.ndim > 1
        or d_raw.ndim > 1
        or g_raw.ndim > 1
        or v_raw.ndim > 1
        or r_raw.dtype.kind not in "fiu"
        or d_raw.dtype.kind not in "fiu"
        or g_raw.dtype.kind not in "fiu"
        or v_raw.dtype.kind not in "fiu"
        or a_raw.dtype.kind not in "fiu"
    ):
        return None
    r = np.atleast_1d(np.asarray(r_raw, dtype=np.float64))
    d = np.atleast_1d(np.asarray(d_raw, dtype=np.float64))
    g = np.atleast_1d(np.asarray(g_raw, dtype=np.float64))
    v = np.atleast_1d(np.asarray(v_raw, dtype=np.float64))
    if not (r.size == d.size == g.size == v.size) or r.size == 0:
        return None
    g2 = g * g
    v2 = v * v
    n = r.size

    alpha_is_scalar = a_raw.ndim == 0
    if not alpha_is_scalar or n <= block_size:
        sum_r = r[:, None] + r[None, :]
        sum_d = d[:, None] + d[None, :]
        g_sqrt = np.sqrt(g2[:, None] + g2[None, :])
        v_sqrt = np.sqrt(v2[:, None] + v2[None, :])
        return (_FOUR_PI * sum_d * sum_r) / (
            sum_r / (sum_r + g_sqrt)
            + 4.0 * sum_d / (sum_r * v_sqrt * alpha_collision_efficiency)
        )

    alpha_scalar = float(a_raw)
    out = np.empty((n, n), dtype=np.float64)
    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        ri = r[i0:i1, None]
        di = d[i0:i1, None]
        g2i = g2[i0:i1, None]
        v2i = v2[i0:i1, None]
        for j0 in range(i0, n, block_size):
            j1 = min(j0 + block_size, n)
            sum_r = ri + r[None, j0:j1]
            sum_d = di + d[None, j0:j1]
            g_sqrt = np.sqrt(g2i + g2[None, j0:j1])
            v_sqrt = np.sqrt(v2i + v2[None, j0:j1])
            blk = (_FOUR_PI * sum_d * sum_r) / (
                sum_r / (sum_r + g_sqrt)
                + 4.0 * sum_d / (sum_r * v_sqrt * alpha_scalar)
            )
            out[i0:i1, j0:j1] = blk
            if j0 > i0:
                out[j0:j1, i0:i1] = blk.T
    return out


def brownian_kernel_row_from_transport(
    r_one: float,
    d_one: float,
    g2_one: float,
    v2_one: float,
    r_all: NDArray[np.float64],
    d_all: NDArray[np.float64],
    g2_all: NDArray[np.float64],
    v2_all: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate one Brownian kernel row against all particles [m³/s]."""
    sum_r = r_one + r_all
    sum_d = d_one + d_all
    g_sqrt = np.sqrt(g2_one + g2_all)
    v_sqrt = np.sqrt(v2_one + v2_all)
    return (_FOUR_PI * sum_d * sum_r) / (
        sum_r / (sum_r + g_sqrt) + 4.0 * sum_d / (sum_r * v_sqrt)
    )
