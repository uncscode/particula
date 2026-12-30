"""Single-scattering elastic lidar returns along a layered path.

The range-corrected atmospheric term is β(r) T²(r), with one-way
transmission T from the instrument to range r. See Burton et al. (2025),
Eqs. 1–2, https://doi.org/10.5194/amt-18-6527-2025.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import exprel

from particula.optics._citations import array_result
from particula.optics.population import _nonnegative


def _has_mask(values: ArrayLike) -> bool:
    """Check nested gate pairs before NumPy can discard masked entries."""
    if isinstance(values, (list, tuple)):
        return any(_has_mask(item) for item in values)
    return bool(np.ma.is_masked(values))


def _profile_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Validate observed fields before converting to double precision."""
    if _has_mask(values):
        raise ValueError(f"{name} cannot contain masked values")
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or np.any(array < 0):
        raise ValueError(f"{name} must contain real, nonnegative numbers")
    with np.errstate(over="ignore"):
        return _nonnegative(array, name)


def _sum_gate_returns(
    backscatter: NDArray[np.float64],
    path: NDArray[np.float64],
    half_transmission: NDArray[np.float64],
) -> float:
    """Sum β × effective path × T² before rounding faint layer returns."""
    # Keep powers of two separate so the product need not fit in float64
    # before attenuation, or each individual return after attenuation.
    beta, beta_exp = np.frexp(backscatter)
    length, length_exp = np.frexp(path)
    # T² = exp(-τ/2)⁴. Even two maximum float64 factors (β and path)
    # cannot rescue a return if exp(-τ/2) itself underflows.
    trans, trans_exp = np.frexp(half_transmission)
    fractions = beta * length * np.square(np.square(trans))
    powers = beta_exp + length_exp + 4 * trans_exp
    # Layers with zero return must not set the gate scale.
    active = fractions > 0
    if not np.any(active):
        return 0.0
    scale = np.max(powers[active])
    total = np.sum(np.ldexp(fractions, powers - scale))
    return float(np.ldexp(total, scale))


@array_result("optics.lidar")
def get_lidar_gate_integral(
    extinction: ArrayLike,
    backscatter: ArrayLike,
    layer_edges_m: ArrayLike,
    gate_bounds_m: ArrayLike,
) -> NDArray[np.float64]:
    """Integrate attenuated differential backscatter over each range gate.

    At one wavelength, take both coefficients as constant within each
    layer, nearest layer first. At range r the integrand is backscatter
    times exp(-2 τ(r)), where τ integrates extinction from zero to r.
    Material before and within the gate attenuates the return.

    Args:
        extinction: Nonnegative extinction [m⁻¹], shape (layers,).
        backscatter: Nonnegative 180° differential backscatter
            [m⁻¹ sr⁻¹], shape (layers,). Divide radar-convention
            PopulationOptics.backscatter by 4π before use.
        layer_edges_m: Strictly increasing ranges [m] from the instrument,
            starting at zero, shape (layers + 1,) with at least one layer.
        gate_bounds_m: Pairs of near and far ranges [m], shape (gates, 2).
            Gates must have positive width and lie within the profile.
            They may overlap and appear in any order.

    Returns:
        Integrals [sr⁻¹], shape (gates,), in input order. Divide each by
        its width [m] for the gate mean [m⁻¹ sr⁻¹]. No geometric spreading,
        instrument response or multiple scattering is included.

    Raises:
        ValueError: Inputs are masked, nonfinite, nonreal, outside the
            stated domains or shapes, or the calculation overflows.
    """
    alpha = _profile_array(extinction, "Extinction")
    beta = _profile_array(backscatter, "Backscatter")
    edges = _profile_array(layer_edges_m, "Layer edges")
    gates = _profile_array(gate_bounds_m, "Gate bounds")
    if alpha.ndim != 1 or not alpha.size or beta.shape != alpha.shape:
        raise ValueError("Require one extinction and backscatter per layer")
    if (
        edges.shape != (alpha.size + 1,)
        or edges[0] != 0
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("Layer edges must increase from zero and match layers")
    if gates.ndim != 2 or gates.shape[1] != 2:
        raise ValueError("Gate bounds must have shape (gates, 2)")
    near, far = gates.T
    if np.any(near >= far) or np.any(far > edges[-1]):
        raise ValueError("Require near < far within the layer edges")

    # Visit only intersected layers. Summing local returns avoids subtracting
    # nearly equal cumulative signals for a narrow or heavily attenuated gate.
    first = np.searchsorted(edges, near, side="right") - 1
    stop = np.searchsorted(edges, far, side="left")
    result = np.empty(near.size)
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            # Only complete layers before the last one reached by a gate
            # contribute to the optical depths at layer entrances.
            prior = np.max(stop, initial=1) - 1
            depth = np.cumsum(alpha[:prior] * np.diff(edges[: prior + 1]))
            half_transmission = np.r_[1.0, np.exp(-0.5 * depth)]
            for i, (start, end) in enumerate(zip(first, stop, strict=True)):
                layers = slice(start, end)
                left = np.maximum(edges[layers], near[i])
                width = np.minimum(edges[1:][layers], far[i]) - left
                offset = left - edges[layers]
                # Keep small local losses separate from large earlier depths.
                local = np.exp(-0.5 * (alpha[layers] * offset))
                half = half_transmission[layers] * local
                # exprel(-x) = (1 - exp(-x)) / x, including its limit at 0.
                path = width * exprel(-2 * (alpha[layers] * width))
                result[i] = _sum_gate_returns(beta[layers], path, half)
    except FloatingPointError as exc:
        raise ValueError("Lidar calculation overflow") from exc
    return result
