"""Axisymmetric vector radiative transfer for an ideal Rayleigh layer.

The overhead beam leaves only the azimuth-independent I,Q mode in local
meridian axes. See Emde et al. (2015), IPRT phase A, case A1,
https://doi.org/10.1016/j.jqsrt.2015.05.007 and Hansen & Travis (1974),
https://doi.org/10.1007/BF00168069 for adding and doubling.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.linalg import expm

from particula.optics._citations import record


@dataclass(frozen=True)
class PolarizedRayleighResult:
    """Radiance and hemispheric fluxes divided by incident irradiance.

    Attributes:
        stokes: Top outgoing (I, Q, U, V) radiance [sr⁻¹], shape (4,).
        reflectance: Upward irradiance fraction at the layer top.
        transmittance: Downward irradiance fraction reaching black ground,
            including the unscattered beam.
    """

    stokes: NDArray[np.float64]
    reflectance: float
    transmittance: float


def _scattering_source(
    mu: NDArray[np.float64], weight: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map one hemisphere's I, Q and direct beam to the diffuse source."""
    # Analytically averaging the rotated Rayleigh matrix over azimuth gives
    # P(mu, mu') = A(mu) A(mu')^T. Both signs of mu give the same matrix.
    # Rows alternate I and Q. The final row represents an unpolarized beam
    # at mu=1, whose irradiance scatters out but receives no diffuse light.
    basis = np.empty((2 * mu.size + 1, 2))
    basis[:-1:2, 0] = 1
    basis[1::2, 0] = 0
    basis[:-1:2, 1] = (3 * mu**2 - 1) / np.sqrt(8)
    basis[1::2, 1] = 3 * (mu**2 - 1) / np.sqrt(8)
    basis[-1] = (1, 2 / np.sqrt(8))
    # Diffuse radiances integrate over 2 pi in azimuth. The collimated
    # beam is already integrated over solid angle.
    measure = np.r_[np.repeat(weight, 2) / 2, 1 / (4 * np.pi)]
    source = (basis @ basis.T) * measure
    source[-1] = 0
    return source


def _outgoing(
    depth: float, mu: NDArray[np.float64], weight: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the reflected and transmitted fields for a unit beam."""
    source = _scattering_source(mu, weight)
    cosine = np.r_[np.repeat(mu, 2), 1.0]
    n = cosine.size
    eye = np.eye(n)
    # With optical depth increasing downwards, mu dD/dtau = S - D and
    # -mu dU/dtau = S - U, where S = source @ (D + U).
    same = (source - eye) / cosine[:, None]
    opposite = source / cosine[:, None]
    generator = np.block([[same, opposite], [-opposite, -same]])

    # Limit the longest slant path to one optical depth before eliminating
    # the growing upward modes from the initial-value propagator.
    doubles = int(np.ceil(np.log2(max(1.0, depth / cosine.min()))))
    transfer = expm(generator * np.ldexp(depth, -doubles))
    reflection = np.linalg.solve(transfer[n:, n:], -transfer[n:, :n])
    transmission = transfer[:n, :n] + transfer[:n, n:] @ reflection

    # Each half has identical operators from either side. Solve for the
    # downward field at their interface including all internal reflections.
    for _ in range(doubles):
        middle = np.linalg.solve(eye - reflection @ reflection, transmission)
        reflection += transmission @ reflection @ middle
        transmission = transmission @ middle

    # No diffuse incidence at the top, no illumination from below.
    return reflection[:, -1], transmission[:, -1]


def _is_scalar_kind(value: object, kinds: str) -> bool:
    """Check the scalar dtype without converting arrays or truncating floats."""
    return np.isscalar(value) and np.asarray(value).dtype.kind in kinds


def solve_polarized_rayleigh(
    optical_depth: float, view_zenith_deg: float, *, streams: int = 16
) -> PolarizedRayleighResult:
    """Calculate top polarized radiance for an unpolarized overhead beam.

    Assumes one plane-parallel, nonabsorbing layer of ideal Rayleigh
    scatterers (zero depolarization) over black ground. In the outgoing
    ray's vertical plane, Q is parallel minus perpendicular radiance.
    U and V vanish by symmetry. Multiply the returned values by incident
    irradiance [W m⁻²] to obtain radiance [W m⁻² sr⁻¹] and fluxes [W m⁻²].

    Args:
        optical_depth: Vertical scattering optical depth, 0 to 100.
        view_zenith_deg: Outgoing angle from upward vertical, 0 to 89.99
            degrees. Zero is a nadir view.
        streams: Gauss–Legendre nodes per hemisphere, 2 to 32.

    Returns:
        Irradiance-normalized Stokes radiance and reflected and transmitted
        fractions for the same layer.

    Raises:
        ValueError: If a scalar input is invalid or outside its range.
    """
    for name, value, maximum in (
        ("optical_depth", optical_depth, 100.0),
        ("view_zenith_deg", view_zenith_deg, 89.99),
    ):
        if not _is_scalar_kind(value, "iuf") or not 0 <= value <= np.float64(
            maximum
        ):
            raise ValueError(f"{name} must be a real scalar in [0, {maximum}]")
    if not _is_scalar_kind(streams, "iu") or not 2 <= streams <= 32:
        raise ValueError("Require 2–32 streams per hemisphere")

    nodes, weights = leggauss(int(streams))
    # Add a passive, zero-weight direction to solve for the requested ray
    # without interpolating or changing the angular integration.
    mu = np.r_[(nodes + 1) / 2, np.cos(np.deg2rad(float(view_zenith_deg)))]
    weight = np.r_[weights / 2, 0.0]
    up, down = _outgoing(float(optical_depth), mu, weight)
    flux_weights = 2 * np.pi * mu * weight
    result = PolarizedRayleighResult(
        stokes=np.array([up[-3], up[-2], 0.0, 0.0]),
        reflectance=float(flux_weights @ up[:-1:2]),
        transmittance=float(flux_weights @ down[:-1:2] + down[-1]),
    )
    record("optics.polarized")
    return result
