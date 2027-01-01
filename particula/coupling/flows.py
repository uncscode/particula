"""Flow strategies for point observations and accepted grid intervals."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from particula._citation_guard import native_real, seen_marks
from particula.coupling._citations import selected, staged
from particula.coupling.dispersion import _BRIGGS
from particula.coupling.prescribed import DuneFlow
from particula.flow.fields import SoundingAir, UniformAir, _points, _profile
from particula.flow.sounding import Sounding as Sounding


def _interval_duration(start, end):
    """Subtract accepted times at their precision or higher, in seconds."""
    if isinstance(start, (int, np.integer)) and isinstance(
        end, (int, np.integer)
    ):
        return np.float64(int(end) - int(start))
    # Rounding a large absolute time first can erase or lengthen a short
    # flight. Use at least float64 for subtraction and retain wider clocks.
    dtype = np.result_type(start, end, np.float64)
    with np.errstate(over="ignore"):
        return np.subtract(end, start, dtype=dtype)


def _factor_ratio(value):
    """Extract a single factor without narrowing integers or long doubles."""
    # item() returns Python ints for NumPy integers and keeps longdouble
    # scalars when conversion to a Python float would lose precision.
    return np.asarray(value).item().as_integer_ratio()


def _swept_volume(wind, area, dt, active, out):
    """Write signed volumes (m³) into a zeroed face column."""
    # Keep the original multiplication order without forming a rate or
    # displacement that could underflow or overflow before integration.
    wind_frac, wind_exp = np.frexp(wind)
    area_frac, area_exp = np.frexp(area)
    time_frac, time_exp = np.frexp(dt)
    fraction = wind_frac * area_frac * time_frac
    exponent = wind_exp + area_exp + time_exp
    # Preserve the dot product's +0 for still air in replay IDs.
    active = active & (wind != 0)

    # Three nonzero fractions give a magnitude in [1/8, 1). For integer
    # winds, frexp can round up to a power of two and raise the exponent
    # by one. Include that extra bin at the smallest normal boundary.
    lower_band_end = -1019 if wind.dtype.kind in "iu" else -1020
    if exponent.min() > lower_band_end and exponent.max() < 1024:
        np.ldexp(fraction, exponent, out=out, where=active)
        return

    edge = (
        active
        & np.isfinite(fraction)
        & (
            ((exponent >= -1074) & (exponent <= lower_band_end))
            | ((exponent >= 1024) & (exponent <= 1026))
        )
    )
    np.ldexp(fraction, exponent, out=out, where=active & ~edge)
    for row in np.flatnonzero(edge):
        # Divide integers once to avoid rounding through a mantissa tie.
        w, wd = _factor_ratio(wind[row])
        a, ad = _factor_ratio(area[row])
        t, td = _factor_ratio(dt)
        numerator = w * a * t
        denominator = wd * ad * td
        try:
            volume = numerator / denominator
        except OverflowError:
            # Honor NumPy's overflow policy for a truly unrepresentable result.
            out[row] = np.ldexp(np.copysign(1.0, fraction[row]), 1024)
            continue
        # Keep the once-rounded volume. A host may detect tininess before
        # or after rounding the significand to float64 precision.
        tiny = np.finfo(float).tiny
        if abs(volume) == tiny:
            scaled = abs(numerator) << 1022
            if scaled < denominator:
                # Probe with a product half or a quarter subnormal unit
                # below tiny. Both are tiny before rounding, but only the
                # first stays tiny when normalized to 53 bits.
                if scaled / denominator < 1.0:
                    np.multiply(volume, 1.0 - 2.0**-53)
                else:
                    np.multiply(1.5 * volume, 2.0 / 3.0)
        elif abs(volume) < tiny and (numerator << 1074) % denominator:
            # Only whole multiples of 2**-1074 are exact below tiny.
            np.ldexp(np.copysign(1.0, volume), -1075)
        out[row] = volume


@dataclass(frozen=True)
class GridInterval:
    """Accepted forcing for one interval, with outward-positive transfers.

    air columns are u,v,w (m/s), T (K), p (Pa), vapor (kg/kg dry air).
    speed contains cell-centered reference-coordinate velocities (m/s).
    With dry_air_mass absent, transfer and mixing are in m³. With fixed
    dry_air_mass (kg per cell), both face arrays are in kg of dry air.
    """

    start: float
    end: float
    air: np.ndarray
    transfer: np.ndarray
    mixing: np.ndarray
    speed: np.ndarray
    diffusivity: np.ndarray
    dry_air_mass: np.ndarray | None = None


class FlowStrategy:
    """A forcing provider exposing the operations its data support."""

    def interval(self, grid, start, end, mixing, *, device="cpu"):
        """Offer a grid interval or reject an incompatible provider."""
        raise TypeError("this flow has no gridded forcing")

    def trajectory(self, parcel_id):
        """Return a recorded native parcel history by stable identity."""
        raise TypeError("this flow has no recorded trajectory")


class SpatialFlow(FlowStrategy, ABC):
    """Spatial air sampling and fixed-grid face quadrature."""

    @abstractmethod
    def sample(self, xyz, time, *, device="cpu"):
        """Sample the six air fields at (n,3) points in metres and seconds."""

    def parcel_trace(self, parcel_id, xyz, time, aerosol, *, provenance):
        """Follow air with the point sampler and build a native replay trace."""
        from scipy.integrate import solve_ivp

        from particula.coupling.prescribed import Track, make_parcel_trace

        t = np.asarray(time, dtype=float)
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("require increasing finite sample times")
        initial = _points(np.asarray(xyz)[None, :], t[0])[0]

        def wind(now, position):
            return self.sample(position[None, :], now)[0, :3]

        result = solve_ivp(
            wind, (t[0], t[-1]), initial, t_eval=t, rtol=1e-8, atol=1e-10
        )
        if not result.success:
            raise RuntimeError(result.message)
        track = Track(t, result.y.T, None)
        air = np.stack(
            [
                self.sample(x[None, :], now)[0, 3:]
                for now, x in zip(t, track.xyz, strict=True)
            ]
        )
        return track, make_parcel_trace(
            parcel_id, track, aerosol, provenance, *air.T
        )

    def reference_air(self, grid, coord, time, device):
        """Sample physical fields on a flat grid."""
        if grid.bed:
            raise ValueError("mapped terrain requires a matching dune provider")
        return self.sample(grid.world(coord), time, device=device)

    @staged
    def interval(self, grid, start, end, mixing, *, device="cpu"):
        """Integrate steady face volume flux and mixing across one interval.

        On each unblocked face, the outward-positive transfer (m³) is the
        midpoint normal wind (m/s) times face area (m²) times duration (s).
        Scaling the three factors together allows the volume to fit in
        float64 even when the intermediate rate (m³/s) would underflow or
        overflow. At the float64 range limits the product is rounded
        once. Underflow signaling at the smallest normal value follows
        the host's NumPy multiplication under round-to-nearest with
        gradual underflow. The wind and area must be representable. Flow
        along terrain layers gives zero transfer across their interfaces.
        """
        if not np.isfinite([start, end]).all() or not end > start:
            raise ValueError("require increasing finite seconds")
        dt = _interval_duration(start, end)
        if mixing is None:
            mixing = DirectionalMixing()
        mid = start + dt / 2
        air = self.reference_air(grid, grid.coordinates, mid, device)
        speed = air[:, :3].copy()
        if grid.bed:
            # Layers follow the prescribed dune streamlines.
            speed[:, 2] = 0
        q = np.zeros((len(air), 6))
        mix = np.zeros_like(q)
        # A single clock value can have extra axes. Keep its precision
        # without broadcasting those axes into the face columns.
        face_dt = np.asarray(dt).reshape(())[()]
        for side in range(6):
            axis = side // 2
            ref, area = grid.face_geometry(side)
            face = self.reference_air(grid, ref, mid, device)
            neighbor = grid.neighbors[:, side]
            # Only terrain layer faces are tilted, and they carry no flow.
            if not (grid.bed and axis == 2):
                active = (neighbor >= 0) | (grid.boundaries[side] == "open")
                _swept_volume(
                    face[:, axis], area[:, axis], face_dt, active, q[:, side]
                )
            # Directional diffusion along grid lines. The transmissibility
            # uses face area projected perpendicular to the center spacing.
            k = mixing.coefficient(self, grid, ref, axis)
            width = grid.spacing[axis]
            if axis == 2:
                width = width * grid.jacobian(ref[:, 0])
            mix[:, side] = dt * k * np.abs(area[:, axis]) / width
            mix[neighbor < 0, side] = 0
        # Own each shared face once, including the periodic seam.
        for side in (1, 3, 5):
            nb = grid.neighbors[:, side]
            active = nb >= 0
            q[nb[active], side - 1] = -q[active, side]
            mix[nb[active], side - 1] = mix[active, side]
        coefficients = np.empty((len(air), 3))
        for axis in range(3):
            coefficients[:, axis] = mixing.coefficient(
                self, grid, grid.coordinates, axis
            )
        return GridInterval(start, end, air, q, mix, speed, coefficients)


class UniformFlow(UniformAir, SpatialFlow):
    """Adapt a uniform atmosphere to parcel and grid transport."""


class SoundingFlow(SoundingAir, SpatialFlow):
    """Adapt a vertical sounding to parcel and grid transport."""


@dataclass(frozen=True)
class DuneFlowStrategy(SpatialFlow):
    """Adapt the moving-parcel dune to point and terrain-grid sampling."""

    dune: DuneFlow

    def parcel_trace(self, parcel_id, xyz, time, aerosol, *, provenance):
        """Use the terrain-coordinate integrator on continuous streamlines."""
        return self.dune.parcel_trace(
            parcel_id, xyz, time, aerosol, provenance=provenance
        )

    def sample(self, xyz, time, *, device="cpu"):
        """Sample the continuous Gaussian dune at physical xyz."""
        return self.dune.sample(xyz, time, device=device)

    def reference_air(self, grid, coord, time, device):
        """Evaluate the same streamlines on the piecewise-linear grid bed."""
        if (
            not grid.bed
            or grid.bounds[2] != (0, self.dune.lid)
            or not np.allclose(
                grid.bed,
                self.dune.ground(grid.edges[0]),
                rtol=1e-12,
                atol=1e-14,
            )
        ):
            raise ValueError("dune grid must match bed vertices and lid")
        x, eta = coord[:, 0], coord[:, 2]
        ix = np.clip(
            np.searchsorted(grid.edges[0], x, side="right") - 1,
            0,
            grid.shape[0] - 1,
        )
        grad = (
            np.diff(grid.bed)[ix] / grid.spacing[0] * (1 - eta / self.dune.lid)
        )
        return _profile(
            self.dune.sounding,
            grid.world(coord)[:, 2],
            eta,
            grid.jacobian(x),
            grad,
            device,
        )


@dataclass(frozen=True)
class DirectionalMixing:
    """Prescribed directional K in m²/s along x, y and layer coordinates."""

    diffusivity: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        """Require three finite nonnegative coefficients."""
        k = np.array(self.diffusivity, dtype=float)
        if k.shape != (3,) or not np.isfinite(k).all() or (k < 0).any():
            raise ValueError("give three nonnegative diffusivities")
        object.__setattr__(self, "diffusivity", tuple(k))

    def coefficient(self, flow, grid, ref, axis):
        """Return K for one face direction."""
        return self.diffusivity[axis]


@dataclass(frozen=True)
class StabilityMixing:
    """Effective transverse K = U/2 d(sigma²)/dx for a flat rural plume.

    Use one Pasquill stability class (A–F) and measure downwind distance
    from `source_x` (m). The Briggs open-country widths apply from 100 m
    to 10 km downwind for averages of about 30 minutes (Briggs, 1973,
    pp. 13, 51). For classes A and B the vertical width follows Pasquill's
    curves only below 100 m. It reaches 100 m at 500 m downwind for A
    and about 830 m for B. The calculation does not enforce these limits.
    """

    stability: str
    source_x: float

    def coefficient(self, flow, grid, ref, axis):
        """Differentiate the Briggs open-country variance at positive fetch."""
        if (
            not isinstance(flow, UniformFlow)
            or flow.velocity[0] <= 0
            or any(flow.velocity[1:])
            or grid.bed
        ):
            raise ValueError(
                "Briggs mixing needs uniform positive x wind over flat terrain"
            )
        if (
            self.stability not in _BRIGGS
            or not np.isfinite(self.source_x)
            or self.source_x >= grid.bounds[0][0]
            or grid.boundaries[0] == "periodic"
        ):
            raise ValueError(
                "supply class A-F and a source upstream of a nonperiodic inlet"
            )
        if axis == 0:
            return 0.0
        ay, az, bz, pz = _BRIGGS[self.stability]
        a, b, p = (ay, 0.0001, -0.5) if axis == 1 else (az, bz, pz)
        x = ref[:, 0] - self.source_x
        result = (
            flow.velocity[0]
            * a
            * a
            * x
            * (1 + b * x) ** (2 * p - 1)
            * (1 + (1 + p) * b * x)
        )
        if (
            seen_marks() is not None
            and native_real(axis)
            and isinstance(axis, (int, np.integer))
            and axis in (1, 2)
            and native_real(x)
            and np.all(x > 0)
        ):
            selected("coupling.briggs", result)
        return result
