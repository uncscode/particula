"""Conservative fixed-grid execution and completed-interval checkpoints."""

import hashlib
import json
from copy import copy
from dataclasses import asdict, dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction

import numpy as np
import warp as wp

from particula.coupling import grid_warp as kernels
from particula.coupling import surface_emission
from particula.coupling._citations import selected, staged
from particula.coupling.flow_replay import (
    LiveGrid,
    _clock_value,
    same_carrier,
    save_archive,
    validated_interval,
)
from particula.coupling.flows import _interval_duration
from particula.coupling.grid_inventory import _host_field, _lost_nonzero
from particula.dynamics.parcel_motion import Particle

# Leave one bit of headroom for rounding rate * duration at dispatch.
_LINEAR_LIMIT = 2.0**-220
_FACTOR_BITS = 24 * kernels._EXPOSURE_DIGITS


def _uptake_units(rate, dt, retain=False):
    """Resolve transfer or survival per kg in minimum float64 mass units."""
    x = Fraction(*rate.as_integer_ratio()) * Fraction(*dt.as_integer_ratio())
    if x <= 2 * _LINEAR_LIMIT:
        # M*x has at most 53 + 53 + 113 significant bits. The relative
        # reduction is less than x/2, smaller than the distance
        # to any distinct rounding midpoint. At a tie, round down.
        return x * (1 << 1074)

    # For larger exposures the nonlinear correction can change more
    # than ties. Subtraction costs at most 66 decimal places, leaving
    # over 300 bits before packing. The 240-bit factor retains guard
    # bits beyond the 219-bit linear product even for a binary128 clock.
    with localcontext(Context(prec=160)):
        survival = (-Decimal(x.numerator) / x.denominator).exp()
        share = survival if retain else 1 - survival
    n, d = share.as_integer_ratio()
    # Round upward because the product code treats equality with a
    # midpoint as just below that midpoint.
    shift = _FACTOR_BITS - 1 + d.bit_length() - n.bit_length()
    upper = ((n << shift) + d - 1) // d
    return Fraction(upper << (1074 - shift))


def _uptake_partition(rate, dt):
    """Return the smaller share, its scale and whether to refine tiny masses."""
    with np.errstate(over="ignore", under="ignore"):
        exposure = rate * dt
        if exposure <= _LINEAR_LIMIT:
            return False, 0.0, 1.0, rate > 0 and dt > 0
        if exposure <= np.log(2.0):
            return False, -np.expm1(-exposure), 1.0, True
        survival = np.exp(-exposure)
        if survival < np.finfo(float).tiny:
            # A large inventory can leave a representable gas mass even
            # when the survival fraction alone would underflow.
            half = np.exp(-exposure / 2)
            return True, half, half, False
        # For initial gas <= twice the smallest normal, at most 2**53
        # minimum mass units remain to partition. At x >= 40 the
        # survivor is below 0.039 units and already rounds to zero.
        return True, survival, 1.0, exposure < 40


def _uptake_factors(rate, dt):
    """Pack the smaller share for Warp without reading cell data.

    With packed digits, scale belongs to the high-precision product.
    Otherwise it supplies the second factor for strong survival.
    """
    digits = kernels._Exposure()
    retain, fraction, scale, refine = _uptake_partition(rate, dt)
    if not refine:
        return retain, fraction, scale, digits
    units = _uptake_units(rate, dt, retain)
    bits = units.numerator.bit_length()
    exponent = bits - units.denominator.bit_length() + 1
    if exponent < -1024:
        # No finite gas transfers half the smallest positive mass.
        return False, 0.0, 1.0, digits
    # Keep at most 2**53 in the digit multiplier. The kernel absorbs
    # any extra power of two into the gas or its local rounding unit.
    digits[0] = 2.0 ** min(exponent, 53)
    scale = 2.0 ** max(exponent - 53, 0)
    packed = (units.numerator << _FACTOR_BITS) >> bits
    for i in range(kernels._EXPOSURE_DIGITS, 0, -1):
        digits[i] = packed & 0xFFFFFF
        packed >>= 24
    return retain, fraction, scale, digits


def _weak_product(initial, units):
    """Round the smaller mass at the local float64 spacing, ties downward."""
    product = np.zeros_like(initial)
    for i in np.flatnonzero(initial > 0):
        n, d = initial[i].as_integer_ratio()
        n *= units.numerator
        d *= units.denominator
        # The denominator is a power of two. Keep 53 significant bits
        # without going below the minimum spacing of 2**-1074 kg.
        shift = max(0, n.bit_length() - d.bit_length() - 52)
        d <<= shift
        product[i] = ((2 * n + d - 1) // (2 * d)) * 2.0 ** (shift - 1074)
    return product


def _particle_clocks(start, end, steps):
    """Yield float64 substep starts, their rounding residuals and ends (s)."""
    if steps == 1 and float(start) == start:
        yield float(start), 0.0, float(end)
        return
    # Divide the accepted clock exactly once per interval. Rounding or
    # accumulating absolute times here can shift even an interior event.
    left = Fraction(*start.as_integer_ratio())
    step = (Fraction(*end.as_integer_ratio()) - left) / steps
    for _ in range(steps):
        right = left + step
        rounded = float(left)
        yield rounded, float(left - Fraction(rounded)), float(right)
        left = right


def _exact_totals(rows):
    """Sum finite inventory columns before rounding any subtotal."""
    if not np.isfinite(rows).all():
        raise FloatingPointError("nonfinite particle inventory")
    return np.array(
        [sum(map(Fraction, col), Fraction()) for col in rows.T], dtype=object
    )


def _rounded(totals, name):
    """Report a range error only at the final float64 conversion."""
    try:
        return np.asarray(totals, dtype=float)
    except OverflowError as exc:
        raise FloatingPointError(f"{name} exceeds float64") from exc


def _face_amount(transfer, measure, inventory, steps):
    """Move a donor fraction of each lane, using m³ or kg of dry air."""
    with np.errstate(under="ignore"):
        fraction = transfer / measure / steps
        small = (transfer > 0) & (fraction < np.finfo(float).tiny)
        if not np.any(small):
            # Even a normal fraction can move a subnormal inventory.
            return fraction[:, None] * inventory
    # A subnormal fraction may have lost all its significant bits.
    # Scaling by 2**1080 puts even the smallest positive ratio of
    # two float64 values in the normal range. Split the scaling
    # evenly so the products and divisors stay finite.
    scale = 2.0**540
    scaled = (transfer[small] * scale) / (measure[small] / scale)
    fraction[small] = 0
    # A subnormal fraction of a tiny inventory can itself round to zero
    # (for instance, reverse mixing on the next substep).
    with np.errstate(under="ignore"):
        amount = fraction[:, None] * inventory
        amount[small] = (
            scaled[:, None] * (inventory[small] / scale) / steps / scale
        )
    return amount


@dataclass(frozen=True)
class Release:
    """One stable particle record, slip (m/s) and launch interval.

    A launch interval of -1 means initially airborne. Other records reserve
    the specified particle inventory in the bed until that interval begins.
    """

    particle: Particle
    slip: float
    interval: int = -1


@dataclass(frozen=True)
class HostTransport:
    """Already transported extensive inventories at a completed host interval.

    imports and exports are nonnegative per-cell boundary totals over the
    interval. Internal redistribution belongs to the host. GridRun rejects
    negative values in wider floating arrays before rounding inventories
    and both ledgers to float64. Each lane must balance after this rounding,
    before uptake. The previous total plus imports must match the supplied
    inventory plus exports (relative tolerance 1e-11, absolute tolerance 0).

    For a single cell with only an export, round the export to float64
    first, then subtract it from the stored inventory to get the remainder.
    Rounding both shares independently can cause a trace gas budget to fail
    even when the shares sum exactly in higher precision.
    """

    start: float
    end: float
    inventories: np.ndarray
    imports: np.ndarray
    exports: np.ndarray


class GridRun:
    """Carry named inventory and stable particles across accepted intervals.

    CPU uses NumPy for conservative transport. Particle face traversal uses
    the same compiled Warp operation on CPU and CUDA. Observation, checkpoint
    and host-owned input are explicit synchronization boundaries. Binned
    intervals also check a device status before accepting the fields.

    Inside `citations.collect()`, a completed Particula field update
    records the face exchange method. Host-supplied inventories bypass
    that method. Replaying stored winds or releases gives no information
    about which wind or emission model produced them.
    """

    def __init__(
        self,
        forcing,
        layout,
        inventory,
        *,
        releases=(),
        bed=None,
        surface=None,
        inlet=None,
        inlet_mixing_ratio=None,
        uptake=None,
        dispersion=None,
        owner="particula",
        device="cpu",
    ):
        """Bind forcing, inventory lanes and the execution device.

        Initial gas masses (kg), counts and material masses (kg) are
        stored in float64. If any nonzero value would round to zero,
        construction raises ValueError before the first interval.

        inlet supplies kg or count per m³ for volume-based transport.
        inlet_mixing_ratio supplies kg or count per kg dry air for mass
        forcing. Both broadcast to (cell, face, inventory lane). CPU, CUDA
        and checkpoint signatures use the same float64 inlet values.
        A nonzero inlet that would round to zero raises ValueError.
        """
        self.forcing = forcing
        self.grid = forcing.grid
        self.layout = layout
        self.device = wp.get_device(device)
        self.gpu = self.device.is_cuda
        if owner not in ("particula", "host"):
            raise ValueError("invalid field transport owner")
        self.owner = owner
        self.index = 0
        self._faulted = False
        self.dispersion = dispersion
        self.uptake = uptake
        self.lanes = uptake.bind(layout) if uptake else ()
        self.releases = tuple(releases)
        self.surface = surface
        self.manual_records = len(self.releases)
        if surface is not None:
            if owner == "host" and surface.representation == "binned":
                raise ValueError(
                    "binned surface emission requires Particula transport"
                )
            self.releases += surface.bind(forcing, layout)
        n = len(self.grid.volume)
        a = self._initial_inventory(inventory, n)
        self.inlet_measure, inlet, self._legacy_inlet = self._prepare_inlet(
            inlet, inlet_mixing_ratio, layout, n
        )
        self.inlet = inlet if self.gpu else inlet.copy()
        # Retain the prescribed forcing for exceptional substep products
        # without downloading the device table or expanding a broadcast.
        self._inlet_forcing = self.inlet
        self.neighbor = self.grid.neighbors
        self.volume = self.grid.volume
        self.state = a.copy()
        self.imports = np.zeros_like(a)
        self.exports = np.zeros_like(a)
        cfg = dict(
            layout=asdict(layout),
            owner=owner,
            uptake=asdict(uptake) if uptake else None,
            releases=[asdict(r) for r in self.releases],
            forcing=forcing.identity,
        )
        cfg.update(
            {"inlet_measure": "kg dry air"}
            if inlet_mixing_ratio is not None
            else {}
        )
        if dispersion is not None:
            cfg["dispersion"] = dispersion.configuration()
        if surface is not None:
            cfg["surface"] = surface.identity
        self._init_particles(bed)
        digest = hashlib.sha256(
            json.dumps(cfg, sort_keys=True, allow_nan=False).encode()
        )
        digest.update(inlet.tobytes())
        digest.update(self.bed_residual.tobytes())
        if self._exact_free is not None and self.manual_records:
            # Different manual beds can have the same rounded residual.
            digest.update(str(self._exact_free.tolist()).encode())
        self.signature = digest.hexdigest()
        if self.gpu:
            for name in ("state", "imports", "exports", "inlet", "volume"):
                setattr(self, name, self._device_array(getattr(self, name)))
            self.neighbor = self._device_array(self.neighbor, wp.int32)
            self.scratch = wp.empty_like(self.state)
        if self.releases and self.dispersion:
            self.jump_neighbors = (
                self.neighbor
                if self.gpu
                else self._device_array(self.neighbor, wp.int32)
            )

    def _initial_inventory(self, inventory, n):
        """Require each nonzero initial lane to survive float64 storage."""
        source = np.asarray(inventory)
        stored = self.layout.validate(source, n)
        if _lost_nonzero(source, stored):
            raise ValueError("unrepresentable initial grid inventory")
        return stored

    @staticmethod
    def _prepare_inlet(volume, ratio, layout, n):
        """Return the measure, float64 table and schema 1 compatibility."""
        if volume is not None and ratio is not None:
            raise ValueError("specify only one inlet measure")
        measure = None
        values = 0.0
        if ratio is not None:
            measure, values = "mass", ratio
        elif volume is not None:
            measure, values = "volume", volume
        # Convert before broadcasting so the gather, substep products and
        # restart signature all use the same detached numeric forcing.
        source = np.array(values, copy=True)
        stored = _host_field(source, "invalid grid inventories")
        if _lost_nonzero(source, stored):
            raise ValueError("unrepresentable inlet value")
        table = np.broadcast_to(stored, (n, 6, layout.width))
        layout.validate(table.reshape(n * 6, -1), n * 6)
        # Schema 1 hashed the original bytes without recording their dtype.
        return measure, table, source.dtype == np.float64

    def _device_array(self, a, dtype=wp.float64):
        return wp.array(
            np.ascontiguousarray(a), dtype=dtype, device=self.device
        )

    def _reserve_bed(self, bed, manual):
        """Reserve only scheduled manual kg, independently of the patches."""
        self._exact_free = None
        if bed is not None:
            bed = np.array(bed, dtype=float)
            if bed.shape != manual.shape[1:] or not np.isfinite(bed).all():
                raise ValueError("bed cannot supply scheduled particles")
        if self.surface is not None:
            # Bound each stock and manual material lane before reduction.
            # Round the cutoff down before scaling it. A valid fraction
            # can slightly exceed one, and an implicit manual bed can
            # span several records. Neither bed grows during replay.
            stock = self.surface.remaining[0]
            terms = stock.size + manual.size + manual.shape[1]
            limit = np.nextafter(2.0**1023 / terms, 0.0)
            scale = max(
                1.0, max(max(d.fractions) for d in self.surface.classes)
            )
            if (
                stock.max() >= limit / scale
                or manual.max(initial=0) >= limit / max(1, len(manual))
                or (bed is not None and bed.max() >= limit)
            ):
                reserved = _exact_totals(manual)
                required = _rounded(reserved, "reserved material")
                if bed is not None and np.any(bed < required):
                    raise ValueError("bed cannot supply scheduled particles")
                # An implicit bed funds exactly the pending records. If
                # the declared stock matches a rounded-up reservation,
                # keep even the sub-spacing remainder after launch.
                self._exact_free = (
                    np.maximum(
                        Fraction(),
                        np.array(list(map(Fraction, bed))) - reserved,
                    )
                    if bed is not None
                    else reserved * 0
                )
                return _rounded(self._exact_free, "bed material")
        reserved = manual.sum(axis=0)
        if bed is None:
            bed = reserved
        if not np.isfinite(bed).all() or np.any(bed < reserved):
            raise ValueError("bed cannot supply scheduled particles")
        return bed - reserved

    def _init_particles(self, bed):
        grid = self.grid
        releases = self.releases
        ids = [r.particle.id for r in releases]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate particle ID")
        materials = (
            len(releases[0].particle.masses)
            if releases
            else len(bed)
            if bed is not None
            else len(self.surface.materials)
            if self.surface is not None
            else 0
        )
        if self.surface is not None and materials != len(
            self.surface.materials
        ):
            raise ValueError(
                "resolved particle and surface material order must match"
            )
        self.payload = np.zeros((len(ids), materials + 2))
        cells = []
        positions = []
        for i, r in enumerate(releases):
            p = r.particle
            if (
                type(r.interval) is not int
                or r.interval < -1
                or (
                    not isinstance(self.forcing, LiveGrid)
                    and r.interval >= len(self.forcing.frames)
                )
                or not np.isfinite(r.slip)
                or r.slip < 0
                or len(p.masses) != materials
            ):
                raise ValueError("invalid particle release")
            ref = np.array(p.position, dtype=float)
            ref[2] = grid.bounds[2][0] + (
                ref[2] - grid.ground(ref[0])
            ) / grid.jacobian(ref[0])
            cell = int(p.cell)
            if not 0 <= cell < len(grid.volume):
                raise ValueError("invalid release cell ID")
            ix = np.array(np.unravel_index(cell, grid.shape))
            lo = np.array(grid.bounds)[:, 0] + grid.spacing * ix
            if np.any(ref < lo - 1e-10) or np.any(
                ref > lo + grid.spacing + 1e-10
            ):
                raise ValueError("particle position disagrees with its cell")
            positions.append(np.clip(ref, lo, lo + grid.spacing))
            cells.append(cell)
            self.payload[i] = [
                p.count,
                p.count * p.charge,
                *np.multiply(p.count, p.masses),
            ]
        status = np.array(
            [int(r.interval < 0) for r in releases], dtype=np.int32
        )
        # The patch inventory independently funds every generated source slot.
        manual = self.payload[: self.manual_records, 2:][
            status[: self.manual_records] == 0
        ]
        self.bed_residual = self._reserve_bed(bed, manual)
        self.max_slip = max((r.slip for r in releases), default=0.0)
        if releases:
            self.positions = self._device_array(np.array(positions))
            self.cells = self._device_array(cells, wp.int32)
            self.status = self._device_array(status, wp.int32)
            self.event_time = self._device_array(np.full(len(ids), -1.0))
            self.slip = self._device_array([r.slip for r in releases])
            self.release = self._device_array(
                [r.interval for r in releases], wp.int32
            )
            self.p_inventory = self._device_array(self.payload)
            codes = {"closed": 0, "periodic": 1, "deposit": 2, "open": 3}
            self.bc = self._device_array(
                [codes[b] for b in grid.boundaries], wp.int32
            )
            self.jac = self._device_array(grid.jacobian(grid.coordinates[:, 0]))
            keys = self.dispersion.keys(ids) if self.dispersion else []
            self.dispersion_keys = self._device_array(keys, wp.uint64)
            if self.dispersion:
                self.edge_jac = self._device_array(grid.jacobian(grid.edges[0]))

    @staged
    def advance(self, host=None):
        """Transport and apply uptake once, rejecting unusable binned fields.

        A ValueError for inconsistent occupancy or unrepresentable particle
        mass leaves the run at the previous completed interval.
        """
        if self.index >= len(self.forcing.frames):
            raise ValueError("forcing exhausted")
        f = self.forcing.frames[self.index]
        return self._advance_frame(f, host)

    @staged
    def advance_interval(self, frame, host=None):
        """Accept one live host interval and retain forcing for exact replay."""
        if not isinstance(self.forcing, LiveGrid):
            raise TypeError("advance_interval requires a live grid binding")
        if (
            self.index != len(self.forcing.frames)
            or frame.start != self.forcing.times[-1]
        ):
            raise ValueError(
                "live host and grid must start at the same boundary"
            )
        f = validated_interval(self.grid, frame)
        if self.forcing.frames and not same_carrier(self.forcing.frames[0], f):
            raise ValueError("carrier measure differs from live history")
        end = self._advance_frame(f, host)
        self.forcing.commit(f)
        return end

    @staged
    def _advance_frame(self, f, host):
        self._require_consistent()
        if (host is not None) != (self.owner == "host"):
            raise ValueError(
                "supply transported fields exactly for a host-owned interval"
            )
        if self.inlet_measure is not None and self.inlet_measure != (
            "mass" if f.dry_air_mass is not None else "volume"
        ):
            raise ValueError("inlet measure differs from face forcing")
        duration = _interval_duration(f.start, f.end)
        dt = float(duration)
        outgoing = np.maximum(f.transfer, 0) + f.mixing
        incoming = np.maximum(-f.transfer, 0) + f.mixing
        measure = self.grid.volume if f.dry_air_mass is None else f.dry_air_mass
        # Limit total outgoing fraction, including all directional diffusion.
        with np.errstate(under="ignore"):
            cfl = np.max(outgoing.sum(axis=1) / measure) if host is None else 0
        sub, k, jumps = self._step_schedule(f, dt, cfl)
        host_data = self._validate_host(f, host) if host is not None else None
        self._faulted = True
        args = (host_data, outgoing, incoming, f.dry_air_mass, sub, duration)
        if self.layout.bins:
            self._stage_binned_fields(*args)
        else:
            self._advance_fields(*args)
        # Resolved releases are independent of the binned fields. Delay
        # their writes until the entire field update has passed validation.
        if self.releases:
            speed = self._device_array(f.speed)
            step_dt = dt / sub
            for i, clock in enumerate(_particle_clocks(f.start, f.end, sub)):
                self._advance_particles(i, clock, step_dt, speed, k, jumps)
        if self.gpu:
            wp.synchronize_device(self.device)
        self._faulted = False
        self.index += 1
        return f.end

    def _stage_binned_fields(self, *args):
        """Keep the accepted fields intact even across several buffer swaps."""
        candidate = copy(self)
        for name in ("state", "imports", "exports"):
            a = getattr(self, name)
            setattr(candidate, name, wp.clone(a) if self.gpu else a.copy())
        try:
            with np.errstate(over="raise", invalid="raise"):
                candidate._advance_fields(*args)
            candidate._validate_fields()
        except (ValueError, FloatingPointError) as exc:
            self._faulted = False
            raise ValueError(f"invalid binned grid interval: {exc}") from exc
        self.state = candidate.state
        self.imports = candidate.imports
        self.exports = candidate.exports
        if self.gpu:
            self.scratch = candidate.scratch

    def _validate_fields(self):
        """Check completed inventories without downloading CUDA fields."""
        if not self.gpu:
            self.layout.validate(self.state, len(self.grid.volume))
            return
        status = wp.zeros(1, dtype=wp.int32, device=self.device)
        wp.launch(
            kernels.check_inventory,
            len(self.grid.volume),
            [
                self.state,
                self.imports,
                self.exports,
                len(self.layout.gases),
                len(self.layout.bins),
                len(self.layout.materials),
                self.layout._mass_sum_limit,
                status,
            ],
            device=self.device,
        )
        code = status.numpy()[0]
        if code:
            raise ValueError(
                {
                    1: "invalid grid inventories or ledgers",
                    2: "particle number and material must occupy the same bins",
                    3: "unrepresentable per-particle mass",
                }[code]
            )

    def _advance_fields(self, host_data, outgoing, incoming, dry_mass, sub, dt):
        self._emit_binned()
        if host_data is not None:
            self._install_host(*host_data)
        elif not (outgoing.any() or incoming.any()):
            # Zero exchange is the identity, including subnormal inventories.
            selected("coupling.grid.exchange")
        else:
            # Keep interval totals when dividing a face by the substep
            # count would lose significant bits. Otherwise reuse the usual
            # precomputed transfers and their original rounding order.
            steps = 1
            if sub > 1:
                limit = sub * np.finfo(float).tiny
                if np.any((outgoing > 0) & (outgoing < limit)) or np.any(
                    (incoming > 0) & (incoming < limit)
                ):
                    steps = sub
                else:
                    outgoing = outgoing / sub
                    incoming = incoming / sub
            inlet = self.inlet
            if steps > 1 and self.inlet_measure is not None:
                inlet = self._substep_inlet(incoming, steps)
            measure = self.volume if dry_mass is None else dry_mass
            if self.gpu:
                if dry_mass is not None:
                    measure = self._device_array(dry_mass)
                outgoing = self._device_array(outgoing)
                incoming = self._device_array(incoming)
            for _ in range(sub):
                self._transport(outgoing, incoming, measure, steps, inlet)
        if self.uptake:
            self._apply_uptake(dt)

    def _substep_inlet(self, incoming, steps):
        """Prepare fixed exterior amounts for indivisible tiny transfers."""
        small = (
            (self.grid.neighbors < 0)
            & (incoming > 0)
            & (incoming < steps * np.finfo(float).tiny)
        )
        table = None
        for cell, side in zip(*np.nonzero(small), strict=True):
            share = Fraction(float(incoming[cell, side])) / steps
            if share == float(share):
                # The gather can multiply the exact share directly.
                continue
            if table is None:
                table = np.array(self._inlet_forcing, dtype=float, copy=True)
            # Round the exact product once. This private incoming array
            # supplies only a multiplier on exterior faces. Use unit weight
            # per step for the already computed amounts, leaving the
            # original forcing, internal faces and retention untouched.
            table[cell, side] = [
                float(share * Fraction(float(value)))
                for value in table[cell, side]
            ]
            incoming[cell, side] = steps
        if table is None:
            return self.inlet
        return self._device_array(table) if self.gpu else table

    def _step_schedule(self, f, dt, cfl):
        """Bound the outgoing fraction and stochastic first-contact step."""
        if self.releases:
            if not (
                0 < dt < np.inf
                and np.isfinite(float(f.start))
                and np.isfinite(float(f.end))
            ):
                raise ValueError("invalid float64 particle interval")
            rate = np.max(np.abs(f.speed), axis=0)
            rate[2] += self.max_slip / min(
                self.grid.jacobian(self.grid.coordinates[:, 0])
            )
            cfl = max(cfl, dt * np.max(rate / self.grid.spacing))
        k = np.zeros(3)
        jumps = None
        dispersion_steps = 1
        if self.dispersion and self.releases:
            k, jumps = self.dispersion.coefficients(self.grid, f)
            if jumps is not None:
                cfl = max(cfl, np.max(jumps.sum(axis=1)))
            if np.any(k) or (jumps is not None and np.any(jumps)):
                dispersion_steps = int(np.ceil(dt / self.dispersion.max_step))
        # Subnormal fractions already satisfy the bound without division.
        cfl_steps = 1 if cfl <= 0.8 else int(np.ceil(cfl / 0.8))
        sub = max(cfl_steps, dispersion_steps)
        if self.releases and dt / sub == 0:
            raise ValueError("particle substep rounds to zero in float64")
        if jumps is not None:
            jumps = self._device_array(jumps / sub)
        return sub, k, jumps

    def _advance_particles(self, i, clock, step_dt, speed, k, jumps):
        """Traverse physical boundaries, then sample mapped mixing faces."""
        g = self.grid
        start, residual, end = clock
        wp.launch(
            kernels.move_particles,
            len(self.releases),
            [
                self.index,
                i,
                self.dispersion_keys,
                wp.vec3d(*k),
                start,
                residual,
                end,
                step_dt,
                wp.vec3i(*g.shape),
                wp.vec3d(*np.asarray(g.bounds)[:, 0]),
                wp.vec3d(*g.spacing),
                self.bc,
                self.jac,
                speed,
                self.slip,
                self.release,
                self.positions,
                self.cells,
                self.status,
                self.event_time,
            ],
            device=self.device,
        )
        if jumps is not None:
            wp.launch(
                kernels.diffuse_cells,
                len(self.releases),
                [
                    self.index,
                    i,
                    end,
                    self.dispersion_keys,
                    jumps,
                    self.jump_neighbors,
                    wp.vec3i(*g.shape),
                    wp.vec3d(*np.asarray(g.bounds)[:, 0]),
                    wp.vec3d(*g.spacing),
                    self.edge_jac,
                    self.bc,
                    self.positions,
                    self.cells,
                    self.status,
                    self.event_time,
                ],
                device=self.device,
            )

    def _emit_binned(self):
        if self.surface is not None and self.surface.representation == "binned":
            increment = self.surface.field_increment(
                self.index, self.layout, len(self.grid.volume)
            )
            if self.gpu:
                wp.launch(
                    kernels.accumulate,
                    self.state.shape,
                    [self.state, self._device_array(increment)],
                    device=self.device,
                )
            else:
                self.state += increment

    def _apply_uptake(self, dt):
        rate = self.uptake.rate
        # Leave a count without material untouched for interval validation.
        # Adding product would hide the mismatch created by transport.
        gas, num, mat = self.lanes
        gases = len(self.layout.gases)
        width = len(self.layout.materials)
        first = gases + len(self.layout.bins) + (num - gases) * width
        stop = first + width
        if self.gpu:
            factors = _uptake_factors(rate, dt)
            wp.launch(
                kernels._uptake_occupied,
                len(self.grid.volume),
                [self.state, gas, num, mat, *factors, first, stop],
                device=self.device,
            )
        else:
            occupied = (self.state[:, num] > 0) & np.any(
                self.state[:, first:stop] > 0, axis=1
            )
            retain, fraction, scale, refine = _uptake_partition(rate, dt)
            initial = self.state[occupied, gas]
            with np.errstate(under="ignore"):
                # Round the smaller mass before taking its complement.
                small = initial * fraction
                if retain:
                    small *= scale
                small = np.asarray(small, dtype=initial.dtype)
            if refine:
                # For survival, bound the initial inventory so both
                # masses share the minimum spacing and subtraction is
                # exact. For transfer, include estimates rounded to zero.
                tiny = (
                    initial <= 2 * np.finfo(float).tiny
                    if retain
                    else small <= kernels._TRANSFER_LIMIT_KG
                ) & (initial > 0)
                if np.any(tiny):
                    small[tiny] = _weak_product(
                        initial[tiny], _uptake_units(rate, dt, retain)
                    )
            large = initial - small
            self.state[occupied, gas] = small if retain else large
            self.state[occupied, mat] += large if retain else small
        selected("coupling.grid.uptake")

    def _validate_host(self, f, h):
        # NumPy scalar equality can round an integer to the forcing time.
        if (_clock_value(h.start), _clock_value(h.end)) != (f.start, f.end):
            raise ValueError("host and aerosol interval endpoints must match")
        n = len(self.grid.volume)
        # Host transport supplies extensive lanes. As for internal transport,
        # the final mass per particle is known only after local uptake.
        a = self.layout._validate(h.inventories, n, before_uptake=True)
        imp = _host_field(h.imports, "invalid host boundary ledgers")
        exp = _host_field(h.exports, "invalid host boundary ledgers")
        if any(
            v.shape != a.shape or not np.isfinite(v).all() or np.any(v < 0)
            for v in (imp, exp)
        ):
            raise ValueError("invalid host boundary ledgers")
        previous = self._field_total(self.state)
        received = previous + imp.sum(axis=0)
        accounted = a.sum(axis=0) + exp.sum(axis=0)
        # The relative tolerance itself can round to zero for trace gas.
        with np.errstate(under="ignore"):
            balanced = np.allclose(received, accounted, rtol=1e-11, atol=0)
        if not balanced:
            raise ValueError(
                "host inventories disagree with boundary transfers"
            )
        return a, imp, exp

    def _install_host(self, a, imp, exp):
        if self.gpu:
            self.state.assign(a)
            for ledger, increment in ((self.imports, imp), (self.exports, exp)):
                wp.launch(
                    kernels.accumulate,
                    ledger.shape,
                    [ledger, self._device_array(increment)],
                    device=self.device,
                )
        else:
            self.state[:] = a
            self.imports += imp
            self.exports += exp

    def _transport(self, outgoing, incoming, measure, steps, inlet):
        # Provisional until the entire interval, including sync, succeeds.
        selected("coupling.grid.exchange")
        if self.gpu:
            inputs = [
                self.neighbor,
                incoming,
                outgoing,
                measure,
                inlet,
                self.state,
                self.scratch,
                self.imports,
                self.exports,
            ]
            kernel = kernels.transport
            if steps > 1:
                kernel = kernels.transport_interval
                inputs.append(float(steps))
            wp.launch(kernel, self.state.shape, inputs, device=self.device)
            self.state, self.scratch = self.scratch, self.state
            return
        with np.errstate(under="ignore"):
            retained = 1 - outgoing.sum(axis=1) / measure / steps
            new = self.state * retained[:, None]
        for side in range(6):
            nb = self.neighbor[:, side]
            valid = (nb >= 0) & (incoming[:, side] > 0)
            if np.any(valid):
                donors = nb[valid]
                new[valid] += _face_amount(
                    incoming[valid, side],
                    measure[donors],
                    self.state[donors],
                    steps,
                )
            external = nb < 0
            if not np.any(external):
                continue
            inflow = incoming[external, side, None]
            with np.errstate(under="ignore"):
                if steps == 1:
                    added = inflow * inlet[external, side]
                else:
                    added = (inflow / steps) * inlet[external, side]
            new[external] += added
            self.imports[external] += added
            self.exports[external] += _face_amount(
                outgoing[external, side],
                measure[external],
                self.state[external],
                steps,
            )
        self.state = new

    def _require_consistent(self):
        if self._faulted:
            raise RuntimeError(
                "incomplete grid step; restore a completed checkpoint"
            )

    def _history_id(self, index):
        if isinstance(self.forcing, LiveGrid) and index:
            from particula.coupling.flow_replay import GridReplay

            return GridReplay(
                self.grid, self.forcing.frames[:index], self.forcing.provenance
            ).identity
        return self.forcing.identity

    def _read(self, a):
        return a.numpy() if self.gpu else a.copy()

    def _field_total(self, a):
        if not self.gpu:
            return a.sum(axis=0)
        total = wp.zeros(
            self.layout.width, dtype=wp.float64, device=self.device
        )
        wp.launch(kernels.field_totals, a.shape, [a, total], device=self.device)
        return total.numpy()

    def budget(self):
        """Reduce fields and resolved count, charge and kg by fate.

        With manual records, exact bed accounting also sums pending count,
        charge and material mass across manual and surface records.

        Raises:
            RuntimeError: A grid step is incomplete.
            FloatingPointError: In exact accounting, a pending value is
                nonfinite or converting a total to float64 overflows.
                Pending count or charge can overflow even when bed mass fits.
        """
        self._require_consistent()
        result = {}
        for name in ("state", "imports", "exports"):
            a = getattr(self, name)
            result[name] = self._field_total(a)
        totals = np.zeros((4, self.payload.shape[1]))
        if self.releases:
            device_total = self._device_array(totals)
            wp.launch(
                kernels.particle_totals,
                self.payload.shape,
                [self.status, self.p_inventory, device_total],
                device=self.device,
            )
            totals = device_total.numpy()
        for key, row in zip(
            ("pending", "airborne", "deposited", "escaped"), totals, strict=True
        ):
            result[key] = row
        if self.surface is None:
            result["bed_mass"] = self.bed_residual + totals[0, 2:]
            return result

        remaining = self.surface.remaining[self.index]
        result["surface_bed_kg"] = remaining.copy()
        result["surface_emitted_kg"] = self.surface._cumulative[
            self.index
        ].copy()
        fractions = np.array([d.fractions for d in self.surface.classes])
        # Future surface slots are already in the patch balances. Only
        # pending manual records belong to the independent bed.
        if self._exact_free is None and self.surface.representation == "binned":
            manual_kg = totals[0, 2:]
        else:
            manual = self.releases[: self.manual_records]
            pending = self.payload[: self.manual_records, 2:][
                [r.interval >= self.index for r in manual]
            ]
            manual_kg = (
                _exact_totals(pending)
                if self._exact_free is not None
                else pending.sum(axis=0)
            )
        if self._exact_free is not None:
            exact = np.frompyfunc(surface_emission._binary_fraction, 1, 1)
            bed = self._exact_free + manual_kg
            bed += _exact_totals(remaining) @ exact(fractions)
            result["bed_mass"] = _rounded(bed, "bed material")
            if self.manual_records:
                # Device addition can overflow even for finite reservations.
                # The pending diagnostic includes both sources of slots.
                rows = self.payload[
                    [r.interval >= self.index for r in self.releases]
                ]
                result["pending"] = _rounded(
                    _exact_totals(rows), "pending inventory"
                )
        else:
            bed = self.bed_residual + manual_kg
            result["bed_mass"] = bed + np.asarray(
                remaining.sum(axis=0) @ fractions, dtype=float
            )
        return result

    def snapshot(self):
        """Download fields, stable IDs, xyz and event times."""
        self._require_consistent()
        data = {
            k: self._read(getattr(self, k))
            for k in ("state", "imports", "exports")
        }
        if self.releases:
            data.update(
                {
                    k: getattr(self, k).numpy().copy()
                    for k in ("positions", "cells", "status", "event_time")
                }
            )
            data["world"] = self.grid.world(data["positions"])
            data["ids"] = np.array([r.particle.id for r in self.releases])
        return data

    def checkpoint(self, path):
        """Write a completed boundary, recording explicit inlet precision."""
        data = self.snapshot()
        data["bed_mass"] = self.bed_residual.copy()
        if self.releases:
            data["bed_mass"] = self._checkpoint_bed(data["status"] == 0)
        if self.surface is not None:
            data["surface_bed_kg"] = self.surface.remaining[self.index]
            if self.surface.moving is not None:
                data["surface_moving"] = self.surface.moving[self.index]
        data.pop("world", None)
        inlet = {}
        if self.inlet_measure is not None:
            inlet["inlet_dtype"] = self._inlet_forcing.dtype.str
        save_archive(
            path,
            dict(
                schema=2 if inlet else 1,
                dispersion=self.dispersion.configuration()
                if self.dispersion
                else None,
                index=self.index,
                signature=self.signature,
                history=self._history_id(self.index),
                **inlet,
            ),
            **data,
        )

    def restore(self, path):
        """Restore matching state at an accepted interval boundary.

        Schema 1 did not record inlet dtype. Only use a legacy checkpoint
        with the original native-order float64 inlet or no prescribed inlet.
        Replay if the original dtype is unknown.
        """
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            idx = meta["index"]
            schema = meta["schema"]
            compatible_inlet = (
                schema == 1 and self._legacy_inlet and "inlet_dtype" not in meta
            ) or (
                schema == 2
                and self.inlet_measure is not None
                and meta.get("inlet_dtype") == self._inlet_forcing.dtype.str
            )
            if (
                not compatible_inlet
                or meta.get("dispersion")
                != (
                    self.dispersion.configuration() if self.dispersion else None
                )
                or meta["signature"] != self.signature
                or type(idx) is not int
                or not 0 <= idx <= len(self.forcing.frames)
                or meta["history"] != self._history_id(idx)
            ):
                raise ValueError("checkpoint configuration or time mismatch")
            if self.surface is not None:
                self._check_checkpoint_surface(archive, idx)
            names = ["state", "imports", "exports"]
            if self.releases:
                names += ["positions", "cells", "status", "event_time"]
            values = {k: archive[k] for k in names}
            bed_mass = archive["bed_mass"]
            if self.releases and archive["ids"].tolist() != [
                r.particle.id for r in self.releases
            ]:
                raise ValueError("checkpoint particle IDs do not match")
        for k, v in values.items():
            if v.shape != getattr(self, k).shape or not np.isfinite(v).all():
                raise ValueError("invalid checkpoint array")
        self.layout.validate(values["state"], len(self.grid.volume))
        if np.any(values["imports"] < 0) or np.any(values["exports"] < 0):
            raise ValueError("invalid checkpoint boundary inventories")
        self._check_checkpoint_particles(values, bed_mass, idx)
        for k, v in values.items():
            a = getattr(self, k)
            if isinstance(a, np.ndarray):
                a[:] = v
            else:
                a.assign(v)
        self.index = idx
        self._faulted = False

    def _check_checkpoint_surface(self, archive, idx):
        if not np.array_equal(
            archive["surface_bed_kg"], self.surface.remaining[idx]
        ):
            raise ValueError(
                "checkpoint surface bed disagrees with source phase"
            )
        # Like bed mass, motion is precomputed for the entire replay.
        # Restore the cursor only after checking the saved boundary.
        if self.surface.moving is not None:
            motion = archive.get("surface_moving")
            if (
                motion is None
                or motion.dtype != np.bool_
                or not np.array_equal(motion, self.surface.moving[idx])
            ):
                raise ValueError(
                    "checkpoint sand motion disagrees with source phase"
                )

    def _checkpoint_bed(self, pending):
        """Sum reserved material identically for checkpoint and restore."""
        kg = self.payload[pending, 2:]
        if self._exact_free is None:
            return self.bed_residual + kg.sum(axis=0)
        if not self.manual_records:
            # Keep existing finite surface-only checkpoints bitwise stable.
            with np.errstate(over="ignore"):
                total = self.bed_residual + kg.sum(axis=0)
            if np.isfinite(total).all():
                return total
        return _rounded(
            self._exact_free + _exact_totals(kg), "reserved material"
        )

    def _check_checkpoint_particles(self, values, bed_mass, index):
        expected = self.bed_residual.copy()
        if self.releases:
            cells, fates = values["cells"], values["status"]
            if (
                cells.dtype.kind not in "iu"
                or fates.dtype.kind not in "iu"
                or np.any((cells < 0) | (cells >= len(self.grid.volume)))
                or np.any((fates < 0) | (fates > 3))
            ):
                raise ValueError("invalid checkpoint particle state")
            pending = np.array([r.interval >= index for r in self.releases])
            if not np.array_equal(pending, fates == 0):
                raise ValueError("checkpoint disagrees with launch schedule")
            expected = self._checkpoint_bed(pending)
            events = values["event_time"]
            # A wide clock can round outward when stored as a float64
            # event. Accept that boundary without adding to the legacy
            # tolerance or changing the forcing history.
            last = self.forcing.times[index]
            latest = max(last + 1e-12, float(last))
            if (
                np.any(events[fates < 2] != -1)
                or np.any(events[fates >= 2] < float(self.forcing.times[0]))
                or np.any(events[fates >= 2] > latest)
            ):
                raise ValueError("invalid particle event times")
            keys = np.stack(np.unravel_index(cells, self.grid.shape), axis=1)
            low = np.asarray(self.grid.bounds)[:, 0] + keys * self.grid.spacing
            local = (values["positions"] - low) / self.grid.spacing
            if np.any(local < -1e-9) or np.any(local > 1 + 1e-9):
                raise ValueError(
                    "checkpoint positions disagree with grid cells"
                )
        if not np.array_equal(expected, bed_mass):
            raise ValueError(
                "checkpoint bed inventory disagrees with particles"
            )
