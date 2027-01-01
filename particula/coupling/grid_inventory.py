"""Conservative grid inventories and native discrete boxes."""

import fractions
from dataclasses import dataclass
from decimal import Decimal

import numpy as np


def _host_field(values, error):
    """Keep a negative host value from rounding to an admissible zero."""
    field = np.asarray(values)
    if field.dtype == np.float64:
        return field
    if field.dtype.type is np.longdouble and np.any(field < 0):
        raise ValueError(error)
    # Object arrays retain the precision of their individual scalars.
    if field.dtype == object and any(
        isinstance(value, np.longdouble) and value < 0 for value in field.flat
    ):
        raise ValueError(error)
    # Positive trace amounts may round to a subnormal mass or to zero.
    with np.errstate(under="ignore"):
        return np.asarray(field, dtype=float)


def _lost_nonzero(source, stored):
    """Check whether conversion erased a nonzero inventory or inlet value."""
    if source is stored:
        return False
    while (names := source.dtype.names) and len(names) == 1:
        # Compare the field at its original precision. Each record must
        # supply one scalar per stored lane, even for a size-one subarray.
        source = source[names[0]].reshape(stored.shape)
    if source.dtype.kind not in "OSUT":
        return np.any((source != 0) & (stored == 0))

    # NumPy already accepted the text. Only the significand determines
    # zero, even if the exponent lies outside the range of longdouble.
    for value in source[stored == 0]:
        # Object arrays can hold text in a single zero-dimensional array.
        if (
            isinstance(value, np.ndarray)
            and value.ndim == 0
            and value.dtype.kind in "OSUT"
        ):
            value = value.item()
        if isinstance(value, memoryview):
            value = value.tobytes()
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("ascii")
        if isinstance(value, str):
            value = Decimal(value.lower().partition("e")[0])
        if value != 0:
            return True
    return False


@dataclass(frozen=True)
class InventoryLayout:
    """Ordered gases, dry size classes and particle materials.

    Lanes contain extensive gas kg, then represented counts by bin, then
    particulate kg in bin-major/material-minor order. Native discrete boxes
    store gas kg/m³, represented counts and kg per individual particle.
    """

    gases: tuple
    bins: tuple = ()
    materials: tuple = ()

    def __post_init__(self):
        """Require unique named lanes and coherent bin/material axes."""
        for name in ("gases", "bins", "materials"):
            seq = tuple(getattr(self, name))
            if len(set(seq)) != len(seq) or any(
                not isinstance(s, str) or not s.strip() for s in seq
            ):
                raise ValueError("inventory names must be unique and nonempty")
            object.__setattr__(self, name, seq)
        if bool(self.bins) != bool(self.materials) or not (
            self.gases or self.bins
        ):
            raise ValueError("supply gases or paired bins and materials")

    @property
    def width(self):
        """Number of extensive lanes per cell."""
        return len(self.gases) + len(self.bins) * (1 + len(self.materials))

    def validate(self, inventory, n):
        """Require matching occupancy and representable per-particle masses."""
        return self._validate(inventory, n)

    @property
    def _mass_sum_limit(self):
        """Leave room for rounding in both serial and native reductions."""
        # Each addition rounds by at most half an epsilon relatively.
        # Allow for two orders of summation with at most n - 1 additions.
        info = np.finfo(float)
        return info.max * (1 - (len(self.materials) - 1) * info.eps)

    def _check_mass_sum(self, masses, counts):
        """Check native totals and match Warp near the overflow boundary."""
        total = np.sum(masses, axis=-1)
        if not np.isfinite(total).all():
            raise ValueError("unrepresentable total per-particle mass")
        if len(self.materials) < 3:
            return
        # Only occupied bins near overflow need the serial sum as well.
        near = (counts[..., 0] > 0) & (total > np.finfo(float).max / 2)
        if np.any(near):
            rows = masses[near]
            serial = np.cumsum(rows, axis=-1)[:, -1]
            if np.any(
                (np.count_nonzero(rows, axis=-1) > 2)
                & (serial > self._mass_sum_limit)
            ):
                raise ValueError("unsafe per-particle mass near overflow")

    def _validate(self, inventory, n, mass_out=None, *, before_uptake=False):
        """Check extensive lanes and, at completed boundaries, native masses."""
        a = _host_field(inventory, "invalid grid inventories")
        if (
            a.shape != (n, self.width)
            or not np.isfinite(a).all()
            or np.any(a < 0)
        ):
            raise ValueError("invalid grid inventories")
        if self.bins:
            g, b = len(self.gases), len(self.bins)
            counts = a[:, g : g + b, None]
            mass = a[:, g + b :].reshape(n, b, len(self.materials))
            if np.any(
                (counts == 0) != np.all(mass == 0, axis=2, keepdims=True)
            ):
                raise ValueError(
                    "particle number and material must occupy the same bins"
                )
            if before_uptake:
                return a
            if mass_out is None:
                mass_out = np.zeros_like(mass)
            with np.errstate(over="ignore", under="ignore"):
                np.divide(mass, counts, out=mass_out, where=counts > 0)
                self._check_mass_sum(mass_out, counts)
            if np.any((mass > 0) & (mass_out == 0)):
                raise ValueError("unrepresentable per-particle mass")
        return a

    def _check_native(self, grid, gas, particles):
        n = len(grid.volume)
        if (
            tuple(gas.name) != self.gases
            or gas.concentration.shape != (n, len(self.gases))
            or particles.distribution_type != "discrete"
            or particles.masses.shape
            != (n, len(self.bins), len(self.materials))
            or particles.volume.shape != (n,)
            or not np.all(np.isfinite(particles.volume))
            or np.any(particles.volume <= 0)
            or np.any(particles.charge)
        ):
            raise ValueError(
                "need matching neutral discrete boxes and named gases"
            )

    def pack(self, grid, gas, particles):
        """Convert native neutral discrete boxes to extensive quantities.

        Gas mass (kg) can be subnormal. Raise ValueError if a nonzero gas
        concentration (kg/m³) would give zero mass in the physical cell.
        """
        self._check_native(grid, gas, particles)
        vol = grid.volume[:, None]
        counts, mass = _pack_particles(particles, grid.volume)
        with np.errstate(under="ignore"):
            gas_mass = gas.concentration * vol
        inventory = self.validate(
            np.column_stack((gas_mass, counts, mass.reshape(len(vol), -1))),
            len(vol),
        )
        stored_gas = inventory[:, : len(self.gases)]
        if np.any((gas.concentration != 0) & (stored_gas == 0)):
            raise ValueError("unrepresentable gas inventory")
        return inventory

    def unpack(self, grid, inventory, gas, particles):
        """Return detached native copies or raise ValueError on range loss.

        Nonzero gas masses, counts and material masses must survive
        float64 storage before conversion to native quantities.
        """
        self._check_native(grid, gas, particles)
        n = len(grid.volume)
        gas, particles = gas.copy(), particles.copy()
        inventory = np.asarray(inventory)
        a = self._validate(inventory, n, particles.masses)
        if _lost_nonzero(inventory, a):
            raise ValueError("unrepresentable gas or particle inventory")
        g, b = len(self.gases), len(self.bins)
        counts = a[:, g : g + b]
        with np.errstate(over="ignore", under="ignore"):
            gas.concentration[:] = a[:, :g] / grid.volume[:, None]
            # Direct multiplication rounds a subnormal population only
            # once. Split exponents only where the ratio itself loses range.
            ratio = particles.volume / grid.volume
            rescale = ~np.isfinite(ratio) | (ratio < np.finfo(float).tiny)
            np.multiply(
                counts,
                ratio[:, None],
                out=particles.population,
                where=~rescale[:, None],
            )
            if np.any(rescale):
                count, count_exp = np.frexp(counts[rescale])
                sample, sample_exp = np.frexp(particles.volume[rescale])
                cell, cell_exp = np.frexp(grid.volume[rescale])
                particles.population[rescale] = np.ldexp(
                    count * (sample / cell)[:, None],
                    count_exp + (sample_exp - cell_exp)[:, None],
                )
        if not np.isfinite(gas.concentration).all() or np.any(
            (a[:, :g] > 0) & (gas.concentration == 0)
        ):
            raise ValueError("unrepresentable gas concentration")
        if not np.isfinite(particles.population).all() or np.any(
            (counts > 0) & (particles.population == 0)
        ):
            raise ValueError("unrepresentable target sample population")
        particles.validate_representation()
        return gas, particles


@dataclass(frozen=True)
class Uptake:
    """First-order gas uptake (s⁻¹) into one occupied particle class.

    After transport, cells with both count and material in the named bin
    retain a gas fraction `exp(-rate * dt)` over the full interval of
    `dt` seconds. The balance goes to the named material. Read the gas
    and product inventories (kg per cell) separately. Computing a small
    remainder or transfer by subtraction can erase it through rounding.
    """

    gas: str
    size_bin: str
    material: str
    rate: float

    def bind(self, layout):
        """Resolve named lanes once before transport."""
        if not np.isfinite(self.rate) or self.rate < 0:
            raise ValueError("uptake rate must be finite and nonnegative")
        b = layout.bins.index(self.size_bin)
        m = layout.materials.index(self.material)
        g = len(layout.gases)
        return (
            layout.gases.index(self.gas),
            g + b,
            g + len(layout.bins) + b * len(layout.materials) + m,
        )


def _pack_particles(particles, cell_volume):
    """Scale native bin counts and material masses to physical cells."""
    population = particles.population
    masses = particles.masses
    info = np.finfo(float)
    with np.errstate(over="ignore", under="ignore"):
        ratio = cell_volume / particles.volume
        extreme = (ratio < info.tiny) | ~np.isfinite(ratio)
        counts = population * np.where(extreme, 1.0, ratio)[:, None]
        # Skip provisional overflows even for zero-mass material lanes.
        mass = masses * np.where(np.isfinite(counts), counts, 0.0)[:, :, None]

    # Near the range limits, rounding the ratio or count first can change
    # which lanes survive. Round each final amount from the original inputs.
    # Include the top binade: successive roundings can hide overflow
    # even when the provisional result lies below the largest float.
    high = info.max / 2
    at_limit = (masses != 0) & ((mass < info.tiny) | (mass >= high))
    retry = (population != 0) & (
        extreme[:, None]
        | (counts < info.tiny)
        | (counts >= high)
        | np.any(at_limit, axis=2)
    )
    for row, slot in zip(*np.nonzero(retry), strict=True):
        try:
            count = (
                fractions.Fraction(float(population[row, slot]))
                * fractions.Fraction(float(cell_volume[row]))
                / fractions.Fraction(float(particles.volume[row]))
            )
            counts[row, slot] = float(count)
            mass[row, slot] = [
                float(count * fractions.Fraction(float(value)))
                for value in masses[row, slot]
            ]
        except OverflowError as exc:
            raise ValueError(
                "unrepresentable cell count or material mass"
            ) from exc
    if np.any((population != 0) & (counts == 0)):
        raise ValueError("unrepresentable cell count")
    if np.any((counts[:, :, None] > 0) & (masses != 0) & (mass == 0)):
        raise ValueError("unrepresentable cell material mass")
    return counts, mass
