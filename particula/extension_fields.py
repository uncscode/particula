"""Explicit descriptors and storage for persistent user simulation fields."""

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from math import fsum
from types import MappingProxyType

import numpy as np

_LAYOUTS = {
    ("box",),
    ("box", "particle"),
    ("box", "gas_species"),
    ("box", "particle_species"),
    ("box", "particle", "particle_species"),
}
_DTYPES = {np.dtype("float64"), np.dtype("int32"), np.dtype("int64")}


@dataclass(frozen=True)
class FieldSpec:
    """Describe persistent state; units are metadata, not a conversion rule.

    Particle policies are passive or additive per physical particle. Births
    use initial_value, while retired slots use zero. Bounds apply to active
    state; finite values are always required.
    """

    name: str
    axes: tuple[str, ...]
    units: str
    dtype: str = "float64"
    initial_value: float = 0.0
    minimum: float | None = None
    maximum: float | None = None
    particle_policy: str = "passive"
    version: int = 1

    def __post_init__(self):  # noqa: C901
        """Reject ambiguous schemas before allocating storage."""
        if not isinstance(self.name, str) or "." not in self.name:
            raise ValueError("field name must be namespaced")
        if self.name.split(".")[0] in {
            "particles",
            "gas",
            "environment",
            "__field_ledger__",
        }:
            raise ValueError("field namespace conflicts with native state")
        if any(not part.isidentifier() for part in self.name.split(".")):
            raise ValueError("field name must contain identifier components")
        if type(self.axes) is not tuple or self.axes not in _LAYOUTS:
            raise ValueError("unsupported field axes")
        if not isinstance(self.units, str) or not self.units.strip():
            raise ValueError("field units must be explicit")
        dtype = np.dtype(self.dtype)
        if dtype not in _DTYPES:
            raise ValueError("unsupported field dtype")
        object.__setattr__(self, "dtype", dtype.name)
        if self.particle_policy not in ("passive", "additive"):
            raise ValueError("unsupported particle field policy")
        if self.particle_policy == "additive" and (
            "particle" not in self.axes or dtype != np.dtype("float64")
        ):
            raise ValueError("additive fields require float64 particle values")
        if type(self.version) is not int or self.version != 1:
            raise ValueError("unsupported field schema version")
        for value in (self.initial_value, self.minimum, self.maximum):
            if value is not None and not np.isfinite(value):
                raise ValueError("field defaults and bounds must be finite")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("field bounds are reversed")
        self.validate(np.asarray(self.initial_value))
        if dtype.kind == "i":
            limits = np.iinfo(dtype)
            if (
                self.initial_value != int(self.initial_value)
                or not limits.min <= self.initial_value <= limits.max
            ):
                raise ValueError("initial value is not representable")

    def validate(self, values):
        """Check finite values and declared physical bounds."""
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{self.name} contains nonfinite values")
        if self.minimum is not None and np.any(values < self.minimum):
            raise ValueError(f"{self.name} is below its minimum")
        if self.maximum is not None and np.any(values > self.maximum):
            raise ValueError(f"{self.name} exceeds its maximum")


def _merger_sum(terms):
    """Retain cancellation even if a partial sum exceeds float64 range."""
    try:
        return fsum(terms)
    except OverflowError:
        # The exact sum can still be finite after a later opposite sign.
        try:
            return float(sum(map(Fraction, terms)))
        except OverflowError as error:
            raise ValueError("particle merger overflow") from error


def _merge_additive(values, donor, recipient):
    """Merge disjoint slots in a staged scalar or vector array for one box."""
    donor = np.atleast_1d(donor)
    recipient = np.atleast_1d(recipient)
    if donor.size == 0:
        return
    if values.ndim == 1:
        values = values[:, None]
    order = np.argsort(recipient, kind="stable")
    ordered = donor[order]
    targets = recipient[order]
    starts = np.r_[0, np.flatnonzero(targets[1:] != targets[:-1]) + 1]
    counts = np.diff(starts, append=len(order))
    single = counts == 1
    first = starts[single]
    with np.errstate(over="ignore", invalid="ignore"):
        values[targets[first]] += values[ordered[first]]

    # Never round the recipient between donors. A later cancellation can
    # expose bits lost even in the first addition.
    for start, count in zip(starts[~single], counts[~single], strict=True):
        target = targets[start]
        group = ordered[start : start + count]
        terms = values[np.append(group, target)]
        values[target] = [_merger_sum(column) for column in terms.T]
    values[donor] = 0


def _tracer_inventory_matches(before, source, after, means):
    """Check each net, including product roundoff when signs cancel."""
    for values, replacements in zip(source.T, means.T, strict=True):
        old = before * values
        new = after * replacements
        for terms, tags in ((old, values), (new, replacements)):
            if not np.all(np.isfinite(terms)) or np.any(
                (tags != 0) & (np.abs(terms) < np.finfo(float).tiny)
            ):
                return False
        try:
            initial = fsum(old)
            final = fsum(new)
            gross = fsum(abs(old)) + fsum(abs(new))
        except OverflowError:
            return False
        # Leave room for rounding both the products and the rounded sums.
        # Only ambiguous balances need exact arithmetic on the binary inputs.
        error = abs(final - initial)
        tolerance = 1e-12 * abs(initial)
        margin = 4 * np.finfo(float).eps * gross
        if error + margin <= tolerance:
            continue
        if error > tolerance + margin:
            return False
        exact_before = _exact_inventory(before, values)
        exact_after = _exact_inventory(after, replacements)
        if abs(exact_after - exact_before) > abs(exact_before) / 10**12:
            return False
    return True


def _exact_inventory(counts, tags):
    """Sum exact binary64 products for an ill-conditioned CPU check."""
    return sum(
        Fraction(count) * Fraction(tag)
        for count, tag in zip(counts, tags, strict=True)
    )


def _tracer_means(weights, source, starts, counts):
    """Preserve small contributions within each replacement and channel."""
    lower = np.minimum.reduceat(source, starts)
    upper = np.maximum.reduceat(source, starts)
    terms = weights[:, None] * source
    means = np.add.reduceat(terms, starts) / counts[:, None]
    # Keep ordinary single donors and pairs vectorized. Longer groups need
    # accurate sums, and opposite signs can expose product roundoff as well.
    stops = np.append(starts[1:], len(weights))
    mixed = (lower < 0) & (upper > 0)
    try:
        for rank, channel in np.argwhere(
            mixed | ((stops - starts)[:, None] > 2)
        ):
            group = slice(starts[rank], stops[rank])
            if mixed[rank, channel]:
                exact = _exact_inventory(weights[group], source[group, channel])
                means[rank, channel] = float(exact / Fraction(counts[rank]))
            else:
                total = fsum(terms[group, channel])
                means[rank, channel] = total / counts[rank]
    except OverflowError as exc:
        raise ValueError("particle tracer resampling overflow") from exc
    if not np.all(np.isfinite(means)):
        raise ValueError("particle tracer resampling overflow")
    # A weighted mean lies in its donors' range, even at a declared bound.
    bounded = np.clip(means, lower, upper)
    # Opposite errors can cancel across survivors. Check subnormal, zero
    # and clipped means against the exact local sum. Constants are exact.
    uncertain = (lower != upper) & (
        (np.abs(means) < np.finfo(float).tiny) | (bounded != means)
    )
    for rank, channel in np.argwhere(uncertain):
        group = slice(starts[rank], stops[rank])
        exact = _exact_inventory(weights[group], source[group, channel])
        weight = Fraction(counts[rank])
        if bounded[rank, channel] != means[rank, channel]:
            # Rounding equal counts can leave a different total overlap in
            # the last group. Recover its convex mean before checking it.
            weight = sum(map(Fraction, weights[group]))
            bounded[rank, channel] = float(exact / weight)
        stored = weight * Fraction(bounded[rank, channel])
        if abs(stored - exact) * 10**12 > abs(exact):
            raise ValueError("particle tracer resampling lost local inventory")
    return bounded


def _bounded_removal(terms, prior):
    """Return a well-conditioned net or request exact recomputation."""
    # Bound the addition depth independently of NumPy's reduction order
    # and the stride of a vector channel. Only the temporary terms change.
    info = np.finfo(float)
    size = terms.size
    depth = (size - 1).bit_length()
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        gross = abs(prior) + np.sum(np.abs(terms)) + size * info.tiny
        while size > 1:
            half = (size + 1) // 2
            terms[: size - half] += terms[half:size]
            size = half
        total = prior + terms[0]

        # One subtraction, one product, at most depth pairwise adds and
        # one ledger add per path. For k = depth + 3 and u = eps/2,
        # k*u/(1-k*u) bounds the accumulated relative factors. Even
        # serial summation of the magnitudes retains at least 1-n*u
        # of their sum, above 7/8 under the size guard. Thus 2*k*u
        # covers both bounds, with tiny per term for subnormal errors.
        # Compare at 5e-14 relative to the net, keeping headroom inside
        # the 1e-12 inventory tolerance. Scale the bound up near zero.
        margin = info.eps * (depth + 3) * gross
        if (
            terms.size * info.eps < 0.25
            and gross < info.max / 2
            and margin * 2e13 < abs(total)
        ):
            return total
    return None


def _split_product(left, right):
    """Return the rounded product and its exact Dekker residual."""
    product = left * right
    # Split both 53-bit significands at bit 27. Keep these operations
    # separate so no multiplication contracts with an addition.
    a = (2**27 + 1) * left
    b = (2**27 + 1) * right
    high_left = a - (a - left)
    high_right = b - (b - right)
    low_left = left - high_left
    low_right = right - high_right
    error = high_left * high_right - product
    error += low_left * high_right
    error += high_left * low_right
    error += low_left * low_right
    return product, error


def _accurate_removal(before, after, tags, prior):
    """Retain count and product residuals through signed cancellation."""
    # Unoccupied capacity contributes neither sign to a uniform group.
    first = np.argmax(before)
    empty = (before == 0) & (after == 0) & (tags == 0)
    if (
        np.all((before == before[first]) | empty)
        and np.all((after == after[first]) | empty)
        and np.all((np.abs(tags) == abs(tags[first])) | empty)
    ):
        # One shared magnitude needs just one exact product, even for
        # fractional weights and a prior ledger of the opposite sign.
        balance = np.count_nonzero(tags > 0) - np.count_nonzero(tags < 0)
        loss = Fraction(before[first]) - Fraction(after[first])
        return Fraction(prior) + balance * loss * Fraction(abs(tags[first]))

    # In this range the smallest input bit is 2**-502, so even the
    # lowest product bit fits in binary64. Splits and sums have headroom.
    for values in (before, after, tags):
        magnitude = np.abs(values)
        if np.any(magnitude > 2.0**450) or np.any(
            (magnitude != 0) & (magnitude < 2.0**-450)
        ):
            return (
                Fraction(prior)
                + _exact_inventory(before, tags)
                - _exact_inventory(after, tags)
            )
    # FastTwoSum for before >= after >= 0, then one accurate reduction
    # across both products and the ledger, with no intermediate net.
    weights = before - after
    tail = (before - weights) - after
    parts = _split_product(weights, tags)
    if np.any(tail):
        parts += _split_product(tail, tags)
    return fsum(chain([prior], *parts))


def _removal_ledger(before, after, values, ledger):
    """Accumulate each signed sink with its prior per-box ledger entry."""
    with np.errstate(over="ignore", invalid="ignore"):
        weights = before - after
    if values.ndim == 3:
        # Reduce contiguous slot rows even for short vector fields.
        weights = weights[:, None, :]
        values = np.ascontiguousarray(values.swapaxes(1, 2))
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        terms = weights * values
        result = ledger + np.sum(terms, axis=-1)
    if not np.all(np.isfinite(terms)):
        raise ValueError("field inventory ledger must be finite")

    # Keep the ordinary sum for one sign. Include the prior ledger in the
    # sign test, even if every new contribution has the same sign.
    active = weights > 0
    positive = np.any(active & (values > 0), axis=-1)
    negative = np.any(active & (values < 0), axis=-1)
    # A subnormal prior can hide losses that round to zero individually.
    underflow = (np.abs(result) < np.finfo(float).tiny) & (positive | negative)
    mixed = (positive | (ledger > 0)) & (negative | (ledger < 0))
    for index in zip(*np.nonzero(mixed | underflow), strict=True):
        bounded = _bounded_removal(terms[index], ledger[index])
        if bounded is not None:
            result[index] = bounded
            continue
        box = index[0]
        try:
            net = _accurate_removal(
                before[box], after[box], values[index], ledger[index]
            )
            result[index] = float(net)
        except OverflowError as error:
            raise ValueError("field inventory ledger must be finite") from error
        if net and result[index] == 0:
            raise ValueError("field inventory ledger underflow")
    if not np.all(np.isfinite(result)):
        raise ValueError("field inventory ledger must be finite")
    return result


class ExtensionFields:
    """Own named numeric arrays with explicit shape and dtype admission."""

    def __init__(self, dimensions):
        """Bind named axis sizes from an owning aerosol schema."""
        self._dimensions = dict(dimensions)
        # Box views share the driver's temporary ownership of removal.
        # Detached copies start with independent, inactive flags.
        self._defer_dilution_removal = np.zeros(dimensions["box"], dtype=bool)
        self._specs: dict[str, FieldSpec] = {}
        self._arrays: dict[str, np.ndarray] = {}
        self._ledgers: dict[str, np.ndarray] = {}

    @property
    def specs(self):
        """Return a read-only view of registered descriptors."""
        return MappingProxyType(self._specs)

    def __getitem__(self, name):
        """Return a held numeric field by identity."""
        return self._arrays[name]

    def add(self, spec, values=None):
        """Register owned storage without replacing an existing field."""
        if type(spec) is not FieldSpec:
            raise TypeError("spec must be FieldSpec")
        if spec.name in self._specs:
            raise ValueError("field already registered")
        if not set(spec.axes) <= self._dimensions.keys():
            raise ValueError("field axes unavailable for this particle layout")
        shape = tuple(self._dimensions[axis] for axis in spec.axes)
        if values is None:
            array = np.full(shape, spec.initial_value, dtype=spec.dtype)
        else:
            array = np.asarray(values)
            if array.shape != shape or array.dtype != np.dtype(spec.dtype):
                raise ValueError("field shape or dtype differs from schema")
            array = array.copy()
        if "particle" not in spec.axes:
            spec.validate(array)
        elif not np.all(np.isfinite(array)):
            raise ValueError("particle field values must be finite")
        self._specs[spec.name] = spec
        self._arrays[spec.name] = array
        if "particle" in spec.axes and spec.particle_policy == "additive":
            ledger_shape = (shape[0],) + shape[2:]
            for event in ("source", "removal"):
                self._ledgers[f"__field_ledger__.{event}.{spec.name}"] = (
                    np.zeros(ledger_shape, dtype=np.float64)
                )

    def copy(self):
        """Detach every field while retaining immutable descriptors."""
        result = ExtensionFields(self._dimensions)
        for name, spec in self._specs.items():
            result.add(spec, self._arrays[name])
        result._ledgers = {k: v.copy() for k, v in self._ledgers.items()}
        return result

    def __deepcopy__(self, memo):
        """Copy persistent state without transferring an active box driver."""
        result = ExtensionFields(self._dimensions)
        memo[id(self)] = result
        result._specs = deepcopy(self._specs, memo)
        result._arrays = deepcopy(self._arrays, memo)
        result._ledgers = deepcopy(self._ledgers, memo)
        return result

    def items(self):
        """Iterate registered names and arrays in registration order."""
        return self._arrays.items()

    def box_view(self, box):
        """Retain writable slices of staged storage for one box."""
        dimensions = dict(self._dimensions, box=1)
        result = ExtensionFields(dimensions)
        result._specs = self._specs.copy()
        result._defer_dilution_removal = self._defer_dilution_removal[
            box : box + 1
        ]
        result._arrays = {
            name: array[box : box + 1] for name, array in self._arrays.items()
        }
        result._ledgers = {
            name: array[box : box + 1] for name, array in self._ledgers.items()
        }
        return result

    def validate_layout(self, dimensions, population, active):
        """Validate shape, population semantics and active-field values."""
        if population == "bulk_moment" and any(
            set(spec.axes) - {"box", "gas_species"}
            for spec in self._specs.values()
        ):
            raise ValueError("bulk fields require box or gas-species axes")
        if self._specs and dimensions != self._dimensions:
            raise ValueError("extension field layout differs from aerosol")
        if any(not np.all(np.isfinite(v)) for v in self._ledgers.values()):
            raise ValueError("field inventory ledger must be finite")
        for name, spec in self._specs.items():
            array = self._arrays[name]
            shape = tuple(dimensions[axis] for axis in spec.axes)
            if array.shape != shape or array.dtype != np.dtype(spec.dtype):
                raise ValueError("extension field shape or dtype changed")
            if "particle" in spec.axes:
                if population != "particle_resolved":
                    raise ValueError("particle fields require resolved storage")
                if np.any(array[~active] != 0):
                    raise ValueError("inactive particle fields must be zero")
                spec.validate(array[active])
            else:
                spec.validate(array)

    def particle_names(self):
        """Return names whose values follow resolved particle slots."""
        return tuple(
            name
            for name, spec in self._specs.items()
            if "particle" in spec.axes
        )

    def require_additive(self):
        """Reject undefined merger rules before selecting collisions."""
        for name in self.particle_names():
            if self._specs[name].particle_policy != "additive":
                raise ValueError("population merging requires additive fields")

    def merge_particles(self, donor, recipient):
        """Apply admitted single-box resolved pairs to additive quantities."""
        self.require_additive()
        candidates = {}
        for name in self.particle_names():
            values = self._arrays[name].copy()
            _merge_additive(values[0], donor, recipient)
            if not np.all(np.isfinite(values)):
                raise ValueError("particle tracer merger overflow")
            candidates[name] = values
        for name, values in candidates.items():
            np.copyto(self._arrays[name], values)

    def _resample_particles(self, plan):
        """Transport tracers using the native remap's exact count overlaps.

        Called on private source-transaction state after native plan validation.
        Changing representation adds no source or removal inventory.
        """
        self.require_additive()
        for box, remap in enumerate(plan.box_plans):
            if not remap.retained_indices:
                continue
            retained = np.asarray(remap.retained_indices)
            active = np.asarray(remap.retained_indices + remap.released_indices)
            before = np.asarray(remap.source_concentrations)
            after = np.asarray(remap.replacement_concentrations)
            # The sweep groups positive overlaps by retained slot, in order.
            targets, donors, overlaps = zip(*remap.transport, strict=True)
            starts = np.flatnonzero(np.diff(targets, prepend=-1))
            weights = np.asarray(overlaps)
            for name in self.particle_names():
                row = self._arrays[name][box]
                values = row.reshape(len(row), -1)
                source = values[list(donors)]
                with np.errstate(over="ignore", invalid="ignore"):
                    means = _tracer_means(weights, source, starts, after)
                    if not _tracer_inventory_matches(
                        before, values[active], after, means
                    ):
                        raise ValueError(
                            f"{name} resampling lost tracer inventory"
                        )
                values[:] = 0
                values[retained] = means

    def _activate_particles(self, before_counts, after_counts):
        """Initialize newly active slots and record their additive inventory."""
        born = (before_counts == 0) & (after_counts > 0)
        for name in self.particle_names():
            spec = self._specs[name]
            values = self._arrays[name]
            values[born] = spec.initial_value
            if spec.particle_policy == "additive":
                counts = np.where(born, after_counts, 0)
                weights = counts if values.ndim == 2 else counts[..., None]
                self._ledgers[f"__field_ledger__.source.{name}"] += np.sum(
                    weights * values, axis=1
                )

    def transaction_arrays(self):
        """Expose internal inventory arrays to transactional publication."""
        return self._ledgers.items()

    def inventory_changes(self, name):
        """Return detached cumulative source and removal inventories per box."""
        return {
            event: self._ledgers[f"__field_ledger__.{event}.{name}"].copy()
            for event in ("source", "removal")
        }

    def retire_particles(self, before_counts, after_counts):
        """Account count-only sinks, then clear retired slot values."""
        if np.any(after_counts > before_counts):
            raise ValueError("sink unexpectedly increased represented counts")
        updates = {}
        for name in self.particle_names():
            values = self._arrays[name]
            if self._specs[name].particle_policy == "additive":
                key = f"__field_ledger__.removal.{name}"
                updates[key] = _removal_ledger(
                    before_counts, after_counts, values, self._ledgers[key]
                )
        for key, update in updates.items():
            self._ledgers[key][...] = update
        for name in self.particle_names():
            self._arrays[name][after_counts == 0] = 0


def field_dimensions(particles, gas):
    """Resolve independent particle-material and gas-species widths."""
    from particula.particles.bulk_particle_data import BulkParticleData

    if isinstance(particles, BulkParticleData):
        return {
            "box": particles.n_boxes,
            "gas_species": gas.concentration.shape[1],
        }
    return {
        "box": particles.n_boxes,
        "particle": particles.n_particles,
        "particle_species": particles.n_species,
        "gas_species": gas.concentration.shape[1],
    }
