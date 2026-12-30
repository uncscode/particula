"""Native CPU gas accounting on transactional aerosol extension fields.

The gas row owns concentrations. Only the rounding error of the kg/m³
conversion supplements it. Comparing with the last publication distinguishes
an intervening writer from a continuation of the same compensated sum.
"""

import json
from dataclasses import asdict
from math import isfinite

import numpy as np

from particula.aerosol import Aerosol
from particula.dynamics.chemistry._citations import record_rates
from particula.dynamics.chemistry.binding import _PhotolysisKinetics
from particula.dynamics.chemistry.catalog.closed_box import (
    BoxInputError,
    IncompatibleBoxInputError,
    _check_oxygen_supply,
)
from particula.dynamics.chemistry.catalog.gas_box import (
    _initial_inventory,
    _ledger,
    _signed_sum,
)
from particula.dynamics.chemistry.catalog.gas_forcing import _read_forcing
from particula.dynamics.chemistry.catalog.photolysis import (
    _Photolysis,
    _read_photolysis,
)
from particula.dynamics.chemistry.catalog.store import _fingerprint, _json
from particula.execution.ode import StepStatistics
from particula.extension_fields import FieldSpec
from particula.particles.statistical_particle_data import (
    _reject_statistical_dynamics,
)

_PREFIX = "gas_chemistry."
_STATS = tuple(asdict(StepStatistics()))


def _affected_channels(bound, index):
    """Identify both net transfers and kinetic uses of a gas column."""
    ids = bound.catalog_channels or tuple(
        reaction.name for reaction in bound.mechanism.reactions
    )
    return [
        rid
        for rid, net, orders in zip(
            ids, bound.stoichiometry, bound.orders, strict=True
        )
        if net[index] or orders[index]
    ]


def _ownership(bound, names, prescribed, schedule):
    if not isinstance(prescribed, (list, tuple)):
        raise IncompatibleBoxInputError(
            "prescribed", "supply a sequence of exact gas names"
        )
    fixed = [False] * len(names)
    for name in (*prescribed, *(schedule.targets if schedule else ())):
        if not isinstance(name, str) or name not in names:
            raise IncompatibleBoxInputError(
                "prescribed", f"expected a bound gas column, got {name!r}"
            )
        index = names.index(name)
        if fixed[index]:
            raise IncompatibleBoxInputError(
                name,
                "duplicate reservoir owner, choose one target or "
                f"prescription for {_affected_channels(bound, index)}",
            )
        if name == "O2" and bound.evolving_oxygen:
            raise IncompatibleBoxInputError(
                name,
                "the lock requires explicit evolving O2 for "
                f"{_affected_channels(bound, index)}",
            )
        fixed[index] = True
    return tuple(fixed)


def _gas_writers(process, aerosol):
    """Resolve native writer columns against the current full gas order."""
    from particula.dynamics.chemistry.process import GasChemistry
    from particula.dynamics.chemistry.resolved import ResolvedChemistry
    from particula.dynamics.optical_heating import OpticalHeating
    from particula.dynamics.particle_process import MassCondensation, Nucleation

    if isinstance(process, GasChemistry):
        process.validate(aerosol)
        active = np.any(process.bound.stoichiometry, axis=0)
        return np.asarray(process.bound.indices)[active]
    if isinstance(process, ResolvedChemistry):
        process.validate(aerosol)
        # The remaining columns are material lanes, even for bulk-only flows.
        net = np.asarray(process.bound.net)[:, : aerosol.gas.n_species]
        return np.flatnonzero(np.any(net, axis=0))
    if isinstance(process, OpticalHeating):
        # Earlier processes may prepare the solute or temperature. Heating
        # validates those inputs when it runs. Only the vapor name is fixed.
        return (aerosol.gas.name.index(process.gas_water),)
    if isinstance(process, Nucleation):
        from particula.dynamics.nucleation.species_mapping import (
            get_nucleation_source_mass,
        )

        config = process.source_config
        counts = np.asarray(
            config.strategy.injection_composition.molecule_counts
        )
        get_nucleation_source_mass(
            aerosol.particles.n_species, aerosol.gas, config.species_map, counts
        )
        # The rate precursor need not contribute molecules to a new particle.
        return np.flatnonzero(counts)
    if isinstance(process, MassCondensation):
        from particula import _cpu_batch
        from particula.dynamics.condensation.species_mapping import (
            validate_condensation_state,
        )

        strategy = process.condensation_strategy
        if not strategy.update_gases:
            return ()
        # The native validator works on one box. Gas order, partitioning,
        # particle width and the process map are shared across the batch.
        view = _cpu_batch.box_view(aerosol, 0)
        sources, _ = validate_condensation_state(
            view.particles,
            view.gas,
            strategy.species_map,
            view.environment.temperature[0],
            view.environment.pressure[0],
            strategy.skip_partitioning_indices,
        )
        return sources
    return ()


def _specs(identity, count):
    """Use one scalar per channel, independent of the native gas width."""
    for key in ("origin", "start", "time"):
        yield FieldSpec(_PREFIX + key, ("box",), "s", minimum=0)
    yield FieldSpec(_PREFIX + "volume", ("box",), "m³", minimum=0)
    for key in (
        "initial",
        "published",
        "other",
        "other_carry",
        "conversion",
        "carry",
    ):
        yield FieldSpec(
            _PREFIX + key,
            ("box", "gas_species"),
            "mol/m³" if key in ("conversion", "carry") else "kg/m³",
            minimum=0 if key in ("initial", "published") else None,
        )
    for i in range(count):
        yield FieldSpec(f"{_PREFIX}extent_{i}", ("box",), "mol/m³", minimum=0)
        yield FieldSpec(f"{_PREFIX}carry_{i}", ("box",), "mol/m³")
    for key in _STATS:
        yield FieldSpec(_PREFIX + key, ("box",), "count", "int64", minimum=0)
    # Direct execution and snapshots must reject a different binding,
    # trajectory or solver even outside a CPUSimulation.
    yield FieldSpec(_PREFIX + "config_" + _fingerprint(identity), ("box",), "1")


def _compile_photolysis(bound, data):
    """Keep catalog histories inside their verified, isolated binding."""
    reactions = bound.mechanism.reactions
    if (
        not bound.requires_photolysis
        or len(reactions) == 1
        or bound.catalog_record is not None
    ):
        if data is not None:
            raise ValueError(
                "photolysis input requires a custom network branch"
            )
        return (
            _Photolysis.from_binding(bound)
            if bound.requires_photolysis
            else None
        ), None
    branch = next(r for r in reactions if r.law == "photolysis")
    if data is None:
        raise IncompatibleBoxInputError(
            "photolysis", f"missing J for {branch.name}"
        )
    history = _read_photolysis(data, branch.name, None)
    return _Photolysis.from_history(history), _json(history)


class _GasBudget:
    """Describe one CPU ledger. All evolving values live on the aerosol."""

    def __init__(self, process, name, prescribed, forcing, photolysis):
        """Freeze input identity and define native field schemas."""
        bound = process.bound
        if any(not atoms for _, atoms in bound.mechanism.species):
            raise IncompatibleBoxInputError(
                "species", "complete elemental compositions required"
            )
        self.photolysis, self.network_history = _compile_photolysis(
            bound, photolysis
        )
        names = [bound.gas_names[i] for i in bound.indices]
        try:
            self.schedule = (
                None
                if forcing is None
                else _read_forcing(forcing, bound, names)
            )
        except BoxInputError:
            raise
        except (ArithmeticError, TypeError, ValueError) as exc:
            raise IncompatibleBoxInputError("forcing", str(exc)) from exc
        self.fixed = _ownership(bound, names, prescribed, self.schedule)
        self.indices = list(bound.indices)
        self.columns = [
            i
            for i, fixed in zip(self.indices, self.fixed, strict=True)
            if fixed
        ]
        self.excess_oxygen = bound.requires_excess_oxygen
        self.species_lock = bound.requires_species_lock
        self.isolated = self.excess_oxygen or self.species_lock
        if self.isolated:
            self.inventory_field = "O2" if self.excess_oxygen else "species"
            self.locked_initial = tuple(
                json.loads(bound.catalog_record)["initial_kg_m3"]
            )
            self.isolated_binding = bound
            self.masses = bound.molar_masses
            self.inert = [
                i for i in range(len(bound.gas_names)) if i not in self.indices
            ]
        if self.excess_oxygen:
            oxygen_column = bound.gas_names.index("O2")
            if any(i != oxygen_column for i in self.columns):
                raise IncompatibleBoxInputError(
                    "prescribed", "only O2 may be prescribed for oxygen uptake"
                )
            if self.schedule and min(self.schedule.targets["O2"].values) <= 0:
                raise IncompatibleBoxInputError(
                    "O2", "all excess O2 targets must be positive"
                )
        self.channels = range(len(bound.mechanism.reactions))
        self.identity = (
            "gas-budget/2",
            self.fixed,
            self.schedule.record if self.schedule else None,
            bound.catalog_record,
            bound.catalog_channels,
            bound.evolving_oxygen,
        )
        if self.network_history is not None:
            self.identity += (self.network_history,)
        self.specs = tuple(
            _specs(
                (name, process.configuration(), self.identity),
                len(self.channels),
            )
        )

    def initialize(self, aerosol, bound, time):
        """Validate all boxes before registering any fields."""
        if any(k.startswith(_PREFIX) for k in aerosol.fields.specs):
            raise ValueError("only one gas budget may own an aerosol")
        self.check_time(time)
        gas = aerosol.gas.concentration
        if bound.catalog_record and time == 0:
            record = json.loads(bound.catalog_record)
            for key, values in (
                ("temperature_K", aerosol.environment.temperature),
                ("pressure_Pa", aerosol.environment.pressure),
            ):
                expected = float(record["inputs"][key])
                mismatch = np.flatnonzero(values != expected)
                if mismatch.size:
                    box = mismatch[0]
                    raise IncompatibleBoxInputError(
                        key,
                        f"box {box} starts at {values[box]}, expected "
                        f"{expected} from preflight. Update the inputs and "
                        "rebind with bind_closed_box for a different start",
                    )
            if np.any(gas != record["initial_kg_m3"]):
                raise ValueError("initial gas differs from catalog inputs")
        for row, volume in zip(gas, aerosol.particles.volume, strict=True):
            _initial_inventory(bound, row[self.indices], float(volume))
            if self.schedule:
                self.schedule.validate_volume(float(volume))
                for i, (_, density), _ in self.schedule.at(time, time):
                    if density != row[self.indices[i]]:
                        raise ValueError("target disagrees with starting gas")
        self._register(aerosol, time)

    def _register(self, aerosol, time):
        gas = aerosol.gas.concentration
        for spec in self.specs:
            aerosol.fields.add(spec)
        for key in ("origin", "start", "time"):
            aerosol.fields[_PREFIX + key][:] = time
        aerosol.fields[_PREFIX + "volume"][:] = aerosol.particles.volume
        for key in ("initial", "published"):
            aerosol.fields[_PREFIX + key][:] = gas

    def check_time(self, time):
        """Require a supported elapsed time in seconds."""
        if (
            time < 0
            or not isfinite(time)
            or (self.schedule and time > self.schedule.times[-1])
        ):
            raise IncompatibleBoxInputError("time", "outside target interval")
        if self.photolysis and time > self.photolysis.times[-1]:
            raise IncompatibleBoxInputError(
                "time", "outside photolysis interval"
            )

    def check_interval(self, start, stop, dt, count):
        """Reject collapsed substeps before even the first writer runs."""
        self.check_time(stop)
        if dt == 0:
            return
        previous = start
        for i in range(1, int(count) + 1):
            end = stop if i == count else start + i * dt
            if end <= previous:
                raise ValueError(
                    "gas chemistry cannot advance floating-point time"
                )
            previous = end

    def _check_isolated_inventory(self, fields, molar):
        """Check evolving gas amounts against the accepted extent in mol/m³."""
        start = fields[_PREFIX + "initial"][:, self.indices] / self.masses
        extent = fields[_PREFIX + "extent_0"]
        (net,) = self.isolated_binding.stoichiometry
        # Maintained gases are checked against their targets separately.
        evolving = np.logical_not(self.fixed)
        change = extent[:, None] * np.asarray(net)[evolving]
        before = start[:, evolving]
        # Depletion can leave a tiny remainder of two large quantities.
        # Scale roundoff to the operands, separately for every gas and box.
        # A subnormal result still has a nonzero rounding quantum.
        info = np.finfo(float)
        scale = np.maximum(before, np.abs(change))
        tolerance = 64 * info.eps * np.maximum(scale, info.tiny)
        error = np.abs(molar[:, evolving] - (before + change))
        if not np.all(np.isfinite(error) & (error <= tolerance)):
            raise IncompatibleBoxInputError(
                self.inventory_field,
                "isolated gas inventory disagrees with reaction extent",
            )

    def _check_isolated_history(self, aerosol):
        """Check clock, initial inventory and exclusive ownership."""
        fields = aerosol.fields
        # No other writer may replenish a limiting reactant between calls.
        # Unlike a shared budget, this channel never rebases gas columns.
        if (
            np.any(aerosol.gas.concentration != fields[_PREFIX + "published"])
            or np.any(fields[_PREFIX + "other"])
            or np.any(fields[_PREFIX + "other_carry"])
        ):
            raise IncompatibleBoxInputError(
                self.inventory_field,
                "isolated gas inventory changed outside chemistry",
            )
        origin = fields[_PREFIX + "origin"]
        start = fields[_PREFIX + "start"]
        stop = fields[_PREFIX + "time"]
        # Only a freshly registered budget has no last step. It may
        # start at a nonzero time, but has no progress or solver counts.
        fresh = start == stop
        if not np.all((0 <= origin) & (origin <= start) & (start <= stop)) or (
            np.any(fresh)
            and (
                np.any(origin[fresh] != stop[fresh])
                or np.any(fields[_PREFIX + "extent_0"][fresh])
                or any(np.any(fields[_PREFIX + k][fresh]) for k in _STATS)
            )
        ):
            raise IncompatibleBoxInputError("time", "inconsistent budget clock")
        at_zero = origin == 0
        if np.any(fields[_PREFIX + "initial"][at_zero] != self.locked_initial):
            raise IncompatibleBoxInputError(
                self.inventory_field,
                "isolated initial inventory differs from catalog",
            )
        if self.inert and np.any(
            aerosol.gas.concentration[:, self.inert]
            != fields[_PREFIX + "initial"][:, self.inert]
        ):
            raise IncompatibleBoxInputError(
                self.inventory_field, "inert gas inventory changed"
            )

    def check_isolated(self, aerosol, *, initial=False):
        """Validate isolated gas inventories and any required oxygen supply."""
        fields = aerosol.fields
        gas = aerosol.gas.concentration[:, self.indices]
        molar = gas / self.masses
        prescribed = bool(self.columns)
        if self.excess_oxygen:
            _check_oxygen_supply(
                self.isolated_binding, molar, prescribed=prescribed
            )
        if initial:
            # Initialization checks the bound state at zero and matches
            # any maintained target at the actual starting time.
            return
        self._check_isolated_history(aerosol)
        # Recover the exact molar state before comparing to the extent.
        # A rounded kg/m³ value can lose many molar ulps near underflow.
        conversion = fields[_PREFIX + "conversion"][:, self.indices]
        carry = fields[_PREFIX + "carry"][:, self.indices]
        restored = molar + conversion
        if self.excess_oxygen:
            _check_oxygen_supply(
                self.isolated_binding, restored, prescribed=prescribed
            )
        # A nonzero conversion must come from publishing this very density.
        # TwoSum carries at most a rounding error, never a second inventory.
        # Fixed and scheduled gases use the native target with no corrections.
        eps = np.finfo(float).eps
        changed = conversion != 0
        if (
            np.any(restored - molar != conversion)
            or np.any((restored * self.masses)[changed] != gas[changed])
            or np.any(np.abs(carry) > eps * restored)
            or np.any(
                np.abs(fields[_PREFIX + "carry_0"])
                > eps * fields[_PREFIX + "extent_0"]
            )
            or np.any(conversion[:, self.fixed])
            or np.any(carry[:, self.fixed])
        ):
            raise IncompatibleBoxInputError(
                self.inventory_field, "invalid isolated inventory roundoff"
            )
        self._check_isolated_inventory(fields, restored)
        if self.excess_oxygen:
            _check_oxygen_supply(
                self.isolated_binding, restored + carry, prescribed=prescribed
            )
        if prescribed:
            self._check_isolated_targets(aerosol)

    def _check_isolated_targets(self, aerosol):
        """Match every maintained gas to its fixed or scheduled density."""
        fields = aerosol.fields
        for box, time in enumerate(fields[_PREFIX + "time"]):
            self.check_time(time)
            initial = fields[_PREFIX + "initial"][box]
            expected = {i: initial[i] for i in self.columns}
            if self.schedule:
                origin = fields[_PREFIX + "origin"][box]
                self.check_time(origin)
                for index, (_, start), _ in self.schedule.at(origin, origin):
                    i = self.indices[index]
                    if initial[i] != start:
                        name = self.isolated_binding.gas_names[i]
                        raise IncompatibleBoxInputError(
                            name, f"initial {name} differs from its target"
                        )
                for index, (_, density), _ in self.schedule.at(time, time):
                    expected[self.indices[index]] = density
            for i, target in expected.items():
                if aerosol.gas.concentration[box, i] != target:
                    name = self.isolated_binding.gas_names[i]
                    raise IncompatibleBoxInputError(
                        name, f"prescribed {name} differs from its target"
                    )

    def check(self, aerosol, time=None):
        """Reject resets, changed sample volume and competing gas writers."""
        if not isinstance(aerosol, Aerosol):
            raise TypeError("gas budget requires a native Aerosol")
        _reject_statistical_dynamics(aerosol.particles, "native CPU gas budget")
        fields = aerosol.fields
        if any(fields.specs.get(spec.name) != spec for spec in self.specs):
            raise ValueError("missing or incompatible gas budget fields")
        if time is not None and np.any(fields[_PREFIX + "time"] != time):
            raise ValueError("gas budget clock differs from simulation time")
        if np.any(fields[_PREFIX + "volume"] != aerosol.particles.volume):
            raise ValueError("gas budget requires constant represented volume")
        if np.any(
            aerosol.gas.concentration[:, self.columns]
            != fields[_PREFIX + "published"][:, self.columns]
        ):
            raise ValueError("another process changed a prescribed gas")
        if self.isolated:
            self.check_isolated(aerosol)

    def check_neighbor(self, process, aerosol):
        """Reject known conflicting writers before starting the cycle."""
        from particula.dynamics.particle_process import Dilution

        if self.species_lock:
            raise ValueError(
                "species correction requires an isolated CPU gas process"
            )

        if self.excess_oxygen:
            raise ValueError(
                "oxygen uptake requires an isolated CPU gas process"
            )
        if any(
            key.startswith(_PREFIX) for key in getattr(process, "writes", ())
        ):
            raise ValueError("another process writes gas budget fields")
        if not self.columns:
            return
        if isinstance(process, Dilution):
            raise ValueError("dilution also owns every prescribed gas")
        if set(self.columns).intersection(_gas_writers(process, aerosol)):
            raise ValueError(
                f"{type(process).__name__} writes a prescribed gas"
            )

    def inventory(self, aerosol, box, masses):
        """Rebase only columns written since the previous chemistry step."""
        fields = aerosol.fields
        gas = aerosol.gas.concentration[box, self.indices]
        published = fields[_PREFIX + "published"][box, self.indices]
        other = fields[_PREFIX + "other"][box, self.indices]
        correction = fields[_PREFIX + "other_carry"][box, self.indices]
        same = gas == published
        for i in np.flatnonzero(~same):
            # Sum both endpoints separately. Rounding gas - published first
            # can erase the entire trace when a large withdrawal is reversed.
            terms = [other[i], correction[i], gas[i], -published[i]]
            other[i] = _signed_sum(terms)
            correction[i] = _signed_sum([*terms, -other[i]])
        # A different density may be an absolute replacement. Applying
        # either old correction to it would restore unowned mass. Repeated
        # replacements can lose sub-spacing gains from the concentration,
        # while the accepted reaction extents still record that chemistry.
        molar = gas / masses
        molar[same] += fields[_PREFIX + "conversion"][box, self.indices][same]
        carry = fields[_PREFIX + "carry"][box, self.indices]
        carry[~same] = 0
        return molar, carry, other, correction

    def extents(self, fields, box):
        """Return cumulative mol/m³ in bound reaction order."""
        return [fields[f"{_PREFIX}extent_{i}"][box] for i in self.channels]

    def _check_oxygen_step(self, final, errors, density, masses):
        """Require adequate O2 in solver and storage units before staging."""
        for amounts in (final, final + errors[: len(final)], density / masses):
            _check_oxygen_supply(
                self.isolated_binding, amounts, prescribed=bool(self.columns)
            )

    def _oxygen_decay(self, bound, kinetics):
        """Identify isolated first-order losses independent of O2 supply."""
        if not self.excess_oxygen:
            return None
        (orders,) = bound.orders
        (net,) = bound.stoichiometry
        if sum(orders) != 1 or 1 not in orders:
            return None
        i = orders.index(1)
        if self.fixed[i] or net[i] != -1 or max(map(abs, net)) != 1:
            return None
        return i, float(kinetics.coefficients[0])

    def _stage_kinetics(self, process, aerosol, initial, extents):
        """Select coupled rates or the isolated first-order decay model."""
        bound = process.bound
        fields = aerosol.fields
        if self.photolysis:
            index = next(
                i
                for i, r in enumerate(bound.mechanism.reactions)
                if r.law == "photolysis"
            )
            reactant = bound.orders[index].index(1)
            density = fields[_PREFIX + "initial"][0, self.indices[reactant]]
            # Another process may supply NO2 after a zero start. The
            # cumulative extent retains a scale even after that gas depletes.
            reference = max(
                float(density) / bound.molar_masses[reactant],
                float(initial[reactant]),
                float(extents[index]),
            )
            absolute = process.solver.atol
            relative = process.solver.rtol * reference
            branch = _PhotolysisKinetics(
                np.asarray(bound.stoichiometry).T,
                reactant,
                min(absolute, relative or absolute, reference),
                self.photolysis.times[-1],
            )
            if self.network_history is None:
                return branch
            return bound._network_kinetics(
                aerosol.environment.temperature[0], index, branch
            )
        if bound.requires_pressure:
            air = aerosol.environment
            return bound._kinetics(
                float(air.temperature[0]), pressure=float(air.pressure[0])
            )
        return bound._kinetics(aerosol.environment.temperature[0])

    def advance(self, process, aerosol, start, stop):
        """Stage one box, its accepted roundoff and its complete budget."""
        from particula.dynamics.chemistry.process import _integrate_gas_extents

        self.check(aerosol, start)
        self.check_time(stop)
        if stop <= start:
            raise ValueError("gas chemistry cannot advance floating-point time")
        fields = aerosol.fields
        bound = process.bound
        masses = np.asarray(bound.molar_masses)
        initial, carry, other, correction = self.inventory(aerosol, 0, masses)
        origin = float(fields[_PREFIX + "origin"][0])
        self._exposure(bound, initial, origin, stop)
        segments = None
        targets = []
        if self.schedule:
            targets = list(self.schedule.at(stop, origin))
            segments = self.schedule.segments(start, stop)
        extents = self.extents(fields, 0)
        if self.photolysis:
            segments = self.photolysis.segments(start, stop)
        kinetics = self._stage_kinetics(process, aerosol, initial, extents)
        final, extents, stats, errors = _integrate_gas_extents(
            kinetics,
            initial,
            np.asarray(self.fixed),
            stop - start,
            process.solver,
            segments=segments,
            decay=self._oxygen_decay(bound, kinetics),
            extents=extents,
            carry=np.concatenate(
                (
                    carry,
                    [fields[f"{_PREFIX}carry_{i}"][0] for i in self.channels],
                )
            ),
        )
        gas = aerosol.gas.concentration[0]
        density = gas[self.indices]
        changed = final != initial
        density[changed] = final[changed] * masses[changed]
        for i, (molar, value), _ in targets:
            final[i], density[i] = molar, value
        if self.excess_oxygen:
            self._check_oxygen_step(final, errors, density, masses)
        gas[self.indices] = density
        fields[_PREFIX + "published"][0] = gas
        fields[_PREFIX + "other"][0, self.indices] = other
        fields[_PREFIX + "other_carry"][0, self.indices] = correction
        fields[_PREFIX + "conversion"][0, self.indices] = (
            final - density / masses
        )
        fields[_PREFIX + "carry"][0, self.indices] = errors[: len(initial)]
        for i in self.channels:
            fields[f"{_PREFIX}extent_{i}"][0] = extents[i]
            fields[f"{_PREFIX}carry_{i}"][0] = errors[len(initial) + i]
        for key, value in asdict(stats).items():
            fields[_PREFIX + key][0] = value
        fields[_PREFIX + "start"][0] = start
        fields[_PREFIX + "time"][0] = stop
        # Check the full staged state before a direct execute publishes it.
        if self.isolated:
            self.check_isolated(aerosol)
        # Reject an unrepresentable exchange before native batch publication.
        self._ledger(bound, aerosol, 0)
        record_rates(process, bound, stats)

    def _ledger(self, bound, aerosol, box):
        fields = aerosol.fields
        volume = float(aerosol.particles.volume[box])
        origin = float(fields[_PREFIX + "origin"][box])
        stop = float(fields[_PREFIX + "time"][box])
        final, _, other, _ = self.inventory(aerosol, box, bound.molar_masses)
        initial = _initial_inventory(
            bound, fields[_PREFIX + "initial"][box, self.indices], volume
        )
        targets = {}
        if self.schedule:
            for i, _, shift in self.schedule.at(stop, origin):
                targets[i] = (
                    aerosol.gas.concentration[box, self.indices[i]],
                    shift,
                )
        return _ledger(
            bound,
            self.fixed,
            volume,
            initial,
            final,
            self.extents(fields, box),
            targets,
            aerosol.gas.concentration[box],
            other,
        )

    def _exposure(self, bound, concentrations, origin, stop):
        """Recover the integral from the original knots, independent of cuts."""
        exposure = {}
        if self.schedule:
            exposure = {
                name: t.exposure(origin, stop)
                for name, t in self.schedule.targets.items()
            }
        for i, column in enumerate(self.indices):
            if self.fixed[i] and bound.gas_names[column] not in exposure:
                exposure[bound.gas_names[column]] = float(concentrations[i]) * (
                    stop - origin
                )
        if not all(map(isfinite, exposure.values())):
            raise IncompatibleBoxInputError(
                "forcing", "exposure outside numeric range"
            )
        return exposure

    def validate_boundary(self, process, aerosol, time):
        """Verify every detached report before committing an entire cycle."""
        self.check(aerosol, time)
        process.validate(aerosol)
        # Only the ledger can change after another writer. Avoid serializing
        # the full immutable forcing history on every CPU cycle.
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for box in range(aerosol.particles.n_boxes):
                    _json(self._ledger(process.bound, aerosol, box))
        except ArithmeticError as exc:
            raise IncompatibleBoxInputError(
                "gas budget", "outside numeric range"
            ) from exc

    def report(self, process, aerosol, box):
        """Reconstruct detached diagnostics from accepted native arrays."""
        fields = aerosol.fields
        origin = float(fields[_PREFIX + "origin"][box])
        stop = float(fields[_PREFIX + "time"][box])
        start = float(fields[_PREFIX + "start"][box])
        self.check_time(stop)
        if not origin <= start <= stop:
            raise IncompatibleBoxInputError("time", "inconsistent budget clock")
        # The immutable box (including any dense J series) is only needed
        # in detached reports. Keep its original position in the output.
        record = process.bound.catalog_record
        result: dict = dict(box=json.loads(record) if record else None)
        result.update(self._ledger(process.bound, aerosol, box))
        exposure = self._exposure(
            process.bound,
            [row["initial"]["mol_m3"] for row in result["species"].values()],
            origin,
            stop,
        )
        result.update(
            format="particula.gas-budget/1",
            backend="cpu",
            solver=asdict(process.solver),
            statistics={key: int(fields[_PREFIX + key][box]) for key in _STATS},
            start_s=start,
            time_s=stop,
            origin_s=origin,
            exposure_mol_s_m3=exposure,
            forcing=json.loads(self.schedule.record) if self.schedule else None,
        )
        if self.network_history is not None:
            result["photolysis"] = json.loads(self.network_history)
        result["sha256"] = _fingerprint(result)
        return result


_NATIVE_BUDGET_HOOKS = {
    name: vars(_GasBudget)[name]
    for name in (
        "advance",
        "check",
        "check_interval",
        "inventory",
        "extents",
        "_stage_kinetics",
        "_oxygen_decay",
        "_exposure",
        "_ledger",
    )
}
