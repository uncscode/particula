"""Detached native observations at accepted complete-step physical times.

Recording has no access to process RNG or intermediate trial states. Requested
output times explicitly shorten outer steps; this may alter a numerical or
stochastic trajectory. An unchanged step schedule is required for bitwise
observer-invariance claims. Full particle arrays are opt-in and byte bounded.
"""

from copy import deepcopy

import numpy as np

from particula import _cpu_batch
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData

# Public observation keys map to native property, SI unit, and named axes.
OBSERVABLES = {
    "number_density": ("particles.number_density", "m^-3", ("box",)),
    "particle_mass_density": (
        "particles.species_mass_density",
        "kg m^-3",
        ("box", "material"),
    ),
    "gas_concentration": ("gas.concentration", "kg m^-3", ("box", "gas")),
    "temperature": ("environment.temperature", "K", ("box",)),
    "pressure": ("environment.pressure", "Pa", ("box",)),
    "volume": ("particles.volume", "m^3", ("box",)),
    "particle_masses": ("particles.masses", "kg", ("box", "slot", "material")),
    "particle_population": ("particles.population", "count", ("box", "slot")),
    "particle_concentration": (
        "particles.concentration",
        "population_measure",
        ("box", "slot"),
    ),
    "particle_charge": (
        "particles.charge",
        "elementary_charge",
        ("box", "slot"),
    ),
}


# Recipes and the analysis schema share OBSERVABLES. Only the native
# recorder can bind these additional names to a particular bulk layout.
_BULK_SHARED = {"gas_concentration", "temperature", "pressure", "volume"}
_BULK_ONLY = {"dry_air_mass"} | {
    "values." + ".".join(spec.key)
    for profile in ("kessler1969", "sb2001")
    for spec in BulkLayout.for_profile(profile).fields
}


def _gas_metadata(gas):
    """Retain all gas lanes, including nonpartitioning species."""
    return {
        "gas_names": list(gas.name),
        "gas_molar_mass_kg_mol": gas.molar_mass.tolist(),
        "gas_partitioning": gas.partitioning.tolist(),
    }


def _bulk_observation(state, variables):
    """Resolve selected moments and both sample measures before copying."""
    particles = state.particles
    layout = particles.layout
    _cpu_batch.validate(state, bulk_layout=layout)
    fields = {"values." + ".".join(spec.key): spec for spec in layout.fields}
    row = {}
    observables = {}
    axes: tuple[str, ...]
    for name in variables:
        if name in fields:
            spec = fields[name]
            row[name] = particles.values[spec.key]
            unit, axes = spec.units, ("box",)
        elif name == "dry_air_mass":
            row[name] = particles.dry_air_mass
            unit, axes = "kg", ("box",)
        elif name in _BULK_SHARED:
            path, unit, axes = OBSERVABLES[name]
            container, field = path.split(".")
            row[name] = getattr(getattr(state, container), field)
        elif name in _BULK_ONLY:
            raise ValueError(f"{layout.profile_id} does not store {name}")
        else:
            raise NotImplementedError(f"bulk_moment does not support {name}")
        observables[name] = {"unit": unit, "axes": ["time", *axes]}
    metadata = {
        **_gas_metadata(state.gas),
        "distribution_type": particles.distribution_type,
        "population_storage": "per_kg_dry_air",
        "bulk_layout": {
            "profile_id": layout.profile_id,
            "schema_version": layout.schema_version,
            "field_keys": [list(spec.key) for spec in layout.fields],
        },
        "dimensions": {"box": particles.n_boxes, "gas": len(state.gas.name)},
        "observables": observables,
    }
    return metadata, row


def _statistical_identity(particles):
    """Identify ordered dry materials and physical boxes in a history."""
    return {
        "dry_species": list(particles.species),
        "box_ids": list(particles.box_ids),
        "material_registry": list(
            map(int, particles.boxes[0].packet["registry"])
        ),
    }


def _validate_statistical_observables(state, variables):
    """Require bulk reads and reject slot histories without stable identity."""
    from particula.aerosol_validation import validate_aerosol_structure

    validate_aerosol_structure(state.particles, state.gas, state.environment)
    state.particles.validate_representation()
    state.environment.__post_init__()
    if any("slot" in OBSERVABLES[name][2] for name in variables):
        raise ValueError("statistical histories do not have persistent slots")
    if state.fields.specs:
        raise NotImplementedError(
            "statistical histories do not project custom fields"
        )


class Recorder:
    """Collect selected detached observations with explicit storage limits.

    Metadata retains full gas order and population-specific dimensions.
    For bulk moments, select explicit names such as `values.mass.cloud`
    and `values.number.rain` (SB2001 only). Each field has shape (time, box)
    in kg/kg or #/kg of dry air. In-memory bulk histories always include
    volume (m³) and dry_air_mass (kg), even for gas-only selections.
    The max_bytes limit includes observation times and numeric arrays.
    Python object overhead is additional. Full slot arrays are opt-in.
    All populations retain volume. Metadata describes observations only
    and cannot restore a simulation.
    """

    def __init__(
        self,
        variables=(
            "number_density",
            "particle_mass_density",
            "gas_concentration",
        ),
        *,
        max_records=100000,
        max_bytes=64 * 1024 * 1024,
    ):
        """Validate names and limits without accessing simulation state."""
        self.variables = tuple(variables)
        if not self.variables or len(set(self.variables)) != len(
            self.variables
        ):
            raise ValueError("choose nonempty unique observation names")
        if any(
            name not in OBSERVABLES and name not in _BULK_ONLY
            for name in self.variables
        ):
            raise ValueError("unknown observation name")
        if "volume" not in self.variables:
            self.variables += ("volume",)
        for value in (max_records, max_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError(
                    "record and byte limits must be positive integers"
                )
        self.max_records, self.max_bytes = max_records, max_bytes
        self._times: list[float] = []
        self._rows: dict[str, list[np.ndarray]] = {}
        self._metadata = None
        self._bytes = 0

    @property
    def metadata(self):
        """Return detached dimensions, units and species provenance."""
        return deepcopy(self._metadata)

    @property
    def last_time(self):
        """Return the last observation time or None for an empty history."""
        return self._times[-1] if self._times else None

    def _new_time(self, time):
        """Validate seconds and skip a repeated resume boundary."""
        time = _cpu_batch.duration(time, 1)
        if self.last_time is not None and time < self.last_time:
            raise ValueError("observation time must not move backwards")
        return None if time == self.last_time else time

    def record(self, time, state):
        """Append one accepted native observation; equal-time resume is a no-op.

        All metadata, shapes and storage limits validate before append. Layout
        changes require a new recorder. Statistical mass densities include
        dry materials only. Statistical slots have no persistent identity.
        """
        time = self._new_time(time)
        if time is None:
            return
        if isinstance(state.particles, BulkParticleData):
            metadata, row = _bulk_observation(state, self._bulk_variables())
            self._append(time, metadata, row)
            return
        if _BULK_ONLY.intersection(self.variables):
            raise ValueError("bulk observations require bulk_moment storage")
        metadata = self._get_metadata(state)
        if self._metadata is not None and metadata != self._metadata:
            raise ValueError("observation layout or species provenance changed")
        row = {}
        for name in self.variables:
            container, field = OBSERVABLES[name][0].split(".")
            value = np.array(
                getattr(getattr(state, container), field), copy=True
            )
            if not np.all(np.isfinite(value)):
                raise ValueError("observations must be finite")
            row[name] = value
        self._append(time, metadata, row)

    def _bulk_variables(self):
        """Include dry mass without binding the recorder on a failed sample."""
        if "dry_air_mass" in self.variables:
            return self.variables
        return (*self.variables, "dry_air_mass")

    def _get_metadata(self, state):
        """Check layout and record stable material and physical box order."""
        from particula.particles import StatisticalParticleData

        particle = state.particles
        statistical = isinstance(particle, StatisticalParticleData)
        if statistical:
            _validate_statistical_observables(state, self.variables)
        else:
            _cpu_batch.validate(state)
        metadata = {
            **_gas_metadata(state.gas),
            "distribution_type": particle.distribution_type,
            "radius_grid_m": (
                None
                if statistical or particle.radius_grid is None
                else particle.radius_grid.tolist()
            ),
            "material_density_kg_m3": particle.density.tolist(),
            "dimensions": {
                "box": particle.n_boxes,
                "slot": particle.n_particles,
                "material": particle.n_species,
                "gas": len(state.gas.name),
            },
            "observables": {
                name: {
                    "unit": OBSERVABLES[name][1],
                    "axes": ["time", *OBSERVABLES[name][2]],
                }
                for name in self.variables
            },
        }
        metadata["population_storage"] = "extensive"
        if statistical:
            metadata.update(_statistical_identity(particle))
        if "particle_population" in metadata["observables"]:
            metadata["observables"]["particle_population"]["unit"] = (
                "m^-1"
                if particle.distribution_type == "continuous_pdf"
                else "count"
            )
        if "particle_concentration" in metadata["observables"]:
            metadata["observables"]["particle_concentration"]["unit"] = {
                "particle_resolved": "count",
                "discrete": "m^-3",
                "continuous_pdf": "m^-4",
            }[particle.distribution_type]
        return metadata

    def _append(self, time, metadata, row):
        """Append native/reduced values through one atomic boundary."""
        time = self._new_time(time)
        if time is None:
            return
        if self._metadata is not None and metadata != self._metadata:
            raise ValueError("observation layout or species provenance changed")
        variables = self.variables
        if metadata["distribution_type"] == "bulk_moment":
            variables = self._bulk_variables()
        if set(row) != set(variables):
            raise ValueError("observation variables changed")
        row = {name: np.array(value, copy=True) for name, value in row.items()}
        for name, value in row.items():
            axes = metadata["observables"][name]["axes"][1:]
            shape = tuple(metadata["dimensions"][axis] for axis in axes)
            if value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError("observations require finite native shapes")
        size = 8 + sum(value.nbytes for value in row.values())
        if (
            len(self._times) >= self.max_records
            or self._bytes + size > self.max_bytes
        ):
            raise ValueError("recording storage limit exceeded")
        if self._metadata is None:
            self._metadata = deepcopy(metadata)
            self.variables = variables
            self._rows = {name: [] for name in variables}
        self._times.append(time)
        for name, value in row.items():
            self._rows[name].append(value)
        self._bytes += size

    def arrays(self):
        """Return detached stacked arrays; time always has units of seconds."""
        if not self._times:
            raise ValueError("no observations recorded")
        return {
            "time": np.array(self._times),
            **{name: np.stack(rows) for name, rows in self._rows.items()},
        }


def _observation_times(output_times, end_time):
    times = np.asarray(output_times, dtype=float)
    if (
        times.ndim != 1
        or not np.all(np.isfinite(times))
        or np.any(times < 0)
        or np.any(np.diff(times) <= 0)
        or np.any(times > end_time)
    ):
        raise ValueError(
            "Output times must be finite, increasing and within the run"
        )
    return set(times) | {end_time}


def _analysis_schedules(
    simulation,
    start,
    end,
    optics,
    optical_times,
    optical_initial,
    ccn,
    ccn_times,
    ccn_initial,
):
    """Bind passive observers and their independent accepted-state schedules."""
    from particula.execution.ccn_recording import CCNObserver
    from particula.execution.optical_recording import OpticalObserver

    schedules = []
    for name, observer, times, initial, expected in (
        ("optical", optics, optical_times, optical_initial, OpticalObserver),
        ("CCN", ccn, ccn_times, ccn_initial, CCNObserver),
    ):
        if observer is None:
            if times is not None or initial:
                raise ValueError(
                    f"A {name} schedule requires a {name} observer"
                )
            continue
        if (
            not isinstance(observer, expected)
            or observer.simulation is not simulation
        ):
            raise ValueError(f"{name} observer belongs to a different owner")
        observer._check_start(start)
        targets = set() if times is None else _observation_times(times, end)
        if initial:
            targets.add(start)
        schedules.append((observer, times is None, targets))
    return schedules


def run_until(  # noqa: C901
    simulation,
    end_time,
    *,
    output_times=(),
    recorder=None,
    optics=None,
    optical_output_times=None,
    optical_initial=False,
    ccn=None,
    ccn_output_times=None,
    ccn_initial=False,
):
    """Advance an owner and observe requested times plus final time.

    The owner supplies time, step(bound), and detached snapshot(). Each output
    is at a complete accepted step. With an OpticalObserver, the default optical
    schedule observes every accepted step without taking snapshots. Explicit
    optical_output_times may shorten CPU steps to reach those times. Set
    optical_initial=True to observe the starting state on the dense schedule.
    CCNObserver accepts an independent ccn_output_times grid and ccn_initial.
    Fixed prepared owners instead use run_prepared.
    """
    end_time = _cpu_batch.duration(end_time, 1)
    start = _cpu_batch.duration(simulation.time, 1)
    if end_time < start:
        raise ValueError("end_time precedes accepted simulation time")
    targets = _observation_times(output_times, end_time)
    schedules = _analysis_schedules(
        simulation,
        start,
        end_time,
        optics,
        optical_output_times,
        optical_initial,
        ccn,
        ccn_output_times,
        ccn_initial,
    )
    for target in sorted(targets.union(*(times for _, _, times in schedules))):
        if target < start:
            continue
        while simulation.time < target:
            before = simulation.time
            simulation.step(target)
            if not before < simulation.time <= target:
                raise RuntimeError(
                    "owner failed to advance to an accepted bounded time"
                )
            for sampler, dense, _ in schedules:
                if dense:
                    sampler.record()
        for sampler, _, times in schedules:
            if target in times:
                sampler.record()
        if target in targets and recorder is not None:
            if isinstance(recorder, Recorder) and (
                recorder.last_time == simulation.time
            ):
                continue
            recorder.record(simulation.time, simulation.snapshot())
    for sampler, _, _ in schedules:
        sampler.flush()
    return simulation
