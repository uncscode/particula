"""EAMxx aligned-grid reference for one neutral, internally mixed seed class.

The host transports number and both mass ratios per kg of moist air. Local
physics uses first-order uptake of a non-water vapor. This controlled material
has density 1500 kg/m³, constant κ=0.3 and a constant complex optical index.
"""

import os
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from particula.optics import get_mie_efficiencies
from particula.particles import get_kappa_kohler_critical_dry_diameter
from particula.particles.properties.kelvin_effect_module import (
    get_kelvin_radius,
)

# Physics constants from the pinned EAMxx physics_constants.hpp.
GRAVITY = 9.80616
TRACERS = ("particula_num", "particula_mass", "particula_vapor")
FEEDBACK = ("nccn", "aero_tau_sw", "aero_ssa_sw", "aero_g_sw", "aero_tau_lw")


def activation_mask(radius, temperature):
    """Return dry seeds activated at the fixture supersaturation of 0.1%."""
    kelvin = 2 * get_kelvin_radius(0.072, 997.0, 0.01801528, temperature)
    cutoff = get_kappa_kohler_critical_dry_diameter(0.3, 1.001, kelvin)
    return 2 * radius >= cutoff


def advance_ratios(number, mass, vapor, rate, dt):
    """Return new particle and vapor kg/kg after uptake by occupied seeds."""
    if not (np.isfinite(dt) and dt > 0 and np.isfinite(rate) and rate >= 0):
        raise ValueError("invalid EAMxx coupling interval or uptake rate")
    for values in (number, mass, vapor):
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("nonfinite or negative tracer inventory")
    if np.any((number > 0) != (mass > 0)):
        raise ValueError("particle number and mass must occupy the same cells")
    transfer = np.where(number > 0, -np.expm1(-dt * rate) * vapor, 0.0)
    return mass + transfer, vapor - transfer


class BandOptics:
    """Band means of Mie cross sections on a bounded dry radius table."""

    def __init__(self, input_dir):
        """Bind the two pinned RRTMGP coefficient files."""
        self.input_dir = Path(input_dir)
        self.radius = np.geomspace(20e-9, 2e-6, 257)

    @cached_property
    def tables(self):
        """SW extinction, scattering, first moment, and LW absorption in m²."""
        return self.band_tables(lambda wavelength: 1.5 + 0.02j)

    def band_tables(self, refractive_index):
        """Integrate a wavelength-dependent material on the radius table."""
        nodes, weights = np.polynomial.legendre.leggauss(8)
        tables = []
        for kind, descriptor, temperature in (
            ("sw", "g112", 5772.0),
            ("lw", "g128", 280.0),
        ):
            filename = f"rrtmgp-data-{kind}-{descriptor}-210809.nc"
            with netcdf_file(self.input_dir / filename, mmap=False) as nc:
                bands = nc.variables["bnd_limits_wavenumber"].data.copy()
            expected_bands = 14 if kind == "sw" else 16
            if bands.shape != (expected_bands, 2) or np.any(
                bands[:, 1] <= bands[:, 0]
            ):
                raise ValueError(f"unexpected {kind} wavenumber limits")
            # Integrate the Planck spectrum per wavenumber within each band.
            wn = bands.mean(axis=1)[:, None] + np.diff(bands) * nodes / 2
            spectral = (
                weights * wn**3 / np.expm1(1.438776877 * wn / temperature)
            )
            spectral /= spectral.sum(axis=1, keepdims=True)
            r = self.radius[:, None, None]
            eff = get_mie_efficiencies(
                r, 0.01 / wn, refractive_index(0.01 / wn)
            )
            area = np.pi * r**2
            channels = (
                (eff.extinction, eff.scattering, eff.scattering * eff.asymmetry)
                if kind == "sw"
                else (eff.absorption,)
            )
            for channel in channels:
                tables.append(np.sum(area * channel * spectral, axis=-1))
        return tuple(tables)

    def layer_properties(self, radius, column_number):
        """Return four arrays in EAMxx (column, band, level) layout."""
        occupied = column_number > 0
        if np.any(
            occupied & ((radius < self.radius[0]) | (radius > self.radius[-1]))
        ):
            raise ValueError("occupied seed radius outside the optical table")
        right = np.clip(
            np.searchsorted(self.radius, radius), 1, len(self.radius) - 1
        )
        left = right - 1
        fraction = np.clip(
            (radius - self.radius[left])
            / (self.radius[right] - self.radius[left]),
            0,
            1,
        )[..., None]
        ext, sca, first, absorb = (
            (table[left] + fraction * (table[right] - table[left]))
            * column_number[..., None]
            for table in self.tables
        )
        ssa = np.divide(sca, ext, out=np.ones_like(ext), where=ext > 0)
        asymmetry = np.divide(first, sca, out=np.zeros_like(sca), where=sca > 0)
        return [a.swapaxes(1, 2) for a in (ext, ssa, asymmetry, absorb)]


class AlignedExchange:
    """One Python object per EAMxx process and rank, with timestamped replay."""

    def __init__(
        self,
        mode,
        directory,
        rank,
        gids,
        input_dir,
        uptake_rate,
        x=None,
        y=None,
        communicator=None,
        refinement=2,
        offset=0.5,
        pulse_time="",
        feedback="both",
    ):
        """Bind this rank and its feedback fields for the chosen exchange."""
        if feedback not in ("both", "ccn", "optics", "lw", "sw"):
            raise ValueError("invalid feedback selection")
        self.feedback = feedback
        self.plane = None
        if mode == "plane":
            from mpi4py import MPI

            from particula.coupling.eamxx_grid import PeriodicPlane

            self.plane = PeriodicPlane(
                MPI.Comm.f2py(communicator), x, y, refinement, offset
            )
        self.x, self.y = x, y
        self.pulse_time = pulse_time
        if mode not in ("record", "replay", "active", "plane"):
            raise ValueError("unknown EAMxx exchange mode")
        self.trace = os.getenv("EAMXX_PARTICULA_TRACE")
        self.last_timestamp = None
        self.mode = mode
        self.directory = Path(directory)
        self.rank = rank
        self.gids = np.array(gids, copy=True)
        self.rate = uptake_rate
        self.optics = BandOptics(input_dir)

    def restore(self, timestamp):
        """Restore the globally ordered fine grid at the host restart time."""
        grid = self.plane
        with np.load(
            self.directory / f"plane-{timestamp}.npz", allow_pickle=False
        ) as state:
            if (
                str(state["timestamp"]) != timestamp
                or state["version"] != 1
                or not np.array_equal(state["x"], grid.axes[0])
                or not np.array_equal(state["y"], grid.axes[1])
                or grid.refinement != state["refinement"]
                or grid.offset != state["offset"]
                or self.rate != state["rate"]
                or self.pulse_time != str(state["pulse_time"])
            ):
                raise ValueError(
                    "Particula checkpoint does not match the exchange"
                )
            air, ratios, winds = (state[k] for k in ("air", "ratios", "winds"))
            shape = tuple(n * grid.refinement for n in grid.shape)
            if (
                air.ndim != 3
                or air.shape[:2] != shape
                or ratios.shape != (*air.shape, 3)
                or winds.shape != (*air.shape, 2)
                or np.any(air <= 0)
                or np.any(ratios < 0)
                or not all(np.isfinite(v).all() for v in (air, ratios, winds))
            ):
                raise ValueError(
                    "invalid Particula checkpoint inventory or geometry"
                )
            grid.air, grid.ratios, grid.winds = air, ratios, winds
            self.last_timestamp = timestamp

    def step(self, timestamp, dt, fields):
        """Advance one host interval and publish its complete update."""
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            raise ValueError("repeated or out-of-order Particula exchange")
        path = self.directory / f"spa-{timestamp}-r{self.rank}.npz"
        if self.mode == "record":
            with path.open("xb") as out:
                np.savez(
                    out,
                    gids=self.gids,
                    dt=dt,
                    **{k: fields[k] for k in FEEDBACK},
                )
            return
        if self.mode == "replay":
            with np.load(path, allow_pickle=False) as src:
                if (
                    not np.array_equal(src["gids"], self.gids)
                    or dt != src["dt"]
                ):
                    raise ValueError(
                        "SPA recording has a different grid or timestep"
                    )
                results = {k: src[k] for k in FEEDBACK}
        else:
            results = self._active_step(timestamp, dt, fields)
        for key, value in results.items():
            if value.shape != fields[key].shape or not np.isfinite(value).all():
                raise ValueError(f"invalid EAMxx result for {key}")
        for key, value in results.items():
            fields[key][:] = value
        self.last_timestamp = timestamp
        if self.plane is not None and self.rank == 0:
            self._save_plane(timestamp, dt)

    def _save_plane(self, timestamp, dt):
        grid = self.plane
        path = self.directory / f"plane-{timestamp}.npz"
        temporary = path.with_suffix(".partial")
        with temporary.open("wb") as out:
            np.savez(
                out,
                version=1,
                timestamp=timestamp,
                ratios=grid.ratios,
                air=grid.air,
                winds=grid.winds,
                boundary=grid.boundary,
                dt=dt,
                refinement=grid.refinement,
                offset=grid.offset,
                x=grid.axes[0],
                y=grid.axes[1],
                rate=self.rate,
                pulse_time=self.pulse_time,
            )
        temporary.replace(path)

    def _active_step(self, timestamp, dt, fields):
        if self.trace:
            with (
                Path(self.trace) / f"forcing-{timestamp}-r{self.rank}.npz"
            ).open("xb") as out:
                np.savez(
                    out,
                    gids=self.gids,
                    T_mid=fields["T_mid"],
                    qv=fields["qv"],
                    vapor=fields["particula_vapor"],
                    mass=fields["particula_mass"],
                )
        inputs = dict(fields)
        if timestamp == self.pulse_time:
            # Place the source near the periodic seam of the 50 km plane.
            dx = (np.asarray(self.x) - 45000 + 25000) % 50000 - 25000
            dy = (np.asarray(self.y) - 25000 + 25000) % 50000 - 25000
            pattern = np.exp(
                -(dx**2 + dy**2)[:, None] / (2 * 6000**2)
                - ((fields["p_mid"] - 85000) / 10000) ** 2 / 2
            )
            for k in TRACERS:
                inputs[k] = fields[k] * (1 + pattern)
        mass, vapor = advance_ratios(
            *(inputs[k] for k in TRACERS), self.rate, dt
        )
        updated = {
            "particula_mass": mass,
            "particula_vapor": vapor,
            "particula_num": inputs["particula_num"],
        }
        if self.plane is None:
            results = self.diagnose(inputs | updated)
        else:
            results = self.plane.step(inputs, dt, self.rate, self.diagnose)
        if self.feedback in ("optics", "lw", "sw"):
            results["nccn"].fill(0)
        if self.feedback in ("ccn", "lw"):
            results["aero_tau_sw"].fill(0)
        if self.feedback in ("ccn", "sw"):
            results["aero_tau_lw"].fill(0)
        results.update(updated)
        return results

    def diagnose(self, fields):
        """Map EAMxx moist-air ratios to dry CCN and layer optics."""
        number, mass = fields["particula_num"], fields["particula_mass"]
        temperature, pressure, qv, dp, dp_dry = (
            fields[k]
            for k in (
                "T_mid",
                "p_mid",
                "qv",
                "pseudo_density",
                "pseudo_density_dry",
            )
        )
        if any(
            np.any(v <= 0) or not np.isfinite(v).all()
            for v in (temperature, pressure, dp, dp_dry)
        ) or np.any((qv < 0) | (qv >= 1) | ~np.isfinite(qv)):
            raise ValueError("invalid EAMxx layer thermodynamics")
        per_seed = np.divide(
            mass, number, out=np.zeros_like(mass), where=number > 0
        )
        radius = np.cbrt(3 * per_seed / (4 * np.pi * 1500.0))
        nccn = np.where(
            activation_mask(radius, temperature), number * (dp / dp_dry), 0.0
        )
        optical = self.optics.layer_properties(radius, number * dp / GRAVITY)
        return dict(zip(FEEDBACK, (nccn, *optical), strict=True))
