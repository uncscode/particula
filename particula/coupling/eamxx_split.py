"""Pressure-coordinate Lagrangian aerosol and native vapor on the CASS plane.

Particle rows have persistent identity. Their coordinates are unwrapped x, y
(m) and absolute pressure (Pa). Number weights are extensive. Material is kg
per represented particle. All ranks replicate the small qualification domain.
"""

import os
from datetime import date
from pathlib import Path

import numpy as np

from particula.coupling.eamxx import (
    FEEDBACK,
    GRAVITY,
    BandOptics,
    activation_mask,
)
from particula.coupling.eamxx_dispersion import (
    mix_pressure,
    pressure_diffusivity,
)
from particula.coupling.eamxx_grid import PeriodicPlane

LENGTH = 50000.0
DENSITY = 1500.0
SEED_MASS = 4 * np.pi / 3 * (100e-9) ** 3 * DENSITY


def exchange_seconds(timestamp):
    """Decode the EAMxx date and seconds since midnight."""
    day, seconds = timestamp.rsplit("-", 1)
    value = int(seconds)
    if not 0 <= value < 86400:
        raise ValueError("invalid EAMxx exchange timestamp")
    return 86400 * date.fromisoformat(day).toordinal() + value


def sample_velocity(position, pressure, velocity):
    """Interpolate (u, v, omega) in each pressure column then horizontally."""
    nx, ny, nz = pressure.shape
    frac = position[:, :2] / (LENGTH / np.array([nx, ny])) - 0.5
    corner = np.floor(frac).astype(int)
    frac -= corner
    result = np.zeros_like(position)
    for i, wx in enumerate((1 - frac[:, 0], frac[:, 0])):
        for j, wy in enumerate((1 - frac[:, 1], frac[:, 1])):
            x = (corner[:, 0] + i) % nx
            y = (corner[:, 1] + j) % ny
            p = position[:, 2]
            k = np.clip(
                (pressure[x, y] <= p[:, None]).sum(axis=1) - 1, 0, nz - 2
            )
            w = np.clip(
                (p - pressure[x, y, k])
                / (pressure[x, y, k + 1] - pressure[x, y, k]),
                0,
                1,
            )
            result += (wx * wy)[:, None] * (
                (1 - w[:, None]) * velocity[x, y, k]
                + w[:, None] * velocity[x, y, k + 1]
            )
    return result


def advance_positions(position, previous, current, dt, max_step):
    """Advance (x, y, p) by midpoint integration between two EAMxx frames."""
    if not np.isfinite([dt, max_step]).all() or min(dt, max_step) <= 0:
        raise ValueError("particle integration requires positive finite steps")
    n = int(np.ceil(dt / max_step))
    h = dt / n
    result = position.copy()

    def sample(point, fraction):
        a = sample_velocity(point, *previous)
        b = sample_velocity(point, *current)
        return (1 - fraction) * a + fraction * b

    for step in range(n):
        mid = result + 0.5 * h * sample(result, step / n)
        result += h * sample(mid, (step + 0.5) / n)
    return result


def mix_positions(
    position,
    pm,
    interfaces,
    diffusivity,
    dt,
    seed,
    timestamp,
    particle_ids=None,
):
    """Apply vertical SHOC mixing in each particle’s destination column."""
    nx, ny, nz = pm.shape
    ij = np.floor(position[:, :2] * [nx, ny] / LENGTH).astype(int)
    columns = (ij[:, 0] % nx) * ny + ij[:, 1] % ny
    position[:, 2] = mix_pressure(
        position[:, 2],
        columns,
        np.arange(len(position)) if particle_ids is None else particle_ids,
        interfaces.reshape(-1, nz + 1),
        pm.reshape(-1, nz),
        diffusivity.reshape(-1, nz),
        dt,
        seed,
        exchange_seconds(timestamp),
    )


def cell_ids(position, interfaces):
    """Map continuous points to periodic columns and moving pressure layers."""
    nx, ny, nzp = interfaces.shape
    x, y = (
        np.floor(position[:, :2] / (LENGTH / np.array([nx, ny]))).astype(int)
        % (nx, ny)
    ).T
    levels = interfaces[x, y]
    k = (levels <= position[:, 2, None]).sum(axis=1) - 1
    if np.any((k < 0) | (k >= nzp - 1)):
        raise ValueError("particle outside the CASS pressure domain")
    return np.ravel_multi_index((x, y, k), (nx, ny, nzp - 1))


def release(interfaces, air, number, refinement, pressure_samples=2):
    """Seed a seam-crossing plume, stratified within occupied host layers."""
    if (
        not isinstance(pressure_samples, (int, np.integer))
        or pressure_samples < 1
    ):
        raise ValueError("pressure_samples must be a positive integer")
    nx, ny, _ = air.shape
    dx, dy = LENGTH / nx, LENGTH / ny
    x, y = np.meshgrid(
        (np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy, indexing="ij"
    )
    rx = (x - 45000 + LENGTH / 2) % LENGTH - LENGTH / 2
    ry = y - 25000
    p = 0.5 * (interfaces[..., 1:] + interfaces[..., :-1])
    mask = (
        ((abs(rx) <= 10000) & (abs(ry) <= 10000))[..., None]
        & (abs(p - 85000) <= 7500)
        & (number > 0)
    )
    i, j, k = np.where(mask)
    amplitude = np.exp(
        -0.5
        * (
            (rx[i, j] / 6000) ** 2
            + (ry[i, j] / 6000) ** 2
            + ((p[i, j, k] - 85000) / 5500) ** 2
        )
    )
    frac = (np.arange(refinement) + 0.5) / refinement
    vertical = (np.arange(pressure_samples) + 0.5) / pressure_samples
    fx, fy, fp = (
        a.ravel() for a in np.meshgrid(frac, frac, vertical, indexing="ij")
    )
    lo, hi = interfaces[i, j, k, None], interfaces[i, j, k + 1, None]
    position = np.stack(
        np.broadcast_arrays(
            (i[:, None] + fx) * dx, (j[:, None] + fy) * dy, lo + (hi - lo) * fp
        ),
        axis=-1,
    ).reshape(-1, 3)
    count = np.repeat(number * amplitude * air[i, j, k] / len(fp), len(fp))
    return position, count, np.full(count.shape, SEED_MASS)


def exchange_material(cells, count, mass, vapor, air, dt, rate, basis):
    """Uptake with frozen area for an interval, conserving kg in each layer.

    The reference rate in s⁻¹ applies to 1e8 spherical 100 nm seeds per kg
    of moist air. The occupied-cell control uses the same rate in every
    occupied layer. The returned particle material is kg per physical seed.
    """
    if basis == "surface":
        # Common factors 4πr₀² cancel in uptake and allocation.
        share = np.cbrt(mass / SEED_MASS) ** 2
    elif basis == "occupied":
        share = np.ones_like(mass)
    else:
        raise ValueError("unknown split uptake basis")
    area_sum = np.bincount(cells, weights=count * share, minlength=air.size)
    area_by_layer = area_sum.reshape(air.shape)
    scale = (
        area_by_layer / (air * 1e8) if basis == "surface" else area_by_layer > 0
    )
    loss = -np.expm1(-rate * dt * scale) * vapor
    gain = loss * air
    return (
        mass + gain.ravel()[cells] * share / area_sum[cells],
        vapor - loss,
        gain,
    )


class ParticleExchange:
    """Two-way CPU callback for resolved aerosol motion on the CASS plane."""

    def __init__(
        self,
        directory,
        rank,
        coefficients,
        rate,
        x,
        y,
        communicator,
        refinement,
        seed_number,
        trajectory_step,
        feedback,
        uptake_basis,
        vertical_mixing_seed=-1,
    ):
        """Bind the physical ordering and configure the controlled release."""
        from mpi4py import MPI

        self.grid = PeriodicPlane(MPI.Comm.f2py(communicator), x, y, 1, 0)
        self.trace_owners = (
            self.grid.gather(np.full(len(x), rank, dtype=int))
            if os.environ.get("EAMXX_PARTICULA_TRACE")
            else None
        )
        self.area = np.prod(self.grid.spacing)
        self.optics = BandOptics(coefficients)
        self.directory = Path(directory)
        self.rank = rank
        self.rate, self.refinement = rate, refinement
        self.seed_number, self.max_step = seed_number, trajectory_step
        self.feedback = feedback
        self.uptake_basis = uptake_basis
        self.vertical_mixing_seed = vertical_mixing_seed
        if (
            not -1 <= vertical_mixing_seed <= 2**31 - 1
            or refinement < 1
            or feedback not in ("both", "off")
            or uptake_basis not in ("surface", "occupied")
            or not np.isfinite([rate, seed_number, trajectory_step]).all()
            or min(rate, seed_number) < 0
            or trajectory_step <= 0
        ):
            raise ValueError("invalid split configuration")
        self.timestamp = None

    def diagnose(
        self, cells, count, mass, air, dry_air, temperature, optical_state=None
    ):
        """Accumulate CCN, optical depths and scattering moments by particle."""
        shape = air.shape

        def collect(weights):
            return np.bincount(
                cells, weights=weights, minlength=air.size
            ).reshape(shape)

        number = collect(count) / air
        material = collect(count * mass) / air
        radius = np.cbrt(3 * mass / (4 * np.pi * DENSITY))
        active = self.feedback == "both" and count.size > 0
        ccn = (
            collect(count * activation_mask(radius, temperature.ravel()[cells]))
            / dry_air
            if active
            else np.zeros(shape)
        )
        sw = np.zeros((*shape[:2], 14, shape[2]))
        ssa = np.ones_like(sw)
        asym = np.zeros_like(sw)
        lw = np.zeros((*shape[:2], 16, shape[2]))
        if active:
            if optical_state is None:
                ext, albedo, g, absorb = self.optics.layer_properties(
                    radius[:, None], count[:, None] / self.area
                )
            else:
                wet_radius, fraction = optical_state
                ext, albedo, g, absorb = self.optics.wet_properties(
                    wet_radius, count / self.area, fraction
                )
            for b in range(14):
                tau = collect(ext[:, b, 0])
                scattered = ext[:, b, 0] * albedo[:, b, 0]
                scattering = collect(scattered)
                sw[:, :, b] = tau
                np.divide(scattering, tau, out=ssa[:, :, b], where=tau > 0)
                np.divide(
                    collect(scattered * g[:, b, 0]),
                    scattering,
                    out=asym[:, :, b],
                    where=scattering > 0,
                )
            for b in range(16):
                lw[:, :, b] = collect(absorb[:, b, 0])
        return dict(zip(FEEDBACK, (ccn, sw, ssa, asym, lw), strict=True)) | {
            "particula_num": number,
            "particula_mass": material,
        }

    def step(self, timestamp, dt, fields):
        """Move particles, consume transported vapor and publish feedback."""
        if self.timestamp is not None and (
            exchange_seconds(timestamp) - exchange_seconds(self.timestamp) != dt
        ):
            raise ValueError("split exchange timestamps disagree with interval")
        gather = self.grid.gather
        pm = gather(fields["p_mid"])
        interfaces = gather(fields["p_int"])
        vel = np.concatenate(
            (
                gather(fields["horiz_winds"].swapaxes(1, 2)),
                gather(fields["omega"])[..., None],
            ),
            axis=-1,
        )
        air = gather(fields["pseudo_density"]) * (self.area / GRAVITY)
        dry_air = gather(fields["pseudo_density_dry"]) * (self.area / GRAVITY)
        vapor = gather(fields["particula_vapor"])
        temp = gather(fields["T_mid"])
        if (
            not np.isfinite(dt)
            or dt <= 0
            or not all(
                np.isfinite(a).all()
                for a in (pm, interfaces, vel, air, dry_air, vapor, temp)
            )
            or np.any(vapor < 0)
            or np.any(air <= 0)
            or np.any(dry_air <= 0)
            or np.any(temp <= 0)
            or np.any(np.diff(pm, axis=2) <= 0)
            or np.any(np.diff(interfaces, axis=2) <= 0)
        ):
            raise ValueError("invalid split transport inputs")
        mixing = self.vertical_mixing_seed >= 0
        if mixing:
            diffusivity = pressure_diffusivity(
                interfaces,
                gather(fields["shoc_mix_dz"]),
                gather(fields["eddy_diff_heat"]),
            )
        if self.timestamp is None:
            position, count, mass = release(
                interfaces, air, self.seed_number, self.refinement
            )
            exposure = 0.0
        else:
            count, mass = self.count, self.mass
            position = advance_positions(
                self.position, self.previous, (pm, vel), dt, self.max_step
            )
            if mixing:
                mix_positions(
                    position,
                    pm,
                    interfaces,
                    diffusivity,
                    dt,
                    self.vertical_mixing_seed,
                    timestamp,
                )
            exposure = dt
        cells = cell_ids(position, interfaces)
        mass, remaining, gain = exchange_material(
            cells,
            count,
            mass,
            vapor,
            air,
            exposure,
            self.rate,
            self.uptake_basis,
        )
        outputs = self.diagnose(cells, count, mass, air, dry_air, temp)
        outputs["particula_vapor"] = remaining
        if not all(np.isfinite(a).all() for a in outputs.values()):
            raise ValueError("nonfinite split feedback")
        for name, value in outputs.items():
            fields[name][:] = value[self.grid.local]
        self.position, self.count, self.mass = position, count, mass
        self.previous = (pm, vel)
        self.timestamp = timestamp
        if self.rank == 0:
            trace = {}
            if mixing and self.trace_owners is not None:
                trace = {
                    "column_owner": self.trace_owners,
                    "dry_air": dry_air,
                    "interfaces": interfaces,
                    "pressure_diffusivity": diffusivity,
                }
            path = self.directory / f"split-{timestamp}.npz"
            with path.with_suffix(".partial").open("wb") as out:
                np.savez(
                    out,
                    **trace,
                    version=3,
                    vertical_mixing_seed=self.vertical_mixing_seed,
                    uptake_basis=self.uptake_basis,
                    timestamp=timestamp,
                    position=position,
                    count=count,
                    mass=mass,
                    pressure=pm,
                    velocity=vel,
                    config=self.config(),
                    feedback=self.feedback,
                    cells=cells,
                    gas_in=vapor * air,
                    gas_out=remaining * air,
                    gain=gain,
                    air=air,
                    temperature=temp,
                    dt=dt,
                )
            path.with_suffix(".partial").replace(path)

    def config(self):
        """Return the numeric release and integration settings for restart."""
        return np.array(
            [
                self.rate,
                self.refinement,
                self.seed_number,
                self.max_step,
                *self.grid.shape,
            ]
        )

    def restore(self, timestamp):
        """Restore particles and the previous velocity frame."""
        with np.load(
            self.directory / f"split-{timestamp}.npz", allow_pickle=False
        ) as f:
            if (
                f["version"] not in (1, 2, 3)
                or int(f.get("vertical_mixing_seed", -1))
                != self.vertical_mixing_seed
                or str(f.get("uptake_basis", "occupied")) != self.uptake_basis
                or str(f["timestamp"]) != timestamp
                or str(f["feedback"]) != self.feedback
                or not np.array_equal(f["config"], self.config())
            ):
                raise ValueError("split restart does not match this case")
            position, count, mass = (
                f[k] for k in ("position", "count", "mass")
            )
            pm, vel = f["pressure"], f["velocity"]
            if (
                count.ndim != 1
                or position.shape != (len(count), 3)
                or mass.shape != count.shape
                or pm.ndim != 3
                or pm.shape[:2] != self.grid.shape
                or vel.shape != (*pm.shape, 3)
                or not all(
                    np.isfinite(v).all()
                    for v in (position, count, mass, pm, vel)
                )
                or np.any(count <= 0)
                or np.any(mass <= 0)
                or np.any(np.diff(pm, axis=2) <= 0)
            ):
                raise ValueError("invalid split restart state")
            self.position, self.count, self.mass = position, count, mass
            self.previous, self.timestamp = (pm, vel), timestamp
