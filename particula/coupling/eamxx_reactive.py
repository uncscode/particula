"""CPU CASS callback for transported gases, particle liquid and latent heat."""

import json

import numpy as np

from particula.coupling.eamxx import GRAVITY
from particula.coupling.eamxx_dispersion import (
    mix_pressure,
    pressure_diffusivity,
)
from particula.coupling.eamxx_donors import (
    chemistry,
    move_liquid,
    residence,
    water_exchange,
    wet_geometry,
)
from particula.coupling.eamxx_split import (
    LENGTH,
    cell_ids,
    exchange_seconds,
    release,
    sample_velocity,
)
from particula.coupling.eamxx_split import (
    ParticleExchange as DryExchange,
)
from particula.coupling.eamxx_wet_optics import WetBandOptics


class ParticleExchange(DryExchange):
    """Retain the dry callback as a control and enable the two-gas fixture."""

    def configure_species(
        self,
        gases,
        water=False,
        wet_optics=False,
        area=25e6,
        latent=2501000.0,
        cp=1004.64,
    ):
        """Bind the mechanism and validate host thermodynamics."""
        if (
            list(gases) != ["particula_precursor"]
            or area != self.area
            or wet_optics
            and not water
        ):
            raise ValueError("incompatible CASS mechanism or host cell area")
        if not np.isfinite([latent, cp]).all() or min(latent, cp) <= 0:
            raise ValueError("invalid host thermodynamic constants")
        self.water_enabled, self.wet_optics = water, wet_optics
        self.latent, self.cp = latent, cp
        if wet_optics:
            self.optics = WetBandOptics(self.optics.input_dir)

    def _catalog(self, fields):
        catalog = fields["transported_species"]
        for name in ("qv", "particula_precursor", "particula_vapor"):
            if name not in catalog or catalog[name][0].flags.writeable:
                raise ValueError(f"missing read-only transported field {name}")
            if catalog[name][1] != "kg/kg" or not np.array_equal(
                fields[name], catalog[name][0]
            ):
                raise ValueError(
                    f"unresolved mass units or unequal input for {name}"
                )
        # Metadata is fixture-specific. Units alone never determine a basis.
        mass = {
            "qv",
            "qc",
            "qi",
            "qr",
            "qm",
            "particula_precursor",
            "particula_vapor",
        }
        number = {"nc", "ni", "nr"}
        basis = {key: "kg/kg moist air" for key in mass}
        basis.update(dict.fromkeys(number, "number/kg moist air"))
        basis.update(
            bm="P3 rime volume (m3/kg moist air); native units label 1/kg",
            tke="turbulent kinetic energy per unit mass",
        )
        return {
            name: dict(
                units=u,
                grid=g,
                time_level=t,
                basis=basis.get(name, "native; conversion unspecified"),
            )
            for name, (_, u, g, t) in catalog.items()
        }

    def step(self, timestamp, dt, fields):
        """Advance particles and return local water (kg) and heat (J)."""
        if (
            dt <= 0
            or not np.isfinite(dt)
            or (
                self.timestamp
                and exchange_seconds(timestamp)
                - exchange_seconds(self.timestamp)
                != dt
            )
        ):
            raise ValueError("invalid reactive exchange interval")
        catalog = self._catalog(fields)
        gather = self.grid.gather
        pm, faces, temp, qv, dp, dp_dry, a, b = (
            gather(fields[k])
            for k in (
                "p_mid",
                "p_int",
                "T_mid",
                "qv",
                "pseudo_density",
                "pseudo_density_dry",
                "particula_precursor",
                "particula_vapor",
            )
        )
        wind = np.concatenate(
            (
                gather(fields["horiz_winds"].swapaxes(1, 2)),
                gather(fields["omega"])[..., None],
            ),
            axis=-1,
        )
        if (
            not all(
                np.isfinite(v).all()
                for v in (pm, faces, temp, qv, dp, dp_dry, a, b, wind)
            )
            or min(a.min(), b.min(), qv.min()) < 0
            or qv.max() > 1
            or min(temp.min(), dp.min(), dp_dry.min()) <= 0
            or np.any(np.diff(faces) <= 0)
            or np.any(np.diff(pm) <= 0)
        ):
            raise ValueError("invalid atmospheric exchange state")
        air, dry_air = dp * self.area / GRAVITY, dp_dry * self.area / GRAVITY
        gas_a_in, gas_b_in = a * air, b * air
        gain, net = np.zeros_like(air), np.zeros_like(air)
        transport = np.zeros_like(air)
        saturated = 0.0
        diffusivity = None
        if self.vertical_mixing_seed >= 0:
            diffusivity = pressure_diffusivity(
                faces,
                gather(fields["shoc_mix_dz"]),
                gather(fields["eddy_diff_heat"]),
            )
        if self.timestamp is None:
            pos, count, dry = release(
                faces, air, self.seed_number, self.refinement
            )
            ids = np.arange(len(dry))
            liquid = np.zeros_like(dry)
            before_water = np.zeros_like(air)
        else:
            pos, count, dry, liquid, ids = (
                self.position,
                self.count,
                self.mass,
                self.liquid,
                self.ids,
            )
            before_water = np.bincount(
                cell_ids(pos, self.faces), count * liquid, minlength=air.size
            ).reshape(air.shape)
            pos, dry, liquid, a, b, gain, net, transport, saturated = (
                self._advance(
                    pos,
                    count,
                    dry,
                    liquid,
                    ids,
                    dt,
                    timestamp,
                    pm,
                    faces,
                    wind,
                    diffusivity,
                    air,
                    a,
                    b,
                    qv,
                    temp,
                )
            )
        cells = cell_ids(pos, faces)
        water_kg = np.bincount(
            cells, count * liquid, minlength=air.size
        ).reshape(air.shape)
        outputs = self.diagnose(
            cells,
            count,
            dry,
            air,
            dry_air,
            temp,
            wet_geometry(dry, liquid) if self.wet_optics else None,
        )
        outputs.update(particula_precursor=a, particula_vapor=b)
        if self.water_enabled:
            outputs["particula_water"] = water_kg / air
        if (
            not all(np.isfinite(v).all() for v in (*outputs.values(), net))
            or np.any(liquid < 0)
            or np.any(qv - net / air < 0)
        ):
            raise ValueError("invalid staged feedback")
        if self.rank == 0:
            path = self.directory / f"split-{timestamp}.npz"
            with path.with_suffix(".partial").open("wb") as out:
                np.savez(
                    out,
                    version=4,
                    phase="after_exchange",
                    timestamp=timestamp,
                    config=self.config(),
                    feedback=self.feedback,
                    vertical_mixing_seed=self.vertical_mixing_seed,
                    water_enabled=self.water_enabled,
                    wet_optics=self.wet_optics,
                    latent=self.latent,
                    cp=self.cp,
                    ids=ids,
                    position=pos,
                    count=count,
                    mass=dry,
                    liquid=liquid,
                    cells=cells,
                    interfaces=faces,
                    pressure=pm,
                    velocity=wind,
                    air=air,
                    dry_air=dry_air,
                    temperature=temp,
                    qv=qv,
                    a_in=gas_a_in,
                    a_out=a * air,
                    b_in=gas_b_in,
                    b_out=b * air,
                    gain=gain,
                    transported_water=transport,
                    water_before=before_water,
                    water_after=water_kg,
                    donor_water=net,
                    heat=net * self.latent,
                    saturated_number_seconds=saturated,
                    catalog=json.dumps(catalog),
                    dt=dt,
                    diffusivity=diffusivity
                    if diffusivity is not None
                    else np.empty(0),
                )
            path.with_suffix(".partial").replace(path)
        for name, value in outputs.items():
            fields[name][:] = value[self.grid.local]
        self.position, self.count, self.mass, self.liquid, self.ids = (
            pos,
            count,
            dry,
            liquid,
            ids,
        )
        self.previous, self.faces, self.timestamp = (pm, wind), faces, timestamp
        return net[self.grid.local], (net * self.latent)[self.grid.local]

    def _advance(
        self,
        pos,
        count,
        dry,
        liquid,
        ids,
        dt,
        timestamp,
        pm,
        faces,
        wind,
        diffusivity,
        air,
        a,
        b,
        qv,
        temp,
    ):
        # Put the SHOC walk and resolved flow on one clock.
        locations = cell_ids(pos, self.faces)
        gain, net, transport = (np.zeros_like(air) for _ in range(3))
        saturated = 0.0
        steps = int(np.ceil(dt / self.max_step))
        if diffusivity is not None:
            inverse = np.max(
                8
                * np.maximum(diffusivity[..., :-1], diffusivity[..., 1:])
                / np.diff(pm) ** 2
            )
            steps = max(steps, int(np.ceil(dt * max(0.2, inverse))))
        h = dt / steps
        old_pm, old_vel = self.previous

        def velocity(points, f):
            return (1 - f) * sample_velocity(
                points, old_pm, old_vel
            ) + f * sample_velocity(points, pm, wind)

        for j in range(steps):
            f0, f1 = j / steps, (j + 1) / steps
            mid = pos + 0.5 * h * velocity(pos, f0)
            end = pos + h * velocity(mid, (f0 + f1) / 2)
            edge0 = self.faces + (faces - self.faces) * f0
            edge1 = self.faces + (faces - self.faces) * f1
            if diffusivity is not None:
                nx, ny, nz = pm.shape
                x, y = (
                    np.floor(end[:, :2] * [nx, ny] / LENGTH).astype(int)
                    % (nx, ny)
                ).T
                end[:, 2] = mix_pressure(
                    end[:, 2],
                    x * ny + y,
                    ids,
                    edge1.reshape(-1, nz + 1),
                    pm.reshape(-1, nz),
                    diffusivity.reshape(-1, nz),
                    h,
                    self.vertical_mixing_seed,
                    (exchange_seconds(timestamp) << 32) + j,
                )
            visits = residence(pos, end, edge0, edge1, h)
            a, b, dry, added = chemistry(
                a, b, air, dry, count, visits, h, self.rate
            )
            gain += added
            if self.water_enabled:
                liquid, change, flag = water_exchange(
                    qv - net / air,
                    temp + self.latent / self.cp * net / air,
                    pm,
                    air,
                    dry,
                    liquid,
                    count,
                    visits,
                    self.latent,
                    self.cp,
                    ledger=(locations, transport),
                )
                net += change
                saturated += flag
            pos = end
        move_liquid(locations, cell_ids(pos, faces), count * liquid, transport)
        return pos, dry, liquid, a, b, gain, net, transport, saturated

    def restore(self, timestamp):
        """Require a paired checkpoint and matching exchange settings."""
        with np.load(
            self.directory / f"split-{timestamp}.npz", allow_pickle=False
        ) as f:
            if (
                f["version"] != 4
                or f["phase"] != "after_exchange"
                or f["timestamp"] != timestamp
                or not np.array_equal(f["config"], self.config())
                or f["feedback"] != self.feedback
                or f["vertical_mixing_seed"] != self.vertical_mixing_seed
                or f["water_enabled"] != self.water_enabled
                or f["wet_optics"] != self.wet_optics
                or f["latent"] != self.latent
                or f["cp"] != self.cp
            ):
                raise ValueError("reactive restart configuration mismatch")
            pos, count, dry, liquid, ids = (
                f[k] for k in ("position", "count", "mass", "liquid", "ids")
            )
            pm, wind, faces = f["pressure"], f["velocity"], f["interfaces"]
            if (
                not np.array_equal(ids, np.arange(len(count)))
                or count.ndim != 1
                or pos.shape != (len(count), 3)
                or dry.shape != count.shape
                or liquid.shape != count.shape
                or np.any(liquid < 0)
                or np.any(count <= 0)
                or np.any(dry <= 0)
                or pm.shape[:2] != self.grid.shape
                or wind.shape != (*pm.shape, 3)
                or faces.shape != (*pm.shape[:2], pm.shape[-1] + 1)
                or np.any(np.diff(faces) <= 0)
                or np.any(np.diff(pm) <= 0)
                or not all(
                    np.isfinite(v).all()
                    for v in (pos, count, dry, liquid, pm, wind, faces)
                )
                or not np.array_equal(cell_ids(pos, faces), f["cells"])
            ):
                raise ValueError("invalid reactive particle checkpoint")
            self.position, self.count, self.mass, self.liquid, self.ids = (
                pos,
                count,
                dry,
                liquid,
                ids,
            )
            self.previous, self.faces, self.timestamp = (
                (pm, wind),
                faces,
                timestamp,
            )
