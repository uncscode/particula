"""Replay tracer capture and export second-cloud wet spectra."""

# %% Finite SO2 tracer capture versus maintained gas at matched effective gamma.
# Nominal 1 m3, 0.8 of initial air and particles, maintained peak LWC.
import numpy as np
import polars as pl
from chamber import OUT, V, dry, ref, sphere
from particula import Aerosol, ProcessRegistry
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.resolved import ResolvedChemistry
from particula.dynamics.chemistry.resolved_adapter import (
    ResolvedChemistryAdapter,
)
from particula.dynamics.parcel import (
    RD,
    RHO_W,
    RV,
    ParcelInitialState,
    ParcelROS3,
    _saturation_pressure,
    run_parcel,
)
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData

M = 0.064066


def setup(row, seconds=180):
    """Calibrate one effective uptake probability for this run."""
    gas = row["cap"] / V * 1e-6 * M * 0.8
    n = row["N"] * 1e6 * 0.8 * row["act"]
    water = row["water"] * 0.001 / n
    radius = (water * 3 / (4 * np.pi * 1000)) ** (1 / 3)
    temperature = row["Tmin"]
    speed = (8 * 8.314462618 * temperature / (np.pi * M)) ** 0.5
    gamma = (
        row["model"] / row["cap"] / (np.pi * radius**2 * speed * n * seconds)
    )
    p = ParticleData(
        masses=np.array([[[water, 0.0]]]),
        density=np.array([1000.0, 1770.0]),
        concentration=np.array([[n]]),
        charge=np.zeros((1, 1)),
        volume=np.ones(1),
        distribution_type="particle_resolved",
    )
    state = Aerosol(
        particles=p,
        gas=GasData(
            ["SO2"], np.array([M]), np.array([[gas]]), np.array([False])
        ),
        environment=EnvironmentData(
            temperature=np.array([temperature]),
            pressure=np.array([0.8 * row["implied_Pa"]]),
            saturation_ratio=np.zeros((1, 1)),
        ),
    )
    spec = {"molar_mass_kg_per_mol": M, "elements": {"S": 1, "O": 2}}
    mech = ReactionMechanism.from_dict(
        {
            "version": 2,
            "basis": "mol/m^3-phase",
            "species": {"gas:SO2": spec, "particle:caught": spec},
            "reactions": [
                {
                    "id": "trap",
                    "reactants": {"gas:SO2": 1},
                    "products": {"particle:caught": 1},
                    "rate": {"type": "reactive_uptake", "gamma": gamma},
                }
            ],
        }
    )
    proc = ResolvedChemistry(
        mech.bind_resolved(state, {"particle:caught": 1}),
        ChemistrySolver(rtol=1e-8, atol=1e-17),
    )
    return state, proc, gas, n, gamma, 2 * radius * 1e6


# %%
def run(row, nsteps):
    """Check finite CUDA uptake against a constant-area sink."""
    state, proc, gas, n, gamma, du = setup(row)
    reg = ProcessRegistry()
    reg.register(ResolvedChemistry, ResolvedChemistryAdapter())

    with proc.prepare(
        state, device="cuda:0", time_step=180.0 / nsteps, process_registry=reg
    ) as sim:
        sim.capture()
        for _ in range(nsteps):
            sim.step()
        s = sim.snapshot()
    z = s.gas.concentration[0, 0] / gas
    f = s.particles.masses[0, 0, 1] * n / gas
    g = row["cap"] * f
    ref = row["cap"] * (-np.expm1(-row["model"] / row["cap"]))
    if not (
        0 <= z <= 1
        and f >= 0
        and abs(z + f - 1) < 1e-7
        and abs(g - ref) < 0.001
    ):
        raise ValueError(
            "Tracer uptake violates closure or the analytic reference"
        )
    return dict(
        stage=row["stage"],
        steps=nsteps,
        gamma=gamma,
        wet_um=du,
        held=row["model"],
        finite=g,
        analytic=ref,
        gas_left=z,
        closure=z + f - 1,
        error=g - row["obs"],
    )


def residue(i, bins, held):
    """Add equal sulfate volume to each activated seed, splitting one bin."""
    s = ref[i]
    d, n, _ = dry(i, bins)
    active = np.clip(np.cumsum(n) - s["N"] * (1 - s["act"]), 0, n)
    gain = s["model"] if held else -s["cap"] * np.expm1(-s["model"] / s["cap"])
    diameter = np.r_[np.cbrt(d**3 + 6e9 * gain / (np.pi * sum(active))), d]
    counts = 0.8 * np.r_[active, n - active]
    if not (abs(counts @ sphere(diameter) / 0.8 - s["seed"] - gain) < 1e-7):
        raise ValueError("Dry residue lost seed or newly captured sulfur")
    return diameter[counts > 0], counts[counts > 0]


def rise(d, n, w, k=0.61, temperature=283.0, spacing=0.25, height=200.0):
    """Pass dry diameters (nm) and concentrations (cm⁻³) to a moist parcel."""
    pressure = 95000.0
    vapor_pressure = 0.99 * _saturation_pressure(temperature)
    mixing = RD / RV * vapor_pressure / (pressure - vapor_pressure)
    volume = (RD + RV * mixing) * temperature / pressure
    radii = d * 5e-10
    numbers = n * 1e6 * volume
    state = ParcelInitialState(
        radii, numbers, float(k), pressure, temperature, mixing
    )
    parcel = run_parcel(
        state,
        device="cuda:0",
        updraft=float(w),
        timestep=spacing / w,
        steps=int(height / spacing),
        adaptive=ParcelROS3(rtol=1e-6),
    )
    water = parcel.vapor + 4 * np.pi / 3 * RHO_W * (
        (parcel.wet_radius**3 - radii**3) @ numbers
    )
    if not (np.ptp(water) < 1e-9 and (parcel.wet_radius >= radii).all()):
        raise ValueError("Parcel water or dry radius bound failed")
    if not (0 < np.argmax(parcel.supersaturation) < len(water) - 1):
        raise ValueError("Ascent missed the supersaturation peak")
    return parcel.wet_radius * 2e6, n * volume / parcel.volume[:, None]


def spectra():
    """Export exact wet-diameter exceedances on a common 0.05 µm grid."""
    for i, speed in [(1, 1.0), (2, 2.0)]:
        for bins in (512, 1024):
            for held in (False, True):
                wet, number = rise(*residue(i, bins, held), speed)
                for height in (50, 65, 120, 200):
                    j = height * 4
                    for diameter in (
                        np.arange(201) / 20
                        if bins == 1024 and height == 120
                        else [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
                    ):
                        yield dict(
                            stage=ref[i]["stage"],
                            speed=speed,
                            bins=bins,
                            held=held,
                            height=height,
                            diameter=diameter,
                            count=number[j] @ (wet[j] >= diameter),
                        )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([run(s, steps) for s in ref for steps in (6, 12)]).write_csv(
        OUT / "tracer.csv"
    )
    pl.DataFrame(list(spectra())).write_csv(OUT / "spectra.csv")
