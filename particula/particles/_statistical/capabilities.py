"""Live capability matrix for native statistical particle support.

Each row records process × strategy × backend qualification status synced with
``_reject_statistical_dynamics`` and the owning process adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CapabilityStatus = Literal[
    "qualified",
    "explicitly_rejected",
    "pending",
    "not_applicable",
]

VALID_STATUSES: frozenset[str] = frozenset(
    {"qualified", "explicitly_rejected", "pending", "not_applicable"}
)


@dataclass(frozen=True)
class StatisticalCapabilityEntry:
    """One row of the tracked statistical-particle capability matrix."""

    key: str
    process: str
    strategy: str
    cpu: CapabilityStatus
    warp_cpu: CapabilityStatus
    cuda: CapabilityStatus
    prepared: CapabilityStatus
    adaptive: CapabilityStatus
    capture: CapabilityStatus
    checkpoint: CapabilityStatus
    rejection_reason: str = ""


STATISTICAL_CAPABILITY_MATRIX: tuple[StatisticalCapabilityEntry, ...] = (
    StatisticalCapabilityEntry(
        key="storage_transfer",
        process="storage",
        strategy="StatisticalParticleData / to_warp_statistical_particles",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="not_applicable",
        adaptive="not_applicable",
        capture="pending",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="transport",
        process="transport",
        strategy=(
            "StatisticalParticleTransport / WarpStatisticalParticleTransport"
        ),
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="not_applicable",
        adaptive="not_applicable",
        capture="pending",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="condensation_isothermal",
        process="condensation",
        strategy="MassCondensation(CondensationIsothermal)",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="not_applicable",
        capture="qualified",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="condensation_staggered",
        process="condensation",
        strategy="MassCondensation(CondensationIsothermalStaggered)",
        cpu="qualified",
        warp_cpu="explicitly_rejected",
        cuda="explicitly_rejected",
        prepared="explicitly_rejected",
        adaptive="not_applicable",
        capture="explicitly_rejected",
        checkpoint="explicitly_rejected",
        rejection_reason=(
            "GPU preparation supports equal-step condensation only "
            "(CondensationIsothermal or CondensationLatentHeat)."
        ),
    ),
    StatisticalCapabilityEntry(
        key="condensation_latent_heat",
        process="condensation",
        strategy="MassCondensation(CondensationLatentHeat) without ventilation",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="not_applicable",
        capture="qualified",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="condensation_adaptive_ode",
        process="condensation",
        strategy=(
            "CondensationODE / GPUCondensationODE / GPUResidentCondensation"
        ),
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="not_applicable",
        adaptive="qualified",
        capture="qualified",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="condensation_rising_parcel",
        process="condensation",
        strategy="StatisticalParcelHandoff(ParcelRK23 / ParcelROS3)",
        cpu="qualified",
        warp_cpu="explicitly_rejected",
        cuda="qualified",
        prepared="not_applicable",
        adaptive="qualified",
        capture="qualified",
        checkpoint="pending",
        rejection_reason=(
            "Resident multi-vapor parcel requires CUDA conditional graphs."
        ),
    ),
    StatisticalCapabilityEntry(
        key="coagulation_resolved_kernels",
        process="coagulation",
        strategy=(
            "Coagulation(particle_resolved kernels — full_pairs; "
            "Brownian size_first)"
        ),
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="qualified",
        capture="explicitly_rejected",
        checkpoint="qualified",
        rejection_reason=(
            "Prepared statistical coagulation runs via explicit step() / "
            "subcycling without CUDA graph capture."
        ),
    ),
    StatisticalCapabilityEntry(
        key="coagulation_non_resolved_or_non_brownian_size_first",
        process="coagulation",
        strategy=(
            "Coagulation(discrete/continuous_pdf or non-Brownian size_first)"
        ),
        cpu="explicitly_rejected",
        warp_cpu="explicitly_rejected",
        cuda="explicitly_rejected",
        prepared="explicitly_rejected",
        adaptive="not_applicable",
        capture="explicitly_rejected",
        checkpoint="explicitly_rejected",
        rejection_reason=(
            "Statistical coagulation requires particle_resolved kernel "
            "strategies, and size_first sampling requires Brownian kernels."
        ),
    ),
    StatisticalCapabilityEntry(
        key="nucleation",
        process="nucleation",
        strategy="Nucleation",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="not_applicable",
        capture="explicitly_rejected",
        checkpoint="qualified",
        rejection_reason="Graph capture is unavailable for this prepared step.",
    ),
    StatisticalCapabilityEntry(
        key="wall_loss",
        process="wall_loss",
        strategy="WallLoss",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="not_applicable",
        capture="explicitly_rejected",
        checkpoint="qualified",
        rejection_reason="Graph capture is unavailable for this prepared step.",
    ),
    StatisticalCapabilityEntry(
        key="dilution",
        process="dilution",
        strategy="Dilution",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="not_applicable",
        capture="explicitly_rejected",
        checkpoint="qualified",
        rejection_reason="Graph capture is unavailable for this prepared step.",
    ),
    StatisticalCapabilityEntry(
        key="gas_chemistry",
        process="chemistry",
        strategy="GasChemistry (RK23 or ROS3)",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="qualified",
        capture="explicitly_rejected",
        rejection_reason="Gas chemistry does not support graph capture.",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="statistical_chemistry",
        process="chemistry",
        strategy="StatisticalChemistry (RK23)",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="qualified",
        capture="qualified",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="statistical_ions",
        process="ions",
        strategy="advance_statistical_ions (LF2013)",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="not_applicable",
        adaptive="not_applicable",
        capture="not_applicable",
        checkpoint="not_applicable",
    ),
    StatisticalCapabilityEntry(
        key="statistical_equilibrium",
        process="equilibrium",
        strategy="Equilibria",
        cpu="explicitly_rejected",
        warp_cpu="explicitly_rejected",
        cuda="explicitly_rejected",
        prepared="explicitly_rejected",
        adaptive="not_applicable",
        capture="not_applicable",
        checkpoint="not_applicable",
        rejection_reason="Equilibria requires a phase-to-particle mapping.",
    ),
    StatisticalCapabilityEntry(
        key="coupled_chemistry_growth",
        process="pipeline",
        strategy="StatisticalChemistry | MassCondensation",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="not_applicable",
        capture="qualified",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="closed_exchange",
        process="transport",
        strategy="StatisticalExchange / WarpStatisticalExchange",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="not_applicable",
        adaptive="not_applicable",
        capture="qualified",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="prepared_coupled_pipeline",
        process="pipeline",
        strategy="Fixed-step statistical endpoints with full-pair collisions",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="not_applicable",
        capture="qualified",
        checkpoint="qualified",
    ),
    StatisticalCapabilityEntry(
        key="coupled_observations",
        process="observations",
        strategy="Bulk, CCN and homogeneous optics in coupled cycles",
        cpu="qualified",
        warp_cpu="qualified",
        cuda="qualified",
        prepared="qualified",
        adaptive="not_applicable",
        capture="not_applicable",
        checkpoint="not_applicable",
    ),
    StatisticalCapabilityEntry(
        key="snapshot_observations",
        process="observations",
        strategy="Dry counter, concentric spheres and air heating",
        cpu="qualified",
        warp_cpu="not_applicable",
        cuda="not_applicable",
        prepared="not_applicable",
        adaptive="not_applicable",
        capture="not_applicable",
        checkpoint="not_applicable",
    ),
    StatisticalCapabilityEntry(
        key="individual_observations",
        process="observations",
        strategy="SeedCohort / DiameterCrossings",
        cpu="explicitly_rejected",
        warp_cpu="not_applicable",
        cuda="not_applicable",
        prepared="not_applicable",
        adaptive="not_applicable",
        capture="not_applicable",
        checkpoint="not_applicable",
        rejection_reason="Rows cannot identify individual resolved members.",
    ),
)


def get_capability_entry(key: str) -> StatisticalCapabilityEntry:
    """Look up a tracked capability row by its stable key."""
    for entry in STATISTICAL_CAPABILITY_MATRIX:
        if entry.key == key:
            return entry
    raise KeyError(f"unknown statistical capability key: {key}")
