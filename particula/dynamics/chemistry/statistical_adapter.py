"""Resident chemistry bindings for shared statistical particle nodes."""

from dataclasses import replace

from particula.aerosol import Aerosol
from particula.dynamics.chemistry.adapter import GasChemistryAdapter
from particula.dynamics.chemistry.process import GasChemistry
from particula.dynamics.chemistry.resolved_adapter import (
    ResolvedChemistryAdapter,
)
from particula.dynamics.chemistry.resolved_binding import BULK
from particula.dynamics.chemistry.statistical import (
    StatisticalChemistry,
    _validate_state,
)
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.execution.extension_registry import ProcessRegistry


class _StatisticalAdapter(ResolvedChemistryAdapter):
    """Use the resolved ODE kernels with statistical material identities."""

    _compensate_bulk = False

    def plan(self, process, aerosol):
        """Include dry species order and identifiers in the restart identity.

        Args:
            process: Statistical chemistry bound to the fitted materials.
            aerosol: Weighted wet endpoints with gas and environment.

        Returns:
            Frozen device plan including the validated scratch requirement.
        """
        plan = super().plan(process._process, aerosol)
        return replace(
            plan,
            extension_id="particula.statistical_chemistry",
            parameters=plan.parameters
            + (
                ("species", process.bound.species),
                ("registry", process.bound.registry),
            ),
        )


def get_chemistry_registry(process, gas=None):
    """Bind the requested chemistry operations to their resident kernels.

    Args:
        process: Native statistical particle chemistry or gas kinetics.
            May be None when only gas kinetics are supplied separately.
        gas: Optional additional gas kinetics for particle chemistry.

    Returns:
        Internal registry for preparing or restoring the requested process.
    """
    registry = ProcessRegistry()
    if type(process) is StatisticalChemistry:
        independent = all(
            kind == BULK for kind in process.bound.reactions.kinds
        )
        registry.register(
            StatisticalChemistry,
            _StatisticalAdapter(independent_bulk=independent),
        )
    elif process is not None and type(process) is not GasChemistry:
        raise TypeError("unsupported statistical chemistry process")
    if process is None and gas is None:
        raise TypeError("expected a chemistry process")
    if gas is not None and type(gas) is not GasChemistry:
        raise TypeError("expected native gas chemistry")
    if type(process) is GasChemistry or gas is not None:
        registry.register(GasChemistry, GasChemistryAdapter())
    return registry


def get_chemistry_nodes(process, aerosol):
    """Detach the weighted state before a resident upload.

    Args:
        process: Native gas or statistical particle chemistry.
        aerosol: Initial native statistical aerosol.

    Returns:
        Immutable shape mapping and solver aerosol. Gas-only kinetics use
        subgroup inventories solely for diagnostics and leave the original
        fitted packet intact.
    """
    _validate_state(aerosol)
    if type(process) is StatisticalChemistry:
        process.bound.validate_materials(aerosol.particles)
        quadrature = "rank"
    else:
        quadrature = "subgroup"
    layout, nodes = StatisticalCondensationLayout.from_particles(
        aerosol.particles, quadrature=quadrature
    )
    return layout, Aerosol(
        particles=nodes,
        gas=aerosol.gas.copy(),
        environment=aerosol.environment.copy(),
    )
