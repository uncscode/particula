"""Native resident bindings for one statistical chemistry process."""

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


def get_chemistry_registry(process):
    """Bind exactly one supported process to its resident kernels.

    Args:
        process: Native statistical particle or gas-only chemistry.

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
    elif type(process) is GasChemistry:
        registry.register(GasChemistry, GasChemistryAdapter())
    else:
        raise TypeError("unsupported statistical chemistry process")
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
