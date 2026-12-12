"""Resident adapter for resolved bulk chemistry and reactive uptake."""

from dataclasses import astuple, dataclass

import numpy as np
import warp as wp

from particula.dynamics.chemistry import resolved_device as kernels
from particula.dynamics.chemistry.binding import _sparse_stoichiometry
from particula.dynamics.chemistry.resolved_binding import BULK
from particula.execution.extension_registry import (
    PreparedOperation,
    ProcessCapabilities,
)
from particula.execution.process_extensions import GPUProcessPlan, GPUStateSpec


@dataclass(frozen=True)
class ResolvedChemistryAdapter:
    """Preallocate trial vectors with a common failure latch across boxes.

    Args:
        workspace_bytes: Upper bound on temporary solver storage, in bytes.
        independent_bulk: Give each particle its own adaptive RK23 controller.
            Requires exclusively bulk reactions. The default uses one
            controller for the entire box, including any shared reservoir.
    """

    workspace_bytes: int = 256 * 1024**2
    independent_bulk: bool = False

    def plan(self, process, aerosol):
        """Validate metadata, index limits and scratch demand before upload."""
        process.validate(aerosol)
        b, solver = process.bound, process.solver
        boxes, slots, ns = aerosol.particles.masses.shape
        if type(self.independent_bulk) is not bool:
            raise TypeError("independent_bulk must be boolean")
        extra = 0
        if self.independent_bulk:
            if any(kind != BULK for kind in b.kinds):
                raise ValueError(
                    "independent controllers require bulk reactions only"
                )
            boxes, slots = boxes * slots, 1
            extra = 8 * boxes * (len(b.gas_names) + 2)
        width = len(b.gas_names) + slots * ns
        required = extra + 8 * boxes * (6 * width + 2 * slots + len(b.kinds))
        if (
            type(self.workspace_bytes) is not int
            or self.workspace_bytes < required
        ):
            raise ValueError(
                f"resolved chemistry requires {required} scratch bytes"
            )
        limit = np.iinfo(np.int32).max
        if max(width, solver.max_trials, boxes * width * 6) > limit or any(
            abs(n) > limit
            for table in (b.net, b.orders)
            for row in table
            for n in row
        ):
            raise ValueError("resolved chemistry exceeds device index limits")
        return GPUProcessPlan(
            name=process.name,
            extension_id=process.extension_id,
            version=process.version,
            reads=process.reads,
            writes=process.writes,
            parameters=(
                ("identity", process.configuration()),
                ("gm", b.gas_masses),
                ("pm", b.particle_masses),
                ("density", b.density),
                ("net", b.net),
                ("orders", b.orders),
                ("params", b.parameters),
                ("kinds", b.kinds),
                ("sources", b.sources),
                ("solver", astuple(solver)),
            )
            + ((("independent_bulk", True),) if self.independent_bulk else ()),
            capabilities=ProcessCapabilities(
                resident=True, capture=True, checkpoint=True
            ),
            state=(GPUStateSpec("work_counts", (boxes, 2), "int64"),),
        )

    def prepare(self, plan, context):
        """Bind native storage and allocate per-box trial workspace."""
        data = plan.values
        target = context.device
        m = kernels.Network()
        for name in ("gm", "pm", "density", "params"):
            setattr(
                m, name, wp.array(data[name], dtype=wp.float64, device=target)
            )
        m.offsets, m.columns, m.coefficients_net = (
            wp.array(array, dtype=int, device=target)
            for array in _sparse_stoichiometry(data["net"])
        )
        for name in ("orders", "kinds", "sources"):
            setattr(m, name, wp.array(data[name], dtype=int, device=target))
        _, m.rtol, m.atol, m.first, m.minimum, m.maximum, m.limit = data[
            "solver"
        ]
        mass = context.arrays["particles.masses"]
        gas = context.arrays["gas.concentration"]
        boxes, slots, ns = mass.shape
        population = context.arrays["particles.population"]
        volume = context.arrays["particles.volume"]
        temperature = context.arrays["environment.temperature"]
        forcing = None
        if data.get("independent_bulk", False):
            # A bulk-only mechanism never reads the common gas. Reuse the
            # single-box integrator with disjoint particles and inert scratch
            # lanes, keeping the actual gas untouched even at publication.
            members = boxes * slots
            mass = mass.reshape((members, 1, ns))
            population = population.reshape((members, 1))
            gas = wp.zeros(
                (members, gas.shape[1]), dtype=wp.float64, device=target
            )
            volume = wp.empty(members, dtype=wp.float64, device=target)
            temperature = wp.empty(members, dtype=wp.float64, device=target)
            forcing = (
                context.arrays["environment.temperature"],
                context.arrays["particles.volume"],
                slots,
                temperature,
                volume,
            )
            boxes, slots = members, 1
        width = gas.shape[1] + slots * ns
        w = kernels.Stages()
        w.v = wp.zeros((boxes, 6, width), dtype=wp.float64, device=target)
        w.reference = wp.zeros((boxes, slots), dtype=wp.float64, device=target)
        w.weights = wp.zeros_like(w.reference)
        w.rates = wp.zeros(
            (boxes, len(data["kinds"])), dtype=wp.float64, device=target
        )
        w.counts = context.state["work_counts"]
        inputs = (
            m,
            w,
            gas,
            mass,
            population,
            volume,
            temperature,
            wp.float64(context.time_step),
            context.failure,
        )
        publish = (m, w, gas, mass, context.failure)

        def enqueue():
            """Refresh forcing and publish if all solves succeed."""
            if forcing is not None:
                wp.launch(
                    kernels.broadcast_forcing,
                    dim=boxes,
                    inputs=forcing,
                    device=target,
                )
            wp.launch(kernels.stage, dim=boxes, inputs=inputs, device=target)
            wp.launch(
                kernels.publish,
                dim=(boxes, width),
                inputs=publish,
                device=target,
            )

        resources = inputs if forcing is None else (*inputs, *forcing)
        return PreparedOperation(
            plan.name, enqueue, resources, plan.capabilities
        )
