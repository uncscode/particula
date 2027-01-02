"""Resident adapter for resolved bulk chemistry and reactive uptake."""

from dataclasses import astuple, dataclass

import numpy as np
import warp as wp

from particula.dynamics.chemistry import resolved_device as kernels
from particula.dynamics.chemistry.binding import _sparse_stoichiometry
from particula.dynamics.chemistry.resolved import _carry_range
from particula.dynamics.chemistry.resolved_binding import BULK, GAS, UPTAKE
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
    _compensate_bulk = True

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
        _, carry_width = _carry_range(
            b.kinds, len(b.gas_names), width, self._compensate_bulk
        )
        # Six RK vectors, accepted/trial carry, gas fluxes and partials.
        vectors = 6 * width + 2 * carry_width + 2 * b.kinds.count(GAS)
        required = extra + 8 * boxes * (vectors + 2 * slots + len(b.kinds))
        algorithm_mode = getattr(process, "algorithm_mode", "optimized")
        if algorithm_mode == "optimized" and slots > 1:
            block_dim = 256
            has_uptake_plan = any(kind == UPTAKE for kind in b.kinds)
            ng = len(b.gas_names)
            required += 8 * ns  # molar_vol
            single_extra = 8 * boxes * block_dim * ng if has_uptake_plan else 8
            mb_extra = 0
            if slots >= 1024 and boxes <= 16:
                n_blks = (slots + block_dim - 1) // block_dim
                mb_extra = (
                    52 * boxes
                    + 4
                    + (8 * boxes * n_blks * ng if has_uptake_plan else 8)
                )
            required += max(single_extra, mb_extra)
        if (
            type(self.workspace_bytes) is not int
            or self.workspace_bytes < required
        ):
            raise ValueError(
                f"resolved chemistry requires {required} scratch bytes"
            )
        limit = np.iinfo(np.int32).max
        if max(width, solver.max_trials, boxes * vectors) > limit or any(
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
            + ((("transport", b.transport),) if b.transport else ())
            + ((("independent_bulk", True),) if self.independent_bulk else ())
            + (
                (("algorithm_mode", process.algorithm_mode),)
                if getattr(process, "algorithm_mode", "optimized")
                != "optimized"
                else ()
            ),
            capabilities=ProcessCapabilities(
                resident=True, capture=True, checkpoint=True
            ),
            state=(GPUStateSpec("work_counts", (boxes, 2), "int64"),),
        )

    def prepare(self, plan, context):  # noqa: C901
        """Bind native storage and allocate per-box trial workspace."""
        data = plan.values
        target = context.device
        m = kernels.Network()
        m.transport = wp.array(
            np.asarray(data.get("transport", ())).reshape(-1, 2),
            dtype=wp.float64,
            device=target,
        )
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
        ng = gas.shape[1]
        kinds = data["kinds"]
        w.carry_start, carry_width = _carry_range(
            kinds, ng, width, self._compensate_bulk
        )
        w.v = wp.zeros((boxes, 6, width), dtype=wp.float64, device=target)
        w.carry = wp.zeros(
            (boxes, 2, carry_width), dtype=wp.float64, device=target
        )
        # Transpose just the homogeneous gas rows. Within each gas lane,
        # put losses first so the evaluator can select either sign.
        net = np.asarray(data["net"])[np.asarray(kinds) == GAS, :ng]
        offsets, rows, coefficients = _sparse_stoichiometry(net.T)
        lanes = np.repeat(np.arange(ng), np.diff(offsets))
        order = np.lexsort((coefficients, lanes))
        m.gas_offsets = wp.array(offsets, dtype=int, device=target)
        m.gas_rows = wp.array(rows[order], dtype=int, device=target)
        m.gas_net = wp.array(coefficients[order], dtype=int, device=target)
        w.gas_work = wp.zeros(
            (boxes, 2, len(net)), dtype=wp.float64, device=target
        )
        w.reference = wp.zeros((boxes, slots), dtype=wp.float64, device=target)
        w.weights = wp.zeros_like(w.reference)
        w.rates = wp.zeros(
            (boxes, len(data["kinds"])), dtype=wp.float64, device=target
        )
        w.counts = context.state["work_counts"]
        algorithm_mode = data.get("algorithm_mode", "optimized")
        gas_scratch = None
        molar_vol = None
        mb_state = None
        uptake_sources = {
            int(src)
            for k, src in zip(data["kinds"], data["sources"], strict=True)
            if k == UPTAKE
        }
        has_uptake = int(bool(uptake_sources))
        single_uptake_src = (
            next(iter(uptake_sources)) if len(uptake_sources) == 1 else -1
        )
        use_multiblock = False
        if algorithm_mode == "optimized":
            from particula.dynamics.chemistry import (
                _resolved_device_opt as opt_kernels,
            )

            if slots > 1:
                molar_vol = wp.array(
                    np.asarray(data["pm"], dtype=np.float64)
                    / np.asarray(data["density"], dtype=np.float64),
                    dtype=wp.float64,
                    device=target,
                )
                dev_obj = wp.get_device(target)
                if (
                    dev_obj.is_cuda
                    and wp.is_conditional_graph_supported()
                    and slots >= 1024
                    and boxes <= 16
                ):
                    use_multiblock = True
                    n_blks = (
                        slots + opt_kernels.BLOCK_DIM - 1
                    ) // opt_kernels.BLOCK_DIM
                    gas_partials = wp.zeros(
                        (boxes, n_blks, gas.shape[1])
                        if has_uptake
                        else (1, 1, 1),
                        dtype=wp.float64,
                        device=target,
                    )
                    mb_state = {
                        "n_blks": n_blks,
                        "gas_partials": gas_partials,
                        "elapsed": wp.zeros(
                            boxes, dtype=wp.float64, device=target
                        ),
                        "step": wp.zeros(
                            boxes, dtype=wp.float64, device=target
                        ),
                        "h": wp.zeros(boxes, dtype=wp.float64, device=target),
                        "attempt": wp.zeros(
                            boxes, dtype=wp.int32, device=target
                        ),
                        "active": wp.zeros(
                            boxes, dtype=wp.int32, device=target
                        ),
                        "valid": wp.zeros(boxes, dtype=wp.int32, device=target),
                        "norm": wp.zeros(
                            boxes, dtype=wp.float64, device=target
                        ),
                        "accepted": wp.zeros(
                            boxes, dtype=wp.int32, device=target
                        ),
                        "cond": wp.zeros(1, dtype=wp.int32, device=target),
                        "graph": None,
                    }
                    wp.load_module(module=opt_kernels, device=target)
                else:
                    gas_scratch = wp.zeros(
                        (boxes, opt_kernels.BLOCK_DIM, gas.shape[1])
                        if has_uptake
                        else (1, 1, 1),
                        dtype=wp.float64,
                        device=target,
                    )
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

        def _emit_multiblock_step():
            from particula.dynamics.chemistry import (
                _resolved_device_opt as opt_kernels,
            )

            s = mb_state
            dt_val = wp.float64(context.time_step)
            wp.launch(
                opt_kernels.chem_mb_init_box,
                dim=boxes,
                inputs=[
                    m,
                    w,
                    gas,
                    temperature,
                    dt_val,
                    s["elapsed"],
                    s["step"],
                    s["h"],
                    s["attempt"],
                    s["active"],
                    s["valid"],
                    s["norm"],
                    s["cond"],
                    context.failure,
                ],
                device=target,
            )
            wp.launch_tiled(
                opt_kernels.chem_mb_init_slots_tiled,
                dim=[boxes, s["n_blks"]],
                inputs=[
                    m,
                    w,
                    mass,
                    population,
                    volume,
                    molar_vol,
                    s["gas_partials"],
                    has_uptake,
                    single_uptake_src,
                    context.failure,
                ],
                block_dim=opt_kernels.BLOCK_DIM,
                device=target,
            )
            if has_uptake:
                wp.launch(
                    opt_kernels.chem_mb_reduce_gas_partials,
                    dim=(boxes, gas.shape[1]),
                    inputs=[
                        w,
                        s["gas_partials"],
                        s["active"],
                        s["valid"],
                        context.failure,
                        s["n_blks"],
                        2,
                    ],
                    device=target,
                )

            def _mb_body():
                for stg in (1, 2, 3):
                    wp.launch(
                        opt_kernels.chem_mb_gas_stage,
                        dim=boxes,
                        inputs=[
                            m,
                            w,
                            s["h"],
                            s["active"],
                            s["valid"],
                            s["cond"],
                            context.failure,
                            stg,
                        ],
                        device=target,
                    )
                    wp.launch_tiled(
                        opt_kernels.chem_mb_slots_stage_tiled,
                        dim=[boxes, s["n_blks"]],
                        inputs=[
                            m,
                            w,
                            molar_vol,
                            s["gas_partials"],
                            s["h"],
                            s["active"],
                            s["valid"],
                            s["norm"],
                            stg,
                            has_uptake,
                            single_uptake_src,
                        ],
                        block_dim=opt_kernels.BLOCK_DIM,
                        device=target,
                    )
                    if has_uptake:
                        wp.launch(
                            opt_kernels.chem_mb_reduce_gas_partials,
                            dim=(boxes, gas.shape[1]),
                            inputs=[
                                w,
                                s["gas_partials"],
                                s["active"],
                                s["valid"],
                                context.failure,
                                s["n_blks"],
                                stg + 2,
                            ],
                            device=target,
                        )
                wp.launch(
                    opt_kernels.chem_mb_decide,
                    dim=boxes,
                    inputs=[
                        m,
                        w,
                        dt_val,
                        s["elapsed"],
                        s["step"],
                        s["h"],
                        s["attempt"],
                        s["active"],
                        s["valid"],
                        s["norm"],
                        s["accepted"],
                        s["cond"],
                        context.failure,
                    ],
                    device=target,
                )
                wp.launch(
                    opt_kernels.chem_mb_commit_fsal,
                    dim=(boxes, width),
                    inputs=[w, s["accepted"]],
                    device=target,
                )

            wp.capture_while(s["cond"], _mb_body)

        if use_multiblock:
            with wp.ScopedCapture(device=target) as cap:
                _emit_multiblock_step()
            mb_state["graph"] = cap.graph

        def enqueue():
            """Refresh forcing and publish if all solves succeed."""
            if forcing is not None:
                wp.launch(
                    kernels.broadcast_forcing,
                    dim=boxes,
                    inputs=forcing,
                    device=target,
                )
            if algorithm_mode == "optimized":
                from particula.dynamics.chemistry import (
                    _resolved_device_opt as opt_kernels,
                )

                if use_multiblock:
                    if wp.get_device(target).is_capturing:
                        _emit_multiblock_step()
                    else:
                        wp.capture_launch(mb_state["graph"])
                elif slots > 1:
                    wp.launch_tiled(
                        opt_kernels.stage_optimized_tiled,
                        dim=[boxes],
                        inputs=[
                            m,
                            w,
                            gas,
                            mass,
                            population,
                            volume,
                            temperature,
                            wp.float64(context.time_step),
                            gas_scratch,
                            molar_vol,
                            has_uptake,
                            context.failure,
                        ],
                        block_dim=opt_kernels.BLOCK_DIM,
                        device=target,
                    )
                else:
                    wp.launch(
                        opt_kernels.stage_independent_optimized,
                        dim=boxes,
                        inputs=inputs,
                        device=target,
                    )
            else:
                wp.launch(
                    kernels.stage, dim=boxes, inputs=inputs, device=target
                )
            wp.launch(
                kernels.publish,
                dim=(boxes, width),
                inputs=publish,
                device=target,
            )

        resources = inputs if forcing is None else (*inputs, *forcing)
        if gas_scratch is not None:
            resources = (*resources, gas_scratch, molar_vol)
        elif mb_state is not None:
            resources = (
                *resources,
                molar_vol,
                mb_state["elapsed"],
                mb_state["step"],
                mb_state["h"],
                mb_state["attempt"],
                mb_state["active"],
                mb_state["valid"],
                mb_state["norm"],
                mb_state["accepted"],
                mb_state["cond"],
                mb_state["graph"],
            )
        return PreparedOperation(
            plan.name, enqueue, resources, plan.capabilities
        )
