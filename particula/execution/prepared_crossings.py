"""Bind diameter crossing counters to committed prepared process updates."""

from uuid import uuid4

import numpy as np

from particula.execution.extension_registry import PreparedOperation
from particula.execution.prepared_processes import _ProcessPlan


def plan_crossings(process, _aerosol):
    """Freeze the diameter and channel definition in restart metadata."""
    return _ProcessPlan(
        "crossings",
        (("diameter", float(process.target_diameter)), ("version", 1)),
    )


def compile_crossings(_plan, _context):
    """Physical operations run the observer independent of composition order."""
    return lambda: None


def validate_crossings(plans, device):
    """Reject unsupported runners and physics before binding resident state."""
    if not any(plan.family == "crossings" for plan in plans):
        return
    if device.native != "cpu":
        raise ValueError("diameter crossings require prepared Warp CPU")
    allowed = {"crossings", "condensation", "coagulation", "wall_loss"}
    for plan in plans:
        if plan.family not in allowed:
            raise ValueError("unsupported process for diameter crossings")
        config = plan.values
        if plan.family == "coagulation" and any(
            key in config
            for key in (
                "charged_model",
                "mechanisms",
                "atmospheric",
                "subcycling",
            )
        ):
            raise ValueError(
                "diameter crossings require fixed-step Brownian coagulation"
            )
        if plan.family == "condensation" and (
            config["latent"] is not None or "provider" in config
        ):
            raise ValueError(
                "diameter crossings require built-in isothermal condensation"
            )


class PreparedCrossings:
    """Own pre-update slot volumes and the cumulative product ledger."""

    def __init__(self, context, diameter):
        """Allocate buffers once for a fixed box and slot layout."""
        wp = context.wp
        p = context.particles
        shape = p.population.shape
        device = context.device.native
        counts = wp.zeros((shape[0], 2), dtype=wp.int64, device=device)
        context.auxiliary["crossing_counts"] = counts
        context.auxiliary["crossing_run_id"] = wp.array(
            np.frombuffer(uuid4().bytes, dtype=np.uint8),
            dtype=wp.uint8,
            device=device,
        )
        previous = wp.empty(shape, dtype=wp.float64, device=device)
        volumes = [p.masses, p.density, previous]
        self.inputs = volumes + [
            wp.float64(np.pi / 6 * diameter**3),
            counts,
            context.failure,
        ]
        self.device = device
        self.wp = wp

        self.volumes = volumes
        self.shape = shape

    def save(self):
        """Save each slot's pre-update material volume [m³]."""
        from particula.gpu.kernels.crossings import save_volumes

        self.wp.launch(
            save_volumes,
            dim=self.shape,
            inputs=self.volumes,
            device=self.device,
        )

    def growth(self):
        """Count new products and verify monotonicity after each substep."""
        from particula.gpu.kernels.crossings import observe_growth

        self.wp.launch(
            observe_growth,
            dim=self.shape,
            inputs=self.inputs,
            device=self.device,
        )

    def wrap(self, operation, family, bindings):
        """Snapshot parents before each pass and inspect only applied pairs."""
        if family not in {"condensation", "coagulation"}:
            return operation
        after = None
        if family == "coagulation":
            from particula.gpu.kernels.crossings import observe_mergers

            resource = bindings[family]
            pairs = resource.collision_pairs
            inputs = self.inputs + [pairs, resource.n_collisions]

            def mergers():
                self.wp.launch(
                    observe_mergers,
                    dim=pairs.shape[:2],
                    inputs=inputs,
                    device=self.device,
                )

            after = mergers

        def enqueue():
            self.save()
            operation()
            if after is not None:
                after()

        return PreparedOperation(
            operation.name + ".crossings",
            enqueue,
            (operation, self),
            operation.capabilities,
        )
