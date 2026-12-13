"""Explicit device binding for fixed-step statistical condensation."""

# mypy: disable-error-code="valid-type"

from dataclasses import replace

import numpy as np
import warp as wp

from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.gpu.conversion import (
    from_warp_particle_data,
    to_warp_particle_data,
)
from particula.gpu.statistical_particles import (
    to_warp_statistical_particles,
)


class WarpStatisticalCondensation:
    """Own weighted shape nodes on one device for direct condensation calls.

    Bind material and gas arrays against nodes using the usual direct kernel
    contract. The original CPU population and source fits remain detached.
    """

    def __init__(
        self,
        particles,
        *,
        device,
        water_index=None,
        flank_intervals=1,
        algorithm_mode="optimized",
    ):
        """Upload statistically weighted triangle endpoints once.

        Args:
            particles: Fitted or previously advanced native CPU population.
            device: Explicit Warp device identifier.
            water_index: Liquid water material lane, default last.
            flank_intervals: Minimum intervals per original triangle flank.
            algorithm_mode: Kernel evaluation mode: ``"optimized"`` (default,
                fused proposal/gate/bound and block-cooperative reductions) or
                ``"reference"`` (textbook multi-stage kernels).
        """
        if not isinstance(algorithm_mode, str) or algorithm_mode not in (
            "optimized",
            "reference",
        ):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )
        self.algorithm_mode = algorithm_mode
        self.resident = to_warp_statistical_particles(particles, device=device)
        self._layout, nodes = StatisticalCondensationLayout.from_particles(
            particles, water_index=water_index, flank_intervals=flank_intervals
        )
        self.nodes = to_warp_particle_data(nodes, device=device)
        self._elapsed = 0.0

    def step(self, gas, temperature, pressure, time_step, **options):
        """Advance the resident shape through four native condensation stages.

        Args:
            gas: Device-resident gas container.
            temperature: Scalar or per-box temperature (K), or None with
                an environment binding.
            pressure: Scalar or per-box pressure (Pa), or None with an
                environment binding.
            time_step: Total duration (s).
            **options: Native condensation configuration, species mapping and
                output buffers bound to this carrier's nodes.

        Returns:
            This carrier and the native per-node, per-material transfer (kg).
            Caller-supplied transfer storage retains its identity.
        """
        from particula.gpu.kernels.condensation import condensation_step_gpu

        mode = options.pop("algorithm_mode", self.algorithm_mode)
        if not isinstance(mode, str) or mode not in ("optimized", "reference"):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )
        if mode != self.algorithm_mode:
            raise ValueError(
                "step algorithm_mode must match carrier algorithm_mode"
            )
        if (
            "reduction" not in options
            and mode == "optimized"
            and self.nodes.masses.shape[1] >= 64
            and wp.get_device(self.nodes.masses.device).is_cuda
        ):
            options["reduction"] = "chunked"
        _, transferred = condensation_step_gpu(
            self.nodes,
            gas,
            temperature,
            pressure,
            time_step,
            algorithm_mode=mode,
            **options,
        )
        self._elapsed += time_step
        return self, transferred

    def to_cpu(self):
        """Synchronize and restore statistical rows, live flanks and clocks.

        Returns:
            Detached statistical population with CPU distribution diagnostics.
        """
        return self._layout.restore(
            from_warp_particle_data(self.nodes), self._elapsed
        )


@wp.kernel
def _count_occupied_rows(
    population: wp.array2d(dtype=wp.float64),
    slots: wp.array2d(dtype=wp.int32),
    offsets: wp.array2d(dtype=wp.int32),
    result: wp.array(dtype=wp.int32),
):
    """Count rows containing a surviving endpoint, once per statistical row.

    Args:
        population: Physical multiplicity by box and evaluation point.
        slots: Evaluation point indices sorted by row in each box.
        offsets: Start and end offsets into slots for each statistical row.
        result: Initially zero occupied row count per parcel.
    """
    box, row = wp.tid()  # type: ignore[misc]
    for position in range(offsets[box, row], offsets[box, row + 1]):
        if population[box, slots[box, position]] > 0.0:
            wp.atomic_add(result, box, 1)
            break


def _bind_shape_diagnostics(owner):
    """Bind a compact occupied-row reduction to native inventory diagnostics.

    Args:
        owner: Prepared statistical session with device-resident node counts.

    Returns:
        Callable producing physical inventories and the occupied row count.
    """
    layout = owner._statistical_layout
    population = owner._session.particles.population
    slots = np.zeros(population.shape, dtype=np.int32)
    offsets = np.zeros(
        (population.shape[0], layout.template.n_particles + 1), dtype=np.int32
    )
    for box, (packet, active) in enumerate(
        zip(layout.packets, layout.indices, strict=True)
    ):
        row = packet["row"][packet["edge_group"][active // 2]]
        slots[box, : len(row)] = np.argsort(row, kind="stable")
        offsets[box, 1:] = np.cumsum(
            np.bincount(row, minlength=layout.template.n_particles)
        )
    device = owner.device.native
    device_slots = wp.array(slots, device=device)
    device_offsets = wp.array(offsets, device=device)
    occupied = wp.zeros(len(slots), dtype=wp.int32, device=device)
    native = owner._diagnostics

    def observe():
        """Reduce live statistical rows alongside native number and mass."""
        diagnostics = native()
        occupied.zero_()
        wp.launch(
            _count_occupied_rows,
            dim=(len(slots), offsets.shape[1] - 1),
            inputs=[population, device_slots, device_offsets, occupied],
            device=device,
        )
        return replace(
            diagnostics, active_slots=occupied.numpy().astype(np.int64)
        )

    return observe
