"""Resident Warp exchange and regrouping of statistical particles."""

from copy import deepcopy

import numpy as np
import warp as wp

from particula.gpu.conversion import _validate_device
from particula.gpu.kernels import statistical_transport as kernels
from particula.particles.statistical_transport import (
    RegroupResult,
    StatisticalParticleTransport,
    _get_allocation_update,
    _get_unit_interval,
)


class WarpStatisticalParticleTransport:
    """Own the ledgers and layout workspace for statistical transport.

    Calls on one session are sequential. Separate sessions own independent
    scratch space and can be advanced in any order. Use to_cpu for an explicit
    synchronized copy including the fitted conditional shapes.
    """

    def __init__(self, source: StatisticalParticleTransport, *, device: str):
        """Upload an independent transport session to Warp CPU or CUDA.

        Args:
            source: Initialized single- or two-parcel CPU transport session.
            device: Explicit Warp device, such as cpu or cuda:0.
        """
        _validate_device(wp, device)
        self.device = str(wp.get_device(device))
        self._source = deepcopy(source)
        self._weights: wp.array = wp.array(source._weights, device=self.device)
        self._starts: wp.array = wp.array(
            source._starts.astype(np.int32), device=self.device
        )
        # Fixed staging buffers prevent allocations during exchange/regroup.
        self._staged_weights: wp.array = wp.empty_like(self._weights)
        self._staged_starts: wp.array = wp.empty_like(self._starts)
        self._status: wp.array = wp.zeros(3, dtype=wp.int32, device=self.device)
        self._initial_order: wp.array = wp.array(
            source._initial_order, device=self.device
        )
        self._receive_order: wp.array = wp.array(
            source._receive_order, device=self.device
        )
        self._classes: wp.array = wp.array(source._classes, device=self.device)
        self._diameter: wp.array = wp.array(
            source._diameter, device=self.device
        )
        self._endpoint_minima: wp.array = wp.array(
            source._min_unit_counts, device=self.device
        )
        self._count_terms: wp.array = wp.array(
            source._count_terms, device=self.device
        )
        self._exact_minima = False
        self._inventory: wp.array = wp.array(
            np.column_stack(
                (
                    source._counts,
                    source._water,
                    source._cloud * source._counts,
                    source._masses,
                )
            ),
            device=self.device,
        )
        self._totals = wp.empty(
            self._inventory.shape[1], dtype=wp.float64, device=self.device
        )
        self._length = len(source._counts)
        self._priority = wp.empty(
            self._length, dtype=wp.float64, device=self.device
        )
        self._scratch = kernels._RowWorkspace()
        for field in ("first", "lengths", "labels"):
            setattr(
                self._scratch,
                field,
                wp.empty(self._length, dtype=wp.int32, device=self.device),
            )
        for field in ("minimum", "maximum", "scores"):
            setattr(
                self._scratch,
                field,
                wp.empty(self._length, dtype=wp.float64, device=self.device),
            )

    def to_cpu(self):
        """Download live boundaries and weights for CPU continuation.

        Returns:
            Independent CPU transport session including the applied allocations.
        """
        result = deepcopy(self._source)
        result._weights = self._weights.numpy().copy()
        result._starts = self._starts.numpy().astype(bool)
        return result

    def _sum_inventory(self, weights, parcel):
        """Reduce resident count, water and dry species inventories.

        Args:
            weights: Device multiplicity ledger for the candidate state.
            parcel: Session-local parcel index.
        """
        wp.launch(
            kernels._compute_totals,
            dim=self._inventory.shape[1],
            inputs=[weights, self._inventory, parcel, self._totals],
            device=self.device,
        )

    def _adjust(
        self, weights, starts, parcel, applied, attempts, fill_only, status
    ):
        """Adjust staged row boundaries using the current inventory totals.

        Args:
            weights: Candidate device ledger.
            starts: Candidate row boundary mask on the device.
            parcel: Target parcel index.
            applied: Updated cloud allocation fraction.
            attempts: Maximum requested moves.
            fill_only: Stop when the core budget is reached on admission.
            status: Device transaction error, arrival and move counters.
        """
        if not self._length or not attempts:
            return
        wp.launch(
            kernels._compute_priorities,
            dim=self._length,
            inputs=[
                weights,
                self._inventory,
                self._totals,
                parcel,
                applied,
                self._priority,
            ],
            device=self.device,
        )
        wp.launch(
            kernels._adjust_layout,
            dim=1,
            inputs=[
                weights,
                starts,
                self._receive_order
                if fill_only or self._source._mapped[parcel]
                else self._initial_order,
                self._classes,
                self._diameter,
                self._priority,
                parcel,
                self._source._ratio,
                self._source._limit,
                self._source._core[parcel],
                attempts,
                int(fill_only),
                self._scratch,
                status,
            ],
            device=self.device,
        )

    def exchange(self, donor, fraction):
        """Transfer multiplicity on device and commit both parcel ledgers.

        Args:
            donor: Sending parcel index, zero or one.
            fraction: Fraction of each donor subgroup's physical multiplicity.

        Raises:
            OverflowError: The transfer exceeds capacity, float64 range or
                multiplicity resolution.
            ValueError: Parcel index or fraction is invalid.
        """
        self._source._check_exchange(donor)
        fraction = _get_unit_interval(fraction, "transfer fraction")
        if not fraction or not self._length:
            return
        receiver = 1 - donor
        error, arrival, _ = self._stage_exchange(donor, fraction)
        if error == 3 and not self._exact_minima:
            # Resolve coincident ranks once, keeping both ledgers on device.
            self._endpoint_minima.assign(self._source._exact_endpoint_minima())
            self._exact_minima = True
            error, arrival, _ = self._stage_exchange(donor, fraction)
        if error in (1, 3):
            raise OverflowError(
                "transfer exceeds float64 multiplicity resolution"
            )
        if error == 2:
            raise OverflowError("receiving statistical row capacity exhausted")
        if arrival == 0:
            return
        if arrival == 2:
            self._source._mapped[receiver] = True
            self._source._relabeled[receiver] = True
        self._weights, self._staged_weights = (
            self._staged_weights,
            self._weights,
        )
        self._starts, self._staged_starts = self._staged_starts, self._starts

    def _stage_exchange(self, donor, fraction):
        """Check the proposed weights and layout before committing either."""
        receiver = 1 - donor
        wp.copy(self._staged_weights, self._weights)
        wp.copy(self._staged_starts, self._starts)
        self._status.zero_()
        # Row priorities are computed only after admission. Reuse their
        # scratch to carry individually rounded counts between kernels.
        counts = self._priority
        wp.launch(
            kernels._stage_exchange,
            dim=self._length,
            inputs=[
                self._weights,
                self._inventory,
                self._endpoint_minima,
                self._staged_weights,
                counts,
                self._staged_starts,
                donor,
                fraction,
                self._status,
            ],
            device=self.device,
        )
        self._sum_inventory(self._staged_weights, receiver)
        wp.launch(
            kernels._pack_arrivals,
            dim=1,
            inputs=[
                self._staged_weights,
                self._staged_starts,
                self._receive_order,
                self._classes,
                self._diameter,
                self._totals,
                self._inventory,
                counts,
                self._count_terms,
                self._source.volume[receiver],
                receiver,
                self._source._ratio,
                self._source._limit,
                self._source._capacity[receiver],
                self._status,
            ],
            device=self.device,
        )
        self._adjust(
            self._staged_weights,
            self._staged_starts,
            receiver,
            self._source._applied[receiver],
            self._source._core[receiver],
            True,
            self._status,
        )
        return self._status.numpy()

    def regroup(self, parcel, *, threshold=40.0, target=None):
        """Check the allocation and move feasible boundaries on device.

        Args:
            parcel: Session-local parcel index.
            threshold: Allocation gap in points, or zero to disable.
            target: Optional explicit cloud allocation fraction.

        Returns:
            Allocation gaps and counts of requested and completed row moves.
        """
        self._source._check_parcel(parcel)
        if target is None:
            self._sum_inventory(self._weights, parcel)
            total, _, cloudy = self._totals.numpy()[:3]
            scaled = min(1.0, cloudy / total / 0.08) if total else 0.0
            target = scaled**2 * (3 - 2 * scaled)
        target = _get_unit_interval(target, "allocation target")
        applied = self._source._applied[parcel]
        updated, requested = _get_allocation_update(
            applied, target, threshold, self._source._core[parcel]
        )
        moved = 0
        if requested and self._length:
            wp.copy(self._staged_starts, self._starts)
            self._status.zero_()
            self._sum_inventory(self._weights, parcel)
            self._adjust(
                self._weights,
                self._staged_starts,
                parcel,
                updated,
                requested,
                False,
                self._status,
            )
            moved = int(self._status.numpy()[2])
            self._starts, self._staged_starts = (
                self._staged_starts,
                self._starts,
            )
        self._source._relabeled[parcel] |= bool(moved)
        self._source._applied[parcel] = updated
        return RegroupResult(
            40 * abs(target - applied),
            40 * abs(target - updated),
            requested,
            moved,
        )

    def to_resident_particles(self, parcel):
        """Export one parcel into the unified fixed-capacity resident carrier.

        Args:
            parcel: Session-local parcel index.

        Returns:
            ``WarpStatisticalParticleData`` on ``self.device``.
        """
        from particula.gpu.statistical_particles import (
            to_warp_statistical_particles,
        )

        return to_warp_statistical_particles(
            self.to_cpu().to_statistical_particles(parcel),
            device=self.device,
        )
