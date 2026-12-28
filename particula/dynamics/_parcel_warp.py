"""Synchronous Warp CPU stages for a host-owned warm parcel batch.

Each kernel sees packed, contiguous float64 views and writes only private
outputs. The host checks air, donor budgets and errors before acceptance.
"""

import numpy as np
import warp as wp

from particula.dynamics import parcel
from particula.dynamics._parcel_exchange import _Step
from particula.execution._condensation_ode_kernels import FloatVector, stage
from particula.execution.ode import TrialDomainError
from particula.gpu.kernels import forced_parcel as kernels


def _view(values):
    """Bind one packed host vector without a conversion or device transfer."""
    if (
        values.dtype != np.float64
        or values.ndim != 1
        or not values.flags.c_contiguous
    ):
        raise ValueError("expected a contiguous float64 parcel vector")
    view: FloatVector = wp.array(
        values, dtype=wp.float64, device="cpu", copy=False
    )
    if not view.device.is_cpu or view.ptr != values.ctypes.data:
        raise RuntimeError("Warp did not bind the requested CPU view")
    return view


class WarpStep(_Step):
    """Run the active particle stages on Warp CPU."""

    device = "warp:cpu"

    def _launch(self, kernel, inputs, outputs):
        """Keep owners alive for the synchronous launch, outside any tape."""
        try:
            wp.launch(
                kernel,
                dim=self.classes.ids.size,
                inputs=[
                    _view(x) if isinstance(x, np.ndarray) else float(x)
                    for x in inputs
                ],
                outputs=[_view(x) for x in outputs],
                device="cpu",
                record_tape=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Warp CPU {kernel.key} failed: {exc}") from exc
        self.launches += 1

    def _probe(self, time, water, evaluations, fixed_h=0.0):
        """Evaluate the native drive and optionally the relaxed water mass."""
        state, delta, gross = self.propose(time, water)
        box = self.classes.box
        outputs = np.full((10, water.size), np.nan)
        self._launch(
            kernels.growth,
            (
                water,
                self.classes.dry,
                state.wet_radius,
                state.temperature[box],
                state.pressure[box],
                state.rh[box],
                self.process.kappa,
                fixed_h,
            ),
            outputs,
        )
        if not np.isfinite(outputs).all():
            raise TrialDomainError("nonfinite Warp growth or water proposal")
        (
            es,
            diffusion,
            conductivity,
            activity,
            kelvin,
            eq,
            resistance,
            dr2,
            rate,
            updated,
        ) = outputs
        growth = parcel._WaterGrowth(
            dr2=dr2,
            equilibrium=eq,
            diffusion=diffusion,
            resistance=resistance,
            conductivity=conductivity,
            activity=activity,
            kelvin=kelvin,
        )
        # Empty boxes have no particle kernel but still report a carrier es.
        saturation = parcel._saturation_pressure(state.temperature)
        saturation[box] = es
        evaluations.append(
            self.record(state, delta, gross, saturation, growth, rate)
        )
        return rate, updated

    def _stage(self, h, k1, k2, k3, a, b, c):
        """Form a distinct stage from the accepted water inventory."""
        water = self.start.water_kg
        result = np.full_like(water, np.nan)
        self._launch(stage, (water, k1, k2, k3, h, a, b, c), (result,))
        return result

    def advance(self, h, end, evaluations):
        """Use the native Warp relaxed increment or all four RK23 rates."""
        start = self.start.time_s
        water = self.start.water_kg
        if self.controls.method == "fixed_relaxed":
            _, candidate = self._probe(start, water, evaluations, fixed_h=h)
            return self.propose(end, candidate)[0], 0.0

        k1, _ = self._probe(start, water, evaluations)
        y2 = self._stage(h, k1, k1, k1, 0.5, 0, 0)
        k2, _ = self._probe(start + h / 2, y2, evaluations)
        y3 = self._stage(h, k1, k2, k2, 0, 0.75, 0)
        k3, _ = self._probe(start + 3 * h / 4, y3, evaluations)
        y4 = self._stage(h, k1, k2, k3, 2 / 9, 1 / 3, 4 / 9)
        k4, _ = self._probe(end, y4, evaluations)
        final = evaluations[-1].state
        return final, self._norm(final, water, h, k1, k2, k3, k4)

    def _norm(self, final, water, h, k1, k2, k3, k4):
        """Reduce the embedded water error on the selected device."""
        defect = np.full_like(water, np.nan)
        self._launch(kernels.defect, (k1, k2, k3, k4, h), (defect,))
        if not np.isfinite(defect).all():
            raise TrialDomainError("nonfinite Warp RK23 defect")
        return self.error(final, defect)
