"""Warp exchange over borrowed, strided float64 EAMxx CUDA fields."""

import numpy as np
import warp as wp

from particula.coupling.eamxx import (
    FEEDBACK,
    GRAVITY,
    TRACERS,
    BandOptics,
    get_kappa_kohler_critical_dry_diameter,
    get_kelvin_radius,
)


@wp.kernel
def _aerosol(
    n: wp.array2d(dtype=wp.float64),
    m: wp.array2d(dtype=wp.float64),
    v: wp.array2d(dtype=wp.float64),
    t: wp.array2d(dtype=wp.float64),
    p: wp.array2d(dtype=wp.float64),
    q: wp.array2d(dtype=wp.float64),
    dp: wp.array2d(dtype=wp.float64),
    dry: wp.array2d(dtype=wp.float64),
    dt_fraction: wp.float64,
    cutoff_times_t: wp.float64,
    gravity: wp.float64,
    mass_to_radius_cubed: wp.float64,
    radius: wp.array1d(dtype=wp.float64),
    bands: wp.array2d(dtype=wp.float64),
    mass: wp.array2d(dtype=wp.float64),
    vapor: wp.array2d(dtype=wp.float64),
    ccn: wp.array2d(dtype=wp.float64),
    tau: wp.array3d(dtype=wp.float64),
    ssa: wp.array3d(dtype=wp.float64),
    asym: wp.array3d(dtype=wp.float64),
    absorption: wp.array3d(dtype=wp.float64),
    error: wp.array1d(dtype=int),
):
    i, k = wp.tid()
    number = n[i, k]
    material = m[i, k]
    gas = v[i, k]
    if (
        not wp.isfinite(
            number
            + material
            + gas
            + t[i, k]
            + p[i, k]
            + q[i, k]
            + dp[i, k]
            + dry[i, k]
        )
        or number < 0
        or material < 0
        or gas < 0
        or (number > 0) != (material > 0)
        or t[i, k] <= 0
        or p[i, k] <= 0
        or q[i, k] < 0
        or q[i, k] >= 1
        or dp[i, k] <= 0
        or dry[i, k] <= 0
    ):
        wp.atomic_max(error, 0, 1)
        return
    r = radius[0]
    if number > 0:
        transfer = dt_fraction * gas
        material += transfer
        gas -= transfer
        r = wp.cbrt(material / number * mass_to_radius_cubed)
        if r < radius[0] or r > radius[radius.shape[0] - 1]:
            wp.atomic_max(error, 0, 2)
            return
    mass[i, k] = material
    vapor[i, k] = gas
    ccn[i, k] = wp.where(
        r + r >= cutoff_times_t / t[i, k],
        number * dp[i, k] / dry[i, k],
        wp.float64(0),
    )
    left = int(0)
    right = radius.shape[0] - 1
    while right - left > 1:
        mid = (left + right) // 2
        if radius[mid] > r:
            right = mid
        else:
            left = mid
    frac = (r - radius[left]) / (radius[right] - radius[left])
    column = number * dp[i, k] / gravity
    for b in range(14):
        ext = wp.lerp(bands[left, b], bands[right, b], frac) * column
        sca = wp.lerp(bands[left, 14 + b], bands[right, 14 + b], frac) * column
        mom = wp.lerp(bands[left, 28 + b], bands[right, 28 + b], frac) * column
        tau[i, b, k] = ext
        ssa[i, b, k] = wp.float64(1)
        asym[i, b, k] = wp.float64(0)
        if ext > 0:
            ssa[i, b, k] = sca / ext
        if sca > 0:
            asym[i, b, k] = mom / sca
    for b in range(16):
        absorption[i, b, k] = (
            wp.lerp(bands[left, 42 + b], bands[right, 42 + b], frac) * column
        )


class DeviceExchange:
    """Stage CUDA outputs and check the cells before committing."""

    def __init__(self, input_dir, rate, ordinal):
        """Bind a physical device and precompute the reference coefficients."""
        if ordinal < 0 or not np.isfinite(rate) or rate < 0:
            raise ValueError(
                "device coupling requires CUDA and a finite nonnegative rate"
            )
        self.device = wp.get_device(f"cuda:{ordinal}")
        self.rate = rate
        optics = BandOptics(input_dir)
        self.radius = wp.array(
            optics.radius, dtype=wp.float64, device=self.device
        )
        self.table = wp.array(
            np.column_stack(optics.tables), dtype=wp.float64, device=self.device
        )
        kelvin = 2 * get_kelvin_radius(0.072, 997.0, 0.01801528, 1.0)
        self.cutoff = get_kappa_kohler_critical_dry_diameter(0.3, 1.001, kelvin)
        self.staged = {}
        self.error = wp.zeros(1, dtype=wp.int32, device=self.device)

    def step(self, timestamp, dt, fields):
        """Borrow the EAMxx device pointers for one synchronous exchange."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("invalid exchange interval")
        views = {}
        for name, descriptor in fields.items():
            if descriptor.dtype != np.float64:
                raise ValueError("CUDA reference requires float64 EAMxx")
            views[name] = wp.array(
                ptr=descriptor.ctypes.data,
                shape=descriptor.shape,
                strides=descriptor.strides,
                dtype=wp.float64,
                device=self.device,
            )
        keys = ("particula_mass", "particula_vapor", *FEEDBACK)
        if not self.staged:
            self.staged = {k: wp.empty_like(views[k]) for k in keys}
        self.error.zero_()
        forcing = (
            *TRACERS,
            "T_mid",
            "p_mid",
            "qv",
            "pseudo_density",
            "pseudo_density_dry",
        )
        wp.launch(
            _aerosol,
            views["T_mid"].shape,
            inputs=[
                *(views[k] for k in forcing),
                -np.expm1(-dt * self.rate),
                self.cutoff,
                GRAVITY,
                3.0 / (4.0 * np.pi * 1500.0),
                self.radius,
                self.table,
                *(self.staged[k] for k in keys),
                self.error,
            ],
            device=self.device,
        )
        if self.error.numpy()[0]:
            raise ValueError(
                "invalid EAMxx device state or radius outside the optical table"
            )
        for k in keys:
            wp.copy(views[k], self.staged[k])
        wp.synchronize_device(self.device)
