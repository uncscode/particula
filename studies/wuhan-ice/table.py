"""Terminal speeds on a regular grid in air density and ice radius."""

import time

import numpy as np
from reference import drag

start = time.monotonic()
a = np.array(
    [
        drag(
            np.arange(1, 452) * 1.0e-6,
            917.0,
            0.44 + i * 0.005,
            1.64e-5,
            1.0,
            tol=1.0e-10,
        )
        for i in range(51)
    ]
)
assert np.isfinite(a).all() and np.min(a) > 0
np.save("velocity.npy", np.column_stack((np.zeros(len(a)), a)))
print("Particula tabulation", a.shape, time.monotonic() - start)
