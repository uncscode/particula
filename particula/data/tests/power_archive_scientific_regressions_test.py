"""Independent solar boundary energy accounting for archived observations."""

from datetime import UTC, datetime

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from particula.data.power import PowerHour
from particula.optics.solar import SolarInput


def test_power_zero_direct_fraction_preserves_diffuse_band_integral():
    """The diffuse input follows its prescribed watts and band widths."""
    hour = PowerHour(
        datetime(2022, 7, 15, 14, tzinfo=UTC),
        26.63,
        67.37,
        179.0,
        53.0,
        16.0,
        20.0,
        "test",
        "fixture",
    )
    # Unequal band widths mean integrated energy is distinct from peak
    # spectral density. Zero direct allocation permits a zero zenith cosine.
    shape = SolarInput(
        [400e-9, 550e-9, 800e-9],
        0,
        [0, 0, 0],
        [1, 2, 3],
        [100e-9, 200e-9, 400e-9],
    )
    result = hour.slab_boundary(shape, direct_fraction=0, diffuse_fraction=0.4)
    assert_array_equal(result.direct_normal, 0)
    assert_allclose(
        result.diffuse_horizontal * np.array([100e-9, 200e-9, 400e-9]),
        [8 / 17, 32 / 17, 96 / 17],
        rtol=1e-14,
        atol=0,
    )
