"""Check the compatibility path for the renamed ion attachment coefficient."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from particula.dynamics.ions.mobility_attachment import (
    get_ion_attachment_coefficient_via_mobility,
    mobility_attachment,
)


@pytest.mark.parametrize("kwargs", [{}, {"ion_radius": 0.4e-9}])
def test_legacy_mobility_attachment_warns_and_forwards(kwargs):
    """Preserve broadcast and optional inputs while identifying the caller."""
    inputs = (35e-9, 2e-19, np.array([-1, 0, 1]), 285, 80000, 2e-25, 1.4e-4, 1)
    expected = get_ion_attachment_coefficient_via_mobility(*inputs, **kwargs)
    with pytest.warns(
        DeprecationWarning,
        match=(
            r"mobility_attachment is deprecated and will be removed in Particula "
            r"0\.5\.0\. Use get_ion_attachment_coefficient_via_mobility instead\."
        ),
    ) as caught:
        actual = mobility_attachment(*inputs, **kwargs)
    assert caught[0].filename == __file__
    assert_array_equal(actual, expected)
