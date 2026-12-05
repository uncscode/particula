"""Example-local fragment and optical kernels, supplied by the experimenter."""

import numpy as np
import warp as wp
from particula.execution.chamber_observation import ChamberResponse
from particula.optics.cross_sections import get_cross_sections
from particula.optics.mie import get_mie_efficiencies

Vector = wp.array(dtype=wp.float64)
Matrix = wp.array2d(dtype=wp.float64)
Indices = wp.array(dtype=int)


@wp.kernel
def fragment(state: Matrix, species: Indices, cal: Vector, signal: Vector):
    """Fragment-equivalent mol/m³ air from the suspended product pools."""
    total = wp.float64(0)
    for cohort in range(1, state.shape[0]):
        total += cal[0] * (
            state[cohort, species[0]] + cal[1] * state[cohort, species[1]]
        )
    signal[0] = total


@wp.kernel
def extinction(geometry: Matrix, species: Indices, cal: Vector, signal: Vector):
    """Integrate a local Mie cross-section approximation over the size cohorts."""
    total = wp.float64(0)
    for cohort in range(geometry.shape[0]):
        ratio = geometry[cohort, 2] / wp.float64(80e-9)
        total += geometry[cohort, 1] * cal[0] * wp.pow(ratio, cal[1])
    signal[0] = total


def responses(gain=1.0, selectivity=0.2):
    """Declare the fragment gain and a locally linear log–log Mie response."""
    radii = 40e-9 * np.exp([-1e-3, 0, 1e-3])
    mie = get_mie_efficiencies(radii, 1064e-9, 1.5)
    ext = get_cross_sections(mie, radii).extinction
    slope = (np.log(ext[2]) - np.log(ext[0])) / 0.002
    operators = (
        ChamberResponse(
            (("fragment", "mol/m3"),),
            ("particle:V", "particle:P"),
            fragment,
            ((0.8, 1.2), (selectivity, selectivity)),
            fields=("state",),
        ),
        ChamberResponse(
            (("extinction_1064", "1/m"),),
            (),
            extinction,
            ((ext[1], ext[1]), (slope, slope)),
            fields=("geometry",),
        ),
    )
    return operators, (gain, selectivity, ext[1], slope)
