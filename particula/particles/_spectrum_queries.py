"""Public spectrum queries with opt-in citation collection.

The archived study runner loads the numerical module directly from its
pinned source file. Keep observation at the public particle API boundary.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from particula.particles._distribution_citations import array_query
from particula.particles.properties import number_spectrum as _spectrum
from particula.particles.properties.number_spectrum import NumberSpectrum


@array_query("particle.distribution.per_decade.edges")
def get_number_per_decade(
    bin_number_density: ArrayLike, diameter_edges: ArrayLike
) -> NDArray[np.float64]:
    """Divide integrated bin densities by their log10 diameter widths.

    Args:
        bin_number_density: Number per m³ with diameter bins on the last axis.
        diameter_edges: Increasing positive diameter boundaries in metres,
            shared across all rows.

    Returns:
        Number per m³ per decade with the input density shape.
    """
    return _spectrum.get_number_per_decade(bin_number_density, diameter_edges)


@array_query("particle.distribution.per_decade.edges")
def get_bin_number_density(
    number_per_decade: ArrayLike, diameter_edges: ArrayLike
) -> NDArray[np.float64]:
    """Integrate number per decade over each diameter interval.

    Args:
        number_per_decade: Number per m³ per decade, bins on the last axis.
        diameter_edges: Increasing positive diameter boundaries in metres,
            shared across all rows.

    Returns:
        Integrated number per m³ per bin with the input density shape.
    """
    return _spectrum.get_bin_number_density(number_per_decade, diameter_edges)


@array_query("particle.distribution.rebin")
def get_rebinned_number_spectrum(
    bin_number_density: ArrayLike,
    source_edges: ArrayLike,
    target_edges: ArrayLike,
) -> NumberSpectrum:
    """Rebin counts assuming constant number per decade within each source bin.

    Args:
        bin_number_density: Number per m³ with source bins on the last axis.
        source_edges: Increasing positive source diameter boundaries in metres.
        target_edges: Increasing positive target diameter boundaries in metres.

    Returns:
        Integrated number per m³ in each target bin and the two tails.
    """
    return _spectrum.get_rebinned_number_spectrum(
        bin_number_density, source_edges, target_edges
    )
