"""Observe public spectrum queries without changing pinned study inputs."""

from functools import wraps

from particula.particles._distribution_citations import array_query
from particula.particles.properties import number_spectrum as _spectrum


@array_query("particle.distribution.per_decade.edges")
@wraps(_spectrum.get_number_per_decade, assigned=("__doc__", "__annotations__"))
def get_number_per_decade(bin_number_density, diameter_edges):
    return _spectrum.get_number_per_decade(bin_number_density, diameter_edges)


@array_query("particle.distribution.per_decade.edges")
@wraps(
    _spectrum.get_bin_number_density, assigned=("__doc__", "__annotations__")
)
def get_bin_number_density(number_per_decade, diameter_edges):
    return _spectrum.get_bin_number_density(number_per_decade, diameter_edges)


@array_query("particle.distribution.rebin")
@wraps(
    _spectrum.get_rebinned_number_spectrum,
    assigned=("__doc__", "__annotations__"),
)
def get_rebinned_number_spectrum(
    bin_number_density, source_edges, target_edges
):
    return _spectrum.get_rebinned_number_spectrum(
        bin_number_density, source_edges, target_edges
    )
