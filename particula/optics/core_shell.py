"""Concentric sphere scattering for number-weighted aerosol populations.

Match tangential fields at both interfaces following Aden and Kerker (1951),
https://doi.org/10.1063/1.1699834. The external wave is outgoing for n+ik.
The direct Riccati–Bessel basis is restricted to moderate size parameters
and weakly attenuating shells to avoid cancellation of growing solutions.
"""

from numbers import Integral

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from particula.optics._citations import record, staged
from particula.optics.cross_sections import get_cross_sections
from particula.optics.mie import (
    MieCoefficients,
    MieEfficiencies,
    _get_efficiencies,
    get_mie_efficiencies,
)
from particula.optics.population import get_population_optics
from particula.optics.state import mix_refractive_index
from particula.particles._population import number_density_weights


def _riccati(function, order, argument):
    """Return z times a spherical Bessel function and its derivative in z."""
    values = function(order, argument)
    return argument * values, argument * function(
        order - 1, argument
    ) - order * values


def _small_basis(order, argument):
    """Scale the Riccati series and its derivative for |z| below 0.1.

    Strip the leading power and double factorial from z*j_n(z) and
    multiply both outputs by z. Negative orders -n-1 give the irregular
    solution up to its leading factor. Eight terms suffice here since
    successive magnitudes decrease by at least a factor of 200.
    """
    term = np.ones(order.shape, dtype=argument.dtype)
    series = term.copy()
    derivative = (order + 1) * term
    for index in range(1, 9):
        term = term * (
            -(argument**2) / (2 * index * (2 * order + 2 * index + 1))
        )
        series += term
        derivative += (order + 1 + 2 * index) * term
    return argument * series, derivative


def _inner_basis(order, argument, *, coating):
    """Normalize fields at small cores before matching both interfaces.

    A common factor cancels from each boundary equation. Normalize the
    core by the leading regular term. On the coating side normalize both
    solutions by the leading irregular term to preserve their ratio.
    """
    small = np.abs(argument[:, 0]) < 0.1
    safe = np.where(small[:, None], 1.0, argument)
    regular, derivative = _riccati(spherical_jn, order, safe)
    if coating:
        irregular, slope = _riccati(spherical_yn, order, safe)
    if np.any(small):
        degree = order[small]
        value = argument[small]
        field, gradient = _small_basis(degree, value)
        if coating:
            irregular[small], slope[small] = _small_basis(-degree - 1, value)
            # -z^(2n+1) / ((2n+1)!! (2n-1)!!)
            factorial = np.cumprod(
                np.arange(1, 2 * int(degree.max()) + 2, 2, dtype=float)
            )
            ratio = (
                -(value ** (2 * degree + 1))
                / factorial[degree]
                / factorial[degree - 1]
            )
            field *= ratio
            gradient *= ratio
        regular[small], derivative[small] = field, gradient
    if coating:
        return regular, derivative, irregular, slope
    return regular, derivative


def _coated_modes(size, inner_size, core, shell):
    """Solve the two boundary conditions for each multipole of coated spheres.

    Args:
        size: External size parameter of each sphere.
        inner_size: External size parameter of the core alone.
        core: Core index relative to the medium.
        shell: Coating index relative to the medium.

    Returns:
        Efficiencies for a bounded batch of nondegenerate spheres.
    """
    if (
        np.any(size > 50)
        or np.any(inner_size < 1e-5)
        or np.any(shell.imag * size > 3)
        or np.any(core.imag * inner_size > 30)
    ):
        raise ValueError(
            "core-shell size or absorption outside supported domain"
        )
    count = np.ceil(size + 4.05 * np.cbrt(size) + 2).astype(np.int64)
    order = np.arange(1, int(count.max()) + 1)
    valid = order <= count[:, None]
    # Avoid evaluating high irregular orders on tiny, padded arguments.
    orders = np.where(valid, order, 1)
    inner = inner_size[:, None]
    outer = size[:, None]
    core_index = core[:, None]
    shell_index = shell[:, None]
    seed, seed_prime = _inner_basis(orders, core_index * inner, coating=False)
    regular, regular_prime, irregular, irregular_prime = _inner_basis(
        orders, shell_index * inner, coating=True
    )
    surface, surface_prime = _riccati(spherical_jn, orders, shell_index * outer)
    second, second_prime = _riccati(spherical_yn, orders, shell_index * outer)
    incident, incident_prime = _riccati(spherical_jn, orders, outer)
    radial, radial_prime = _riccati(spherical_yn, orders, outer)
    outgoing = incident + 1j * radial
    outgoing_prime = incident_prime + 1j * radial_prime

    def solve(inner_scale, outer_scale):
        """Match scaled radial derivatives without dividing by a field node."""
        slope = inner_scale * seed_prime
        first = seed * irregular_prime - slope * irregular
        other = slope * regular - seed * regular_prime
        field = first * surface + other * second
        derivative = outer_scale * (
            first * surface_prime + other * second_prime
        )
        numerator = incident_prime * field - incident * derivative
        denominator = outgoing_prime * field - outgoing * derivative
        return np.divide(
            numerator, denominator, out=np.zeros_like(field), where=valid
        )

    electric = solve(shell_index / core_index, 1 / shell_index)
    magnetic = solve(core_index / shell_index, shell_index)
    result = _get_efficiencies(
        MieCoefficients(electric, magnetic, count),
        size,
        (core.imag == 0) & (shell.imag == 0),
    )
    record("optics.coated")
    return result


@staged
def _get_coated_efficiencies(radius, fraction, wavelength, core, shell, medium):
    """Evaluate wet spheres in bounded tiles, including pure-component limits.

    Radius and wavelength are in metres. Fraction is core volume divided by
    wet volume. All refractive indices are absolute.
    """
    radius, fraction, wavelength, core, shell = np.broadcast_arrays(
        radius, fraction, wavelength, core, shell
    )
    output = MieEfficiencies(
        *(
            np.zeros(
                radius.shape,
                dtype=bool if field == "scattering_valid" else float,
            )
            for field in MieEfficiencies._fields
        )
    )
    size = 2 * np.pi * radius * medium / wavelength
    inner_size = size * np.cbrt(fraction)
    uniform = (fraction == 0) | (fraction == 1) | (core == shell)
    for homogeneous in (False, True):
        indices = np.flatnonzero(uniform == homogeneous)
        for start in range(0, len(indices), 1024):
            tile = indices[start : start + 1024]
            if homogeneous:
                result = get_mie_efficiencies(
                    radius.flat[tile],
                    wavelength.flat[tile],
                    np.where(
                        fraction.flat[tile] == 1,
                        core.flat[tile],
                        shell.flat[tile],
                    ),
                    medium,
                )
            else:
                result = _coated_modes(
                    size.flat[tile],
                    inner_size.flat[tile],
                    core.flat[tile] / medium,
                    shell.flat[tile] / medium,
                )
            for target, values in zip(output, result, strict=True):
                target.flat[tile] = values
    return output


def _get_core_shell_optics(particles, config, core_material):
    """Calculate concentric-sphere coefficients for weighted physical nodes.

    Args:
        particles: Resolved particle data with per-member masses (kg).
        config: OpticalConfig with absolute material indices by wavelength.
        core_material: Column containing the entire spherical core.

    Returns:
        PopulationOptics by box and wavelength. Coefficients are in m⁻¹.

    Raises:
        ValueError: Invalid material mapping or unsupported optical domain.
        FloatingPointError: A boundary system cannot be resolved.
    """
    particles.validate_representation()
    config.validate_materials(particles.n_species)
    if (
        particles.distribution_type != "particle_resolved"
        or config.species_index is None
        or not isinstance(core_material, Integral)
        or isinstance(core_material, bool)
        or not 0 <= core_material < particles.n_species
    ):
        raise ValueError(
            "core-shell requires nodes, species indices and a core material"
        )
    table = np.asarray(config.species_index)
    active = particles.population > 0
    volume = (
        np.where(active[..., None], particles.masses, 0) / particles.density
    )
    core_volume = volume[..., core_material].copy()
    volume[..., core_material] = 0
    shell_volume = volume.sum(-1)
    total = core_volume + shell_volume
    if np.any(active & (total <= 0)):
        raise ValueError(
            "Species optics require positive active material volume"
        )
    fraction = np.divide(
        core_volume, total, out=np.zeros_like(total), where=total > 0
    )
    mixture = np.divide(
        volume,
        shell_volume[..., None],
        out=np.zeros_like(volume),
        where=shell_volume[..., None] > 0,
    )
    mixture[..., 0] += shell_volume == 0
    shell = mix_refractive_index(
        table[None, :, None, :], mixture[:, None, :, :]
    )
    # Preserve the exact supplied index of a single optical material.
    # Mixing roundoff could otherwise create a spurious interface or
    # push a shell at the allowed absorption boundary outside its domain.
    representative = volume.argmax(axis=-1)
    reference = table[:, representative].transpose(1, 0, 2)
    identical = np.all(
        (volume[:, None, :, :] == 0)
        | (table[None, :, None, :] == reference[..., None]),
        axis=-1,
    )
    shell = np.where(identical, reference, shell)
    core = table[None, :, core_material, None]
    radius = np.where(active, particles.radii, 0)[:, None, :]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        efficiency = _get_coated_efficiencies(
            radius,
            fraction[:, None, :],
            np.asarray(config.wavelength)[None, :, None],
            core,
            shell,
            config.medium_index,
        )
    return get_population_optics(
        get_cross_sections(efficiency, radius),
        efficiency.asymmetry,
        number_density_weights(particles)[:, None, :],
    )
