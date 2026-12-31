"""Bulk and individual optics from native particle state."""

from dataclasses import dataclass

import numpy as np

from particula.optics._citations import staged
from particula.optics.cross_sections import get_cross_sections
from particula.optics.mie import get_mie_efficiencies
from particula.optics.population import (
    PopulationOptics,
    _get_bulk_properties,
    get_population_optics,
)
from particula.particles._population import number_density_weights


def _index(values):
    result = np.asarray(values, dtype=np.complex128)
    if (
        not np.all(np.isfinite(result))
        or np.any(result.real <= 0)
        or np.any(result.imag < 0)
    ):
        raise ValueError("Require finite optical indices with n>0 and k>=0")
    return result


def lorentz_lorenz(index):
    """Convert absolute refractive index to Lorentz–Lorenz polarizability."""
    dielectric = _index(index) ** 2
    return (dielectric - 1) / (dielectric + 2)


def mix_refractive_index(index, volume_fraction):
    """Mix absolute indices along the last axis on a volume basis.

    The fractions are dimensionless, nonnegative and sum to one.
    Both inputs broadcast with their common final material axis.
    """
    fraction = np.asarray(volume_fraction, dtype=np.float64)
    if (
        np.any(~np.isfinite(fraction))
        or np.any(fraction < 0)
        or not np.allclose(np.sum(fraction, axis=-1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Optical volume fractions must sum to one")
    mixed = np.sum(fraction * lorentz_lorenz(index), axis=-1)
    return _index(np.sqrt((1 + 2 * mixed) / (1 - mixed)))


@dataclass(frozen=True, init=False)
class OpticalConfig:
    """Prescribed sphere indices for homogeneous or layered population optics.

    Wavelengths are ordered vacuum wavelengths [m]. Supply an absolute
    particle index (scalar or per wavelength), or a species index table
    (wavelength, material) in native particle-material order. Medium index
    is real, positive and constant across the spectrum.

    For a continuous PDF, `pdf_radius="grid"` uses the explicit radius
    nodes as sphere sizes. Choose `"material"` to follow per-particle
    mass changes on a fixed integration grid. Other distributions always
    use material radii.
    """

    wavelength: tuple[float, ...]
    medium_index: float
    particle_index: tuple[complex, ...] | None
    species_index: tuple[tuple[complex, ...], ...] | None
    pdf_radius: str = "grid"

    def __init__(
        self,
        wavelength,
        *,
        particle_index=None,
        species_index=None,
        medium_index=1.0,
        pdf_radius="grid",
    ):
        """Validate and freeze the optical spectrum and PDF size convention."""
        if not isinstance(pdf_radius, str) or pdf_radius not in (
            "grid",
            "material",
        ):
            raise ValueError("pdf_radius must be 'grid' or 'material'")
        if np.iscomplexobj(wavelength) or np.iscomplexobj(medium_index):
            raise ValueError("Wavelength and medium index must be real")
        wave = np.atleast_1d(np.asarray(wavelength, dtype=np.float64))
        medium = float(medium_index)
        if (
            wave.ndim != 1
            or not wave.size
            or np.any(~np.isfinite(wave))
            or np.any(wave <= 0)
            or np.any(np.diff(wave) <= 0)
            or not np.isfinite(medium)
            or medium <= 0
        ):
            raise ValueError(
                "Require increasing positive wavelengths and medium"
            )
        if (particle_index is None) == (species_index is None):
            raise ValueError(
                "Specify either particle or species optical indices"
            )
        prescribed = None
        species = None
        if particle_index is not None:
            prescribed = tuple(
                np.broadcast_to(_index(particle_index), wave.shape)
            )
        else:
            table = _index(species_index)
            if (
                table.ndim != 2
                or table.shape[0] != wave.size
                or not table.shape[1]
            ):
                raise ValueError(
                    "Species indices require (wavelength, material)"
                )
            species = tuple(map(tuple, table))
            if not np.all(np.isfinite(lorentz_lorenz(table))):
                raise ValueError("Species mixing polarizability must be finite")
        object.__setattr__(self, "wavelength", tuple(wave))
        object.__setattr__(self, "medium_index", medium)
        object.__setattr__(self, "particle_index", prescribed)
        object.__setattr__(self, "species_index", species)
        object.__setattr__(self, "pdf_radius", pdf_radius)

    def validate_materials(self, materials):
        """Check the species table against the native material axis."""
        if (
            self.species_index is not None
            and len(self.species_index[0]) != materials
        ):
            raise ValueError("Optical table and particle material axes differ")

    def metadata(self):
        """Return JSON-compatible optical inputs."""
        values = (
            self.particle_index
            if self.species_index is None
            else self.species_index
        )
        index = np.asarray(values)
        metadata = {
            "wavelength_m": list(self.wavelength),
            "medium_index": self.medium_index,
            "index_type": "prescribed"
            if self.species_index is None
            else "species",
            "index_real": index.real.tolist(),
            "index_imag": index.imag.tolist(),
        }
        # Existing optical histories compare serialized metadata exactly.
        if self.pdf_radius != "grid":
            metadata["pdf_radius"] = self.pdf_radius
        return metadata


@staged
def particle_optics(particles, config):
    """Return per-particle Mie efficiencies and cross sections.

    Arrays have axes (box, wavelength, slot). Empty slots have zero radius
    for the optical calculation. Discrete and resolved sizes come from
    material mass and density. Continuous PDFs use their explicit nodes
    unless config.pdf_radius is "material". In that mode a cohort with
    zero representable volume has zero area even if its PDF ordinate
    remains positive. Overflow in occupied material volumes raises
    FloatingPointError.
    """
    if particles.distribution_type == "statistical_particle":
        raise ValueError("use population_optics for statistical particles")
    particles.validate_representation()
    config.validate_materials(particles.n_species)
    active = particles.population > 0
    is_pdf = particles.distribution_type == "continuous_pdf"
    material_pdf = is_pdf and config.pdf_radius == "material"
    if material_pdf:
        # Empty nodes can retain unused mass templates. Use the same
        # representable volume for the sphere size and the mixture.
        with np.errstate(over="raise"):
            volumes = np.divide(
                particles.masses,
                particles.density,
                out=np.zeros_like(particles.masses),
                where=active[..., None],
            )
            total = volumes.sum(axis=-1, keepdims=True)
        volume = total[..., 0]
        active &= volume > 0
        # Preserve the native order of operations unless 3V would overflow
        # or 3V/(4π) would enter the subnormal range before the cube root.
        limits = np.finfo(np.float64)
        extreme = (volume >= limits.max / 3) | (
            active & (volume < limits.tiny * (4 * np.pi / 3))
        )
        ordinary = np.where(extreme, 0.0, volume)
        native_radius = np.cbrt(3.0 * ordinary / (4.0 * np.pi))
        if np.any(extreme):
            native_radius[extreme] = np.cbrt(volume[extreme]) * np.cbrt(
                3.0 / (4.0 * np.pi)
            )
    else:
        native_radius = particles.radius_grid if is_pdf else particles.radii
    radius = np.where(active, native_radius, 0)[:, None, :]
    if config.species_index is None:
        index = np.asarray(config.particle_index)[None, :, None]
    else:
        if not material_pdf:
            volumes = particles.masses / particles.density
            volumes = np.where(active[..., None], volumes, 0)
            total = volumes.sum(axis=-1, keepdims=True)
        if np.any(active & (total[..., 0] <= 0)):
            raise ValueError(
                "Species optics require positive active material volume"
            )
        fraction = np.divide(
            volumes, total, out=np.zeros_like(volumes), where=total > 0
        )
        fraction[..., 0] += total[..., 0] == 0
        index = mix_refractive_index(
            np.asarray(config.species_index)[None, :, None, :],
            fraction[:, None, :, :],
        )
    efficiency = get_mie_efficiencies(
        radius,
        np.asarray(config.wavelength)[None, :, None],
        index,
        config.medium_index,
    )
    return efficiency, get_cross_sections(efficiency, radius)


@staged
def population_optics(
    particles, config, *, core_material=None, statistical_quadrature="rank"
) -> PopulationOptics:
    """Evaluate number-weighted optics on a CPU snapshot.

    A continuous PDF always integrates over its original radius grid.
    By default these nodes also set the optical size, even after growth.
    Set `pdf_radius="material"` in OpticalConfig for wet spheres whose
    per-particle masses evolve at fixed nodes.

    Args:
        particles: Native population. Statistical observations integrate
            weighted nodes, with liquid water after dry species.
        config: OpticalConfig with absolute indices and wavelengths (m).
        core_material: Optional material index for a concentric core. All
            remaining materials form a Lorentz–Lorenz mixed shell. Requires
            species indices and resolved or statistical particle masses.
        statistical_quadrature: Use rank to retain stored chemistry variation
            or subgroup to evaluate one mean per statistical subgroup.

    Returns:
        PopulationOptics with coefficients (m⁻¹) by box and wavelength.
    """
    statistical = particles.distribution_type == "statistical_particle"
    if statistical:
        if core_material is not None and core_material == particles.n_species:
            raise ValueError("the statistical core must be a dry material")
        from particula.particles.statistical_observations import (
            get_observation_nodes,
        )

        particles = get_observation_nodes(
            particles, quadrature=statistical_quadrature
        )
    elif statistical_quadrature != "rank":
        raise ValueError(
            "statistical quadrature requires statistical particles"
        )
    if statistical or core_material is not None:
        return _get_tiled_optics(particles, config, core_material)
    return _get_homogeneous_optics(particles, config)


def _get_homogeneous_optics(particles, config):
    """Reduce native homogeneous spheres over the weighted particle axis."""
    with np.errstate(over="ignore", invalid="ignore"):
        weights = number_density_weights(particles)
    if not np.all(np.isfinite(weights)):
        raise ValueError("Optical number-density weights must be finite")
    if not particles.n_particles:
        zero = np.zeros((particles.n_boxes, len(config.wavelength)))
        config.validate_materials(particles.n_species)
        particles.validate_representation()
        return PopulationOptics(
            zero,
            zero.copy(),
            zero.copy(),
            zero.copy(),
            zero.copy(),
            zero.copy(),
            zero.copy(),
            zero.astype(bool),
            zero.astype(bool),
        )
    efficiency, cross = particle_optics(particles, config)
    return get_population_optics(
        cross, efficiency.asymmetry, weights[:, None, :]
    )


def _get_tiled_optics(particles, config, core_material):
    """Limit material mixing and multipole workspace for resolved nodes.

    Args:
        particles: Resolved slots or statistical quadrature nodes.
        config: Spectrum with vacuum wavelengths (m) and absolute indices.
        core_material: Core column, or None for homogeneous mixing.

    Returns:
        PopulationOptics with intensities normalized after tile reduction.
    """
    from particula.optics.core_shell import _get_core_shell_optics
    from particula.particles.particle_data import ParticleData

    particles.validate_representation()
    config.validate_materials(particles.n_species)
    if particles.distribution_type != "particle_resolved":
        raise ValueError("expected statistical or resolved particles")

    def evaluate(nodes, spectrum):
        """Sum weighted optical coefficients within one bounded tile."""
        if core_material is None:
            return _get_homogeneous_optics(nodes, spectrum)
        return _get_core_shell_optics(nodes, spectrum, core_material)

    active = particles.population > 0
    radius = np.max(particles.radii, where=active, initial=0.0)
    size = 2 * np.pi * radius * config.medium_index / config.wavelength[0]
    if not np.isfinite(size) or size > 10000:
        raise ValueError("size parameter exceeds the Mie domain")
    max_order = int(np.ceil(size + 4.05 * np.cbrt(size) + 2))
    cases = min(1024, 65536 // max_order)
    waves = len(config.wavelength)
    if particles.n_boxes * particles.n_particles * waves <= cases:
        return evaluate(particles, config)
    sums = np.zeros((6, particles.n_boxes, waves))
    width = min(32, cases)
    for start in range(0, waves, width):
        band = slice(start, start + width)
        spectrum = OpticalConfig(
            config.wavelength[band],
            medium_index=config.medium_index,
            particle_index=None
            if config.particle_index is None
            else config.particle_index[band],
            species_index=None
            if config.species_index is None
            else config.species_index[band],
        )
        slots = cases // len(spectrum.wavelength)
        for box in range(particles.n_boxes):
            for first in range(0, particles.n_particles, slots):
                indices = (slice(box, box + 1), slice(first, first + slots))
                nodes = ParticleData(
                    masses=particles.masses[indices],
                    population=particles.population[indices],
                    charge=particles.charge[indices],
                    density=particles.density,
                    volume=particles.volume[box : box + 1],
                    distribution_type="particle_resolved",
                )
                partial = evaluate(nodes, spectrum)
                sums[:5, box, band] += np.stack(partial[:5])[:, 0]
                sums[5, box, band] += (
                    partial.scattering[0] * partial.asymmetry[0]
                )
    return _get_bulk_properties(sums[:5], sums[5])
