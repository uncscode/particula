"""Module for aerodynamic size and shape factor of a particle in a fluid."""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula.particles._property_citations import (
    observing,
    property_query,
    require_native,
)
from particula.util.validate_inputs import validate_inputs

AERODYNAMIC_SHAPE_FACTOR_DICT = {
    "sphere": 1.0,
    "cube": 1.08,
    "cylinder_avg_aspect_2": 1.09,
    "cylinder_avg_aspect_5": 1.23,
    "cylinder_avg_aspect_10": 1.43,
    "spheres_cluster_3": 1.15,
    "spheres_cluster_4": 1.17,
    "bituminous_coal": 1.08,
    "quartz": 1.36,
    "sand": 1.57,
    "talc": 1.88,
}
_TABULATED = AERODYNAMIC_SHAPE_FACTOR_DICT.copy()


@property_query("particle.transport.aerodynamic_length")
@validate_inputs(
    {
        "physical_length": "nonnegative",
        "physical_slip_correction_factor": "nonnegative",
        "aerodynamic_slip_correction_factor": "positive",
        "density": "positive",
        "reference_density": "positive",
        "aerodynamic_shape_factor": "positive",
    }
)
def get_aerodynamic_length(
    physical_length: Union[float, NDArray[np.float64]],
    physical_slip_correction_factor: Union[float, NDArray[np.float64]],
    aerodynamic_slip_correction_factor: Union[float, NDArray[np.float64]],
    density: Union[float, NDArray[np.float64]],
    reference_density: float = 1000,
    aerodynamic_shape_factor: float = 1.0,
) -> Union[float, NDArray[np.float64]]:
    # pylint: disable=too-many-positional-arguments, too-many-arguments
    """Calculate the aerodynamic length scale of a particle for a given shape.

    The aerodynamic length (d_a) is determined by:

    - d_a = d_p × √( (C_p / C_a) × (ρ / (ρ₀ × χ)) )
        - d_a is the aerodynamic size (m).
        - d_p is the physical size (m).
        - C_p is the slip correction factor for the physical size.
        - C_a is the slip correction factor for the aerodynamic size.
        - ρ is the particle density (kg/m³).
        - ρ₀ is the reference density (kg/m³).
        - χ is the shape factor (dimensionless).

    Each call evaluates the formula once with the two supplied slip
    factors. If the aerodynamic diameter is unknown, recompute C_a at
    each trial diameter until the calculated diameter matches the trial.

    Args:
        physical_length: Physical length scale of the particle (m).
        physical_slip_correction_factor: Slip correction factor for the
            particle's physical size (dimensionless).
        aerodynamic_slip_correction_factor: Positive slip correction factor
            for the particle's aerodynamic size (dimensionless).
        density: Positive particle density in kg/m³.
        reference_density: Positive reference density in kg/m³ (default 1000).
        aerodynamic_shape_factor: Positive dynamic shape factor
            (dimensionless, 1.0 for spheres).

    Returns:
        Aerodynamic length scale (m) with the broadcast shape of the inputs.

    Raises:
        ValueError: If any input is nonfinite, either density, the aerodynamic
            slip correction or the shape factor is nonpositive, or the
            physical length or physical slip correction is negative.

    Examples:
        A 50 µm sphere at the reference density matches itself in the
        same gas. Both slip factors are equal and cancel.

        ``` py title="Sphere at the reference density"
        import particula as par

        diameter = 50e-6  # m
        mean_free_path = 65e-9  # m
        slip = par.particles.get_cunningham_slip_correction(
            2 * mean_free_path / diameter
        )
        aerodynamic = par.particles.get_aerodynamic_length(
            physical_length=diameter,
            physical_slip_correction_factor=slip,
            aerodynamic_slip_correction_factor=slip,
            density=1000,
        )
        print(f"{aerodynamic * 1e6:g} µm")  # 50 µm
        ```

        Now match a 120 nm sphere of density 2000 kg/m³ to a reference
        sphere of density 1000 kg/m³. For Stokes settling without buoyancy,
        equal speeds require equal ρ D² C(D). Use Kn = 2λ/D with mean free
        path λ = 65 nm. For this density ratio the match lies between
        one and two physical diameters.

        ``` py title="Recompute reference slip at each trial diameter"
        from scipy.optimize import brentq
        import particula as par

        diameter = 120e-9  # m
        mean_free_path = 65e-9  # m

        def slip(d):
            return par.particles.get_cunningham_slip_correction(
                2 * mean_free_path / d
            )

        physical_slip = slip(diameter)

        def residual(trial):
            calculated = par.particles.get_aerodynamic_length(
                diameter, physical_slip, slip(trial), density=2000
            )
            return calculated - trial

        equal_slip = par.particles.get_aerodynamic_length(
            diameter, physical_slip, physical_slip, density=2000
        )
        matched = brentq(residual, diameter, 2 * diameter, xtol=1e-18)
        print(f"{equal_slip * 1e9:.2f} nm")  # 169.71 nm
        print(f"{matched * 1e9:.2f} nm")  # 196.28 nm
        ```

        Reusing the physical slip underestimates the diameter because
        the larger reference sphere has a smaller slip correction.

    References:
        - DeCarlo et al. (2004), p. 1191, Eqs. (26)–(29).
          https://doi.org/10.1080/027868290903907
        - Hinds, W.C. (1998). Aerosol Technology: Properties, behavior, and
          measurement of airborne particles (2nd ed.). Wiley-Interscience.
          (pp. 51–53, Section 3.6).
    """
    return physical_length * np.sqrt(
        (physical_slip_correction_factor / aerodynamic_slip_correction_factor)
        * (density / (reference_density * aerodynamic_shape_factor))
    )


@property_query("particle.transport.shape_lookup")
def get_aerodynamic_shape_factor(shape_key: str) -> float:
    """Retrieve the aerodynamic shape factor for a given particle shape.

    The dynamic shape factor χ compares particle drag with the drag on an
    equal-volume sphere at the same speed. For spheres, χ = 1.

    The `cylinder_avg_aspect_2`, `cylinder_avg_aspect_5` and
    `cylinder_avg_aspect_10` keys use Hinds's orientation-averaged cylinder
    factors (1.09, 1.23 and 1.43). The suffix gives the cylinder length
    divided by its diameter. Recompute results that used the previous
    straight-chain factors (1.10, 1.35 and 1.68) for cylinders.

    Args:
        shape_key: String representing the particle's shape
            (e.g. "sphere", "sand").

    Returns:
        The shape factor (dimensionless).

    Examples:
        ``` py title="Example"
        shape_factor = get_aerodynamic_shape_factor("sand")
        # shape_factor = 1.57
        ```

    Raises:
        ValueError: If the shape key is not found in the predefined
            dictionary.

    References:
        - Hinds, W.C. (2007). AAAR tutorial, p. 20, Table 3.2,
          "Dynamic Shape Factors", Cylinder, "Orientation averaged" row.
          https://cires1.colorado.edu/jimenez-group/UsrMtgs/UsersMtg8/HindsAAARTutorial.2007.pdf#page=20
        - Hinds, W.C. (1998). Aerosol Technology: Properties, behavior, and
          measurement of airborne particles (2nd ed.). Wiley-Interscience.
    """
    shape_key = shape_key.strip().lower()  # Clean up the input

    # Retrieve the shape factor from the dictionary, or raise an error
    try:
        value = AERODYNAMIC_SHAPE_FACTOR_DICT[shape_key]
        if observing():
            require_native(
                type(value) is float and _TABULATED.get(shape_key) == value
            )
        return value
    except KeyError as exc:
        raise ValueError(
            f"The shape factor for the shape '{shape_key}' is not available."
        ) from exc
