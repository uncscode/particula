"""Convert between different size distribution formats.

SizerConverter uses a conversion strategy to translate between number per
decade, number per bin (PMF) and number per unit diameter (PDF). Conversions
from number per decade infer arithmetic bin edges from the diameter centers.
Use explicit edges when the instrument reports them or the bins are geometric.

Examples:
    For centers 100 nm apart, the first bin spans 50 to 150 nm. Multiply
    the number density per decade by log10(150 / 50) to obtain m⁻³.

    ```py
    import numpy as np
    from particula.particles import get_distribution_conversion_strategy
    from particula.particles.properties.convert_size_distribution import (
        SizerConverter,
    )

    diameters = np.array([1e-7, 2e-7, 3e-7])
    per_decade = np.array([1e6, 1e5, 1e4])
    strategy = get_distribution_conversion_strategy("dn/dlogdp", "pmf")
    converter = SizerConverter(strategy)
    per_bin = converter.convert(diameters, per_decade)
    np.testing.assert_allclose(per_bin[0], 1e6 * np.log10(3))
    ```

    For contiguous geometric bins centered at 0.1, 1 and 10 µm, each
    bin spans one decade. Supply all four diameter edges in metres.

    ```py
    import numpy as np
    from particula.particles import get_bin_number_density

    edges = np.array([1e-7, 1e-6, 1e-5, 1e-4]) / np.sqrt(10)
    per_decade = np.array([1e6, 1e5, 1e4])
    per_bin = get_bin_number_density(per_decade, edges)
    np.testing.assert_allclose(per_bin, per_decade)
    ```

References:
    - W. C. Hinds, "Aerosol Technology," 2nd ed., Wiley-Interscience, 1999.
"""

# pylint: disable=too-few-public-methods

import numpy as np

from particula.particles._distribution_citations import array_query


class ConversionStrategy:
    """Conversion strategy interface for particle size distribution data.

    Methods:
        - convert: Convert distribution data between input and output scales.
    Defines an interface for conversion strategies between particle size
    distribution formats.

    All subclasses must implement the convert method to perform the actual
    conversion logic.

    Examples:
        ``` py title="Subclass Example"
        from particula.particles.properties.convert_size_distribution import (
            ConversionStrategy,
        )

        class CustomStrategy(ConversionStrategy):
            def convert(self, diameters, concentration, inverse=False):
                # Custom conversion logic here
                return concentration
        ```
    """

    def convert(
        self,
        diameters: np.ndarray,
        concentration: np.ndarray,
        inverse: bool = False,
    ) -> np.ndarray:
        """Convert distribution data from one scale to another.

        Args:
            diameters: Array of particle diameters.
            concentration: The distribution data corresponding to these
                diameters.
            inverse: If True, reverse the direction of the conversion.

        Returns:
            np.ndarray of converted distribution data.

        Raises:
            NotImplementedError: If not overridden by a subclass.
        """
        raise NotImplementedError(
            "This method should be overridden by subclasses."
        )


class SameScaleConversionStrategy(ConversionStrategy):
    """Conversion strategy that returns the input concentration unchanged.

    No conversion is performed because the input and output scales are the
    same.

    Examples:
        ```py title="Example Usage"
        import numpy as np
        from particula.particles import SameScaleConversionStrategy

        diameters = np.array([1e-7, 2e-7, 3e-7])
        concentration = np.array([1e6, 1e5, 1e4])
        strategy = SameScaleConversionStrategy()
        result = strategy.convert(diameters, concentration)
        # result is identical to concentration
        ```
    """

    def convert(
        self,
        diameters: np.ndarray,
        concentration: np.ndarray,
        inverse: bool = False,
    ) -> np.ndarray:
        """Return the concentration unchanged, since no conversion is needed.

        Args:
            diameters: Array of particle diameters (unused).
            concentration: The original distribution data.
            inverse: Flag indicating direction (unused).

        Returns:
            np.ndarray identical to the input concentration.
        """
        return concentration


class DNdlogDPtoPMFConversionStrategy(ConversionStrategy):
    """Conversion strategy for converting between dn/dlogdp and PMF formats.

    Examples:
        ``` py title="Example Usage"
        import numpy as np
        from particula.particles import DNdlogDPtoPMFConversionStrategy

        diameters = np.array([1e-7, 2e-7, 3e-7])
        dn_dlogdp_conc = np.array([1e6, 1e5, 1e4])
        strategy = DNdlogDPtoPMFConversionStrategy()
        result = strategy.convert(diameters, dn_dlogdp_conc)
        # result is now in PMF format
        ```
    """

    def convert(
        self,
        diameters: np.ndarray,
        concentration: np.ndarray,
        inverse: bool = False,
    ) -> np.ndarray:
        """Perform the conversion between dn/dlogdp and PMF formats.

        Args:
            diameters: Array of particle diameters.
            concentration: Distribution data in dn/dlogdp or PMF format.
            inverse: If True, convert from PMF to dn/dlogdp; otherwise the
                opposite.

        Returns:
            np.ndarray of the distribution in the target format.
        """
        return get_distribution_in_dn(diameters, concentration, inverse=inverse)


class PMFtoPDFConversionStrategy(ConversionStrategy):
    """Conversion strategy for converting between PMF and PDF formats.

    Examples:
        ``` py title="Example Usage"
        import numpy as np
        from particula.particles import PMFtoPDFConversionStrategy

        diameters = np.array([1e-7, 2e-7, 3e-7])
        PMF_data = np.array([1e6, 1e5, 1e4])
        strategy = PMFtoPDFConversionStrategy()
        result_pdf = strategy.convert(diameters, PMF_data, inverse=False)
        # result_pdf is now in PDF format
        ```
    """

    def convert(
        self,
        diameters: np.ndarray,
        concentration: np.ndarray,
        inverse: bool = False,
    ) -> np.ndarray:
        """Perform the conversion between PMF and PDF formats.

        Args:
            diameters: Array of particle diameters.
            concentration: Distribution data in PMF or PDF format.
            inverse: If True, convert from PDF to PMF; otherwise from PMF
                to PDF.

        Returns:
            np.ndarray of the distribution in the target format.
        """
        return get_pdf_distribution_in_pmf(
            diameters, concentration, to_pdf=not inverse
        )


class DNdlogDPtoPDFConversionStrategy(ConversionStrategy):
    """Conversion strategy for converting between dn/dlogdp and PDF formats.

    This strategy first converts dn/dlogdp to PMF, then to PDF, or the
    reverse if inverse is True.

    Examples:
        ``` py title="Example Usage"
        import numpy as np
        from particula.particles import DNdlogDPtoPDFConversionStrategy

        diameters = np.array([1e-7, 2e-7, 3e-7])
        dn_dlogdp_data = np.array([1e6, 1e5, 1e4])
        strategy = DNdlogDPtoPDFConversionStrategy()
        result_pdf = strategy.convert(diameters, dn_dlogdp_data)
        # result_pdf is now in PDF format
        ```
    """

    @array_query(
        "particle.distribution.per_decade.centers",
        "particle.distribution.linear_width",
        native_only=True,
    )
    def convert(
        self,
        diameters: np.ndarray,
        concentration: np.ndarray,
        inverse: bool = False,
    ) -> np.ndarray:
        """Convert between dn/dlogdp and PDF formats.

        This method first converts dn/dlogdp to PMF, then to PDF, or the
        reverse if inverse is True.

        Args:
            diameters: Array of particle diameters.
            concentration: Distribution data in dn/dlogdp or PDF format.
            inverse: If True, convert from PDF to dn/dlogdp; otherwise the
                opposite.

        Returns:
            np.ndarray of the distribution in the target format.
        """
        if inverse:
            concentration_pmf = get_pdf_distribution_in_pmf(
                diameters, concentration, to_pdf=False
            )
            return get_distribution_in_dn(
                diameters, concentration_pmf, inverse=True
            )
        # if not inverse, then dn/dlogdp to PDF
        concentration_pmf = get_distribution_in_dn(
            diameters, concentration, inverse=False
        )
        return get_pdf_distribution_in_pmf(
            diameters, concentration_pmf, to_pdf=True
        )


class SizerConverter:
    """A converter that composes a ConversionStrategy.

    For conversions between number per decade and number per bin, see
    get_distribution_in_dn for the assumed bin widths.

    Examples:
        ```py
        import numpy as np
        from particula.particles.properties.convert_size_distribution import (
            DNdlogDPtoPMFConversionStrategy,
            SizerConverter,
        )

        diameters = np.array([1e-7, 2e-7, 3e-7])
        per_decade = np.array([1e6, 1e5, 1e4])
        converter = SizerConverter(DNdlogDPtoPMFConversionStrategy())
        per_bin = converter.convert(diameters, per_decade)
        recovered = converter.convert(diameters, per_bin, inverse=True)
        np.testing.assert_allclose(recovered, per_decade)
        ```
    """

    def __init__(self, strategy: ConversionStrategy):
        """Initializes the converter with a conversion strategy.

        Args:
            strategy (ConversionStrategy): The strategy to use for conversion.
        """
        self.strategy = strategy

    def convert(
        self,
        diameters: np.ndarray,
        concentration: np.ndarray,
        inverse: bool = False,
    ) -> np.ndarray:
        """Convert the particle size distribution data.

        Args:
            diameters: Array of particle diameters.
            concentration: Distribution data.
            inverse: If True, reverse the conversion direction
                (if supported).

        Returns:
            np.ndarray of the converted distribution.
        """
        return self.strategy.convert(diameters, concentration, inverse=inverse)


def get_distribution_conversion_strategy(
    input_scale: str, output_scale: str
) -> ConversionStrategy:
    """Factory function to obtain a conversion strategy.

    Args:
        input_scale: Scale of the input distribution, e.g.
            'dn/dlogdp' or 'pmf'.
        output_scale: Desired scale of the output distribution, e.g.
            'pmf' or 'pdf'.

    Returns:
        A ConversionStrategy object supporting the requested conversion.

    Raises:
        ValueError: If scales are invalid or unsupported.

    Examples:
        ``` py title="Example Usage"
        import numpy as np
        from particula.particles import get_distribution_conversion_strategy

        diameters = np.array([1e-7, 2e-7, 3e-7])
        per_decade = np.array([1e6, 1e5, 1e4])
        strategy = get_distribution_conversion_strategy("dn/dlogdp", "pdf")
        converted_data = strategy.convert(diameters, per_decade)
        ```
    """
    # force lower case scales
    input_scale = input_scale.lower()
    output_scale = output_scale.lower()

    if input_scale == output_scale:  # early return for same scales
        return SameScaleConversionStrategy()

    # Validate input and output scales
    valid_input_scales = ["dn/dlogdp", "pmf"]
    valid_output_scales = ["pmf", "pdf"]
    if input_scale not in valid_input_scales:
        raise ValueError(
            f"input_scale '{input_scale}' is not supported."
            + f"Must be one of {valid_input_scales}."
            "Inverse flag can invert the input-output."
        )

    if output_scale not in valid_output_scales:
        raise ValueError(
            f"output_scale '{output_scale}' is not supported."
            + f"Must be one of {valid_output_scales}."
            "Inverse flag can invert the input-output."
        )

    # Determine and return the appropriate conversion strategy
    if input_scale == "dn/dlogdp" and output_scale == "pmf":
        return DNdlogDPtoPMFConversionStrategy()
    if input_scale == "pmf" and output_scale == "pdf":
        return PMFtoPDFConversionStrategy()
    if input_scale == "dn/dlogdp" and output_scale == "pdf":
        return DNdlogDPtoPDFConversionStrategy()
    raise ValueError(
        f"Unsupported conversion from {input_scale} to {output_scale}"
    )


@array_query("particle.distribution.per_decade.centers", native_only=True)
def get_distribution_in_dn(
    diameter: np.ndarray, dn_dlogdp: np.ndarray, inverse: bool = False
) -> np.ndarray:
    """Convert between number density per decade and per diameter bin.

    Centers alone do not determine bin edges. For compatibility, each
    diameter D uses the forward difference Δ to the next center as its
    width. The last width is the previous width squared divided by the
    preceding width. The inferred edges D ± Δ/2 are symmetric in linear
    diameter. Adjacent bins can overlap or leave gaps on irregular grids.

    Multiply by log10(upper / lower) to integrate a bin average, or divide
    by the same factor for the inverse. Use get_bin_number_density with
    explicit edges for contiguous geometric bins.

    Args:
        diameter: Supply a one-dimensional float64 array of at least three
            finite, positive, strictly increasing diameter centers in metres.
            Check these conditions before calling. Widths use the input
            dtype, so squaring a small spacing can underflow in float16.
        dn_dlogdp: Number density per decade (m⁻³ per decade) or, for
            inverse conversion, per bin (m⁻³). The last axis indexes bins.
        inverse: If True, convert from per bin to per decade.

    Returns:
        Number density per bin (m⁻³) or per decade (m⁻³ per decade) with
        the input density shape.

    Raises:
        TypeError: Either input array is empty.
        ValueError: The inferred diameter edges are nonpositive.

    Examples:
        Doubling the centers gives arithmetic edges D/2 and 3D/2. For
        contiguous bins with the same geometric centers, the edges are
        D/√2 and D√2. The two widths differ even though both are finite.

        ```py
        import numpy as np
        from particula.particles import (
            get_bin_number_density,
            get_distribution_in_dn,
        )

        centers = np.array([1e-7, 2e-7, 4e-7])
        per_decade = np.ones(3)
        arithmetic = get_distribution_in_dn(centers, per_decade)
        np.testing.assert_allclose(arithmetic, np.log10(3))

        edges = np.array([1e-7, 2e-7, 4e-7, 8e-7]) / np.sqrt(2)
        geometric = get_bin_number_density(per_decade, edges)
        np.testing.assert_allclose(geometric, np.log10(2))
        ```

    References:
        - "dN/dlogD_p and dN/dD_p," TSI Application Note PR-001, 2010.
            [link](
            https://tsi.com/getmedia/1621329b-f410-4dce-992b-e21e1584481a/
            PR-001-RevA_Aerosol-Statistics-AppNote?ext=.pd)
    """
    # Validate inputs are non-empty arrays
    if len(diameter) == 0 or len(dn_dlogdp) == 0:
        raise TypeError("Both diameter and dn_dlogdp must be numpy arrays.")

    # Compute the bin widths
    delta = np.zeros_like(diameter)
    delta[:-1] = np.diff(diameter)
    delta[-1] = delta[-2] ** 2 / delta[-3]

    # Compute the lower and upper bin edges
    lower = diameter - delta / 2
    upper = diameter + delta / 2

    if np.any(lower <= 0) or np.any(upper <= 0):
        raise ValueError(
            "Sizer conversion requires positive inferred diameter edges. "
            "For geometric bins, supply explicit edges to "
            "get_bin_number_density or get_number_per_decade."
        )

    log_width = np.log10(upper / lower)
    return dn_dlogdp / log_width if inverse else dn_dlogdp * log_width


@array_query("particle.distribution.linear_width", native_only=True)
def get_pdf_distribution_in_pmf(
    x_array: np.ndarray, distribution: np.ndarray, to_pdf: bool = True
) -> np.ndarray:
    """Convert from PMF to PDF or vice versa.

    The conversion uses:
    - y_pdf = y_PMF / Δx
    - y_PMF = y_pdf * Δx
      - Δx is the bin width, determined by consecutive differences in x_array.

    Args:
        x_array: An array of diameters/radii for the distribution bins.
        distribution: The original distribution data (PMF or PDF).
        to_pdf: If True, convert from PMF to PDF; if False, from PDF to PMF.

    Returns:
        A np.ndarray of the converted distribution data.

    Examples:
        ```py
        import numpy as np
        from particula.particles import get_pdf_distribution_in_pmf
        x_vals = np.array([1.0, 2.0, 3.0])
        PMF = np.array([10.0, 5.0, 2.5])
        pdf = get_pdf_distribution_in_pmf(x_vals, PMF, to_pdf=True)
        np.testing.assert_allclose(pdf, PMF)  # Each bin has unit width.
        ```

    References:
        - Detailed bin width discussion in: TSI Application Note
          "Aerosol Statistics and Densities."
    """
    # Calculate the differences between consecutive x_array values for bin
    # widths.
    delta_x_array = np.empty_like(x_array)
    delta_x_array[:-1] = np.diff(x_array)
    # For the last bin, extrapolate the width assuming constant growth
    # rate from the last two bins.
    delta_x_array[-1] = delta_x_array[-2] ** 2 / delta_x_array[-3]

    # Converting PMF to PDF by dividing the PMF values by the bin widths. or
    # Converting PDF to PMF by multiplying the PDF values by the bin widths.
    return (
        distribution / delta_x_array if to_pdf else distribution * delta_x_array
    )
