# particula.particles.properties.convert_size_distribution

*module*

Convert between different size distribution formats.

SizerConverter uses a conversion strategy to translate between number per
decade, number per bin (PMF) and number per unit diameter (PDF). Conversions
from number per decade infer arithmetic bin edges from the diameter centers.
Use explicit edges when the instrument reports them or the bins are geometric.

**Examples**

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

> **References**
>
> - W. C. Hinds, "Aerosol Technology," 2nd ed., Wiley-Interscience, 1999.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L1-L1)

## particula.particles.properties.convert_size_distribution.ConversionStrategy

*class*

```python
class ConversionStrategy
```

Conversion strategy interface for particle size distribution data.

**Functions**

- `- convert` — Convert distribution data between input and output scales.

Defines an interface for conversion strategies between particle size
distribution formats.

All subclasses must implement the convert method to perform the actual
conversion logic.

**Examples**

``` py title="Subclass Example"
from particula.particles.properties.convert_size_distribution import (
    ConversionStrategy,
)

class CustomStrategy(ConversionStrategy):
    def convert(self, diameters, concentration, inverse=False):
        # Custom conversion logic here
        return concentration
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L51-L97)

### particula.particles.properties.convert_size_distribution.ConversionStrategy.convert

*method*

```python
def convert(diameters: np.ndarray, concentration: np.ndarray, inverse: bool = False) -> np.ndarray
```

Convert distribution data from one scale to another.

**Parameters**

- `diameters` (`np.ndarray`) — Array of particle diameters.
- `concentration` (`np.ndarray`) — The distribution data corresponding to these diameters.
- `inverse` (`bool`) (default: `False`) — If True, reverse the direction of the conversion.

**Returns**

- (`np.ndarray`) — np.ndarray of converted distribution data.

**Raises**

- `NotImplementedError` — If not overridden by a subclass.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L75-L97)

## particula.particles.properties.convert_size_distribution.DNdlogDPtoPDFConversionStrategy

*class*

```python
class DNdlogDPtoPDFConversionStrategy(ConversionStrategy)
```

Bases: `particula.particles.properties.convert_size_distribution.ConversionStrategy`

Conversion strategy for converting between dn/dlogdp and PDF formats.

This strategy first converts dn/dlogdp to PMF, then to PDF, or the
reverse if inverse is True.

**Examples**

``` py title="Example Usage"
import numpy as np
from particula.particles import DNdlogDPtoPDFConversionStrategy

diameters = np.array([1e-7, 2e-7, 3e-7])
dn_dlogdp_data = np.array([1e6, 1e5, 1e4])
strategy = DNdlogDPtoPDFConversionStrategy()
result_pdf = strategy.convert(diameters, dn_dlogdp_data)
# result_pdf is now in PDF format
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L212-L269)

### particula.particles.properties.convert_size_distribution.DNdlogDPtoPDFConversionStrategy.convert

*method*

```python
def convert(diameters: np.ndarray, concentration: np.ndarray, inverse: bool = False) -> np.ndarray
```

Convert between dn/dlogdp and PDF formats.

This method first converts dn/dlogdp to PMF, then to PDF, or the
reverse if inverse is True.

**Parameters**

- `diameters` (`np.ndarray`) — Array of particle diameters.
- `concentration` (`np.ndarray`) — Distribution data in dn/dlogdp or PDF format.
- `inverse` (`bool`) (default: `False`) — If True, convert from PDF to dn/dlogdp; otherwise the opposite.

**Returns**

- (`np.ndarray`) — np.ndarray of the distribution in the target format.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L231-L269)

## particula.particles.properties.convert_size_distribution.DNdlogDPtoPMFConversionStrategy

*class*

```python
class DNdlogDPtoPMFConversionStrategy(ConversionStrategy)
```

Bases: `particula.particles.properties.convert_size_distribution.ConversionStrategy`

Conversion strategy for converting between dn/dlogdp and PMF formats.

**Examples**

``` py title="Example Usage"
import numpy as np
from particula.particles import DNdlogDPtoPMFConversionStrategy

diameters = np.array([1e-7, 2e-7, 3e-7])
dn_dlogdp_conc = np.array([1e6, 1e5, 1e4])
strategy = DNdlogDPtoPMFConversionStrategy()
result = strategy.convert(diameters, dn_dlogdp_conc)
# result is now in PMF format
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L138-L171)

### particula.particles.properties.convert_size_distribution.DNdlogDPtoPMFConversionStrategy.convert

*method*

```python
def convert(diameters: np.ndarray, concentration: np.ndarray, inverse: bool = False) -> np.ndarray
```

Perform the conversion between dn/dlogdp and PMF formats.

**Parameters**

- `diameters` (`np.ndarray`) — Array of particle diameters.
- `concentration` (`np.ndarray`) — Distribution data in dn/dlogdp or PMF format.
- `inverse` (`bool`) (default: `False`) — If True, convert from PMF to dn/dlogdp; otherwise the opposite.

**Returns**

- (`np.ndarray`) — np.ndarray of the distribution in the target format.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L154-L171)

## particula.particles.properties.convert_size_distribution.PMFtoPDFConversionStrategy

*class*

```python
class PMFtoPDFConversionStrategy(ConversionStrategy)
```

Bases: `particula.particles.properties.convert_size_distribution.ConversionStrategy`

Conversion strategy for converting between PMF and PDF formats.

**Examples**

``` py title="Example Usage"
import numpy as np
from particula.particles import PMFtoPDFConversionStrategy

diameters = np.array([1e-7, 2e-7, 3e-7])
PMF_data = np.array([1e6, 1e5, 1e4])
strategy = PMFtoPDFConversionStrategy()
result_pdf = strategy.convert(diameters, PMF_data, inverse=False)
# result_pdf is now in PDF format
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L174-L209)

### particula.particles.properties.convert_size_distribution.PMFtoPDFConversionStrategy.convert

*method*

```python
def convert(diameters: np.ndarray, concentration: np.ndarray, inverse: bool = False) -> np.ndarray
```

Perform the conversion between PMF and PDF formats.

**Parameters**

- `diameters` (`np.ndarray`) — Array of particle diameters.
- `concentration` (`np.ndarray`) — Distribution data in PMF or PDF format.
- `inverse` (`bool`) (default: `False`) — If True, convert from PDF to PMF; otherwise from PMF to PDF.

**Returns**

- (`np.ndarray`) — np.ndarray of the distribution in the target format.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L190-L209)

## particula.particles.properties.convert_size_distribution.SameScaleConversionStrategy

*class*

```python
class SameScaleConversionStrategy(ConversionStrategy)
```

Bases: `particula.particles.properties.convert_size_distribution.ConversionStrategy`

Conversion strategy that returns the input concentration unchanged.

No conversion is performed because the input and output scales are the
same.

**Examples**

```py title="Example Usage"
import numpy as np
from particula.particles import SameScaleConversionStrategy

diameters = np.array([1e-7, 2e-7, 3e-7])
concentration = np.array([1e6, 1e5, 1e4])
strategy = SameScaleConversionStrategy()
result = strategy.convert(diameters, concentration)
# result is identical to concentration
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L100-L135)

### particula.particles.properties.convert_size_distribution.SameScaleConversionStrategy.convert

*method*

```python
def convert(diameters: np.ndarray, concentration: np.ndarray, inverse: bool = False) -> np.ndarray
```

Return the concentration unchanged, since no conversion is needed.

**Parameters**

- `diameters` (`np.ndarray`) — Array of particle diameters (unused).
- `concentration` (`np.ndarray`) — The original distribution data.
- `inverse` (`bool`) (default: `False`) — Flag indicating direction (unused).

**Returns**

- (`np.ndarray`) — np.ndarray identical to the input concentration.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L119-L135)

## particula.particles.properties.convert_size_distribution.SizerConverter

*class*

```python
class SizerConverter
```

A converter that composes a ConversionStrategy.

For conversions between number per decade and number per bin, see
get_distribution_in_dn for the assumed bin widths.

**Examples**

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L272-L320)

### particula.particles.properties.convert_size_distribution.SizerConverter.strategy

*attribute* · *instance attribute*

```python
strategy = strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L301-L301)

### particula.particles.properties.convert_size_distribution.SizerConverter.__init__

*method*

```python
def __init__(strategy: ConversionStrategy)
```

Initializes the converter with a conversion strategy.

**Parameters**

- `strategy` (`ConversionStrategy`) — The strategy to use for conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L295-L301)

### particula.particles.properties.convert_size_distribution.SizerConverter.convert

*method*

```python
def convert(diameters: np.ndarray, concentration: np.ndarray, inverse: bool = False) -> np.ndarray
```

Convert the particle size distribution data.

**Parameters**

- `diameters` (`np.ndarray`) — Array of particle diameters.
- `concentration` (`np.ndarray`) — Distribution data.
- `inverse` (`bool`) (default: `False`) — If True, reverse the conversion direction (if supported).

**Returns**

- (`np.ndarray`) — np.ndarray of the converted distribution.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L303-L320)

## particula.particles.properties.convert_size_distribution.get_distribution_conversion_strategy

*function*

```python
def get_distribution_conversion_strategy(input_scale: str, output_scale: str) -> ConversionStrategy
```

Factory function to obtain a conversion strategy.

**Parameters**

- `input_scale` (`str`) — Scale of the input distribution, e.g. 'dn/dlogdp' or 'pmf'.
- `output_scale` (`str`) — Desired scale of the output distribution, e.g. 'pmf' or 'pdf'.

**Returns**

- (`ConversionStrategy`) — A ConversionStrategy object supporting the requested conversion.

**Raises**

- `ValueError` — If scales are invalid or unsupported.

**Examples**

``` py title="Example Usage"
import numpy as np
from particula.particles import get_distribution_conversion_strategy

diameters = np.array([1e-7, 2e-7, 3e-7])
per_decade = np.array([1e6, 1e5, 1e4])
strategy = get_distribution_conversion_strategy("dn/dlogdp", "pdf")
converted_data = strategy.convert(diameters, per_decade)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L323-L384)

## particula.particles.properties.convert_size_distribution.get_distribution_in_dn

*function*

```python
def get_distribution_in_dn(diameter: np.ndarray, dn_dlogdp: np.ndarray, inverse: bool = False) -> np.ndarray
```

Convert between number density per decade and per diameter bin.

Centers alone do not determine bin edges. For compatibility, each
diameter D uses the forward difference Δ to the next center as its
width. The last width is the previous width squared divided by the
preceding width. The inferred edges D ± Δ/2 are symmetric in linear
diameter. Adjacent bins can overlap or leave gaps on irregular grids.

Multiply by log10(upper / lower) to integrate a bin average, or divide
by the same factor for the inverse. Use get_bin_number_density with
explicit edges for contiguous geometric bins.

**Parameters**

- `diameter` (`np.ndarray`) — Supply a one-dimensional float64 array of at least three finite, positive, strictly increasing diameter centers in metres. Check these conditions before calling. Widths use the input dtype, so squaring a small spacing can underflow in float16.
- `dn_dlogdp` (`np.ndarray`) — Number density per decade (m⁻³ per decade) or, for inverse conversion, per bin (m⁻³). The last axis indexes bins.
- `inverse` (`bool`) (default: `False`) — If True, convert from per bin to per decade.

**Returns**

- (`np.ndarray`) — Number density per bin (m⁻³) or per decade (m⁻³ per decade) with
- (`np.ndarray`) — the input density shape.

**Raises**

- `TypeError` — Either input array is empty.
- `ValueError` — The inferred diameter edges are nonpositive.

**Examples**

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

> **References**
>
> - "dN/dlogD_p and dN/dD_p," TSI Application Note PR-001, 2010.
>     [link](
>     https://tsi.com/getmedia/1621329b-f410-4dce-992b-e21e1584481a/
>     PR-001-RevA_Aerosol-Statistics-AppNote?ext=.pd)

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L387-L469)

## particula.particles.properties.convert_size_distribution.get_pdf_distribution_in_pmf

*function*

```python
def get_pdf_distribution_in_pmf(x_array: np.ndarray, distribution: np.ndarray, to_pdf: bool = True) -> np.ndarray
```

Convert from PMF to PDF or vice versa.

The conversion uses:
- y_pdf = y_PMF / Δx
- y_PMF = y_pdf * Δx
  - Δx is the bin width, determined by consecutive differences in x_array.

**Parameters**

- `x_array` (`np.ndarray`) — An array of diameters/radii for the distribution bins.
- `distribution` (`np.ndarray`) — The original distribution data (PMF or PDF).
- `to_pdf` (`bool`) (default: `True`) — If True, convert from PMF to PDF; if False, from PDF to PMF.

**Returns**

- (`np.ndarray`) — A np.ndarray of the converted distribution data.

**Examples**

```py
import numpy as np
from particula.particles import get_pdf_distribution_in_pmf
x_vals = np.array([1.0, 2.0, 3.0])
PMF = np.array([10.0, 5.0, 2.5])
pdf = get_pdf_distribution_in_pmf(x_vals, PMF, to_pdf=True)
np.testing.assert_allclose(pdf, PMF)  # Each bin has unit width.
```

> **References**
>
> - Detailed bin width discussion in: TSI Application Note
>   "Aerosol Statistics and Densities."

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_size_distribution.py#L472-L517)
