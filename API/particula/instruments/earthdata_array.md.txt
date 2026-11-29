# particula.instruments.earthdata_array

*module*

Windowed aerosol retrievals, lidar layers and airborne profiles.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L1-L1)

## particula.instruments.earthdata_array.EarthdataArrayProduct

*class* · *dataclass*

```python
class EarthdataArrayProduct
```

Science fields, colocated coordinates, QA and source metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L32-L40)

### particula.instruments.earthdata_array.EarthdataArrayProduct.fields

*attribute* · *instance attribute*

```python
fields: dict[str, EarthdataVariable]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L38-L38)

### particula.instruments.earthdata_array.EarthdataArrayProduct.metadata

*attribute* · *instance attribute*

```python
metadata: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L39-L39)

### particula.instruments.earthdata_array.EarthdataArrayProduct.product

*attribute* · *instance attribute*

```python
product: EarthdataAerosolProduct
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L36-L36)

### particula.instruments.earthdata_array.EarthdataArrayProduct.source

*attribute* · *instance attribute*

```python
source: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L37-L37)

### particula.instruments.earthdata_array.EarthdataArrayProduct.window

*attribute* · *instance attribute*

```python
window: dict[str, slice]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L40-L40)

### particula.instruments.earthdata_array.EarthdataArrayProduct.__init__

*method*

```python
def __init__(product: EarthdataAerosolProduct, source: Path, fields: dict[str, EarthdataVariable], metadata: dict, window: dict[str, slice]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L0-L0)

## particula.instruments.earthdata_array.EarthdataVariable

*class* · *dataclass*

```python
class EarthdataVariable
```

A masked array with its named axes, units and source attributes.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L22-L29)

### particula.instruments.earthdata_array.EarthdataVariable.attributes

*attribute* · *instance attribute*

```python
attributes: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L29-L29)

### particula.instruments.earthdata_array.EarthdataVariable.dimensions

*attribute* · *instance attribute*

```python
dimensions: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L27-L27)

### particula.instruments.earthdata_array.EarthdataVariable.units

*attribute* · *instance attribute*

```python
units: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L28-L28)

### particula.instruments.earthdata_array.EarthdataVariable.values

*attribute* · *instance attribute*

```python
values: np.ma.MaskedArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L26-L26)

### particula.instruments.earthdata_array.EarthdataVariable.__init__

*method*

```python
def __init__(values: np.ma.MaskedArray, dimensions: tuple[str, ...], units: str | None, attributes: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L0-L0)

## particula.instruments.earthdata_array._dataset

*function*

```python
def _dataset(path: Path) -> Iterator[tuple]
```

Open HDF4 or NetCDF by signature and release the file on exit.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L63-L84)

## particula.instruments.earthdata_array._decode

*function*

```python
def _decode(raw, attrs, hdf4, name)
```

Unpack samples, convert recognized units and retain categorical QA.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L169-L189)

## particula.instruments.earthdata_array._dimensions

*function*

```python
def _dimensions(product, field, names)
```

Map native names to axes shared by science and QA fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L43-L60)

## particula.instruments.earthdata_array._field

*function*

```python
def _field(handle, path, hdf4)
```

Expose a variable with ordered axes, shape and packed attributes.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L87-L110)

## particula.instruments.earthdata_array._identity

*function*

```python
def _identity(path, metadata)
```

Match granule identity and version metadata to a product profile.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L113-L146)

## particula.instruments.earthdata_array._mask_values

*function*

```python
def _mask_values(data, attrs)
```

Mask nonfinite values, fill codes and out-of-range packed samples.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L149-L166)

## particula.instruments.earthdata_array._profile_layout

*function*

```python
def _profile_layout(handle, hdf4, short, paths)
```

Collect axis lengths and check consistency across selected fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L221-L231)

## particula.instruments.earthdata_array._raw_window

*function*

```python
def _raw_window(var, attrs, hdf4, key)
```

Read packed samples and honor unsigned NetCDF metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L192-L218)

## particula.instruments.earthdata_array._resolve_window

*function*

```python
def _resolve_window(axes, window)
```

Expand native-axis slices to contiguous, nonempty index ranges.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L234-L250)

## particula.instruments.earthdata_array.earthdata_array_dimensions

*function*

```python
def earthdata_array_dimensions(path: str | Path) -> dict[str, int]
```

Inspect the native axes of a supported granule before selecting a window.

**Parameters**

- `path` (`str | Path`) — Local HDF4 or NetCDF-compatible granule. Keep the archive basename for products that omit an embedded granule identifier.

**Returns**

- (`dict[str, int]`) — Dimension names and lengths across the profiled science and
- (`dict[str, int]`) — companion variables. Only metadata is read.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L253-L269)

## particula.instruments.earthdata_array.read_earthdata_array

*function*

```python
def read_earthdata_array(path: str | Path, *, window: Mapping[str, slice] | None = None, variables: tuple[str, ...] | None = None) -> EarthdataArrayProduct
```

Read a native window of satellite, lidar or ATom synthesis data.

**Parameters**

- `path` (`str | Path`) — Local granule. Keep its archive basename for products that omit an embedded granule identifier.
- `window` (`Mapping[str, slice] | None`) (default: `None`) — Dimension names mapped to nonempty, unit-stride slices. Omitted axes are read in full. A one-cell slice retains its axis.
- `variables` (`tuple[str, ...] | None`) (default: `None`) — Archive paths of the science variables to read. Defaults to all profiled science variables. Companions are always included.

**Returns**

- (`EarthdataArrayProduct`) — Fields indexed by archive path, with named axes, decoded units,
- (`EarthdataArrayProduct`) — packed source attributes and masks. Apply product-specific quality
- (`EarthdataArrayProduct`) — criteria using the returned QA fields.

**Raises**

- `ValueError` — The product or revision is unrecognized, a requested
variable is unsupported, or the selected window is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_array.py#L272-L323)
