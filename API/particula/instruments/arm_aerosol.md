# particula.instruments.arm_aerosol

*module*

Read local ARM NetCDF aerosol observations into measurement products.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L1-L1)

## particula.instruments.arm_aerosol._ACSM_STREAMS

*attribute* · *module attribute*

```python
_ACSM_STREAMS = {'aosacsm.b1', 'aosacsmtofspec.b1'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L25-L25)

## particula.instruments.arm_aerosol._LENGTH

*attribute* · *module attribute*

```python
_LENGTH = {'nm': 1e-09, 'um': 1e-06, 'm': 1.0}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L40-L40)

## particula.instruments.arm_aerosol._PROFILES

*attribute* · *module attribute*

```python
_PROFILES = {item.stream: item for item in ARM_AEROSOL_INSTRUMENTS}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L24-L24)

## particula.instruments.arm_aerosol._UNITS

*attribute* · *module attribute*

```python
_UNITS = {'1/cm^3': ('1/m^3', 1000000.0), 'ug/m^3': ('kg/m^3', 1e-09), 'ng/m^3': ('kg/m^3', 1e-12), 'ng m-3': ('kg/m^3', 1e-12), '1/Mm': ('1/m', 1e-06), 'Mm-1': ('1/m', 1e-06), '%': ('1', 0.01), 'nm': ('m', 1e-09), 's': ('s', 1.0), 'unitless': ('1', 1.0), '1': ('1', 1.0)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L27-L39)

## particula.instruments.arm_aerosol._acsm_context

*function*

```python
def _acsm_context(dataset, stream, columns, context)
```

Keep efficiencies and both time cell edges attached to each scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L171-L231)

## particula.instruments.arm_aerosol._acsm_metadata

*function*

```python
def _acsm_metadata(mass, flag)
```

Keep the file's QC definitions and corresponding stored mass limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L234-L258)

## particula.instruments.arm_aerosol._attribute_value

*function*

```python
def _attribute_value(value)
```

Convert classic and NetCDF-4 attributes to portable manifest values.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L158-L168)

## particula.instruments.arm_aerosol._channel_metadata

*function*

```python
def _channel_metadata(variable, channel)
```

Preserve wavelength selectors and the meanings of instrument states.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L385-L394)

## particula.instruments.arm_aerosol._channel_slice

*function*

```python
def _channel_slice(channel, instrument, variables)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L118-L134)

## particula.instruments.arm_aerosol._column

*function*

```python
def _column(name, array, dtype)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L137-L143)

## particula.instruments.arm_aerosol._flag_metadata

*function*

```python
def _flag_metadata(variable)
```

Keep the source codes paired with their instrument-specific meanings.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L370-L382)

## particula.instruments.arm_aerosol._grid

*function*

```python
def _grid(variables, instrument)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L89-L115)

## particula.instruments.arm_aerosol._indeterminate_bits

*function*

```python
def _indeterminate_bits(attributes)
```

ARM numbers the bits of an ACSM integer flag from one.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L261-L269)

## particula.instruments.arm_aerosol._open

*function*

```python
def _open(path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L43-L59)

## particula.instruments.arm_aerosol._profile

*function*

```python
def _profile(stream, keep_indeterminate)
```

Include stream-specific screening in the measurement identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L397-L408)

## particula.instruments.arm_aerosol._quality_flags

*function*

```python
def _quality_flags(variables, name, dims, index)
```

Read one QC code per observation or a separate code per channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L146-L155)

## particula.instruments.arm_aerosol._read_channel

*function*

```python
def _read_channel(variables, instrument: ArmAerosolInstrument, channel: Channel, grid, *, keep_indeterminate)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L312-L367)

## particula.instruments.arm_aerosol._revision_channels

*function*

```python
def _revision_channels(instrument, dod_version, variables)
```

Use the documented SP2 channels for the revision present in the file.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L294-L309)

## particula.instruments.arm_aerosol._screened_values

*function*

```python
def _screened_values(variables, name, dims, index, *, require_qc=False, allowed_bits=0)
```

Mask a field using its own QC and retain the source codes.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L272-L291)

## particula.instruments.arm_aerosol._stream

*function*

```python
def _stream(dataset, path, requested)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L62-L86)

## particula.instruments.arm_aerosol.read_arm_aerosol

*function*

```python
def read_arm_aerosol(path: str | Path, *, stream: str | None = None, keep_indeterminate: bool = False) -> Measurement
```

Process one local NetCDF file from a supported ARM aerosol stream.

Source fill values, invalid ranges and missing QC become null per
channel. By default any nonzero QC code also masks the observation.

**Parameters**

- `path` (`str | Path`) — Local file to read into memory.
- `stream` (`str | None`) (default: `None`) — Catalog ID for a renamed file without a datastream identifier.
- `keep_indeterminate` (`bool`) (default: `False`) — For ACSM species only, retain a flagged reading if its QC variable assesses every set bit as Indeterminate.

**Returns**

- (`Measurement`) — Measurement with UTC scans, source QC codes, file SHA-256 and
- (`Measurement`) — measured diameter bounds where applicable. ACSM mass concentrations
- (`Measurement`) — are in kg/m³ with ARM's collection efficiency already applied.
- (`Measurement`) — ACSM timestamps mark interval ends. Supplied efficiencies and time
- (`Measurement`) — bounds remain beside each scan, with averaging and QC metadata
- (`Measurement`) — in the profile.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L411-L542)
