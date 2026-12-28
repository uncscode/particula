# particula.instruments.arm_aerosol

*module*

Read local ARM NetCDF aerosol observations into measurement products.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L1-L1)

## particula.instruments.arm_aerosol._LENGTH

*attribute* · *module attribute*

```python
_LENGTH = {'nm': 1e-09, 'um': 1e-06, 'm': 1.0}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L39-L39)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L26-L38)

## particula.instruments.arm_aerosol._channel_metadata

*function*

```python
def _channel_metadata(variable, channel)
```

Preserve wavelength selectors and the meanings of instrument states.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L246-L255)

## particula.instruments.arm_aerosol._channel_slice

*function*

```python
def _channel_slice(channel, instrument, variables)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L117-L133)

## particula.instruments.arm_aerosol._column

*function*

```python
def _column(name, array, dtype)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L136-L142)

## particula.instruments.arm_aerosol._flag_metadata

*function*

```python
def _flag_metadata(variable)
```

Keep the source codes paired with their instrument-specific meanings.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L231-L243)

## particula.instruments.arm_aerosol._grid

*function*

```python
def _grid(variables, instrument)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L88-L114)

## particula.instruments.arm_aerosol._open

*function*

```python
def _open(path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L42-L58)

## particula.instruments.arm_aerosol._quality_flags

*function*

```python
def _quality_flags(variables, name, dims, index)
```

Read one QC code per observation or a separate code per channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L145-L154)

## particula.instruments.arm_aerosol._read_channel

*function*

```python
def _read_channel(variables, instrument: ArmAerosolInstrument, channel: Channel, grid)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L190-L228)

## particula.instruments.arm_aerosol._revision_channels

*function*

```python
def _revision_channels(instrument, dod_version, variables)
```

Use the documented SP2 channels for the revision present in the file.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L172-L187)

## particula.instruments.arm_aerosol._screened_values

*function*

```python
def _screened_values(variables, name, dims, index, *, require_qc=False)
```

Mask a field using its own QC and retain the source codes.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L157-L169)

## particula.instruments.arm_aerosol._stream

*function*

```python
def _stream(dataset, path, requested)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L61-L85)

## particula.instruments.arm_aerosol.read_arm_aerosol

*function*

```python
def read_arm_aerosol(path: str | Path, *, stream: str | None = None) -> Measurement
```

Process one local NetCDF file from a supported ARM aerosol stream.

Select the profile from the declared datastream or archive filename. Use
stream (e.g. "aosaps.b1") for a renamed file without an identifier.
Source fill values and nonzero/missing QC become null per channel. UTC
scan rows, original QC codes, measured diameter bounds and the SHA-256
remain available on the returned Measurement. Reads one file into memory.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L258-L367)
