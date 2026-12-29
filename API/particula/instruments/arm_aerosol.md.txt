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

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L43-L43)

## particula.instruments.arm_aerosol._POPS_STREAM

*attribute* · *module attribute*

```python
_POPS_STREAM = 'microaospops1m.b1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L27-L27)

## particula.instruments.arm_aerosol._PROFILES

*attribute* · *module attribute*

```python
_PROFILES = {item.stream: item for item in ARM_AEROSOL_INSTRUMENTS}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L24-L24)

## particula.instruments.arm_aerosol._SP2_STREAM

*attribute* · *module attribute*

```python
_SP2_STREAM = 'aossp2bc60s.b1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L26-L26)

## particula.instruments.arm_aerosol._UNITS

*attribute* · *module attribute*

```python
_UNITS = {'m-3': ('1/m^3', 1.0), '1/cm^3': ('1/m^3', 1000000.0), 'ug/m^3': ('kg/m^3', 1e-09), 'ng/m^3': ('kg/m^3', 1e-12), 'ng m-3': ('kg/m^3', 1e-12), '1/Mm': ('1/m', 1e-06), 'Mm-1': ('1/m', 1e-06), '%': ('1', 0.01), 'nm': ('m', 1e-09), 's': ('s', 1.0), 'unitless': ('1', 1.0), '1': ('1', 1.0)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L29-L42)

## particula.instruments.arm_aerosol._acsm_context

*function*

```python
def _acsm_context(dataset, stream, columns, context)
```

Keep efficiencies and both time cell edges attached to each scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L256-L293)

## particula.instruments.arm_aerosol._acsm_metadata

*function*

```python
def _acsm_metadata(mass, flag)
```

Keep the file's QC definitions and corresponding stored mass limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L324-L348)

## particula.instruments.arm_aerosol._attribute_value

*function*

```python
def _attribute_value(value)
```

Convert classic and NetCDF-4 attributes to portable manifest values.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L243-L253)

## particula.instruments.arm_aerosol._averaging_context

*function*

```python
def _averaging_context(dataset, profile, columns, context)
```

Keep the timing and calibration of ACSM and SP2 observations.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L384-L403)

## particula.instruments.arm_aerosol._channel_metadata

*function*

```python
def _channel_metadata(variable, channel)
```

Preserve wavelength selectors and the meanings of instrument states.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L501-L510)

## particula.instruments.arm_aerosol._channel_slice

*function*

```python
def _channel_slice(channel, instrument, variables)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L203-L219)

## particula.instruments.arm_aerosol._column

*function*

```python
def _column(name, array, dtype)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L222-L228)

## particula.instruments.arm_aerosol._flag_metadata

*function*

```python
def _flag_metadata(variable)
```

Keep the source codes paired with their instrument-specific meanings.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L486-L498)

## particula.instruments.arm_aerosol._grid

*function*

```python
def _grid(variables, instrument)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L172-L200)

## particula.instruments.arm_aerosol._indeterminate_bits

*function*

```python
def _indeterminate_bits(attributes)
```

ARM numbers the bits of an ACSM integer flag from one.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L351-L359)

## particula.instruments.arm_aerosol._open

*function*

```python
def _open(path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L46-L62)

## particula.instruments.arm_aerosol._profile

*function*

```python
def _profile(stream, keep_indeterminate)
```

Include stream-specific screening in the measurement identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L513-L524)

## particula.instruments.arm_aerosol._quality_flags

*function*

```python
def _quality_flags(variables, name, dims, index)
```

Read one QC code per observation or a separate code per channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L231-L240)

## particula.instruments.arm_aerosol._read_channel

*function*

```python
def _read_channel(variables, instrument: ArmAerosolInstrument, channel: Channel, grid, *, keep_indeterminate)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L426-L483)

## particula.instruments.arm_aerosol._screened_values

*function*

```python
def _screened_values(variables, name, dims, index, *, require_qc=False, allowed_bits=0)
```

Mask a field using its own QC and retain the source codes.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L362-L381)

## particula.instruments.arm_aerosol._select_pops_calibration

*function*

```python
def _select_pops_calibration(instrument, variables, profile, requested)
```

Pair one POPS spectrum with its grid and retain ARM's source text.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L92-L135)

## particula.instruments.arm_aerosol._select_sp2

*function*

```python
def _select_sp2(instrument, dod_version, variables)
```

Select the available SP2 channels and their revision-specific QC.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L406-L423)

## particula.instruments.arm_aerosol._sp2_grid

*function*

```python
def _sp2_grid(variables)
```

Keep ARM's size limits without inventing a diameter or median.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L138-L169)

## particula.instruments.arm_aerosol._stream

*function*

```python
def _stream(dataset, path, requested)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L65-L89)

## particula.instruments.arm_aerosol._time_bounds

*function*

```python
def _time_bounds(variables, columns, context, timing)
```

Keep source interval edges and units without moving scan timestamps.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L296-L321)

## particula.instruments.arm_aerosol.read_arm_aerosol

*function*

```python
def read_arm_aerosol(path: str | Path, *, stream: str | None = None, keep_indeterminate: bool = False, pops_calibration: str | None = None) -> Measurement
```

Process one local NetCDF file from a supported ARM aerosol stream.

Source fill values, invalid ranges and missing QC become null per
channel. By default any nonzero QC code also masks the observation.

**Parameters**

- `path` (`str | Path`) — Local file to read into memory.
- `stream` (`str | None`) (default: `None`) — Catalog ID for a renamed file without a datastream identifier.
- `keep_indeterminate` (`bool`) (default: `False`) — For ACSM species only, retain a flagged reading if its QC variable assesses every set bit as Indeterminate.
- `pops_calibration` (`str | None`) (default: `None`) — For microaospops1m.b1 only, select "psl" (default) or "ammonium_sulfate". Each uses its own optical diameter bounds. The selected source calibration attributes remain in the profile.

**Raises**

- `ValueError` — The requested calibration is invalid or unavailable.

**Returns**

- (`Measurement`) — Measurement with UTC scans, source QC codes, file SHA-256 and
- (`Measurement`) — measured diameter bounds where applicable. ACSM mass concentrations
- (`Measurement`) — are in kg/m³ with ARM's collection efficiency already applied.
- (`Measurement`) — ACSM timestamps mark interval ends. Supplied efficiencies and time
- (`Measurement`) — bounds remain beside each scan, with averaging and QC metadata
- (`Measurement`) — in the profile. SP2 retains reported number per bin (m⁻³), size
- (`Measurement`) — limits (m), calibration attributes and time bounds when supplied.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L527-L663)
