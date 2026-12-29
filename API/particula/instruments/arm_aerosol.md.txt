# particula.instruments.arm_aerosol

*module*

Read local ARM NetCDF aerosol observations into measurement products.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L1-L1)

## particula.instruments.arm_aerosol._ACSM_STREAMS

*attribute* · *module attribute*

```python
_ACSM_STREAMS = {'aosacsm.b1', 'aosacsmtofspec.b1'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L26-L26)

## particula.instruments.arm_aerosol._LENGTH

*attribute* · *module attribute*

```python
_LENGTH = {'nm': 1e-09, 'um': 1e-06, 'm': 1.0}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L49-L49)

## particula.instruments.arm_aerosol._POPS_STREAM

*attribute* · *module attribute*

```python
_POPS_STREAM = 'microaospops1m.b1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L28-L28)

## particula.instruments.arm_aerosol._PROFILES

*attribute* · *module attribute*

```python
_PROFILES = {item.stream: item for item in ARM_AEROSOL_INSTRUMENTS}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L25-L25)

## particula.instruments.arm_aerosol._SP2_STREAM

*attribute* · *module attribute*

```python
_SP2_STREAM = 'aossp2bc60s.b1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L27-L27)

## particula.instruments.arm_aerosol._UNITS

*attribute* · *module attribute*

```python
_UNITS = {'m-3': ('1/m^3', 1.0, 0.0), '1/cm^3': ('1/m^3', 1000000.0, 0.0), 'ug/m^3': ('kg/m^3', 1e-09, 0.0), 'ng/m^3': ('kg/m^3', 1e-12, 0.0), 'ng m-3': ('kg/m^3', 1e-12, 0.0), '1/Mm': ('1/m', 1e-06, 0.0), 'Mm-1': ('1/m', 1e-06, 0.0), '%': ('1', 0.01, 0.0), 'nm': ('m', 1e-09, 0.0), 's': ('s', 1.0, 0.0), 'unitless': ('1', 1.0, 0.0), '1': ('1', 1.0, 0.0), 'Pa': ('Pa', 1.0, 0.0), 'hPa': ('Pa', 100.0, 0.0), 'torr': ('Pa', torr, 0.0), 'K': ('K', 1.0, 0.0), 'degC': ('K', 1.0, zero_Celsius)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L30-L48)

## particula.instruments.arm_aerosol._acsm_context

*function*

```python
def _acsm_context(dataset, stream, columns, context)
```

Keep efficiencies and both time cell edges attached to each scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L262-L299)

## particula.instruments.arm_aerosol._acsm_metadata

*function*

```python
def _acsm_metadata(mass, flag)
```

Keep the file's QC definitions and corresponding stored mass limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L330-L354)

## particula.instruments.arm_aerosol._attribute_value

*function*

```python
def _attribute_value(value)
```

Convert classic and NetCDF-4 attributes to portable manifest values.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L249-L259)

## particula.instruments.arm_aerosol._averaging_context

*function*

```python
def _averaging_context(dataset, profile, columns, context)
```

Keep the timing and calibration of ACSM and SP2 observations.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L390-L409)

## particula.instruments.arm_aerosol._channel_metadata

*function*

```python
def _channel_metadata(variable, channel)
```

Keep source wavelengths, reference conditions and instrument states.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L509-L535)

## particula.instruments.arm_aerosol._channel_slice

*function*

```python
def _channel_slice(channel, instrument, variables)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L209-L225)

## particula.instruments.arm_aerosol._column

*function*

```python
def _column(name, array, dtype)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L228-L234)

## particula.instruments.arm_aerosol._flag_metadata

*function*

```python
def _flag_metadata(variable)
```

Keep the source codes paired with their instrument-specific meanings.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L494-L506)

## particula.instruments.arm_aerosol._grid

*function*

```python
def _grid(variables, instrument)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L178-L206)

## particula.instruments.arm_aerosol._indeterminate_bits

*function*

```python
def _indeterminate_bits(attributes)
```

ARM numbers the bits of an ACSM integer flag from one.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L357-L365)

## particula.instruments.arm_aerosol._open

*function*

```python
def _open(path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L52-L68)

## particula.instruments.arm_aerosol._profile

*function*

```python
def _profile(stream, keep_indeterminate)
```

Include stream-specific screening in the measurement identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L538-L549)

## particula.instruments.arm_aerosol._quality_flags

*function*

```python
def _quality_flags(variables, name, dims, index)
```

Read one QC code per observation or a separate code per channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L237-L246)

## particula.instruments.arm_aerosol._read_channel

*function*

```python
def _read_channel(variables, instrument: ArmAerosolInstrument, channel: Channel, grid, *, keep_indeterminate)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L432-L491)

## particula.instruments.arm_aerosol._screened_values

*function*

```python
def _screened_values(variables, name, dims, index, *, require_qc=False, allowed_bits=0)
```

Mask a field using its own QC and retain the source codes.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L368-L387)

## particula.instruments.arm_aerosol._select_pops_calibration

*function*

```python
def _select_pops_calibration(instrument, variables, profile, requested)
```

Pair one POPS spectrum with its grid and retain ARM's source text.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L98-L141)

## particula.instruments.arm_aerosol._select_sp2

*function*

```python
def _select_sp2(instrument, dod_version, variables)
```

Select the available SP2 channels and their revision-specific QC.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L412-L429)

## particula.instruments.arm_aerosol._sp2_grid

*function*

```python
def _sp2_grid(variables)
```

Keep ARM's size limits without inventing a diameter or median.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L144-L175)

## particula.instruments.arm_aerosol._stream

*function*

```python
def _stream(dataset, path, requested)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L71-L95)

## particula.instruments.arm_aerosol._time_bounds

*function*

```python
def _time_bounds(variables, columns, context, timing)
```

Keep source interval edges and units without moving scan timestamps.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L302-L327)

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
- (`Measurement`) — CAPS extinction, nephelometer total scattering and optional
- (`Measurement`) — hemispheric backscattering (m⁻¹) retain their reported reference
- (`Measurement`) — conditions. Optional pressure (Pa), temperature (K) and
- (`Measurement`) — density factors are screened separately. No density correction is
- (`Measurement`) — applied. CAPS ambient temperature is measured near the instrument.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L552-L698)
