# particula.data.sources.arm_met

*module*

Convert a quality-screened ARM surface meteorology observation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/arm_met.py#L1-L1)

## particula.data.sources.arm_met._UNITS

*attribute* · *module attribute*

```python
_UNITS = {'temp_mean': 'degC', 'atmos_pressure': 'kPa', 'rh_mean': '%'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/arm_met.py#L15-L15)

## particula.data.sources.arm_met._file_times

*function*

```python
def _file_times(variable)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/arm_met.py#L81-L106)

## particula.data.sources.arm_met._observed_value

*function*

```python
def _observed_value(name, fields, units, missing_values, row, shape)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/arm_met.py#L18-L34)

## particula.data.sources.arm_met.arm_environment_from_fields

*function*

```python
def arm_environment_from_fields(times_utc: ArrayLike, fields: Mapping[str, ArrayLike], units: Mapping[str, str], when: datetime, *, missing_values: Mapping[str, Sequence[float]] | None = None, other_saturation_ratios: Sequence[float] = (), water_index: int | None = None) -> EnvironmentData
```

Construct one box at an exact timezone-aware observation time.

times_utc is a 1-D datetime64 array interpreted as UTC. Supply temp_mean
(degC), atmos_pressure (kPa), rh_mean (%) and their three qc_ fields on
the same axis. Mask or declare raw missing values before conversion.
Other species' saturation ratios follow model order with water removed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/arm_met.py#L37-L78)

## particula.data.sources.arm_met.read_arm_environment

*function*

```python
def read_arm_environment(path: str | Path, when: datetime, *, other_saturation_ratios: Sequence[float] = (), water_index: int | None = None) -> EnvironmentData
```

Read one exact UTC time from an ARM MET classic NetCDF file.

Requires a time coordinate in seconds since a reference epoch. Use
arm_environment_from_fields for arrays decoded by other file readers.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/arm_met.py#L109-L152)
