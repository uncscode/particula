# particula.instruments._earthdata_profiles

*module*

Science fields, coordinate variables and quality flags in NASA files.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L1-L1)

## particula.instruments._earthdata_profiles._ATOM_TRAJECTORY

*attribute* · *module attribute*

```python
_ATOM_TRAJECTORY = ArrayProfile('ATom_60s_aerosol_data.nc', ('dndlogd', 'dndlogd_ambRH', 'ext_dry_ambPT', 'ext_ambRHPT'), ('DateTime_UTC', 'latitude', 'longitude', 'gps_altitude', 'ambient_pressure', 'Wavelength', 'Diameter'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L213-L225)

## particula.instruments._earthdata_profiles._CAL_L2

*attribute* · *module attribute*

```python
_CAL_L2 = ('Latitude', 'Longitude', 'Profile_UTC_Time', 'Extinction_QC_Flag_532')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L136-L141)

## particula.instruments._earthdata_profiles._CAL_L3

*attribute* · *module attribute*

```python
_CAL_L3 = ('Latitude_Midpoint', 'Longitude_Midpoint', 'Altitude_Midpoint')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L161-L161)

## particula.instruments._earthdata_profiles._PROFILES

*attribute* · *module attribute*

```python
_PROFILES: dict[str, ArrayProfile] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L20-L20)

## particula.instruments._earthdata_profiles.ArrayProfile

*class* · *dataclass*

```python
class ArrayProfile
```

Expected granule naming convention and science/ancillary fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L6-L12)

### particula.instruments._earthdata_profiles.ArrayProfile.companions

*attribute* · *instance attribute*

```python
companions: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L12-L12)

### particula.instruments._earthdata_profiles.ArrayProfile.filename

*attribute* · *instance attribute*

```python
filename: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L10-L10)

### particula.instruments._earthdata_profiles.ArrayProfile.science

*attribute* · *instance attribute*

```python
science: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L11-L11)

### particula.instruments._earthdata_profiles.ArrayProfile.__init__

*method*

```python
def __init__(filename: str, science: tuple[str, ...], companions: tuple[str, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L0-L0)

## particula.instruments._earthdata_profiles._group

*function*

```python
def _group(prefix: str, names: str) -> tuple[str, ...]
```

Expand space-separated variable names under one archive group.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_earthdata_profiles.py#L15-L17)
